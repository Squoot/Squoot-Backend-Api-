"""T-5 (#189): a lost media path is noticed from its data-channel ping, within seconds.

A **sign of life** is the client's keep-alive on the call's data channel: a text message starting
``ping``, the only message Pipecat's own ``SmallWebRTCConnection`` counts (it stamps
``_last_received_time`` from it). After a call's first connection, a path that has had at least one
sign of life and then none for 3 seconds is **declared dead**: that is a media-down moment, so the
call's grace window (T-4, #188) starts there. A path that has never had one is never declared dead.
A sign of life arriving on a declared-dead path before the window ends **restores** it — no restart
offer needed — and the next media-down moment is set afresh. A replaced path that is connected
while its data channel is still opening is not restored.

Everything runs through the voice service's real app, its real offer route, Pipecat's real
``SmallWebRTCRequestHandler``, real ``Settings`` and the real ``_run_voice_session``. The media path
is Pipecat's own ``SmallWebRTCConnection`` class with its real listeners, real ``is_connected`` and
real ``renegotiate``; only its SDP negotiation is stood in for (no remote peer exists to connect
to). A data channel arrives the way aiortc delivers one (the peer connection's ``datachannel``
event) and a ping arrives as that channel's ``message`` event, so Pipecat's own handler is what
records it. The pipeline under the call and the brain bridge are doubles; nothing reaches the
network.

Time: ``time.monotonic`` and ``time.time`` are both replaced for the test with real time plus one
offset the test advances, so the event loop's clock, Pipecat's ping stamp and anything else reading
either clock see the same jump. ``t`` in each row is virtual seconds from that row's mark. Silence
that a row expects to be noticed is stepped through a quarter-second at a time, as real time would
pass, so a dead path is noticed when it goes quiet rather than when the test jumps far past it.

Out of scope here, and asserted by the tasks that own them: what a restore re-speaks and how the
gap is recorded (TC-103's and TC-063's re-speak checks), and first-connection edges (#190).
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from pipecat.transports.smallwebrtc.connection import (
    SmallWebRTCConnection as _VendorConnection,
)
from pyee.asyncio import AsyncIOEventEmitter

from concierge.config import get_settings
from concierge.transport.capacity import HeartbeatOutcome, SessionEndReport
from concierge.transport.runner import create_app
from concierge.transport.session import VoiceSessionRegistry

from ._helpers import mint_test_artifact, permission_verifier_for_tests

_CALLER = "caller-1"
_LEASE = "lease-1"
_GRACE_EXPIRED = "grace_expired"
_GRACE_ENV = "CONCIERGE_VOICE_GRACE_WINDOW_SECONDS"
_REAL_TIME = time.time


@pytest.fixture(autouse=True)
def _clear_settings_cache(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.delenv(_GRACE_ENV, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@asynccontextmanager
async def _noop_lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield


async def _until(predicate: Any, *, seconds: float = 2.0) -> None:
    for _ in range(int(seconds / 0.005)):
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition never held")


async def _settle() -> None:
    """Let every callback a clock move made due run to completion."""
    for _ in range(10):
        await asyncio.sleep(0.001)


class _Clock:
    """``time.monotonic`` and ``time.time`` as real time plus one offset the test advances."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._real_monotonic = time.monotonic
        self._real_time = time.time
        self._offset = 0.0
        self._origin = self()
        monkeypatch.setattr(time, "monotonic", self)
        monkeypatch.setattr(time, "time", lambda: self._real_time() + self._offset)

    def __call__(self) -> float:
        return self._real_monotonic() + self._offset

    @property
    def t(self) -> float:
        return self() - self._origin

    def mark(self) -> None:
        """Make now ``t=0``."""
        self._origin = self()

    async def at(self, t: float) -> None:
        """Jump to ``t`` virtual seconds past the mark, then let whatever fell due run."""
        jump = self._origin + t - self()
        assert jump >= -0.05, f"the clock only moves forward (t={t})"
        self._offset += max(jump, 0.0)
        await _settle()

    async def quiet_until(self, t: float, *, step: float = 0.25) -> None:
        """Let time pass to ``t`` in small steps, as it would for real, with nothing arriving."""
        while self.t < t - 1e-6:
            await self.at(min(self.t + step, t))

    async def pinging(self, peer: SmallWebRTCConnection, *, start: float, last: float) -> None:
        """A sign of life every second on ``peer``'s path, from ``start`` to ``last`` inclusive."""
        n = 0
        while start + n <= last + 1e-6:
            await self.at(start + n)
            await peer.ping()
            n += 1


def _permission(*, subject: str = _CALLER, sid: str = _LEASE) -> dict[str, str]:
    """A fresh, really signed permission for one offer. Signed at the real wall clock with a long
    life, so a test that has moved its clock forward can still present one."""
    return {
        "X-Voice-Permission": mint_test_artifact(
            subject=subject, sid=sid, jti=uuid.uuid4().hex, now=_REAL_TIME(), expires_in=3600.0
        )
    }


_OFFER_SDP: list[str] = []


async def _offer_sdp() -> str:
    """A real, parseable offer (audio + data channel) from a throwaway aiortc peer with no ICE
    servers, made once per module."""
    if not _OFFER_SDP:
        from aiortc import RTCConfiguration, RTCPeerConnection

        pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        try:
            pc.addTransceiver("audio", direction="sendrecv")
            pc.createDataChannel("chat")
            await pc.setLocalDescription(await pc.createOffer())
            _OFFER_SDP.append(pc.localDescription.sdp)
        finally:
            await pc.close()
    return _OFFER_SDP[0]


class _Answer:
    def __init__(self) -> None:
        self.sdp = "v=0\r\n"
        self.type = "answer"


class _DataChannel(AsyncIOEventEmitter):
    """An aiortc ``RTCDataChannel`` as Pipecat sees it: an event emitter with a ``readyState``."""

    def __init__(self, ready_state: str) -> None:
        super().__init__()
        self.label = "chat"
        self.readyState = ready_state
        self.sent: list[str] = []

    def send(self, message: str) -> None:
        self.sent.append(message)


class SmallWebRTCConnection(_VendorConnection):
    """Pipecat's own connection class (so its ids read ``SmallWebRTCConnection#n-<hex>``), real in
    everything but SDP negotiation: real listeners on a real aiortc peer connection, real
    ``is_connected``, real ``renegotiate(restart_pc=True)`` (fires ``disconnected``, closes the
    old peer, mints a new pc_id and resets the ping stamp)."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.pc_ids = [self.pc_id]
        self.restarts = 0

    async def _create_answer(self, sdp: str, type: str) -> None:
        self._answer = _Answer()  # type: ignore[assignment]

    async def renegotiate(self, sdp: str, type: str, restart_pc: bool = False) -> None:
        if restart_pc:
            self.restarts += 1
        await super().renegotiate(sdp=sdp, type=type, restart_pc=restart_pc)
        if self.pc_id != self.pc_ids[-1]:
            self.pc_ids.append(self.pc_id)

    async def _state(self, state: str) -> None:
        """The peer connection reaches ``state``; Pipecat's own handler decides what fires."""
        self._pc._RTCPeerConnection__connectionState = state  # type: ignore[attr-defined]
        await self._handle_new_connection_state()

    async def open_channel(self, ready_state: str = "open") -> None:
        """The caller's data channel arrives, as aiortc delivers it."""
        self._pc.emit("datachannel", _DataChannel(ready_state))
        await _settle()

    async def come_up(self, *, channel: str | None = "open") -> None:
        """The media path connects; its data channel (if any) arrives in ``channel`` state first."""
        if channel is not None:
            await self.open_channel(channel)
        await self._state("connected")
        await _settle()

    async def ping(self) -> None:
        """One sign of life on the data channel."""
        assert self._data_channel is not None, "a ping needs the data channel"
        self._data_channel.emit("message", "ping")
        for _ in range(5):
            await asyncio.sleep(0)

    async def drop(self) -> None:
        """The media path closes with no hang-up message."""
        await self._state("closed")
        await _settle()

    async def quiesce(self) -> None:
        """Cancel the vendor's own timers so none outlives the test."""
        self._cancel_monitoring_connecting_state()
        self._cancel_data_channel_timeout()
        task = getattr(self, "_renegotiation_task", None)
        if task is not None:
            task.cancel()


class _PipelineTask:
    """A pipeline task double: ``cancel`` releases the runner waiting on it, like a real one."""

    def __init__(self) -> None:
        self.cancelled = False
        self.ended = asyncio.Event()

    async def cancel(self) -> None:
        self.cancelled = True
        self.ended.set()

    async def queue_frame(self, frame: Any) -> None:
        return None


class _Reporter:
    def __init__(self) -> None:
        self.reports: list[SessionEndReport] = []

    async def report_ended(self, report: SessionEndReport) -> None:
        self.reports.append(report)

    async def report_heartbeat(self, session_id: str) -> HeartbeatOutcome:
        return HeartbeatOutcome.RENEWED


class _Bridge:
    def __init__(self) -> None:
        self.ended: list[str] = []

    async def end_session(self, session_id: str, *, bearer_token: str) -> None:
        self.ended.append(session_id)


class _VoiceApp:
    """The voice app through its real offer endpoint, Pipecat's real request handler and the real
    ``_run_voice_session``. Each pipeline starts its transport the way Pipecat's input transport
    does (``connect()``), then runs until something ends it, like a real one."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import concierge.transport.runner as runner_module

        self.peers: list[SmallWebRTCConnection] = []
        self.tasks: list[_PipelineTask] = []
        self.ran: list[_PipelineTask] = []
        self.stages: list[dict[str, Any]] = []
        self.reporter = _Reporter()
        self.bridge = _Bridge()
        self._runner_module = runner_module
        self._sessions_before = set(runner_module._SESSION_TASKS)
        harness = self

        def _peer(**kwargs: Any) -> SmallWebRTCConnection:
            peer = SmallWebRTCConnection(**kwargs)
            harness.peers.append(peer)
            return peer

        async def _realtime_stages(**kwargs: Any) -> Any:
            harness.stages.append(kwargs)
            return object()

        def _task(*_args: Any, **_kwargs: Any) -> _PipelineTask:
            task = _PipelineTask()
            harness.tasks.append(task)
            return task

        class _Runner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            async def run(self, task: Any) -> None:
                harness.ran.append(task)
                await harness.stages[-1]["webrtc_connection"].connect()
                await task.ended.wait()

        monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
        monkeypatch.setenv("CONCIERGE_VOICE_STUN_SERVERS", "")  # no STUN: never reach the network
        monkeypatch.setattr(
            "pipecat.transports.smallwebrtc.request_handler.SmallWebRTCConnection", _peer
        )
        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stages)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", _task)
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _Runner)
        self.app = create_app(
            lifespan_=_noop_lifespan,
            permission_verifier=permission_verifier_for_tests(),
            capacity_reporter=self.reporter,
        )
        self.app.state.brain_bridge = self.bridge
        self.registry: VoiceSessionRegistry = self.app.state.voice_sessions
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://voice.test"
        )

    async def post(
        self, *, pc_id: str | None = None, restart: bool = False, subject: str = _CALLER
    ) -> httpx.Response:
        body: dict[str, Any] = {"sdp": await _offer_sdp(), "type": "offer"}
        if pc_id is not None:
            body["pc_id"] = pc_id
        if restart:
            body["restart_pc"] = True
        return await self.client.post(
            "/webrtc/offer", json=body, headers=_permission(subject=subject)
        )

    async def dial(self) -> SmallWebRTCConnection:
        """A first offer, answered, its pipeline running; the media path not yet connected."""
        response = await self.post()
        assert response.status_code == 200, response.text
        await _until(lambda: len(self.ran) == len(self.peers) == 1)
        await _settle()
        return self.peers[0]

    async def start_call(self) -> SmallWebRTCConnection:
        """A first offer, its pipeline running, its media path connected with its data channel
        open — and no sign of life on it yet."""
        peer = await self.dial()
        await peer.come_up()
        assert peer.is_connected()
        return peer

    def assert_live(self, when: str) -> None:
        assert self.reporter.reports == [], f"the call ended {when}: {self.reported()}"
        assert self.registry.active_session_ids() == [_LEASE], f"the call is not live {when}"
        assert len(self.ran) == 1 and not self.tasks[0].cancelled, f"pipeline torn down {when}"

    def reported(self) -> list[tuple[str, str]]:
        return [(r.session_id, str(r.reason)) for r in self.reporter.reports]

    async def assert_ended_by_grace(self, when: str) -> None:
        with contextlib.suppress(AssertionError):
            await _until(lambda: bool(self.reporter.reports))
        assert self.reporter.reports, f"the call was still live {when}"
        assert self.reported() == [(_LEASE, _GRACE_EXPIRED)], f"{when}: {self.reported()}"
        assert self.registry.active_session_ids() == []
        assert self.tasks[0].cancelled, "the call's pipeline must be torn down"

    async def aclose(self) -> None:
        """Every caller hangs up, including a call still in setup when the test stopped."""
        for _ in range(500):  # ~5s
            ours = self._runner_module._SESSION_TASKS - self._sessions_before
            if not ours:
                break
            for task in self.tasks:
                task.ended.set()
            await asyncio.sleep(0.01)
        for peer in self.peers:
            await peer.quiesce()
        await self.client.aclose()


# --- FR-034 / NFR-003 ---------------------------------------------------------------------------


async def test_tc045a_a_path_quiet_for_three_seconds_is_declared_dead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-034 (TC-045): a connected call whose path had one sign of life at t=0 and none after is
    declared dead at t=3 s — its grace window starts there, so, never restored, the call ends as
    grace window expired at t=123 s."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        clock.mark()
        await peer.ping()
        assert peer._last_received_time is not None, "Pipecat's own handler never saw the ping"

        await clock.quiet_until(6.0)
        app.assert_live("6 s after the last sign of life")

        await clock.at(122.5)
        app.assert_live("before a window started at t=3 s ended (t=122.5 s)")

        await clock.at(123.5)
        await app.assert_ended_by_grace("at t=123.5 s, 3 s + 120 s after the last sign of life")
    finally:
        await app.aclose()


async def test_tc045b_a_lost_path_is_declared_dead_within_five_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NFR-003 (TC-045): a path with a sign of life every second to t=10 s, then none, is declared
    dead no later than 5 s after that last sign — the call ends as grace window expired by
    t=10 + 5 + 120 s."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        clock.mark()
        await clock.pinging(peer, start=0.0, last=10.0)

        await clock.quiet_until(16.0)
        app.assert_live("at t=16 s (the grace window, not the call, starts)")

        await clock.at(135.5)
        await app.assert_ended_by_grace("at t=135.5 s: not declared dead within 5 s of t=10 s")
    finally:
        await app.aclose()


async def test_tc045c_a_path_pinging_every_second_is_never_declared_dead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-034 (TC-045): a path with a sign of life every second for 60 s is never declared dead in
    that minute; once the signs stop at t=60 s it is declared dead at t=63 s, so the call ends at
    t=183 s — not at any earlier window's end."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        clock.mark()
        await clock.pinging(peer, start=0.0, last=60.0)
        app.assert_live("after 60 s of a sign of life every second")

        await clock.quiet_until(66.0)
        await clock.at(182.5)
        app.assert_live("before a window started at t=63 s ended (t=182.5 s)")

        await clock.at(183.5)
        await app.assert_ended_by_grace("at t=183.5 s, 3 s + 120 s after the last sign of life")
    finally:
        await app.aclose()


# --- FR-067 -------------------------------------------------------------------------------------


async def test_tc089_a_path_that_never_pinged_is_never_declared_dead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-067 (TC-089): a connected call whose path has never had a sign of life is not declared
    dead in 60 s; when the media stack then reports the path closed, that close starts the grace
    window — the call ends at t=60 + 120 s, not 120 s after any earlier moment."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        clock.mark()
        await clock.quiet_until(60.0, step=1.0)
        app.assert_live("after 60 s with no sign of life ever")

        await peer.drop()
        app.assert_live("as the never-pinged path closed (t=60 s)")

        await clock.at(179.5)
        app.assert_live("before a window started by the close at t=60 s ended (t=179.5 s)")

        await clock.at(180.5)
        await app.assert_ended_by_grace("at t=180.5 s, 120 s after the close")
    finally:
        await app.aclose()


# --- FR-079 / EC-023 ----------------------------------------------------------------------------


async def _declared_dead_then_resumed(monkeypatch: pytest.MonkeyPatch, *, resume_at: float) -> None:
    """Last sign of life at t=0, declared dead at t=3 s, signs resume at ``resume_at`` on the same
    path and keep coming every second to t=125.5 s, then stop. Restored: the t=3 s window is
    cleared, the call is live past t=123 s, no restart offer is ever made, and the next media-down
    moment is the next declared-dead one, at t=128.5 s (call ends at t=248.5 s)."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        first_pc_id = peer.pc_id
        clock.mark()
        await peer.ping()

        await clock.quiet_until(resume_at)
        await peer.ping()
        await clock.pinging(peer, start=resume_at + 1.0, last=125.5)
        app.assert_live("at t=125.5 s, after its signs of life resumed on the same path")
        assert peer.restarts == 0 and peer.pc_id == first_pc_id, "no restart offer was made"
        assert len(app.peers) == len(app.stages) == 1, "the same call, on the same path"

        await clock.quiet_until(131.0)
        await clock.at(248.0)
        app.assert_live("before a window started at t=128.5 s ended (t=248 s)")

        await clock.at(249.0)
        await app.assert_ended_by_grace("at t=249 s, 3 s + 120 s after the last sign of life")
    finally:
        await app.aclose()


async def test_tc103a_pings_resuming_on_a_dead_path_restore_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-079 (TC-103): a path declared dead at t=3 s whose signs of life resume at t=4.5 s, inside
    its grace window, is restored without a restart offer: the window is cleared."""
    await _declared_dead_then_resumed(monkeypatch, resume_at=4.5)


async def test_tc103b_a_quiet_data_channel_is_restored_without_a_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-023 (TC-103): the data channel goes quiet for 5 s with no network change and the client
    does not restart; the path is declared dead, then restored when its signs of life resume — no
    restart offer needed, and the call carries on past the cleared window's end."""
    await _declared_dead_then_resumed(monkeypatch, resume_at=5.0)


# --- glossary restored --------------------------------------------------------------------------


async def test_tc063_a_connected_path_with_its_data_channel_still_opening_is_not_restored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """glossary restored (TC-063): a restart offer accepted at t=0 replaces the path; the new path
    connects but its data channel never opens. That is not restored: the call ends as grace
    window expired when the window ends at t=120 s."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        await peer.ping()

        clock.mark()
        response = await app.post(pc_id=peer.pc_id, restart=True)
        assert response.status_code == 200, response.text
        assert peer.restarts == 1, "the restart must reach the call's own connection"
        assert len(app.stages) == 1, "the restart started a second call"

        await peer.come_up(channel="connecting")
        assert peer.is_connected(), "Pipecat itself calls this path connected"
        assert peer._data_channel is not None and peer._data_channel.readyState != "open"

        await clock.at(119.5)
        app.assert_live("before the grace window ended (t=119.5 s)")

        await clock.at(120.5)
        await app.assert_ended_by_grace(
            "at t=120.5 s: a connected path whose data channel never opened was taken as restored"
        )
    finally:
        await app.aclose()


# --- glossary media-down ------------------------------------------------------------------------


async def test_tc101a_a_refused_restart_is_not_the_media_down_moment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """glossary media-down (TC-101): a live call with a sign of life every second; a restart offer
    refused 403 at t=0 is not a media-down moment, the path declared dead at t=50 s is — the call
    ends at t=170 s, not t=120 s."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        first_pc_id = peer.pc_id
        await peer.ping()

        clock.mark()
        refused = await app.post(pc_id=peer.pc_id, restart=True, subject="caller-2")
        assert refused.status_code == 403, refused.text
        assert refused.json() == {"detail": "restart_not_permitted"}
        assert peer.restarts == 0 and peer.pc_id == first_pc_id, "the refused offer reached it"

        await clock.pinging(peer, start=0.0, last=47.0)
        await clock.quiet_until(53.0)

        await clock.at(120.5)
        app.assert_live("at t=120.5 s: the refused offer at t=0 started the grace window")
        await clock.at(169.5)
        app.assert_live("before a window started at t=50 s ended (t=169.5 s)")

        await clock.at(170.5)
        await app.assert_ended_by_grace("at t=170.5 s, 120 s after the path was declared dead")
    finally:
        await app.aclose()


async def test_tc101b_the_media_down_moment_is_set_again_after_a_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """glossary media-down (TC-101): down at t=0 (declared dead), restored at t=10 s (signs of life
    resume), down again at t=50 s (declared dead) — the call ends at t=170 s, not t=120 s."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        clock.mark()
        await peer.ping()
        await clock.quiet_until(3.0)  # declared dead: the first media-down moment
        clock.mark()

        await clock.quiet_until(10.0)
        await clock.pinging(peer, start=10.0, last=47.0)  # restored at t=10 s
        await clock.quiet_until(53.0)  # declared dead again at t=50 s

        await clock.at(120.5)
        app.assert_live("at t=120.5 s: the first media-down moment was not cleared by the restore")
        await clock.at(169.5)
        app.assert_live("before a window started at t=50 s ended (t=169.5 s)")

        await clock.at(170.5)
        await app.assert_ended_by_grace("at t=170.5 s, 120 s after the second media-down moment")
    finally:
        await app.aclose()
