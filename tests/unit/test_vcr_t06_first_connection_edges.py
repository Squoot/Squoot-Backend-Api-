"""T-6 (#190): the edges of a call's first connection, and of a call that cannot be restarted.

A restart offer for a call whose first media path has not connected yet is accepted on that same
call, but it buys no extra time: the 15-second first-connection limit is measured from the call's
first offer, whatever restart offers follow, and a call that reaches it ends as **first connection
timed out** (``connect_timeout``) — not as a hang-up, and not as a grace window that expired. A
call whose permission named no session id can never be restarted, so it has no grace window: the
moment its media path goes down (declared dead, or closed with no hang-up) it ends as **media
lost** (``media_lost``). A restart offer that is accepted but whose new media path never connects
ends the call when the grace window measured from the media-down moment expires — not from the
restart offer, and not from the new path giving up.

Everything runs through the voice service's real app, its real offer route, Pipecat's real
``SmallWebRTCRequestHandler``, real ``Settings`` and the real ``_run_voice_session``. The media path
is Pipecat's own ``SmallWebRTCConnection`` class with its real listeners, real ``is_connected``,
real connecting-state monitor and real ``renegotiate`` (which mints a new connection identifier on a
restart); only its SDP negotiation is stood in for (no remote peer exists to connect to). The
pipeline under the call and the brain bridge are doubles; nothing reaches the network.

Time: ``time.monotonic`` and ``time.time`` are both replaced for the test with real time plus one
offset the test advances, so the event loop's clock, Pipecat's ping stamp and anything else reading
either clock see the same jump. ``t`` in each row is virtual seconds from that row's mark.

Out of scope here: the close-cause roll-up (#206).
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
_CONNECT_TIMEOUT = "connect_timeout"
_MEDIA_LOST = "media_lost"
_GRACE_EXPIRED = "grace_expired"
_GRACE_ENV = "CONCIERGE_VOICE_GRACE_WINDOW_SECONDS"
_CONNECT_ENV = "CONCIERGE_VOICE_CONNECT_TIMEOUT_SECONDS"
_REAL_TIME = time.time


@pytest.fixture(autouse=True)
def _clear_settings_cache(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.delenv(_GRACE_ENV, raising=False)
    monkeypatch.delenv(_CONNECT_ENV, raising=False)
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


def _permission(*, subject: str = _CALLER, sid: str | None = _LEASE) -> dict[str, str]:
    """A fresh, really signed permission for one offer — naming the session id ``sid``, or no
    session id at all when ``sid`` is ``None``. Signed at the real wall clock with a long life, so
    a test that has moved its clock forward can still present one."""
    claims: dict[str, object] = {"jti": uuid.uuid4().hex}
    if sid is not None:
        claims["sid"] = sid
    return {
        "X-Voice-Permission": mint_test_artifact(
            subject=subject, now=_REAL_TIME(), expires_in=3600.0, **claims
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
    ``is_connected``, real connecting-state monitor, real ``renegotiate(restart_pc=True)`` (fires
    ``disconnected``, closes the old peer, mints a new pc_id and resets the ping stamp)."""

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

    async def come_up(self) -> None:
        """The media path connects, its data channel arriving open first."""
        self._pc.emit("datachannel", _DataChannel("open"))
        await _settle()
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

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, sid: str | None = _LEASE) -> None:
        import concierge.transport.runner as runner_module

        self.sid = sid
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
        self.key = ""
        """The id the call is tracked and reported under: its session id, or with none, the
        connection identifier it started on."""

    async def post(self, *, pc_id: str | None = None, restart: bool = False) -> httpx.Response:
        body: dict[str, Any] = {"sdp": await _offer_sdp(), "type": "offer"}
        if pc_id is not None:
            body["pc_id"] = pc_id
        if restart:
            body["restart_pc"] = True
        return await self.client.post("/webrtc/offer", json=body, headers=_permission(sid=self.sid))

    async def dial(self) -> SmallWebRTCConnection:
        """A first offer, answered, its pipeline running; the media path not yet connected."""
        response = await self.post()
        assert response.status_code == 200, response.text
        await _until(lambda: len(self.ran) == len(self.peers) == 1)
        await _settle()
        peer = self.peers[0]
        self.key = self.sid if self.sid is not None else peer.pc_ids[0]
        assert self.registry.active_session_ids() == [self.key]
        return peer

    async def start_call(self) -> SmallWebRTCConnection:
        """A first offer, its pipeline running, its media path connected with its data channel
        open — and no sign of life on it yet."""
        peer = await self.dial()
        await peer.come_up()
        assert peer.is_connected()
        return peer

    async def restart(self, peer: SmallWebRTCConnection) -> str:
        """A restart offer naming ``peer``'s newest connection identifier, accepted on that same
        call; returns the connection identifier the answer names."""
        before = peer.restarts
        response = await self.post(pc_id=peer.pc_ids[-1], restart=True)
        assert response.status_code == 200, response.text
        assert peer.restarts == before + 1, "the restart must reach the call's own connection"
        assert len(self.peers) == len(self.stages) == 1, "the restart started a second call"
        pc_id = response.json()["pc_id"]
        assert pc_id == peer.pc_id and pc_id not in peer.pc_ids[:-1], "no new connection id"
        return str(pc_id)

    def assert_live(self, when: str) -> None:
        assert self.reporter.reports == [], f"the call ended {when}: {self.reported()}"
        assert self.registry.active_session_ids() == [self.key], f"the call is not live {when}"
        assert len(self.ran) == 1 and not self.tasks[0].cancelled, f"pipeline torn down {when}"

    def reported(self) -> list[tuple[str, str]]:
        return [(r.session_id, str(r.reason)) for r in self.reporter.reports]

    async def assert_ended_as(self, reason: str, when: str) -> None:
        with contextlib.suppress(AssertionError):
            await _until(lambda: bool(self.reporter.reports))
        assert self.reporter.reports, f"the call was still live {when}"
        assert self.reported() == [(self.key, reason)], f"{when}: {self.reported()}"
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


# --- FR-059 / FR-060 ----------------------------------------------------------------------------


async def test_tc077a_a_restart_before_the_first_connection_keeps_the_first_offers_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-059 (TC-077): a call whose first path has not connected takes a restart offer at t=10 s
    on that same call; no path ever connects, so the call ends as first connection timed out at
    t=15 s from the first offer."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        clock.mark()
        peer = await app.dial()
        assert not peer.is_connected()

        await clock.at(10.0)
        await app.restart(peer)
        app.assert_live("as its restart offer was accepted (t=10 s)")

        await clock.at(14.5)
        app.assert_live("before the first-connection limit (t=14.5 s)")

        await clock.at(15.5)
        await app.assert_ended_as(
            _CONNECT_TIMEOUT, "at t=15.5 s, past the 15 s limit from the first offer"
        )
    finally:
        await app.aclose()


async def test_tc077b_restart_offers_never_move_the_first_connection_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-060 (TC-077): restart offers at t=5 s and t=12 s, before any path connected, do not
    re-measure the first-connection limit: the call ends as first connection timed out at t=15 s
    from the first offer, not 15 s after either restart."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        clock.mark()
        peer = await app.dial()

        await clock.at(5.0)
        await app.restart(peer)
        await clock.at(12.0)
        await app.restart(peer)

        await clock.at(14.5)
        app.assert_live("before the first-connection limit (t=14.5 s)")

        await clock.at(15.5)
        await app.assert_ended_as(
            _CONNECT_TIMEOUT, "at t=15.5 s: the limit runs from the first offer, not a restart"
        )
    finally:
        await app.aclose()


# --- FR-061 -------------------------------------------------------------------------------------


async def test_tc078a_a_call_with_no_session_id_ends_at_once_when_declared_dead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-061 (TC-078): a connected call whose permission named no session id, with one sign of
    life at t=0 and none after, is declared dead at t=3 s and ends there as media lost — no grace
    window."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch, sid=None)
    try:
        peer = await app.start_call()
        clock.mark()
        await peer.ping()
        assert peer._last_received_time is not None, "Pipecat's own handler never saw the ping"

        await clock.quiet_until(2.5)
        app.assert_live("before its path was declared dead (t=2.5 s)")

        await clock.quiet_until(3.5)
        await app.assert_ended_as(_MEDIA_LOST, "at t=3.5 s, once its path was declared dead")
    finally:
        await app.aclose()


async def test_tc078b_a_call_with_no_session_id_ends_at_once_when_its_path_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-061 (TC-078): a connected call whose permission named no session id ends as media lost
    the moment its path closes with no hang-up — at once, with no grace window, and not as a
    hang-up."""
    app = _VoiceApp(monkeypatch, sid=None)
    try:
        peer = await app.start_call()
        await peer.ping()

        await peer.drop()
        await app.assert_ended_as(_MEDIA_LOST, "as its path closed, with no time passing")
    finally:
        await app.aclose()


# --- EC-012 -------------------------------------------------------------------------------------


async def test_tc087a_a_restart_whose_path_never_connects_ends_with_the_window_from_the_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-012 (TC-087): a connected call's path closes with no hang-up at t=0; a restart offer at
    t=30 s is accepted and its new path starts connecting but never connects (Pipecat gives it up
    60 s later). The call ends as grace window expired at t=120 s, measured from the close — not
    from the restart offer, and not from the new path giving up."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        await peer.ping()

        clock.mark()
        await peer.drop()
        app.assert_live("as its path closed (t=0)")

        await clock.at(30.0)
        await app.restart(peer)
        await peer._state("connecting")
        await _settle()

        await clock.at(95.0)
        app.assert_live("after the new path gave up connecting (t=90 s)")

        await clock.at(119.5)
        app.assert_live("before the grace window from the close ended (t=119.5 s)")

        await clock.at(120.5)
        await app.assert_ended_as(_GRACE_EXPIRED, "at t=120.5 s, 120 s after the close")
    finally:
        await app.aclose()


async def test_tc087b_a_restart_after_a_declared_dead_path_never_connects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-012 (TC-087): a connected call's last sign of life is at t=0, so its path is declared
    dead at t=3 s; a restart offer at t=20 s is accepted but its new path never connects. The call
    ends as grace window expired at t=123 s, measured from the media-down moment."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        clock.mark()
        await peer.ping()
        await clock.quiet_until(6.0)

        await clock.at(20.0)
        await app.restart(peer)

        await clock.at(122.5)
        app.assert_live("before the grace window from t=3 s ended (t=122.5 s)")

        await clock.at(123.5)
        await app.assert_ended_as(_GRACE_EXPIRED, "at t=123.5 s, 120 s after it was declared dead")
    finally:
        await app.aclose()
