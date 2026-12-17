"""T-21 (#205): a dropped call is diagnosable from its call-flow lines.

Every change of a call's media condition, every accepted restart offer (its attempt number and how
long its answer took), every restored media path (the gap from its last sign of life) and the route
type each time the path connects is one call-flow step (``observability/call_flow.py``): one
``call_flow event=… call_id=… seq=…`` line on the ``concierge.call_flow`` logger, which is what
CloudWatch holds. The steps this task adds, and their fields:

* ``media_state`` — ``state`` (the call's media condition), ``stack_state`` (the media stack's own
  connection state, aiortc's ``connectionState``) and ``since_first_offer_ms``;
* ``restart_accepted`` — ``attempt`` (1 for the call's first accepted restart offer) and
  ``answer_ms`` (receipt of the offer to its answer);
* ``media_restored`` — ``gap_ms``, from the last sign of life before the media-down moment to the
  restore;
* ``media_route`` — ``route_type``: host, srflx, prflx, relay or unknown, read from the caller-side
  candidate of the selected pair (``telemetry.route_type``), never an address.

Everything runs through the voice service's real app, its real offer route, Pipecat's real
``SmallWebRTCRequestHandler``, real ``Settings``, the real ``_run_voice_session`` and the real
recorder it builds per call. The media path is Pipecat's own ``SmallWebRTCConnection`` class; only
its SDP negotiation is stood in for, except in the route-type row, where two real aiortc peers
connect in-process over host candidates with no ICE servers. The pipeline under the call and the
brain bridge are doubles; nothing reaches the network.

Out of scope here: the close cause (#206). NFR-004 (a restart answered within 2 s on STUN-only
routes in production) is checked by hand (MT-003).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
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

from ._helpers import mint_test_artifact, permission_verifier_for_tests

_CALLER = "caller-1"
_LEASE = "lease-1"
_GRACE_ENV = "CONCIERGE_VOICE_GRACE_WINDOW_SECONDS"
_REAL_TIME = time.time
_FLOW_LOGGER = "concierge.call_flow"


@pytest.fixture(autouse=True)
def _clear_settings_cache(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.delenv(_GRACE_ENV, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def flow(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    caplog.set_level(logging.INFO, logger=_FLOW_LOGGER)
    return caplog


def _steps(caplog: pytest.LogCaptureFixture, event: str) -> list[dict[str, str]]:
    """Every call-flow line for ``event``, in order, as its ``key=value`` fields."""
    steps: list[dict[str, str]] = []
    for record in caplog.records:
        if record.name != _FLOW_LOGGER:
            continue
        fields = dict(part.split("=", 1) for part in record.getMessage().split()[1:] if "=" in part)
        if fields.get("event") == event:
            steps.append(fields)
    return steps


def _lines(caplog: pytest.LogCaptureFixture, event: str) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == _FLOW_LOGGER and f"event={event} " in record.getMessage() + " "
    ]


def _call_id(caplog: pytest.LogCaptureFixture) -> str:
    starts = _steps(caplog, "session_start")
    assert len(starts) == 1, f"one session_start expected: {starts}"
    return starts[0]["call_id"]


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


def _rtc_peer() -> Any:
    """A caller-side aiortc peer with no ICE servers (aiortc's default asks Google's STUN)."""
    from aiortc import RTCConfiguration, RTCPeerConnection

    pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    pc.addTransceiver("audio", direction="sendrecv")
    pc.createDataChannel("chat")
    return pc


async def _offer_sdp() -> str:
    """A real, parseable offer (audio + data channel) from a throwaway aiortc peer, made once."""
    if not _OFFER_SDP:
        pc = _rtc_peer()
        try:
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
    """Pipecat's own connection class, real in everything but SDP negotiation: real listeners on a
    real aiortc peer connection, real ``is_connected``, real ``renegotiate(restart_pc=True)``
    (fires ``disconnected``, closes the old peer, mints a new pc_id, resets the ping stamp).
    ``answer_delay`` stands in for how long the media negotiation takes."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.restarts = 0
        self.answer_delay = 0.0

    async def _create_answer(self, sdp: str, type: str) -> None:
        if self.answer_delay:
            await asyncio.sleep(self.answer_delay)
        self._answer = _Answer()  # type: ignore[assignment]

    async def renegotiate(self, sdp: str, type: str, restart_pc: bool = False) -> None:
        if restart_pc:
            self.restarts += 1
        await super().renegotiate(sdp=sdp, type=type, restart_pc=restart_pc)

    async def _state(self, state: str) -> None:
        """The peer connection reaches ``state``; Pipecat's own handler decides what fires."""
        self._pc._RTCPeerConnection__connectionState = state  # type: ignore[attr-defined]
        await self._handle_new_connection_state()

    async def come_up(self, *, channel: str | None = "open") -> None:
        """The media path connects; its data channel (if any) arrives in ``channel`` state first."""
        if channel is not None:
            self._pc.emit("datachannel", _DataChannel(channel))
            await _settle()
        await self._state("connected")
        await _settle()

    async def ping(self) -> None:
        """One sign of life on the data channel."""
        assert self._data_channel is not None, "a ping needs the data channel"
        self._data_channel.emit("message", "ping")
        for _ in range(5):
            await asyncio.sleep(0)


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
    async def end_session(self, session_id: str, *, bearer_token: str) -> None:
        return None


class _VoiceApp:
    """The voice app through its real offer endpoint, Pipecat's real request handler and the real
    ``_run_voice_session``. Each pipeline starts its transport the way Pipecat's input transport
    does (``connect()``), then runs until something ends it. ``real_media`` builds Pipecat's
    connection unchanged, so a real caller peer can connect to it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, real_media: bool = False) -> None:
        import concierge.transport.runner as runner_module

        self.peers: list[Any] = []
        self.tasks: list[_PipelineTask] = []
        self.ran: list[_PipelineTask] = []
        self.stages: list[dict[str, Any]] = []
        self.reporter = _Reporter()
        self._runner_module = runner_module
        self._sessions_before = set(runner_module._SESSION_TASKS)
        harness = self

        def _peer(**kwargs: Any) -> Any:
            peer = _VendorConnection(**kwargs) if real_media else SmallWebRTCConnection(**kwargs)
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
        self.app.state.brain_bridge = _Bridge()
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://voice.test"
        )

    async def post(
        self, *, pc_id: str | None = None, restart: bool = False, sdp: str | None = None
    ) -> httpx.Response:
        body: dict[str, Any] = {"sdp": sdp or await _offer_sdp(), "type": "offer"}
        if pc_id is not None:
            body["pc_id"] = pc_id
        if restart:
            body["restart_pc"] = True
        return await self.client.post("/webrtc/offer", json=body, headers=_permission())

    async def dial(self) -> SmallWebRTCConnection:
        """A first offer, answered, its pipeline running; the media path not yet connected."""
        response = await self.post()
        assert response.status_code == 200, response.text
        await _until(lambda: len(self.ran) == len(self.peers) == 1)
        await _settle()
        peer: SmallWebRTCConnection = self.peers[0]
        return peer

    async def start_call(self) -> SmallWebRTCConnection:
        """A first offer, its pipeline running, its media path connected with its data channel
        open — and no sign of life on it yet."""
        peer = await self.dial()
        await peer.come_up()
        assert peer.is_connected()
        return peer

    async def restart(self, peer: SmallWebRTCConnection) -> None:
        """An accepted restart offer naming the path's current connection identifier."""
        restarts = peer.restarts
        response = await self.post(pc_id=peer.pc_id, restart=True)
        assert response.status_code == 200, response.text
        assert peer.restarts == restarts + 1, "the restart must reach the call's own connection"
        assert len(self.stages) == 1, "the restart started a second call"

    def assert_live(self, when: str) -> None:
        assert self.reporter.reports == [], f"the call ended {when}"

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
            peer._cancel_monitoring_connecting_state()
            peer._cancel_data_channel_timeout()
            task = getattr(peer, "_renegotiation_task", None)
            if task is not None:
                task.cancel()
        await self.client.aclose()


def _ms(step: dict[str, str], key: str) -> float:
    assert key in step, f"the {step.get('event')} line carries no {key}: {step}"
    return float(step[key])


# --- FR-026 -------------------------------------------------------------------------------------


async def test_tc026_each_media_condition_change_is_one_record_timed_from_the_first_offer(
    monkeypatch: pytest.MonkeyPatch, flow: pytest.LogCaptureFixture
) -> None:
    """FR-026 (TC-026): a call whose first offer arrives at t=0, connects at t=1 s, is declared
    dead at t=4 s (last sign of life t=1 s) and is restored at t=6 s when its signs of life resume
    gets exactly one ``media_state`` record per change — three in all — each carrying the media
    stack's own state and the milliseconds since the first offer; nothing more while it stays up."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        clock.mark()
        peer = await app.dial()
        call_id = _call_id(flow)
        before = len(_steps(flow, "media_state"))

        await clock.at(1.0)
        await peer.come_up()
        await peer.ping()
        with contextlib.suppress(AssertionError):
            await _until(lambda: len(_steps(flow, "media_state")) > before)
        connected = _steps(flow, "media_state")[before:]
        assert len(connected) == 1, f"one record when the path connected, got {connected}"

        await clock.quiet_until(6.0)
        down = _steps(flow, "media_state")[before + 1 :]
        assert len(down) == 1, f"one record when the path was declared dead, got {down}"

        await peer.ping()  # restored: signs of life resume on the same path
        await clock.pinging(peer, start=7.0, last=10.0)
        app.assert_live("while restored and pinging")
        changes = _steps(flow, "media_state")[before:]
        assert len(changes) == 3, f"one record per change (up, down, restored), got {changes}"

        for step in changes:
            assert step["call_id"] == call_id, "a change logged under another call's id"
            assert step.get("state"), f"no media condition on {step}"
            assert step.get("stack_state") == "connected", f"not the stack's own state: {step}"
        states = [step["state"] for step in changes]
        assert states[0] != states[1] != states[2], f"a record that is not a change: {states}"

        elapsed = [_ms(step, "since_first_offer_ms") for step in changes]
        assert 900 <= elapsed[0] <= 1400, f"connected at t=1 s, logged {elapsed[0]} ms"
        assert 3900 <= elapsed[1] <= 4700, f"declared dead at t=4 s, logged {elapsed[1]} ms"
        assert 5900 <= elapsed[2] <= 6400, f"restored at t=6 s, logged {elapsed[2]} ms"
    finally:
        await app.aclose()


# --- FR-027 -------------------------------------------------------------------------------------


async def test_tc027_each_accepted_restart_offer_is_recorded_with_its_attempt_number(
    monkeypatch: pytest.MonkeyPatch, flow: pytest.LogCaptureFixture
) -> None:
    """FR-027 (TC-027): two accepted restart offers on one call are recorded as two
    ``restart_accepted`` steps under the call's id, with attempt 1 and attempt 2."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        call_id = _call_id(flow)
        await peer.ping()

        await app.restart(peer)
        await peer.come_up()
        await peer.ping()
        await app.restart(peer)
        await peer.come_up()

        with contextlib.suppress(AssertionError):
            await _until(lambda: len(_steps(flow, "restart_accepted")) >= 2)
        restarts = _steps(flow, "restart_accepted")
        assert [step.get("attempt") for step in restarts] == ["1", "2"], restarts
        assert all(step["call_id"] == call_id for step in restarts), restarts
    finally:
        await app.aclose()


# --- FR-077 -------------------------------------------------------------------------------------


async def test_tc099_a_restart_record_carries_its_receipt_to_answer_milliseconds(
    monkeypatch: pytest.MonkeyPatch, flow: pytest.LogCaptureFixture
) -> None:
    """FR-077 (TC-099): an accepted restart offer whose media negotiation takes 200 ms is
    recorded with ``answer_ms`` of at least 200 — from its receipt to its answer, not some other
    span of the call."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        await peer.ping()

        peer.answer_delay = 0.2
        await app.restart(peer)

        with contextlib.suppress(AssertionError):
            await _until(lambda: bool(_steps(flow, "restart_accepted")))
        restarts = _steps(flow, "restart_accepted")
        assert len(restarts) == 1, f"one accepted restart, recorded {restarts}"
        answered = _ms(restarts[0], "answer_ms")
        assert 200 <= answered < 2000, f"a 200 ms negotiation recorded as {answered} ms"
    finally:
        await app.aclose()


# --- FR-028 -------------------------------------------------------------------------------------


async def test_tc028a_a_restore_gap_is_measured_from_the_last_sign_of_life(
    monkeypatch: pytest.MonkeyPatch, flow: pytest.LogCaptureFixture
) -> None:
    """FR-028 (TC-028): last sign of life at t=0, declared dead (the media-down moment) at t=3 s,
    restored at t=4 s when signs of life resume — the ``media_restored`` record carries a gap of
    about 4000 ms, not the 1000 ms since the media-down moment."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        call_id = _call_id(flow)
        clock.mark()
        await peer.ping()

        await clock.quiet_until(4.0)
        await peer.ping()
        await _settle()

        with contextlib.suppress(AssertionError):
            await _until(lambda: bool(_steps(flow, "media_restored")))
        restored = _steps(flow, "media_restored")
        assert len(restored) == 1, f"one restore, recorded {restored}"
        assert restored[0]["call_id"] == call_id
        gap = _ms(restored[0], "gap_ms")
        assert 3700 <= gap <= 4400, f"a 4 s gap from the last sign of life recorded as {gap} ms"
    finally:
        await app.aclose()


async def test_tc028b_a_replaced_path_gap_is_measured_from_the_last_sign_of_life(
    monkeypatch: pytest.MonkeyPatch, flow: pytest.LogCaptureFixture
) -> None:
    """FR-028 (TC-028): last sign of life at t=0, a restart offer accepted at t=2 s (the
    media-down moment) and its new path restored at t=4 s — the ``media_restored`` record carries
    about 4000 ms, not the 2000 ms since the media-down moment."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        call_id = _call_id(flow)
        clock.mark()
        await peer.ping()

        await clock.quiet_until(2.0)
        await app.restart(peer)
        await clock.at(4.0)
        await peer.come_up()

        with contextlib.suppress(AssertionError):
            await _until(lambda: bool(_steps(flow, "media_restored")))
        restored = _steps(flow, "media_restored")
        assert len(restored) == 1, f"one restore, recorded {restored}"
        assert restored[0]["call_id"] == call_id
        gap = _ms(restored[0], "gap_ms")
        assert 3700 <= gap <= 4400, f"a 4 s gap from the last sign of life recorded as {gap} ms"
    finally:
        await app.aclose()


# --- FR-029 -------------------------------------------------------------------------------------


async def test_tc029_a_call_connected_over_host_candidates_records_route_type_host(
    monkeypatch: pytest.MonkeyPatch, flow: pytest.LogCaptureFixture
) -> None:
    """FR-029 (TC-029): a real caller peer and the service's real Pipecat connection, in-process,
    no ICE servers, connect over host candidates — the call's ``media_route`` record names route
    type ``host``, and carries no address."""
    from aiortc import RTCSessionDescription

    app = _VoiceApp(monkeypatch, real_media=True)
    caller = _rtc_peer()
    try:
        await caller.setLocalDescription(await caller.createOffer())
        response = await app.post(sdp=caller.localDescription.sdp)
        assert response.status_code == 200, response.text
        answer = response.json()
        await caller.setRemoteDescription(
            RTCSessionDescription(sdp=answer["sdp"], type=answer["type"])
        )

        await _until(lambda: len(app.peers) == 1 and len(app.ran) == 1, seconds=5.0)
        server = app.peers[0]
        await _until(lambda: server.pc.connectionState == "connected", seconds=15.0)
        call_id = _call_id(flow)

        with contextlib.suppress(AssertionError):
            await _until(lambda: bool(_steps(flow, "media_route")), seconds=3.0)
        routes = _steps(flow, "media_route")
        assert len(routes) == 1, f"one connect, recorded {routes}"
        assert routes[0]["call_id"] == call_id
        assert routes[0].get("route_type") == "host", routes[0]
        for line in _lines(flow, "media_route"):
            assert not re.search(r"\b\d{1,3}(\.\d{1,3}){3}\b", line), f"an address: {line}"
            assert "port=" not in line and "ip=" not in line, line
    finally:
        await caller.close()
        await app.aclose()
        for peer in app.peers:
            await peer.disconnect()


async def _negotiated_peer(remote_type: str | None) -> Any:
    """A real aiortc peer with its ICE transports gathered; when ``remote_type`` is given, every
    transport's selected pair has a caller-side candidate of that type."""
    from aioice.candidate import Candidate
    from aioice.ice import CandidatePair

    pc = _rtc_peer()
    await pc.setLocalDescription(await pc.createOffer())
    if remote_type is not None:
        for transport in pc._RTCPeerConnection__iceTransports:
            ice = transport._connection
            remote = Candidate(
                foundation="remote1",
                component=1,
                transport="udp",
                priority=1,
                host="192.0.2.10",
                port=50000,
                type=remote_type,
            )
            ice._nominated[1] = CandidatePair(ice._protocols[0], remote)
    return pc


async def test_tc105_route_type_is_read_from_the_selected_pairs_caller_candidate() -> None:
    """FR-029 (TC-105): the selected-pair read names the caller-side candidate's type — relay,
    prflx, srflx, host — and ``unknown`` when the media path has no selected pair."""
    from concierge.transport import telemetry

    read: dict[str | None, str] = {}
    for remote_type in ("relay", "prflx", "srflx", "host", None):
        pc = await _negotiated_peer(remote_type)
        try:
            read[remote_type] = telemetry.route_type(pc)  # type: ignore[attr-defined]
        finally:
            await pc.close()
    assert read == {
        "relay": "relay",
        "prflx": "prflx",
        "srflx": "srflx",
        "host": "host",
        None: "unknown",
    }
