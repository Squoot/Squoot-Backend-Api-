"""T-4 (#188): a call whose media path drops stays alive for its grace window; a hang-up does not.

A media path that closes without a hang-up, or an accepted restart offer, is a media-down moment:
the call stays live until its grace window ends (the configured length, 120 s by default, pushed by
a late restart offer to at most 10 s past that length), then ends with the close cause "grace
window expired". A restore clears the window. These tests never declare a path dead from missing
pings (#189, out of scope): every media-down moment here is a close or a restart offer.

Everything runs through the voice service's real app, its real offer route, Pipecat's real
``SmallWebRTCRequestHandler``, real ``Settings`` and the real ``_run_voice_session``; only the peer
connection, the pipeline under it and the brain bridge are doubles, except in the SC-001 row, which
uses two real aiortc peers. Nothing reaches the network.

Time: the grace window is minutes long, so the unit rows run on a virtual clock. ``time.monotonic``
is replaced for the test with real time plus an offset the test advances, so the event loop's own
clock (``loop.time()`` reads ``time.monotonic``) and anything that reads ``time.monotonic`` see the
same jump: an ``asyncio.sleep``/``wait_for``/``call_later`` deadline falls due exactly when the
test moves past it. ``t`` in each row is virtual seconds from that row's mark.

A restart offer is Pipecat's own wire: the body names the media path's connection identifier
(``pc_id``) and asks for a new peer (``restart_pc: true``), with a fresh permission naming the live
call's subject and session id. Pipecat's ``renegotiate(restart_pc=True)`` fires ``disconnected``
and mints a NEW connection identifier on the same connection object; the double here does exactly
that, and fires ``closed`` (as Pipecat does) when the path closes.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from concierge.config import get_settings
from concierge.transport.capacity import HeartbeatOutcome, SessionEndReport
from concierge.transport.runner import create_app
from concierge.transport.session import VoiceSessionRegistry

from ._helpers import mint_test_artifact, permission_verifier_for_tests

_CALLER = "caller-1"
_LEASE = "lease-1"
_GRACE_EXPIRED = "grace_expired"
_GRACE_ENV = "CONCIERGE_VOICE_GRACE_WINDOW_SECONDS"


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
    for _ in range(5):
        await asyncio.sleep(0.01)


class _Clock:
    """``time.monotonic`` as real time plus an offset the test advances (see the module docstring)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._real = time.monotonic
        self._offset = 0.0
        self._origin = self._real()
        monkeypatch.setattr(time, "monotonic", self)

    def __call__(self) -> float:
        return self._real() + self._offset

    def mark(self) -> None:
        """Make now ``t=0``."""
        self._origin = self()

    async def at(self, t: float) -> None:
        """Jump to ``t`` virtual seconds past the mark, then let whatever fell due run."""
        jump = self._origin + t - self()
        assert jump >= 0, f"the clock only moves forward (t={t})"
        self._offset += jump
        await _settle()


def _permission(*, subject: str = _CALLER, sid: str = _LEASE) -> dict[str, str]:
    """A fresh, really signed permission for one offer: a restart offer presents its own, naming
    the live call's subject and session id, as the client does."""
    return {
        "X-Voice-Permission": mint_test_artifact(subject=subject, sid=sid, jti=uuid.uuid4().hex)
    }


_PEER_NUMBERS = itertools.count(1)


def _pipecat_pc_id() -> str:
    """The shape Pipecat mints: ``f"{self.name}-{uuid4().hex}"``, its name carrying a ``#``."""
    return f"SmallWebRTCConnection#{next(_PEER_NUMBERS)}-{uuid.uuid4().hex}"


class _DataChannel:
    def __init__(self) -> None:
        self.readyState = "connecting"


class _Peer:
    """A ``SmallWebRTCConnection`` double that behaves like the vendor's: several handlers per
    event; ``renegotiate(restart_pc=True)`` fires ``disconnected``, drops the old path and mints a
    new pc_id; a path that closes fires ``closed``; a path that comes up fires ``connected``."""

    def __init__(self) -> None:
        self.pc_id = _pipecat_pc_id()
        self.pc_ids = [self.pc_id]
        self._handlers: dict[str, list[Any]] = {}
        self._connected = False
        self._data_channel = _DataChannel()
        self.renegotiations = 0
        self.restarts = 0
        self.disconnects = 0

    def event_handler(self, name: str) -> Any:
        def _register(fn: Any) -> Any:
            self._handlers.setdefault(name, []).append(fn)
            return fn

        return _register

    async def fire(self, name: str) -> None:
        for handler in list(self._handlers.get(name, [])):
            await handler(self)

    def is_connected(self) -> bool:
        return self._connected

    async def initialize(self, *, sdp: str, type: str) -> None:
        return None

    async def renegotiate(self, *, sdp: str, type: str, restart_pc: bool = False) -> None:
        self.renegotiations += 1
        if restart_pc:
            self.restarts += 1
            await self.fire("disconnected")
            self._connected = False
            self._data_channel = _DataChannel()
            self.pc_id = _pipecat_pc_id()
            self.pc_ids.append(self.pc_id)

    def get_answer(self) -> dict[str, str]:
        return {"sdp": "answer-sdp", "type": "answer", "pc_id": self.pc_id}

    async def come_up(self) -> None:
        """The media path connects with its data channel open."""
        self._connected = True
        self._data_channel.readyState = "open"
        await self.fire("connected")

    async def drop(self) -> None:
        """The media path closes with no hang-up message (a network loss, or the client closing
        its old path cleanly while it restarts)."""
        self._connected = False
        self._data_channel.readyState = "closed"
        await self.fire("closed")

    async def disconnect(self) -> None:
        self.disconnects += 1
        await self.drop()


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
    """The brain bridge: records every end-of-call request (which releases an open hold)."""

    def __init__(self) -> None:
        self.ended: list[str] = []

    async def end_session(self, session_id: str, *, bearer_token: str) -> None:
        self.ended.append(session_id)


class _VoiceApp:
    """The voice app through its real offer endpoint, Pipecat's real request handler and the real
    ``_run_voice_session``. Each pipeline runs until something ends it, like a real one."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import concierge.transport.runner as runner_module

        self.peers: list[_Peer] = []
        self.tasks: list[_PipelineTask] = []
        self.ran: list[_PipelineTask] = []
        self.stages: list[dict[str, Any]] = []
        self.reporter = _Reporter()
        self.bridge = _Bridge()
        self._runner_module = runner_module
        self._sessions_before = set(runner_module._SESSION_TASKS)
        harness = self

        def _peer(**_kwargs: Any) -> _Peer:
            peer = _Peer()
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
                await task.ended.wait()

        monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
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

    async def post(self, *, pc_id: str | None = None, restart: bool = False) -> httpx.Response:
        body: dict[str, Any] = {"sdp": "offer-sdp", "type": "offer"}
        if pc_id is not None:
            body["pc_id"] = pc_id
        if restart:
            body["restart_pc"] = True
        return await self.client.post("/webrtc/offer", json=body, headers=_permission())

    async def dial(self) -> _Peer:
        """A first offer, answered, its pipeline running; the media path not yet connected."""
        response = await self.post()
        assert response.status_code == 200, response.text
        await _until(lambda: len(self.ran) == len(self.peers) == 1)
        return self.peers[0]

    async def start_call(self) -> _Peer:
        """A first offer, its pipeline running and its media path connected."""
        peer = await self.dial()
        await peer.come_up()
        await _settle()
        return peer

    async def restart(self, peer: _Peer) -> httpx.Response:
        """A restart offer naming the call's newest connection identifier."""
        return await self.post(pc_id=peer.pc_id, restart=True)

    def assert_live(self, when: str) -> None:
        assert self.reporter.reports == [], f"the call ended {when}: {self.reported()}"
        assert self.registry.active_session_ids() == [_LEASE], f"the call is not live {when}"
        assert len(self.ran) == 1 and not self.tasks[0].cancelled, f"pipeline torn down {when}"

    def assert_same_call(self) -> None:
        """No second call or pipeline was started: one brain thread, one pipeline."""
        assert len(self.stages) == 1, "a second pipeline (and brain thread) was built"
        assert len(self.peers) == 1, "a second connection was built"
        assert self.registry.active_session_ids() == [_LEASE]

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
        await self.client.aclose()


# --- FR-012 -------------------------------------------------------------------------------------


async def test_tc012_a_call_whose_path_went_down_is_live_at_119_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-012 (TC-012): a call whose media path went down (closed, no hang-up) is still live
    119 s later — its lease held, its pipeline running, nothing reported."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        clock.mark()
        await peer.drop()
        await _settle()
        app.assert_live("as its media path went down")

        await clock.at(119.0)
        app.assert_live("at t=119 s")
    finally:
        await app.aclose()


# --- FR-013 -------------------------------------------------------------------------------------


async def test_tc013_a_path_not_restored_ends_the_call_at_120_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-013 (TC-013): a call whose media path went down and is never restored ends when the
    120 s grace window ends, once, with the close cause "grace window expired"."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        clock.mark()
        await peer.drop()

        await clock.at(119.5)
        app.assert_live("before the grace window ended (t=119.5 s)")

        await clock.at(120.5)
        await app.assert_ended_by_grace("at t=120.5 s")
    finally:
        await app.aclose()


# --- FR-014 -------------------------------------------------------------------------------------


async def test_tc014_a_restart_offer_does_not_lengthen_the_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-014 (TC-014): the window runs from the media-down moment at t=0; an accepted restart
    offer at t=100 s that is never restored does not lengthen it — the call ends at t=120 s."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        clock.mark()
        await peer.drop()

        await clock.at(100.0)
        response = await app.restart(peer)
        assert response.status_code == 200, response.text
        app.assert_same_call()

        await clock.at(119.5)
        app.assert_live("before the grace window ended (t=119.5 s)")

        await clock.at(120.5)
        await app.assert_ended_by_grace("the t=100 s restart lengthened the window")
    finally:
        await app.aclose()


# --- FR-015 -------------------------------------------------------------------------------------


async def test_tc015_a_restore_clears_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """FR-015 (TC-015): a call down at t=0 and restored at t=10 s (a restart offer whose new path
    connects) is still live at t=130 s, past where the cleared window would have ended."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        clock.mark()
        await peer.drop()

        await clock.at(8.0)
        response = await app.restart(peer)
        assert response.status_code == 200, response.text
        app.assert_same_call()

        await clock.at(10.0)
        await peer.come_up()
        await _settle()

        await clock.at(130.0)
        app.assert_live("at t=130 s, after a restore at t=10 s")
    finally:
        await app.aclose()


# --- FR-035 / EC-014 ----------------------------------------------------------------------------


async def test_tc046a_a_clean_close_is_not_a_hang_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """FR-035 (TC-046): a live call whose media path closes cleanly with no hang-up message stays
    live — its grace window started — and a restart offer inside the window is accepted on the
    same call."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        brain_thread = app.stages[0]["session_id"]
        clock.mark()
        await peer.drop()

        await clock.at(30.0)
        app.assert_live("30 s after a clean close")

        response = await app.restart(peer)
        assert response.status_code == 200, response.text
        assert response.json()["pc_id"] == peer.pc_id == peer.pc_ids[-1] != peer.pc_ids[0]
        assert peer.restarts == 1, "the restart must reach the call's own connection"
        app.assert_same_call()
        assert app.stages[0]["session_id"] == brain_thread
        app.assert_live("after the restart offer was accepted")
        assert app.bridge.ended == [], "the brain was told the call ended: its hold is released"
    finally:
        await app.aclose()


async def test_tc046b_a_first_path_closing_before_it_connects_starts_no_grace_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-035 (TC-046): a first media path that closes at t=5 s before it ever connected starts no
    grace window; the call ends at t=15 s as first connection timed out (not as a hang-up, and not
    as a grace window expiring)."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.dial()
        clock.mark()

        await clock.at(5.0)
        await peer.drop()
        await _settle()

        await clock.at(14.5)
        app.assert_live("before the first-connection limit (t=14.5 s)")

        await clock.at(15.5)
        with contextlib.suppress(AssertionError):
            await _until(lambda: bool(app.reporter.reports))
        assert app.reporter.reports, "the call was still live past the first-connection limit"
        assert app.registry.active_session_ids() == []
        assert len(app.reporter.reports) == 1
        cause = str(app.reporter.reports[0].reason)
        assert cause not in {"client_closed", _GRACE_EXPIRED}, (
            f"a first connection that timed out ended as {cause!r}"
        )
    finally:
        await app.aclose()


async def test_tc046c_closing_the_old_path_while_restarting_is_not_a_hang_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-014 (TC-046): the client closes its old media path cleanly while restarting. Not a
    hang-up: the restart offer that follows is accepted on the same call, and the grace window
    started at the close (never restored, the call ends at t=120 s)."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        clock.mark()
        await peer.drop()

        await clock.at(0.5)
        response = await app.restart(peer)
        assert response.status_code == 200, response.text
        assert peer.restarts == 1, "the restart must reach the call's own connection"
        app.assert_same_call()
        app.assert_live("after the old path closed and the restart was accepted")

        await clock.at(119.5)
        app.assert_live("before the grace window ended (t=119.5 s)")

        await clock.at(120.5)
        await app.assert_ended_by_grace("at t=120.5 s")
    finally:
        await app.aclose()


# --- FR-048 -------------------------------------------------------------------------------------


async def test_tc062a_a_late_restart_keeps_the_call_ten_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-048 (TC-062): media down at t=0, a restart offer accepted at t=115 s and never
    restored — the call is kept 10 s past that offer and ends at t=125 s."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        clock.mark()
        await peer.drop()

        await clock.at(115.0)
        response = await app.restart(peer)
        assert response.status_code == 200, response.text

        await clock.at(124.5)
        app.assert_live("within 10 s of the t=115 s restart (t=124.5 s)")

        await clock.at(125.5)
        await app.assert_ended_by_grace("at t=125.5 s")
    finally:
        await app.aclose()


async def test_tc062b_late_restarts_stop_at_ten_seconds_past_the_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-048 (TC-062): restarts at t=118 s and t=125 s — the t=125 s one is accepted (the window
    then ends at t=128 s), the call ends at t=130 s (configured length + 10 s), and a restart at
    t=131 s is refused 410 ``call_ended``."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        clock.mark()
        await peer.drop()

        await clock.at(118.0)
        first = await app.restart(peer)
        assert first.status_code == 200, first.text

        await clock.at(125.0)
        app.assert_live("at t=125 s, inside the window the t=118 s restart extended to 128 s")
        second = await app.restart(peer)
        assert second.status_code == 200, second.text
        app.assert_same_call()

        await clock.at(129.5)
        app.assert_live("before configured length + 10 s (t=129.5 s)")

        await clock.at(130.5)
        await app.assert_ended_by_grace("at t=130.5 s")

        await clock.at(131.0)
        late = await app.restart(peer)
        assert late.status_code == 410, late.text
        assert late.json() == {"detail": "call_ended"}
        assert len(app.stages) == 1, "a restart after the call ended started a new call"
    finally:
        await app.aclose()


# --- FR-065 -------------------------------------------------------------------------------------


async def test_tc082a_the_grace_window_length_comes_from_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-065 (TC-082): with the grace window configured to 30 s, a path that goes down at t=0
    and is never restored ends the call at t=30 s."""
    monkeypatch.setenv(_GRACE_ENV, "30")
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        clock.mark()
        await peer.drop()

        await clock.at(29.5)
        app.assert_live("before a 30 s grace window ended (t=29.5 s)")

        await clock.at(30.5)
        await app.assert_ended_by_grace("at t=30.5 s with a 30 s window")
    finally:
        await app.aclose()


async def test_tc082b_the_grace_window_is_120_seconds_when_none_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-065 (TC-082): with no grace window configured, a path that goes down at t=0 and is
    never restored ends the call at t=120 s — not before."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        clock.mark()
        await peer.drop()

        await clock.at(30.5)
        app.assert_live("at t=30.5 s with no grace window configured")
        await clock.at(119.5)
        app.assert_live("at t=119.5 s with no grace window configured")

        await clock.at(120.5)
        await app.assert_ended_by_grace("at t=120.5 s with no grace window configured")
    finally:
        await app.aclose()


# --- EC-001 -------------------------------------------------------------------------------------


async def test_tc084_a_restart_while_the_path_is_up_starts_the_window_at_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-001 (TC-084): a restart offer for a live call whose path is still up is accepted on the
    same call, and its grace window starts at the offer's receipt — never restored, the call
    ends 120 s after it."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        assert peer.is_connected()

        clock.mark()
        response = await app.restart(peer)
        assert response.status_code == 200, response.text
        assert peer.restarts == 1, "the restart must reach the call's own connection"
        app.assert_same_call()
        app.assert_live("after a restart offer on an up path")

        await clock.at(119.5)
        app.assert_live("before the grace window ended (t=119.5 s)")

        await clock.at(120.5)
        await app.assert_ended_by_grace("120 s after a restart offer that was never restored")
    finally:
        await app.aclose()


# --- SC-001 -------------------------------------------------------------------------------------


async def test_tc043_two_real_peers_survive_a_dropped_and_replaced_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SC-001 (TC-043): with two real aiortc peers in-process, the caller's media path is dropped
    (its peer closed) and replaced by a restart offer; the same call, the same brain thread and
    the open hold carry on, on a new connected path."""
    from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription

    import concierge.transport.runner as runner_module

    stages: list[dict[str, Any]] = []
    tasks: list[_PipelineTask] = []
    reporter = _Reporter()
    bridge = _Bridge()

    async def _realtime_stages(**kwargs: Any) -> Any:
        stages.append(kwargs)
        return object()

    def _task(*_args: Any, **_kwargs: Any) -> _PipelineTask:
        task = _PipelineTask()
        tasks.append(task)
        return task

    class _Runner:
        """Starts the transport the way Pipecat's input transport does, then runs until ended."""

        def __init__(self, *, name: str, handle_sigint: bool) -> None:
            pass

        async def run(self, task: Any) -> None:
            await stages[-1]["webrtc_connection"].connect()
            await task.ended.wait()

    monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
    monkeypatch.setenv("CONCIERGE_VOICE_STUN_SERVERS", "")  # no STUN: never reach the network
    monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stages)
    monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
    monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", _task)
    monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _Runner)
    sessions_before = set(runner_module._SESSION_TASKS)
    app = create_app(
        lifespan_=_noop_lifespan,
        permission_verifier=permission_verifier_for_tests(),
        capacity_reporter=reporter,
    )
    app.state.brain_bridge = bridge
    registry: VoiceSessionRegistry = app.state.voice_sessions

    async def _caller_offer() -> RTCPeerConnection:
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))  # no STUN: no network
        pc.addTransceiver("audio", direction="sendrecv")
        pc.createDataChannel("chat")
        await pc.setLocalDescription(await pc.createOffer())
        return pc

    callers: list[RTCPeerConnection] = []
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://voice.test")
    try:
        caller = await _caller_offer()
        callers.append(caller)
        first = await client.post(
            "/webrtc/offer",
            json={"sdp": caller.localDescription.sdp, "type": "offer"},
            headers=_permission(),
        )
        assert first.status_code == 200, first.text
        await caller.setRemoteDescription(
            RTCSessionDescription(sdp=first.json()["sdp"], type="answer")
        )
        await _until(lambda: len(stages) == 1, seconds=15.0)
        server = stages[0]["webrtc_connection"]
        await _until(server.is_connected, seconds=15.0)
        brain_thread = stages[0]["session_id"]
        first_pc_id = first.json()["pc_id"]

        await caller.close()  # the media path drops
        await asyncio.sleep(0.5)
        assert reporter.reports == [], f"the call ended when its path dropped: {reporter.reports}"
        assert registry.active_session_ids() == [_LEASE]

        caller = await _caller_offer()
        callers.append(caller)
        restarted = await client.post(
            "/webrtc/offer",
            json={
                "sdp": caller.localDescription.sdp,
                "type": "offer",
                "pc_id": first_pc_id,
                "restart_pc": True,
            },
            headers=_permission(),
        )
        assert restarted.status_code == 200, restarted.text
        assert restarted.json()["pc_id"] != first_pc_id
        await caller.setRemoteDescription(
            RTCSessionDescription(sdp=restarted.json()["sdp"], type="answer")
        )
        await _until(server.is_connected, seconds=15.0)

        assert len(stages) == 1, "the restart built a second pipeline (a new call)"
        assert stages[0]["session_id"] == brain_thread
        assert registry.active_session_ids() == [_LEASE]
        assert len(tasks) == 1 and not tasks[0].cancelled
        assert reporter.reports == []
        assert bridge.ended == [], "the brain was told the call ended: its hold is released"
    finally:
        for pc in callers:
            await pc.close()
        for _ in range(500):  # ~5s: every call ends, including one still in setup
            if not runner_module._SESSION_TASKS - sessions_before:
                break
            for task in tasks:
                task.ended.set()
            await asyncio.sleep(0.01)
        for kwargs in stages:
            await kwargs["webrtc_connection"].disconnect()
        await client.aclose()
