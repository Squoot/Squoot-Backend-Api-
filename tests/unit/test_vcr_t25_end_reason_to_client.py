"""T-25 (#209): before ending a call whose media path is up, the client is told why.

The voice service ends a live call for three reasons of its own: the duration cap, a newer line of
the same caller, and a drain. When the call's media path is up at that moment, the caller's client
receives an RTVI server message ``call_ended`` carrying the reason (``duration_cap``, ``replaced``
or ``drain``) before the path closes, so it can tell the caller rather than guess. A call in its
grace window has no path to send on: nothing is sent, and it still ends with its own close cause.

Everything runs through the voice service's real app, its real offer route, Pipecat's real
``SmallWebRTCRequestHandler``, real ``Settings`` and the real ``_run_voice_session`` (and, for the
drain, the real ``lifespan``); only the peer connection, the pipeline under it and the brain bridge
are doubles. Nothing reaches the network.

What the client receives is what crosses the connection's data channel: the double records every
``send_app_message`` (and any direct data-channel send) in one ordered log beside the path closing
(``disconnect``/``closed``) and the pipeline being torn down (``cancel``), and counts a message as
received only when the data channel was open when it was sent — as Pipecat's own
``send_app_message`` only delivers then, and otherwise queues it for a channel that may never open.

Time: the duration cap and the grace window are minutes long, so those rows run on a virtual clock.
``time.monotonic`` is replaced for the test with real time plus an offset the test advances, so the
event loop's own clock and anything that reads ``time.monotonic`` see the same jump.
"""

from __future__ import annotations

import asyncio
import itertools
import json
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
_NEWER_LEASE = "lease-2"
_CALL_ENDED = "call_ended"
_GRACE_ENV = "CONCIERGE_VOICE_GRACE_WINDOW_SECONDS"
_CAP_ENV = "CONCIERGE_VOICE_MAX_SESSION_SECONDS"


@pytest.fixture(autouse=True)
def _clear_settings_cache(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.delenv(_GRACE_ENV, raising=False)
    monkeypatch.delenv(_CAP_ENV, raising=False)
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
    """A fresh, really signed permission for one offer."""
    return {
        "X-Voice-Permission": mint_test_artifact(subject=subject, sid=sid, jti=uuid.uuid4().hex)
    }


_PEER_NUMBERS = itertools.count(1)


def _pipecat_pc_id() -> str:
    """The shape Pipecat mints: ``f"{self.name}-{uuid4().hex}"``, its name carrying a ``#``."""
    return f"SmallWebRTCConnection#{next(_PEER_NUMBERS)}-{uuid.uuid4().hex}"


def _as_object(message: Any) -> Any:
    if isinstance(message, bytes | bytearray):
        message = message.decode("utf-8", "replace")
    if isinstance(message, str):
        try:
            return json.loads(message)
        except ValueError:
            return message
    return message


def _call_ended_reason(message: Any) -> str | None:
    """The reason a ``call_ended`` RTVI server message carries, or ``None`` if ``message`` is not
    one. An RTVI server message is ``{"label": "rtvi-ai", "type": "server-message", "data": ...}``;
    its ``data`` names ``call_ended`` as ``type`` (or ``t``) and carries ``reason`` directly or in
    its ``d``/``data`` body. A ``call_ended`` with no reason reads as ``""``."""
    obj = _as_object(message)
    if not isinstance(obj, dict):
        return None
    if obj.get("label") != "rtvi-ai" or obj.get("type") != "server-message":
        return None
    data = obj.get("data")
    if not isinstance(data, dict) or data.get("type", data.get("t")) != _CALL_ENDED:
        return None
    for body in (data, data.get("d"), data.get("data")):
        if isinstance(body, dict) and isinstance(body.get("reason"), str):
            return str(body["reason"])
    return ""


def _mentions_call_ended(message: Any) -> bool:
    """Whether ``message`` says ``call_ended`` in any shape at all — the broad check for "nothing
    is sent"."""
    obj = _as_object(message)
    text = obj if isinstance(obj, str) else json.dumps(obj, default=str)
    return _CALL_ENDED in text


class _Log:
    """One ordered log of what crossed each media path and when each path or pipeline closed."""

    def __init__(self) -> None:
        self.entries: list[tuple[str, Any, Any, bool]] = []

    def sent(self, peer: Any, message: Any, *, delivered: bool) -> None:
        self.entries.append(("send", peer, message, delivered))

    def closed(self, owner: Any) -> None:
        self.entries.append(("close", owner, None, False))


class _DataChannel:
    def __init__(self, peer: _Peer) -> None:
        self.readyState = "connecting"
        self._peer = peer

    def send(self, message: Any) -> None:
        self._peer.log.sent(self._peer, message, delivered=self.readyState == "open")


class _Peer:
    """A ``SmallWebRTCConnection`` double that behaves like the vendor's: several handlers per
    event; a path that comes up fires ``connected`` with its data channel open; a path that closes
    fires ``closed``; ``disconnect`` tells the peer it left (over the data channel) and closes;
    ``send_app_message`` delivers only while the data channel is open."""

    def __init__(self, log: _Log) -> None:
        self.log = log
        self.pc_id = _pipecat_pc_id()
        self.pc_ids = [self.pc_id]
        self._handlers: dict[str, list[Any]] = {}
        self._connected = False
        self._data_channel = _DataChannel(self)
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
        if restart_pc:
            await self.fire("disconnected")
            self._connected = False
            self._data_channel = _DataChannel(self)
            self.pc_id = _pipecat_pc_id()
            self.pc_ids.append(self.pc_id)

    def get_answer(self) -> dict[str, str]:
        return {"sdp": "answer-sdp", "type": "answer", "pc_id": self.pc_id}

    def send_app_message(self, message: Any) -> None:
        self.log.sent(self, message, delivered=self._data_channel.readyState == "open")

    async def come_up(self) -> None:
        """The media path connects with its data channel open."""
        self._connected = True
        self._data_channel.readyState = "open"
        await self.fire("connected")

    async def drop(self) -> None:
        """The media path closes with no hang-up message."""
        self.log.closed(self)
        self._connected = False
        self._data_channel.readyState = "closed"
        await self.fire("closed")

    async def disconnect(self) -> None:
        self.disconnects += 1
        self.send_app_message({"type": "signalling", "message": {"type": "peerLeft"}})
        await self.drop()


class _PipelineTask:
    """A pipeline task double: ``cancel`` releases the runner waiting on it, like a real one."""

    def __init__(self, log: _Log) -> None:
        self._log = log
        self.cancelled = False
        self.ended = asyncio.Event()

    async def cancel(self) -> None:
        self._log.closed(self)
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
    ``_run_voice_session``. Each pipeline runs until something ends it, like a real one."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        cap_seconds: int | None = None,
        lifespan_: Any = _noop_lifespan,
    ) -> None:
        import concierge.transport.runner as runner_module

        self.log = _Log()
        self.peers: list[_Peer] = []
        self.tasks: list[_PipelineTask] = []
        self.ran: list[_PipelineTask] = []
        self.reporter = _Reporter()
        self.bridge = _Bridge()
        self._runner_module = runner_module
        self._sessions_before = set(runner_module._SESSION_TASKS)
        harness = self

        def _peer(**_kwargs: Any) -> _Peer:
            peer = _Peer(harness.log)
            harness.peers.append(peer)
            return peer

        async def _realtime_stages(**_kwargs: Any) -> Any:
            return object()

        def _task(*_args: Any, **_kwargs: Any) -> _PipelineTask:
            task = _PipelineTask(harness.log)
            harness.tasks.append(task)
            return task

        class _Runner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            async def run(self, task: Any) -> None:
                harness.ran.append(task)
                await task.ended.wait()

        monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
        if cap_seconds is not None:
            monkeypatch.setenv(_CAP_ENV, str(cap_seconds))
        get_settings.cache_clear()
        monkeypatch.setattr(
            "pipecat.transports.smallwebrtc.request_handler.SmallWebRTCConnection", _peer
        )
        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stages)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", _task)
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _Runner)
        self.app = create_app(
            lifespan_=lifespan_,
            permission_verifier=permission_verifier_for_tests(),
            capacity_reporter=self.reporter,
        )
        self.wire_doubles()
        self.registry: VoiceSessionRegistry = self.app.state.voice_sessions
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://voice.test"
        )

    def wire_doubles(self) -> None:
        """Put the brain bridge and capacity reporter doubles on ``app.state`` (again after the
        real lifespan has put its own there)."""
        self.app.state.brain_bridge = self.bridge
        self.app.state.voice_capacity_reporter = self.reporter

    async def post(self, *, sid: str = _LEASE) -> httpx.Response:
        body = {"sdp": "offer-sdp", "type": "offer"}
        return await self.client.post("/webrtc/offer", json=body, headers=_permission(sid=sid))

    async def start_call(self, *, sid: str = _LEASE) -> _Peer:
        """A first offer, its pipeline running and its media path connected."""
        n = len(self.peers) + 1
        response = await self.post(sid=sid)
        assert response.status_code == 200, response.text
        await _until(lambda: len(self.peers) == n and len(self.ran) >= n)
        peer = self.peers[n - 1]
        await peer.come_up()
        await _settle()
        return peer

    def reported(self) -> list[tuple[str, str]]:
        return [(r.session_id, str(r.reason)) for r in self.reporter.reports]

    def call_ended_on(self, index: int) -> list[str]:
        """The reasons of every ``call_ended`` the client on ``peers[index]`` received."""
        peer = self.peers[index]
        return [
            reason
            for kind, owner, message, delivered in self.log.entries
            if kind == "send" and owner is peer and delivered
            for reason in [_call_ended_reason(message)]
            if reason is not None
        ]

    def mentions_of_call_ended(self) -> list[Any]:
        """Every attempt, delivered or not, on any path, to send anything naming ``call_ended``."""
        return [
            message
            for kind, _owner, message, _delivered in self.log.entries
            if kind == "send" and _mentions_call_ended(message)
        ]

    def assert_told_before_close(self, index: int, reason: str) -> None:
        """The client on ``peers[index]`` received exactly one ``call_ended`` naming ``reason``,
        before that path closed and before its call's pipeline was torn down."""
        received = self.call_ended_on(index)
        assert received == [reason], (
            f"the client must receive one call_ended with reason {reason!r}; it received "
            f"{received} (all messages on its path: {self.messages_on(index)})"
        )
        peer, task = self.peers[index], self.tasks[index]
        told = next(
            i
            for i, (kind, owner, message, delivered) in enumerate(self.log.entries)
            if kind == "send" and owner is peer and delivered and _call_ended_reason(message)
        )
        closes = [
            i
            for i, (kind, owner, _m, _d) in enumerate(self.log.entries)
            if kind == "close" and owner in (peer, task)
        ]
        assert all(told < i for i in closes), (
            "call_ended must reach the client before its path closes and before its pipeline "
            f"is torn down: {[(k, m) for k, _o, m, _d in self.log.entries]}"
        )

    def messages_on(self, index: int) -> list[Any]:
        peer = self.peers[index]
        return [m for k, o, m, _d in self.log.entries if k == "send" and o is peer]

    async def aclose(self) -> None:
        """Every caller hangs up, including a call still running when the test stopped."""
        for _ in range(500):  # ~5s
            ours = self._runner_module._SESSION_TASKS - self._sessions_before
            if not ours:
                break
            for task in self.tasks:
                task.ended.set()
            await asyncio.sleep(0.01)
        await self.client.aclose()


# --- FR-041 -------------------------------------------------------------------------------------


async def test_tc052a_duration_cap_with_the_path_up_tells_the_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-041 (TC-052): a call whose media path is up reaches its duration cap; its client
    receives ``call_ended`` with reason ``duration_cap`` before the path closes."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch, cap_seconds=60)
    try:
        await app.start_call()
        clock.mark()

        await clock.at(66.0)
        await _until(lambda: bool(app.reporter.reports))
        # The cap path really fired (not a hang-up, not an error).
        assert app.reported() == [(_LEASE, "duration_cap")], app.reported()

        app.assert_told_before_close(0, "duration_cap")
    finally:
        await app.aclose()


async def test_tc052b_a_newer_line_with_the_path_up_tells_the_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-041 (TC-052): the same caller opens a newer line while the older call's media path is
    up; the older call's client receives ``call_ended`` with reason ``replaced`` before its path
    closes, and the newer line is told nothing."""
    app = _VoiceApp(monkeypatch)
    try:
        await app.start_call(sid=_LEASE)
        await app.start_call(sid=_NEWER_LEASE)
        await _until(lambda: bool(app.reporter.reports))
        # The newer line really replaced the older call.
        assert app.reported() == [(_LEASE, "replaced")], app.reported()
        assert app.registry.active_session_ids() == [_NEWER_LEASE]

        app.assert_told_before_close(0, "replaced")
        assert app.call_ended_on(1) == [], "the newer line must not be told it ended"
    finally:
        await app.aclose()


async def test_tc052c_a_drain_with_the_path_up_tells_the_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-041 (TC-052): the instance drains for shutdown while a call's media path is up; the
    client receives ``call_ended`` with reason ``drain`` before its path closes."""
    import concierge.transport.runner as runner_module
    from concierge.transport.runner import lifespan

    monkeypatch.setenv("CONCIERGE_REALTIME_API_KEY", "x")
    monkeypatch.setenv("CONCIERGE_BRAIN_BASE_URL", "http://brain.local")
    monkeypatch.setenv("CONCIERGE_VOICE_METRICS_EMIT_INTERVAL_SECONDS", "10")
    monkeypatch.setenv("CONCIERGE_VOICE_DRAIN_TIMEOUT_SECONDS", "0.05")
    monkeypatch.setenv("CONCIERGE_CONVERSATION_LOG_GROUP", "")
    monkeypatch.setattr(runner_module, "configure_tracing", lambda: False)
    monkeypatch.setattr(runner_module, "configure_conversation_log", lambda: None)
    monkeypatch.setattr(runner_module, "configure_log_hygiene", lambda *_a, **_k: None)
    monkeypatch.setattr(runner_module, "flush", lambda: None)
    monkeypatch.setattr(runner_module, "shutdown_conversation_log", lambda *_a, **_k: None)

    app = _VoiceApp(monkeypatch, lifespan_=lifespan)
    shared: list[Any] = []
    try:
        async with lifespan(app.app):
            shared = [app.app.state.brain_bridge, app.app.state.aiohttp_session]
            app.wire_doubles()
            await app.start_call()
        await _settle()

        # The drain really ended the call.
        assert app.registry.draining
        assert app.registry.active_session_ids() == [], "the drain must end the live call"

        app.assert_told_before_close(0, "drain")
    finally:
        await app.aclose()
        if shared:
            await shared[0].aclose()
            await shared[1].close()


async def test_tc052d_duration_cap_in_the_grace_window_sends_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-041 (TC-052): a call in its grace window (its path closed with no hang-up) reaches its
    duration cap; no ``call_ended`` is sent on any path, and the call ends."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch, cap_seconds=300)
    try:
        peer = await app.start_call()
        clock.mark()
        await clock.at(250.0)
        await peer.drop()
        await clock.at(299.0)
        assert app.reported() == [], (
            f"the call must be in its grace window at t=299 s: {app.reported()}"
        )
        assert app.registry.active_session_ids() == [_LEASE]

        await clock.at(306.0)
        await _until(lambda: bool(app.reporter.reports))
        assert app.registry.active_session_ids() == [], "the call must end at its duration cap"
        assert app.mentions_of_call_ended() == [], "nothing may be sent: no path is up"
    finally:
        await app.aclose()


# --- EC-010 -------------------------------------------------------------------------------------


async def test_tc086_cap_reached_in_grace_ends_with_the_duration_cap_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-010 (TC-086): a duration cap reached while the call is in its grace window ends the call
    with the duration-cap close cause, before the grace window would have; no ``call_ended``
    message is sent."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch, cap_seconds=300)
    try:
        peer = await app.start_call()
        clock.mark()
        await clock.at(250.0)
        await peer.drop()
        await clock.at(299.0)
        assert app.reported() == [], (
            f"the call must be in its grace window at t=299 s: {app.reported()}"
        )

        # The cap at 300 s falls inside the window (it would end at 370 s).
        await clock.at(306.0)
        await _until(lambda: bool(app.reporter.reports))
        assert app.reported() == [(_LEASE, "duration_cap")], app.reported()
        assert app.tasks[0].cancelled, "the call's pipeline must be torn down"
        assert app.mentions_of_call_ended() == [], "no call_ended may be sent: no path is up"
    finally:
        await app.aclose()
