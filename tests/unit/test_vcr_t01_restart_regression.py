"""T-1 (#185) regression guard, unlocked: what a restart offer already does today and must keep doing.

These rows hold before T-1's change (Pipecat's own restart routing, below the call limit), so they
are never locked as red tests; they stay to catch the rewrite of that routing breaking them. A
restart offer is Pipecat's own wire: the body names the media path's connection identifier
(``pc_id``) and asks for a new peer (``restart_pc: true``); Pipecat closes the old peer and mints a
NEW connection identifier on the same ``SmallWebRTCConnection`` object, and the doubles here do
exactly that.

Everything runs through the voice service's real app, its real offer route, Pipecat's real
``SmallWebRTCRequestHandler`` and the real ``_run_voice_session``; only the peer connection (except
in the latency row, which uses two real aiortc peers), the pipeline under it and the brain bridge
are doubles. Nothing reaches the network.
"""

from __future__ import annotations

import asyncio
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


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> Any:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@asynccontextmanager
async def _noop_lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield


async def _until(predicate: Any) -> None:
    for _ in range(400):  # ~2s
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition never held")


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


class _Peer:
    """A ``SmallWebRTCConnection`` double that behaves like the vendor's: several handlers per
    event, and ``renegotiate(restart_pc=True)`` fires ``disconnected`` and mints a new pc_id."""

    def __init__(self) -> None:
        self.pc_id = _pipecat_pc_id()
        self.pc_ids = [self.pc_id]
        self._handlers: dict[str, list[Any]] = {}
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

    async def initialize(self, *, sdp: str, type: str) -> None:
        return None

    async def renegotiate(self, *, sdp: str, type: str, restart_pc: bool = False) -> None:
        self.renegotiations += 1
        if restart_pc:
            self.restarts += 1
            await self.fire("disconnected")
            self.pc_id = _pipecat_pc_id()
            self.pc_ids.append(self.pc_id)

    def get_answer(self) -> dict[str, str]:
        return {"sdp": "answer-sdp", "type": "answer", "pc_id": self.pc_id}

    async def disconnect(self) -> None:
        self.disconnects += 1
        await self.fire("closed")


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
    """The brain bridge: records every end-of-call request and whose thread it named."""

    def __init__(self) -> None:
        self.ended: list[str] = []

    async def end_session(self, session_id: str, *, bearer_token: str) -> None:
        self.ended.append(session_id)


class _VoiceApp:
    """The voice app through its real offer endpoint, Pipecat's real request handler and the real
    ``_run_voice_session``. Each pipeline runs until something ends it, like a real one."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, max_sessions: int = 90) -> None:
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
        monkeypatch.setenv("CONCIERGE_VOICE_MAX_CONCURRENT_SESSIONS", str(max_sessions))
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
        self,
        *,
        subject: str = _CALLER,
        sid: str = _LEASE,
        pc_id: str | None = None,
        restart: bool = False,
    ) -> httpx.Response:
        body: dict[str, Any] = {"sdp": "offer-sdp", "type": "offer"}
        if pc_id is not None:
            body["pc_id"] = pc_id
        if restart:
            body["restart_pc"] = True
        return await self.client.post(
            "/webrtc/offer", json=body, headers=_permission(subject=subject, sid=sid)
        )

    async def start_call(self, *, subject: str = _CALLER, sid: str = _LEASE) -> _Peer:
        """A first offer, its pipeline running and its media path connected."""
        response = await self.post(subject=subject, sid=sid)
        assert response.status_code == 200, response.text
        peer = self.peers[-1]
        await _until(lambda: len(self.ran) == len(self.peers))
        await peer.fire("connected")
        return peer

    async def restart(self, pc_id: str) -> httpx.Response:
        return await self.post(pc_id=pc_id, restart=True)

    async def end_call(self) -> None:
        """The call's pipeline stops (the caller is gone): every ending path runs from here."""
        for task in self.tasks:
            task.ended.set()
        ours = self._runner_module._SESSION_TASKS - self._sessions_before
        await asyncio.wait_for(asyncio.gather(*ours), timeout=5.0)

    async def aclose(self) -> None:
        await self.end_call()
        await self.client.aclose()


# --- FR-001 -------------------------------------------------------------------------------------


async def test_tc001_an_accepted_restart_continues_the_same_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-001 (TC-001): a restart offer for a live call with an open hold continues that call —
    the same call object, the same brain thread, the hold still open, no second call started."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        brain_thread = app.stages[0]["session_id"]
        first_pc_id = peer.pc_id

        response = await app.restart(first_pc_id)
        await asyncio.sleep(0.05)

        assert response.status_code == 200, response.text
        assert peer.restarts == 1, "the restart must reach the live call's own connection"
        assert len(app.peers) == 1, "a restart must not build a second connection"
        assert len(app.stages) == 1, "a restart must not build a second pipeline"
        assert len(app.ran) == 1 and not app.tasks[0].cancelled, "the call's pipeline stays up"
        assert app.stages[0]["session_id"] == brain_thread
        assert app.registry.active_session_ids() == [_LEASE]
        assert app.bridge.ended == [], "the brain was told the call ended: its hold is released"
        assert app.reporter.reports == [], "the call's lease was released by a restart"
    finally:
        await app.aclose()


# --- FR-002 -------------------------------------------------------------------------------------


async def test_tc002_each_accepted_restart_returns_the_id_for_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-002 (TC-002): every accepted restart answer carries a new connection identifier, and a
    later restart naming it is accepted for the same call."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        offered = peer.pc_id

        first = await app.restart(offered)
        assert first.status_code == 200, first.text
        next_id = first.json()["pc_id"]
        assert next_id != offered

        second = await app.restart(next_id)
        assert second.status_code == 200, second.text
        assert second.json()["pc_id"] not in {offered, next_id}
        assert peer.restarts == 2
        assert len(app.peers) == 1 and len(app.stages) == 1
        assert app.registry.active_session_ids() == [_LEASE]
    finally:
        await app.aclose()


# --- NFR-002 ------------------------------------------------------------------------------------


async def test_tc042_a_restart_offer_is_answered_within_one_second(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NFR-002 (TC-042): with two real aiortc peers in-process, a restart offer for a live call is
    answered within 1 s of receipt."""
    from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
    from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

    import concierge.transport.runner as runner_module

    servers: list[SmallWebRTCConnection] = []
    tasks: list[_PipelineTask] = []

    class _RecordedConnection(SmallWebRTCConnection):  # type: ignore[misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            servers.append(self)

    async def _realtime_stages(**_kwargs: Any) -> Any:
        return object()

    def _task(*_args: Any, **_kwargs: Any) -> _PipelineTask:
        task = _PipelineTask()
        tasks.append(task)
        return task

    class _Runner:
        def __init__(self, *, name: str, handle_sigint: bool) -> None:
            pass

        async def run(self, task: Any) -> None:
            await task.ended.wait()

    monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
    monkeypatch.setenv("CONCIERGE_VOICE_STUN_SERVERS", "")  # no STUN: never reach the network
    monkeypatch.setattr(
        "pipecat.transports.smallwebrtc.request_handler.SmallWebRTCConnection",
        _RecordedConnection,
    )
    monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stages)
    monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
    monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", _task)
    monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _Runner)
    sessions_before = set(runner_module._SESSION_TASKS)
    app = create_app(
        lifespan_=_noop_lifespan,
        permission_verifier=permission_verifier_for_tests(),
        capacity_reporter=_Reporter(),
    )
    app.state.brain_bridge = _Bridge()

    async def _client_offer() -> tuple[RTCPeerConnection, str]:
        # aiortc's default configuration queries Google's STUN server: none, so nothing leaves.
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        pc.addTransceiver("audio", direction="sendrecv")
        pc.createDataChannel("chat")
        await pc.setLocalDescription(await pc.createOffer())
        return pc, pc.localDescription.sdp

    callers: list[RTCPeerConnection] = []
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://voice.test")
    try:
        caller, sdp = await _client_offer()
        callers.append(caller)
        first = await client.post(
            "/webrtc/offer", json={"sdp": sdp, "type": "offer"}, headers=_permission()
        )
        assert first.status_code == 200, first.text
        await caller.setRemoteDescription(
            RTCSessionDescription(sdp=first.json()["sdp"], type="answer")
        )
        await _until(lambda: len(tasks) == 1)

        caller, sdp = await _client_offer()
        callers.append(caller)
        received = time.monotonic()
        restarted = await client.post(
            "/webrtc/offer",
            json={"sdp": sdp, "type": "offer", "pc_id": first.json()["pc_id"], "restart_pc": True},
            headers=_permission(),
        )
        elapsed = time.monotonic() - received

        assert restarted.status_code == 200, restarted.text
        assert restarted.json()["pc_id"] != first.json()["pc_id"]
        assert len(servers) == 1, "the restart must reuse the live call's connection"
        assert elapsed <= 1.0, f"restart answered in {elapsed:.2f}s"
    finally:
        for task in tasks:
            task.ended.set()
        ours = runner_module._SESSION_TASKS - sessions_before
        await asyncio.wait_for(asyncio.gather(*ours, return_exceptions=True), timeout=5.0)
        for server in servers:
            await server.disconnect()
        for caller in callers:
            await caller.close()
        await client.aclose()
