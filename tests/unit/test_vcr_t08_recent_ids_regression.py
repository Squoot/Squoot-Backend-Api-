"""T-8 (#192) regression guard, unlocked: a restart naming one of the call's 5 most recent
connection identifiers (not the current one) already reaches the call today, through Pipecat's
own ``_pcs_map``. Kept so the change that refuses older identifiers cannot also refuse these.

Same real assembly and vendor-shaped doubles as ``test_vcr_t08_recent_ids.py``.
"""

from __future__ import annotations

import asyncio
import itertools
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
    event, ``renegotiate(restart_pc=True)`` fires ``disconnected`` and mints a new pc_id, and
    ``disconnect`` fires ``closed`` with the connection's current pc_id."""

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
    """The brain bridge: records every end-of-call request."""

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
        self.reporter = _Reporter()
        self.bridge = _Bridge()
        self._runner_module = runner_module
        self._sessions_before = set(runner_module._SESSION_TASKS)
        harness = self

        def _peer(**_kwargs: Any) -> _Peer:
            peer = _Peer()
            harness.peers.append(peer)
            return peer

        async def _realtime_stages(**_kwargs: Any) -> Any:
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

    @property
    def pcs_map(self) -> dict[str, Any]:
        """Pipecat's own connection-identifier map: what a restart offer is routed through."""
        return dict(self.app.state.webrtc_handler._pcs_map)

    async def post(self, *, pc_id: str | None = None, restart: bool = False) -> httpx.Response:
        body: dict[str, Any] = {"sdp": "offer-sdp", "type": "offer"}
        if pc_id is not None:
            body["pc_id"] = pc_id
        if restart:
            body["restart_pc"] = True
        return await self.client.post("/webrtc/offer", json=body, headers=_permission())

    async def start_call(self) -> _Peer:
        """A first offer, its pipeline running and its media path connected."""
        response = await self.post()
        assert response.status_code == 200, response.text
        peer = self.peers[-1]
        await _until(lambda: len(self.ran) == len(self.peers))
        await peer.fire("connected")
        return peer

    async def restart(self, pc_id: str) -> httpx.Response:
        return await self.post(pc_id=pc_id, restart=True)

    async def replace(self, peer: _Peer, times: int) -> None:
        """Replace the call's media path ``times`` times, each restart naming the current id."""
        for _ in range(times):
            response = await self.restart(peer.pc_id)
            assert response.status_code == 200, response.text
            await peer.fire("connected")

    async def end_call(self, peer: _Peer) -> None:
        """The call ends as a real one does: Pipecat's transport disconnects the peer (``closed``
        fires with its current id) and the pipeline stops; every ending path runs from here."""
        if not peer.disconnects:
            await peer.disconnect()
        for task in self.tasks:
            task.ended.set()
        await self._wait_sessions()

    async def _wait_sessions(self) -> None:
        ours = self._runner_module._SESSION_TASKS - self._sessions_before
        await asyncio.wait_for(asyncio.gather(*ours), timeout=5.0)

    async def aclose(self) -> None:
        for task in self.tasks:
            task.ended.set()
        await self._wait_sessions()
        await self.client.aclose()


# --- FR-005 -------------------------------------------------------------------------------------


async def test_tc005a_a_restart_naming_the_fifth_most_recent_id_reaches_the_same_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-005 (TC-005): a call replaced 6 times (ids A…G) accepts a restart naming C, its fifth
    most recent id, on the same call: the call's own connection restarts and answers a new id."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        await app.replace(peer, 6)
        c = peer.pc_ids[2]
        assert len(peer.pc_ids) == 7

        named_c = await app.restart(c)

        assert named_c.status_code == 200, named_c.text
        assert peer.restarts == 7, "the restart naming C must reach the call's own connection"
        assert named_c.json()["pc_id"] == peer.pc_id
        assert named_c.json()["pc_id"] not in peer.pc_ids[:-1]
        assert len(app.peers) == 1, "the restart must not start a second call"
        assert not app.tasks[0].cancelled
        assert app.registry.active_session_ids() == [_LEASE]
        assert app.reporter.reports == []
    finally:
        await app.aclose()
