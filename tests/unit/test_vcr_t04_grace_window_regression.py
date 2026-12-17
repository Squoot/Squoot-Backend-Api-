"""T-4 (#188) regression guard, unlocked: a hang-up ends the call at once, as it already does today.

This row holds before T-4's change (today every close ends the call), so it is never locked as a
red test; it stays to catch the grace window swallowing a real hang-up. The hang-up is the caller's
RTVI ``disconnect-bot`` message: Pipecat ends the pipeline on it (``EndWorkerFrame``) and the
transport then closes the media path. Driven through the real app, offer route, Pipecat request
handler and ``_run_voice_session``; only the peer, the pipeline under it and the brain bridge are
doubles. Nothing reaches the network.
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


_PEER_NUMBERS = itertools.count(1)


class _Peer:
    """A ``SmallWebRTCConnection`` double: several handlers per event, real-shaped pc_id."""

    def __init__(self) -> None:
        self.pc_id = f"SmallWebRTCConnection#{next(_PEER_NUMBERS)}-{uuid.uuid4().hex}"
        self._handlers: dict[str, list[Any]] = {}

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

    def get_answer(self) -> dict[str, str]:
        return {"sdp": "answer-sdp", "type": "answer", "pc_id": self.pc_id}

    async def disconnect(self) -> None:
        await self.fire("closed")


class _PipelineTask:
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


async def test_tc016_a_hang_up_ends_the_call_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """FR-016 (TC-016): when the caller sends the hang-up message, the call ends at once — no
    grace window — with the close cause "caller hung up", and the brain is told the call ended."""
    import concierge.transport.runner as runner_module

    peers: list[_Peer] = []
    tasks: list[_PipelineTask] = []
    reporter = _Reporter()
    bridge = _Bridge()
    sessions_before = set(runner_module._SESSION_TASKS)

    def _peer(**_kwargs: Any) -> _Peer:
        peers.append(_Peer())
        return peers[-1]

    async def _realtime_stages(**_kwargs: Any) -> Any:
        return object()

    def _task(*_args: Any, **_kwargs: Any) -> _PipelineTask:
        tasks.append(_PipelineTask())
        return tasks[-1]

    class _Runner:
        def __init__(self, *, name: str, handle_sigint: bool) -> None:
            pass

        async def run(self, task: Any) -> None:
            await task.ended.wait()

    monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
    monkeypatch.setattr(
        "pipecat.transports.smallwebrtc.request_handler.SmallWebRTCConnection", _peer
    )
    monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stages)
    monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
    monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", _task)
    monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _Runner)
    app = create_app(
        lifespan_=_noop_lifespan,
        permission_verifier=permission_verifier_for_tests(),
        capacity_reporter=reporter,
    )
    app.state.brain_bridge = bridge
    registry: VoiceSessionRegistry = app.state.voice_sessions
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://voice.test")
    try:
        response = await client.post(
            "/webrtc/offer",
            json={"sdp": "offer-sdp", "type": "offer"},
            headers={
                "X-Voice-Permission": mint_test_artifact(
                    subject=_CALLER, sid=_LEASE, jti=uuid.uuid4().hex
                )
            },
        )
        assert response.status_code == 200, response.text
        await _until(lambda: len(tasks) == 1)
        peer = peers[0]
        await peer.fire("connected")
        await asyncio.sleep(0.02)
        assert registry.active_session_ids() == [_LEASE]

        # The hang-up: Pipecat ends the pipeline, then the transport closes the media path.
        tasks[0].ended.set()
        await peer.fire("closed")

        await _until(lambda: bool(reporter.reports))
        assert [(r.session_id, str(r.reason)) for r in reporter.reports] == [
            (_LEASE, "client_closed")
        ]
        assert registry.active_session_ids() == []
        # D2: the call's brain thread is its conversation (a uuid minted at the first offer), not
        # the connection id, so the brain is told that conversation ended.
        await _until(lambda: len(bridge.ended) == 1)
        assert str(uuid.UUID(bridge.ended[0])) == bridge.ended[0] != peer.pc_id
    finally:
        for task in tasks:
            task.ended.set()
        ours = runner_module._SESSION_TASKS - sessions_before
        await asyncio.wait_for(asyncio.gather(*ours), timeout=5.0)
        await client.aclose()
