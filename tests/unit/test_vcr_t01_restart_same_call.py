"""T-1 (#185, tracer): a restart offer for a live call keeps the same call.

A restart offer is Pipecat's own wire: the offer body names the media path's connection identifier
(``pc_id``) and asks for a new peer (``restart_pc: true``). Pipecat answers it by closing the old
peer and minting a NEW connection identifier on the same ``SmallWebRTCConnection`` object
(``connection.py`` ``renegotiate``), so the doubles below do exactly that — a fake that kept the id
would hide every defect this module exists to catch.

Everything runs through the voice service's real app, its real offer route, Pipecat's real
``SmallWebRTCRequestHandler`` and the real ``_run_voice_session``; only the peer connection, the
pipeline under it and the brain bridge are doubles. Nothing reaches the network.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import re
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


# --- FR-003 -------------------------------------------------------------------------------------


async def test_tc003_the_call_ends_the_brain_session_it_started_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-003 (TC-003): a call whose media path was replaced twice, when it ends, ends the brain
    session it started with — once, by the brain thread it was given at the start."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        brain_thread = app.stages[0]["session_id"]
        for _ in range(2):
            response = await app.restart(peer.pc_id)
            assert response.status_code == 200, response.text
            await peer.fire("connected")
        assert peer.restarts == 2

        await app.end_call()

        assert app.bridge.ended == [brain_thread], (
            f"brain end named {app.bridge.ended}, not the thread the call started with "
            f"({brain_thread}); replaced connection ids were {peer.pc_ids}"
        )
    finally:
        await app.aclose()


# --- FR-004 -------------------------------------------------------------------------------------

_CALL_ID = re.compile(r"\bcall_id=(\S+)")


async def test_tc004_every_line_naming_the_call_carries_one_call_identifier(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """FR-004 (TC-004): across a call with two replacements, every call-flow line carries the
    same call identifier, and so does every voice-service log line that names the call by any of
    its connection identifiers."""
    app = _VoiceApp(monkeypatch)
    try:
        with caplog.at_level(logging.INFO):
            peer = await app.start_call()
            for _ in range(2):
                response = await app.restart(peer.pc_id)
                assert response.status_code == 200, response.text
                await peer.fire("connected")
            await app.end_call()
    finally:
        await app.aclose()

    assert peer.restarts == 2
    flow = [r.getMessage() for r in caplog.records if r.name == "concierge.call_flow"]
    starts = [line for line in flow if "event=session_start" in line]
    assert len(starts) == 1, flow
    found = _CALL_ID.search(starts[0])
    assert found is not None, starts[0]
    call_id = found.group(1)
    assert {m.group(1) for m in map(_CALL_ID.search, flow) if m} == {call_id}, flow
    assert any("event=session_end" in line for line in flow), flow

    connection_ids = set(peer.pc_ids)
    naming = [
        (record.name, record.getMessage())
        for record in caplog.records
        if record.name.startswith("concierge.")
        and any(pc_id in record.getMessage() for pc_id in connection_ids)
    ]
    assert naming, "no voice-service line named the call at all"
    missing = [(name, line) for name, line in naming if call_id not in line]
    assert missing == [], f"lines naming the call without its call identifier {call_id}"


# --- FR-010 -------------------------------------------------------------------------------------


async def test_tc010_a_live_calls_restart_is_not_refused_at_the_call_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-010 (TC-010): an instance at its call limit with a live call accepts that call's
    restart offer — not 503 — while a new call is still refused at the limit."""
    app = _VoiceApp(monkeypatch, max_sessions=1)
    try:
        peer = await app.start_call()
        assert not app.registry.has_capacity(), "the instance must be at its call limit"

        response = await app.restart(peer.pc_id)

        assert response.status_code == 200, response.text
        assert response.json()["pc_id"] != peer.pc_ids[0]
        assert peer.restarts == 1, "the restart must reach the live call's own connection"
        assert app.registry.active_session_ids() == [_LEASE]
        assert not app.tasks[0].cancelled

        newcomer = await app.post(subject="caller-2", sid="lease-2")
        assert newcomer.status_code == 503, "a new call must still be refused at the limit"
        assert newcomer.json()["detail"] == "voice at capacity"
        assert len(app.peers) == 1
    finally:
        await app.aclose()


# --- EC-006 -------------------------------------------------------------------------------------


async def test_tc040_a_draining_instance_accepts_the_restart_of_a_call_it_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-006 (TC-040): a restart offer reaching the draining instance that holds the call is
    accepted, not refused as draining; a new call is still refused there."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        app.registry.begin_drain()

        response = await app.restart(peer.pc_id)

        assert response.status_code == 200, response.text
        assert response.json()["pc_id"] != peer.pc_ids[0]
        assert peer.restarts == 1, "the restart must reach the live call's own connection"
        assert app.registry.active_session_ids() == [_LEASE]
        assert not app.tasks[0].cancelled

        newcomer = await app.post(subject="caller-2", sid="lease-2")
        assert newcomer.status_code == 503, "a new call must still be refused while draining"
        assert newcomer.json()["detail"] == "voice instance draining for shutdown"
        assert len(app.peers) == 1
    finally:
        await app.aclose()
