"""T-10 (#194): a first offer whose verified subject and session id match a live call is that call's
restart, so a client that lost its connection identifier still resumes.

Today such an offer builds a second connection and its session dies on ``session_id already
active`` (or, once the old path closed, starts a second call under the same session id).

Every row drives the real voice app through its real offer route, Pipecat's real
``SmallWebRTCRequestHandler`` and the real ``_run_voice_session``; only the peer connection and
the pipeline under it are doubles. The peer double behaves like Pipecat's: several handlers per
event, ``renegotiate(restart_pc=True)`` fires ``disconnected`` and mints a NEW pc_id in Pipecat's
own ``SmallWebRTCConnection#<n>-<hex>`` shape, and a path that closes fires ``closed``.

A call is put in its grace window the way the glossary defines a media-down moment: its path came
up, then closed with no hang-up.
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
from concierge.transport.session import TerminationReason, VoiceSessionRegistry

from ._helpers import mint_test_artifact, permission_verifier_for_tests

_SUBJECT = "caller-7f3a"
_SID = "vs_01JA7K2M9QX4R8T6Y3N5B0C1D2"
_NEW_SID = "vs_01JA7K9Z3WQ5E8R1T4Y7U0I2O6"
_REFUSED = {"detail": "restart_not_permitted"}
_RESUME_FROM = "X-Voice-Resume-From"
"""The header a first offer names a lost call with: that call's session id (API contract)."""

_pc_counter = itertools.count()


def _pipecat_pc_id() -> str:
    """A connection identifier shaped like Pipecat's own (``f"{self.name}-{uuid4().hex}"``)."""
    return f"SmallWebRTCConnection#{next(_pc_counter)}-{uuid.uuid4().hex}"


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> Any:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@asynccontextmanager
async def _noop_lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield


async def _until(predicate: Any, what: str) -> None:
    for _ in range(400):  # ~2s
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError(f"never happened: {what}")


class _Peer:
    """A ``SmallWebRTCConnection`` double that behaves like the vendor's."""

    def __init__(self, **_kwargs: Any) -> None:
        self.pc_id = _pipecat_pc_id()
        self.pc_ids = [self.pc_id]
        self._handlers: dict[str, list[Any]] = {}
        self._connected = False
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
            self.pc_id = _pipecat_pc_id()
            self.pc_ids.append(self.pc_id)

    def get_answer(self) -> dict[str, str]:
        return {"sdp": "answer-sdp", "type": "answer", "pc_id": self.pc_id}

    async def come_up(self) -> None:
        self._connected = True
        await self.fire("connected")

    async def drop(self) -> None:
        """The media path closes with no hang-up message."""
        self._connected = False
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
    """The backend capacity reporter: records every end; heartbeats answer ``outcome``."""

    def __init__(self) -> None:
        self.reports: list[SessionEndReport] = []
        self.heartbeats: list[str] = []
        self.outcome = HeartbeatOutcome.RENEWED

    async def report_ended(self, report: SessionEndReport) -> None:
        self.reports.append(report)

    async def report_heartbeat(self, session_id: str) -> HeartbeatOutcome:
        self.heartbeats.append(session_id)
        return self.outcome


class _VoiceService:
    """The voice app as a caller and the backend see it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import concierge.transport.runner as runner_module

        self.peers: list[_Peer] = []
        self.tasks: list[_PipelineTask] = []
        self.ran: list[_PipelineTask] = []
        self.pipeline_connections: list[Any] = []
        self.session_errors: list[BaseException] = []
        self.reporter = _Reporter()
        service = self

        def _peer(**kwargs: Any) -> _Peer:
            peer = _Peer(**kwargs)
            service.peers.append(peer)
            return peer

        def _task(*_args: Any, **_kwargs: Any) -> _PipelineTask:
            task = _PipelineTask()
            service.tasks.append(task)
            return task

        class _Runner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            async def run(self, task: _PipelineTask) -> None:
                service.ran.append(task)
                await task.ended.wait()

        async def _realtime_stages(**kwargs: Any) -> Any:
            # One per call: the media path a call's pipeline is bound to.
            service.pipeline_connections.append(kwargs["webrtc_connection"])
            return object()

        real_run_voice_session = runner_module._run_voice_session

        async def _observed_run_voice_session(*args: Any, **kwargs: Any) -> None:
            try:
                await real_run_voice_session(*args, **kwargs)
            except BaseException as exc:
                service.session_errors.append(exc)
                raise

        monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
        monkeypatch.setattr(
            "pipecat.transports.smallwebrtc.request_handler.SmallWebRTCConnection", _peer
        )
        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stages)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", _task)
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _Runner)
        monkeypatch.setattr(runner_module, "_run_voice_session", _observed_run_voice_session)
        self._runner_module = runner_module
        self._sessions_before = set(runner_module._SESSION_TASKS)
        self.app = create_app(
            lifespan_=_noop_lifespan,
            permission_verifier=permission_verifier_for_tests(),
            capacity_reporter=self.reporter,
        )
        self.registry: VoiceSessionRegistry = self.app.state.voice_sessions
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://voice.test"
        )

    async def post(
        self,
        *,
        sid: str,
        subject: str = _SUBJECT,
        pc_id: str | None = None,
        restart_pc: bool | None = None,
        request_data: dict[str, Any] | None = None,
        resume_from: str | None = None,
    ) -> httpx.Response:
        body: dict[str, Any] = {"sdp": "offer-sdp", "type": "offer"}
        if pc_id is not None:
            body["pc_id"] = pc_id
        if restart_pc is not None:
            body["restart_pc"] = restart_pc
        if request_data is not None:
            body["request_data"] = request_data
        headers = {"X-Voice-Permission": mint_test_artifact(subject=subject, sid=sid)}
        if resume_from is not None:
            headers[_RESUME_FROM] = resume_from
        return await self.client.post("/webrtc/offer", json=body, headers=headers)

    async def start_call(self, *, sid: str = _SID) -> _Peer:
        """A first offer, answered; its pipeline running and its path up."""
        response = await self.post(sid=sid)
        assert response.status_code == 200, response.text
        await _until(lambda: len(self.ran) == 1, "the call's pipeline ran")
        peer = self.peers[0]
        assert response.json()["pc_id"] == peer.pc_id
        await peer.come_up()
        return peer

    async def into_grace_window(self, peer: _Peer) -> None:
        """The call's media path closes with no hang-up: a media-down moment."""
        await peer.drop()
        await asyncio.sleep(0.05)

    def reported(self) -> list[tuple[str, TerminationReason]]:
        return [(r.session_id, r.reason) for r in self.reporter.reports]

    async def aclose(self) -> None:
        """Every caller hangs up, including a call still in setup when the test body stopped."""
        for _ in range(100):  # ~5s
            ours = self._runner_module._SESSION_TASKS - self._sessions_before
            if not ours:
                break
            for task in self.tasks:
                task.ended.set()
            await asyncio.wait(ours, timeout=0.05)
        leftover = self._runner_module._SESSION_TASKS - self._sessions_before
        for session_task in leftover:
            session_task.cancel()
        await asyncio.gather(*leftover, return_exceptions=True)
        await self.client.aclose()
        assert not leftover, "a session task never finished"


def _assert_resumed_on_the_same_call(
    service: _VoiceService, peer: _Peer, response: httpx.Response, old_ids: list[str]
) -> None:
    assert response.status_code == 200, response.text
    new_pc_id = response.json()["pc_id"]
    assert new_pc_id not in old_ids, "a new connection identifier must be returned"
    assert len(service.pipeline_connections) == 1, (
        f"no second call may start: {len(service.pipeline_connections)} pipelines built"
    )
    assert service.pipeline_connections[0].pc_id == new_pc_id, (
        "the answered connection identifier must be the media path of the existing call"
    )
    assert service.session_errors == [], f"no error: {service.session_errors!r}"
    assert service.registry.active_session_ids() == [_SID]
    assert service.reported() == [], "the call must not end"
    assert not service.tasks[0].cancelled, "the call's pipeline must not be torn down"
    handler = service.app.state.webrtc_handler
    assert all(conn is peer for conn in handler._pcs_map.values()), (
        "no connection may exist that belongs to no call"
    )


async def test_tc058a_a_same_sid_first_offer_resumes_a_call_in_its_grace_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-045 (TC-058): a call in its grace window for subject S and session id X; a first offer
    (no connection identifier) with a permission for S and X is accepted on the same call — a new
    connection identifier returned, no second call, no error."""
    service = _VoiceService(monkeypatch)
    try:
        peer = await service.start_call()
        await service.into_grace_window(peer)
        old_ids = list(peer.pc_ids)

        response = await service.post(sid=_SID)
        await asyncio.sleep(0.05)

        _assert_resumed_on_the_same_call(service, peer, response, old_ids)
    finally:
        await service.aclose()


async def test_tc058b_a_same_sid_first_offer_resumes_a_call_whose_path_is_still_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-045 (TC-058): the client lost its connection identifier while the call's path is still
    up; a first offer with a permission for the call's subject and session id is that call's
    restart — a new connection identifier returned, no second call, and no
    ``session_id already active`` error."""
    service = _VoiceService(monkeypatch)
    try:
        peer = await service.start_call()
        old_ids = list(peer.pc_ids)

        response = await service.post(sid=_SID)
        await asyncio.sleep(0.05)

        _assert_resumed_on_the_same_call(service, peer, response, old_ids)
    finally:
        await service.aclose()


async def test_tc059a_a_restart_offer_with_a_new_session_id_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-008 (TC-059): a backend that mints a new session id per request; a restart offer naming
    a call in its grace window carries a permission with a new session id. It is refused 403
    ``restart_not_permitted`` and the call is untouched: no renegotiation, no second call, not
    ended."""
    service = _VoiceService(monkeypatch)
    try:
        peer = await service.start_call()
        await service.into_grace_window(peer)

        response = await service.post(sid=_NEW_SID, pc_id=peer.pc_id, restart_pc=True)
        await asyncio.sleep(0.05)

        assert response.status_code == 403, response.text
        assert response.json() == _REFUSED
        assert peer.renegotiations == 0, "a refused restart must never reach the connection"
        assert len(service.pipeline_connections) == 1, "a refused restart starts no call"
        assert service.registry.active_session_ids() == [_SID]
        assert service.reported() == [], "the refusal itself ends nothing and releases no lease"
    finally:
        await service.aclose()


async def test_tc059b_after_a_new_sid_refusal_the_old_call_ends_as_lease_lost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-008 (TC-059): minting the new-sid permission already evicted the old lease, so after
    the restart is refused the old call ends as lease lost at its next heartbeat — once, and no
    new call is started on its behalf."""
    monkeypatch.setenv("CONCIERGE_VOICE_LEASE_HEARTBEAT_SECONDS", "0.05")
    service = _VoiceService(monkeypatch)
    try:
        peer = await service.start_call()
        await service.into_grace_window(peer)

        response = await service.post(sid=_NEW_SID, pc_id=peer.pc_id, restart_pc=True)
        assert response.status_code == 403, response.text
        assert response.json() == _REFUSED

        service.reporter.outcome = HeartbeatOutcome.LEASE_LOST  # the backend evicted it
        await _until(lambda: bool(service.reporter.reports), "the old call ended")
        await asyncio.sleep(0.05)

        assert service.reported() == [(_SID, TerminationReason.LEASE_LOST)]
        assert service.registry.active_session_ids() == []
        assert len(service.pipeline_connections) == 1, "no new call without a new first offer"
    finally:
        await service.aclose()


async def test_tc059c_a_new_sid_first_offer_naming_no_lost_call_replaces_the_old_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-017 (TC-059): after the new-sid restart is refused, a first offer from the same caller
    with the new session id that names no lost call starts a new call, and the call in its grace
    window ends as replaced by a newer line — exactly once."""
    service = _VoiceService(monkeypatch)
    try:
        peer = await service.start_call()
        await service.into_grace_window(peer)

        refused = await service.post(sid=_NEW_SID, pc_id=peer.pc_id, restart_pc=True)
        assert refused.status_code == 403, refused.text
        assert refused.json() == _REFUSED

        response = await service.post(sid=_NEW_SID)
        assert response.status_code == 200, response.text
        await _until(lambda: len(service.ran) == 2, "the new call's pipeline ran")
        await _until(lambda: bool(service.reporter.reports), "the old call ended")
        await asyncio.sleep(0.05)

        assert len(service.pipeline_connections) == 2
        assert service.pipeline_connections[1].pc_id == response.json()["pc_id"]
        assert service.registry.active_session_ids() == [_NEW_SID]
        assert service.reported() == [(_SID, TerminationReason.REPLACED)]
        assert service.tasks[0].cancelled
        assert not service.tasks[1].cancelled
    finally:
        await service.aclose()


async def test_tc091_a_sid_match_naming_its_own_call_as_lost_is_a_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-069 (TC-091): call C of subject S and session id X is in its grace window; a first offer
    with a permission for S and X that also names C as a lost call (``X-Voice-Resume-From: X``) is
    accepted as a restart of C — C is not ended, no second call, a new connection identifier."""
    service = _VoiceService(monkeypatch)
    try:
        peer = await service.start_call()
        await service.into_grace_window(peer)
        old_ids = list(peer.pc_ids)

        response = await service.post(sid=_SID, resume_from=_SID)
        await asyncio.sleep(0.05)

        _assert_resumed_on_the_same_call(service, peer, response, old_ids)
    finally:
        await service.aclose()
