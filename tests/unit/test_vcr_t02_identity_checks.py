"""T-2 (#186): only the caller who owns a call, on the same session id, may replace its media path.

A restart offer is Pipecat's own wire: the body names the live media path's connection identifier
(``pc_id``) and asks for a new peer (``restart_pc: true``), with a fresh permission in
``X-Voice-Permission``. Today any body naming a known ``pc_id`` is renegotiated with no identity
check. These tests present restart offers whose REALLY SIGNED permission names another subject,
another session id, no session id, or a ``jti`` the call already accepted, and expect 403
``restart_not_permitted`` with the live call left exactly as it was.

Everything runs through the voice service's real app, its real offer route, Pipecat's real
``SmallWebRTCRequestHandler`` and the real ``_run_voice_session``; only the peer connection, the
pipeline under it and the brain bridge are doubles. The peer double behaves like the vendor's:
``renegotiate(restart_pc=True)`` fires ``disconnected`` and mints a NEW pc_id. Nothing reaches the
network.

Each refusal is recorded as one call-flow step, ``restart_refused``, whose ``reason`` is exactly
one of the four identity refusal values (FR-030, FR-063).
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

_CALLER = "caller-s"
_OTHER_CALLER = "caller-t"
_LEASE = "lease-x"
_OTHER_LEASE = "lease-y"

_NOT_PERMITTED = "restart_not_permitted"

# The four identity refusal values (FR-063), as the `reason` of a `restart_refused` step.
_SUBJECT_MISMATCH = "subject_mismatch"
_SESSION_ID_MISMATCH = "session_id_mismatch"
_NO_SESSION_ID = "no_session_id"
_ALREADY_ACCEPTED = "permission_already_accepted"
_IDENTITY_REFUSALS = (_SUBJECT_MISMATCH, _SESSION_ID_MISMATCH, _NO_SESSION_ID, _ALREADY_ACCEPTED)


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


def _jti() -> str:
    return uuid.uuid4().hex


def _permission(*, subject: str, sid: str | None, jti: str) -> str:
    """A really signed permission. ``sid=None`` mints one with no session id claim at all."""
    claims: dict[str, Any] = {"jti": jti}
    if sid is not None:
        claims["sid"] = sid
    return mint_test_artifact(subject=subject, **claims)


_PEER_NUMBERS = itertools.count(1)


def _pipecat_pc_id() -> str:
    """The shape Pipecat mints: ``f"{self.name}-{uuid4().hex}"``, its name carrying a ``#``."""
    return f"SmallWebRTCConnection#{next(_PEER_NUMBERS)}-{uuid.uuid4().hex}"


class _Peer:
    """A ``SmallWebRTCConnection`` double that behaves like the vendor's: several handlers per
    event, and ``renegotiate(restart_pc=True)`` fires ``disconnected`` and mints a new pc_id."""

    def __init__(self) -> None:
        self.pc_id = _pipecat_pc_id()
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
    """The backend capacity client: every release request it would send is recorded."""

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

    async def post(
        self,
        permission: str,
        *,
        pc_id: str | None = None,
        restart: bool = False,
        request_data: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        body: dict[str, Any] = {"sdp": "offer-sdp", "type": "offer"}
        if pc_id is not None:
            body["pc_id"] = pc_id
        if restart:
            body["restart_pc"] = True
        if request_data is not None:
            body["request_data"] = request_data
        return await self.client.post(
            "/webrtc/offer",
            json=body,
            headers={**(headers or {}), "X-Voice-Permission": permission},
        )

    async def start_call(self, *, subject: str = _CALLER, sid: str = _LEASE) -> _Peer:
        """A first offer, its pipeline running and its media path connected."""
        response = await self.post(_permission(subject=subject, sid=sid, jti=_jti()))
        assert response.status_code == 200, response.text
        peer = self.peers[-1]
        await _until(lambda: len(self.ran) == len(self.peers))
        await peer.fire("connected")
        return peer

    async def restart(
        self,
        peer: _Peer,
        *,
        subject: str = _CALLER,
        sid: str | None = _LEASE,
        jti: str | None = None,
        request_data: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        """A restart offer naming the call's CURRENT connection identifier."""
        return await self.post(
            _permission(subject=subject, sid=sid, jti=jti or _jti()),
            pc_id=peer.pc_id,
            restart=True,
            request_data=request_data,
            headers=headers,
        )

    async def aclose(self) -> None:
        for task in self.tasks:
            task.ended.set()
        ours = self._runner_module._SESSION_TASKS - self._sessions_before
        await asyncio.wait_for(asyncio.gather(*ours), timeout=5.0)
        await self.client.aclose()


async def _offending_restart(app: _VoiceApp, peer: _Peer, refusal: str) -> httpx.Response:
    """Send the one restart offer that must be refused for ``refusal``. For a replayed permission,
    the call first accepts a restart with permission P, then P is presented again."""
    if refusal == _SUBJECT_MISMATCH:
        return await app.restart(peer, subject=_OTHER_CALLER, sid=_LEASE)
    if refusal == _SESSION_ID_MISMATCH:
        return await app.restart(peer, subject=_CALLER, sid=_OTHER_LEASE)
    if refusal == _NO_SESSION_ID:
        return await app.restart(peer, subject=_CALLER, sid=None)
    assert refusal == _ALREADY_ACCEPTED
    jti = _jti()
    first = await app.restart(peer, jti=jti)
    assert first.status_code == 200, f"the first use of permission P is accepted: {first.text}"
    return await app.restart(peer, jti=jti)


def _refusal_reasons(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The ``reason`` of every ``restart_refused`` call-flow step logged so far, in order."""
    reasons: list[str] = []
    for record in caplog.records:
        if record.name != "concierge.call_flow":
            continue
        line = record.getMessage()
        if "event=restart_refused" not in line.split():
            continue
        match = re.search(r"\breason=(\S+)", line)
        reasons.append(match.group(1) if match else "")
    return reasons


def _flow_events(caplog: pytest.LogCaptureFixture, event: str) -> int:
    return sum(
        1
        for record in caplog.records
        if record.name == "concierge.call_flow" and f"event={event}" in record.getMessage().split()
    )


def _assert_refused(response: httpx.Response) -> None:
    assert response.status_code == 403, (
        f"expected 403 {_NOT_PERMITTED}, got {response.status_code}: {response.text}"
    )
    assert response.json() == {"detail": _NOT_PERMITTED}


# --- FR-006 / FR-007 / FR-008 -------------------------------------------------------------------


async def test_tc006_a_restart_for_another_subject_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-006 (TC-006): a live call for subject S; a restart offer carrying a valid permission for
    subject T (same session id) is refused 403 ``restart_not_permitted`` and replaces nothing."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        pc_id = peer.pc_id

        response = await app.restart(peer, subject=_OTHER_CALLER, sid=_LEASE)

        _assert_refused(response)
        assert peer.renegotiations == 0, "a refused restart must never reach the media path"
        assert peer.pc_id == pc_id
    finally:
        await app.aclose()


async def test_tc007_a_restart_for_another_session_id_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-007 (TC-007): a live call with session id X; a restart offer carrying a valid permission
    for session id Y (same subject) is refused 403 ``restart_not_permitted``."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        pc_id = peer.pc_id

        response = await app.restart(peer, subject=_CALLER, sid=_OTHER_LEASE)

        _assert_refused(response)
        assert peer.renegotiations == 0, "a refused restart must never reach the media path"
        assert peer.pc_id == pc_id
    finally:
        await app.aclose()


async def test_tc008_a_restart_whose_permission_names_no_session_id_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-008 (TC-008): a live call; a restart offer carrying a valid permission with no session
    id claim is refused 403 ``restart_not_permitted``."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        pc_id = peer.pc_id

        response = await app.restart(peer, subject=_CALLER, sid=None)

        _assert_refused(response)
        assert peer.renegotiations == 0, "a refused restart must never reach the media path"
        assert peer.pc_id == pc_id
    finally:
        await app.aclose()


# --- FR-046 -------------------------------------------------------------------------------------


async def test_tc060_a_permission_the_call_already_accepted_is_refused(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """FR-046 (TC-060): a restart accepted with permission P; a second restart offer presenting P
    again is refused 403 ``restart_not_permitted`` and the call is untouched."""
    caplog.set_level(logging.INFO, logger="concierge.call_flow")
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        jti = _jti()
        first = await app.restart(peer, jti=jti)
        assert first.status_code == 200, first.text
        assert peer.restarts == 1
        pc_id = peer.pc_id

        replay = await app.restart(peer, jti=jti)

        _assert_refused(replay)
        assert peer.restarts == 1, "the replayed permission must not replace the media path"
        assert peer.renegotiations == 1
        assert peer.pc_id == pc_id
        assert not app.tasks[0].cancelled
        assert app.registry.active_session_ids() == [_LEASE]
        assert app.reporter.reports == []
    finally:
        await app.aclose()


# --- FR-009 / FR-058 ----------------------------------------------------------------------------


@pytest.mark.parametrize("refusal", _IDENTITY_REFUSALS)
async def test_tc009_a_refused_restart_leaves_the_call_running(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, refusal: str
) -> None:
    """FR-009 (TC-009): for each identity refusal (TC-006/007/008, TC-060) the live call keeps
    running — its pipeline, its media path and its connection identifier untouched, its lease not
    released, no end recorded."""
    caplog.set_level(logging.INFO, logger="concierge.call_flow")
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        # Only the replay case has an accepted restart (its first use of P) before the refused one.
        restarts_before = 1 if refusal == _ALREADY_ACCEPTED else 0
        response = await _offending_restart(app, peer, refusal)

        _assert_refused(response)
        await asyncio.sleep(0.05)  # anything the refusal set off has had time to land
        assert peer.restarts == restarts_before, "the refused offer replaced the media path"
        assert peer.disconnects == 0
        assert len(app.peers) == 1
        assert not app.tasks[0].cancelled, "the refused offer ended the call's pipeline"
        assert app.registry.active_session_ids() == [_LEASE]
        assert app.reporter.reports == [], "the refused offer released the call's lease"
        assert app.bridge.ended == []
        assert _flow_events(caplog, "session_end") == 0
    finally:
        await app.aclose()


@pytest.mark.parametrize("refusal", _IDENTITY_REFUSALS)
async def test_tc076_a_refused_restart_releases_no_lease(
    monkeypatch: pytest.MonkeyPatch, refusal: str
) -> None:
    """FR-058 (TC-076): a live call on session id X; a restart offer for it refused 403 sends no
    release request for X (nor any other) to the backend, and the call keeps its lease."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()

        response = await _offending_restart(app, peer, refusal)

        _assert_refused(response)
        await asyncio.sleep(0.05)
        assert [r.session_id for r in app.reporter.reports] == [], (
            "a refused restart must never release a backend lease"
        )
        assert app.registry.active_session_ids() == [_LEASE]
    finally:
        await app.aclose()


# --- FR-030 / FR-063 ----------------------------------------------------------------------------


@pytest.mark.parametrize("refusal", _IDENTITY_REFUSALS)
async def test_tc030_each_refused_restart_is_recorded_with_its_reason(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, refusal: str
) -> None:
    """FR-030 (TC-030): each refused restart offer produces exactly one ``restart_refused`` record
    carrying its refusal reason."""
    caplog.set_level(logging.INFO, logger="concierge.call_flow")
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()

        response = await _offending_restart(app, peer, refusal)

        _assert_refused(response)
        assert _refusal_reasons(caplog) == [refusal]
    finally:
        await app.aclose()


async def test_tc080_the_four_identity_refusals_record_four_distinct_values(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """FR-063 (TC-080): restart offers refused for subject mismatch, session id mismatch, no
    session id and permission already accepted record four records with four distinct refusal
    values — each exactly one of the four."""
    caplog.set_level(logging.INFO, logger="concierge.call_flow")
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        statuses = []
        for refusal in _IDENTITY_REFUSALS:
            statuses.append((await _offending_restart(app, peer, refusal)).status_code)

        assert statuses == [403, 403, 403, 403], statuses
        reasons = _refusal_reasons(caplog)
        assert reasons == list(_IDENTITY_REFUSALS)
        assert len(set(reasons)) == 4
    finally:
        await app.aclose()


# --- INV-002 / INV-003 --------------------------------------------------------------------------


async def test_tc034_the_media_path_is_only_replaced_for_the_calls_own_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-002 (TC-034): across restart offers naming another subject, another session id, no
    session id, the call's own subject and session id, and a replay of that last permission, the
    media path is replaced exactly once — for the call's own subject and session id."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        own_jti = _jti()
        offers: list[tuple[str, dict[str, Any]]] = [
            ("other subject", {"subject": _OTHER_CALLER, "sid": _LEASE}),
            ("other session id", {"subject": _CALLER, "sid": _OTHER_LEASE}),
            ("no session id", {"subject": _CALLER, "sid": None}),
            ("own identity", {"subject": _CALLER, "sid": _LEASE, "jti": own_jti}),
            ("own identity, replayed", {"subject": _CALLER, "sid": _LEASE, "jti": own_jti}),
        ]
        replaced: dict[str, bool] = {}
        for label, identity in offers:
            before = peer.restarts
            await app.restart(peer, **identity)
            replaced[label] = peer.restarts > before

        assert replaced == {
            "other subject": False,
            "other session id": False,
            "no session id": False,
            "own identity": True,
            "own identity, replayed": False,
        }
        assert peer.restarts == 1
        assert app.registry.active_session_ids() == [_LEASE]
    finally:
        await app.aclose()


async def test_tc035_only_the_verified_claims_decide(monkeypatch: pytest.MonkeyPatch) -> None:
    """INV-003 (TC-035): a live call for subject S, session id X. A restart offer whose verified
    permission names S and X while its body and headers name subject T is accepted; one whose
    permission names T and X while its body and headers name S is refused 403. Only verified claims
    decide."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call(subject=_CALLER, sid=_LEASE)
        pc_id = peer.pc_id

        def _asserted(subject: str) -> dict[str, Any]:
            return {
                "request_data": {"subject": subject, "sub": subject, "sid": _LEASE},
                "headers": {
                    "X-Voice-Subject": subject,
                    "X-Subject": subject,
                    "X-Session-Id": _LEASE,
                },
            }

        own = await app.restart(peer, subject=_CALLER, sid=_LEASE, **_asserted(_OTHER_CALLER))
        assert own.status_code == 200, own.text
        assert own.json()["pc_id"] != pc_id
        assert peer.restarts == 1

        other = await app.restart(peer, subject=_OTHER_CALLER, sid=_LEASE, **_asserted(_CALLER))
        _assert_refused(other)
        assert peer.restarts == 1, "a permission for another subject replaced the media path"
    finally:
        await app.aclose()
