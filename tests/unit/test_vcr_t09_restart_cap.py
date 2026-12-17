"""T-9 (#193): a call that has accepted 20 restart offers ends on the 21st valid one, which is
refused 410 ``call_ended``; the cap applies only after the identity checks and the parse.

A restart offer is Pipecat's own wire: the offer body names a connection identifier (``pc_id``)
and asks for a new peer (``restart_pc: true``). Pipecat answers it by closing the old peer and
minting a NEW connection identifier on the same ``SmallWebRTCConnection`` object
(``connection.py`` ``renegotiate``). The double below does exactly that, and every restart here
names the call's current identifier with a fresh permission (its own ``jti``) naming the call's
subject and session id, so each one is a restart the call would accept on its own merits.

Everything runs through the voice service's real app, its real offer route, Pipecat's real
``SmallWebRTCRequestHandler`` and the real ``_run_voice_session``; only the peer connection, the
pipeline under it and the brain bridge are doubles. Nothing reaches the network.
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
_RESTART_CAP = 20

_OFFER_SDP = "v=0\r\no=- 1 1 IN IP4 0.0.0.0\r\ns=-\r\nt=0 0\r\n"
"""A session description aiortc parses."""

_UNPARSEABLE_SDP = "v=zero\r\no=- 1 1 IN IP4 0.0.0.0\r\ns=-\r\nt=0 0\r\n"
"""A session description aiortc cannot parse: its version line raises ``ValueError``."""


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


async def _settle() -> None:
    """Let any session task an offer started reach its first await."""
    for _ in range(10):
        await asyncio.sleep(0.005)


def _permission(*, subject: str, sid: str) -> dict[str, str]:
    """A fresh, really signed permission for one offer, with its own ``jti``."""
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


class _Call:
    """One live call: its connection, its pipeline task and the identity its permission names."""

    def __init__(self, peer: _Peer, task: _PipelineTask, subject: str, sid: str) -> None:
        self.peer = peer
        self.task = task
        self.subject = subject
        self.sid = sid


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
        *,
        subject: str,
        sid: str,
        pc_id: str | None = None,
        restart: bool = False,
        sdp: str = _OFFER_SDP,
    ) -> httpx.Response:
        body: dict[str, Any] = {"sdp": sdp, "type": "offer"}
        if pc_id is not None:
            body["pc_id"] = pc_id
        if restart:
            body["restart_pc"] = True
        return await self.client.post(
            "/webrtc/offer", json=body, headers=_permission(subject=subject, sid=sid)
        )

    async def start_call(self, *, subject: str = _CALLER, sid: str = _LEASE) -> _Call:
        """A first offer, its pipeline running and its media path connected."""
        response = await self.post(subject=subject, sid=sid)
        assert response.status_code == 200, response.text
        peer = self.peers[-1]
        await _until(lambda: len(self.ran) == len(self.peers))
        await peer.fire("connected")
        return _Call(peer, self.tasks[-1], subject, sid)

    async def restart(
        self,
        call: _Call,
        *,
        subject: str | None = None,
        sdp: str = _OFFER_SDP,
    ) -> httpx.Response:
        """A restart offer naming the call's current connection identifier."""
        return await self.post(
            subject=subject or call.subject,
            sid=call.sid,
            pc_id=call.peer.pc_id,
            restart=True,
            sdp=sdp,
        )

    async def replace(self, call: _Call, times: int) -> None:
        """Replace the call's media path ``times`` times; each restart is accepted and restored."""
        for n in range(times):
            response = await self.restart(call)
            assert response.status_code == 200, f"restart {n + 1}: {response.text}"
            await call.peer.fire("connected")

    async def _wait_sessions(self) -> None:
        ours = self._runner_module._SESSION_TASKS - self._sessions_before
        await asyncio.wait_for(asyncio.gather(*ours, return_exceptions=True), timeout=5.0)

    async def aclose(self) -> None:
        for task in self.tasks:
            task.ended.set()
        await self._wait_sessions()
        await self.client.aclose()


def _assert_untouched(app: _VoiceApp, call: _Call) -> None:
    """The call a refused 21st offer named is exactly as it was: no renegotiation beyond its 20
    accepted restarts, its pipeline running, its lease held and not released, no brain end."""
    assert call.peer.restarts == _RESTART_CAP, "a refused offer must never reach the connection"
    assert call.peer.renegotiations == _RESTART_CAP
    assert call.peer.disconnects == 0
    assert not call.task.cancelled
    assert not call.task.ended.is_set()
    assert app.registry.active_session_ids() == [call.sid]
    assert app.reporter.reports == []
    assert app.bridge.ended == []


# --- FR-047 / FR-078 (TC-061) -------------------------------------------------------------------


async def test_tc061a_the_21st_valid_restart_offer_is_refused_410_call_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-047 (TC-061): a call that has accepted 20 restart offers refuses the 21st — one that
    passes the identity checks and whose session description parses — with 410 ``call_ended``,
    and that offer never reaches the call's connection."""
    app = _VoiceApp(monkeypatch)
    try:
        call = await app.start_call()
        await app.replace(call, _RESTART_CAP)

        response = await app.restart(call)

        assert response.status_code == 410, (
            f"the 21st valid restart offer was answered {response.status_code}: {response.text}"
        )
        assert response.json() == {"detail": "call_ended"}
        assert call.peer.restarts == _RESTART_CAP, "the 21st offer must not replace the media path"
        assert len(app.peers) == 1, "the 21st offer must not start a second call"
    finally:
        await app.aclose()


async def test_tc061b_the_21st_valid_restart_offer_ends_the_call_before_it_is_answered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-078 (TC-061): the 21st valid restart offer ends its call before the answer is sent —
    by the time the 410 arrives the call is no longer live and its pipeline is torn down — with
    close cause "restart limit reached" (``restart_cap``), reported once."""
    app = _VoiceApp(monkeypatch)
    try:
        call = await app.start_call()
        await app.replace(call, _RESTART_CAP)
        assert app.registry.active_session_ids() == [_LEASE]

        response = await app.restart(call)
        live_at_answer = app.registry.active_session_ids()
        torn_down_at_answer = call.task.cancelled

        assert live_at_answer == [], "the call must be ended before the 21st offer is answered"
        assert torn_down_at_answer, "the call's pipeline must be torn down before the answer"
        assert response.status_code == 410, response.text

        await _until(lambda: len(app.reporter.reports) >= 1)
        await _settle()
        assert len(app.reporter.reports) == 1, "the ended call must be reported exactly once"
        report = app.reporter.reports[0]
        assert report.session_id == _LEASE
        assert str(report.reason) == "restart_cap", (
            f"close cause was {report.reason!r}, not restart limit reached"
        )
    finally:
        await app.aclose()


async def test_tc061c_a_21st_offer_from_another_subject_is_refused_403_and_the_call_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-047 (TC-061): the cap applies only after the identity checks — a 21st restart offer
    whose permission names another subject is refused 403 ``restart_not_permitted``, not 410, and
    the call is untouched; the next valid offer is still the 21st and ends it with 410."""
    app = _VoiceApp(monkeypatch)
    try:
        call = await app.start_call()
        await app.replace(call, _RESTART_CAP)

        response = await app.restart(call, subject="caller-2")

        assert response.status_code == 403, (
            f"a 21st offer from another subject was answered {response.status_code}: "
            f"{response.text}"
        )
        assert response.json() == {"detail": "restart_not_permitted"}
        _assert_untouched(app, call)

        valid = await app.restart(call)
        assert valid.status_code == 410, "the refused offer must not count as an accepted restart"
        assert valid.json() == {"detail": "call_ended"}
        assert app.registry.active_session_ids() == []
    finally:
        await app.aclose()


async def test_tc061d_a_21st_offer_with_an_unparseable_description_is_refused_400_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-047 (TC-061): the cap applies only after the parse — a 21st restart offer of the call's
    own subject whose session description cannot be parsed is refused 400 ``bad_offer``, not 410,
    and the call is untouched; the next valid offer is still the 21st and ends it with 410."""
    app = _VoiceApp(monkeypatch)
    try:
        call = await app.start_call()
        await app.replace(call, _RESTART_CAP)

        response = await app.restart(call, sdp=_UNPARSEABLE_SDP)

        assert response.status_code == 400, (
            f"a 21st offer with an unparseable session description was answered "
            f"{response.status_code}: {response.text}"
        )
        assert response.json() == {"detail": "bad_offer"}
        _assert_untouched(app, call)

        valid = await app.restart(call)
        assert valid.status_code == 410, "the refused offer must not count as an accepted restart"
        assert valid.json() == {"detail": "call_ended"}
        assert app.registry.active_session_ids() == []
    finally:
        await app.aclose()


# --- INV-001 (TC-033) ---------------------------------------------------------------------------


async def test_tc033a_accepted_and_refused_restart_offers_never_change_the_live_call_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-001 (TC-033): with 3 live calls, accepted restart offers and refused ones (another
    subject, an unparseable description, a connection identifier without a restart request, an
    identifier no call holds) — none of them a 21st — leave the live-call count at 3 after every
    offer, end no call and start none."""
    app = _VoiceApp(monkeypatch)
    try:
        calls = [await app.start_call(subject=f"caller-{n}", sid=f"lease-{n}") for n in (1, 2, 3)]
        live = sorted(call.sid for call in calls)
        assert sorted(app.registry.active_session_ids()) == live
        first, second, third = calls

        async def _accepted(call: _Call) -> None:
            response = await app.restart(call)
            assert response.status_code == 200, response.text
            await call.peer.fire("connected")

        offers: list[tuple[str, Any]] = [
            ("an accepted restart", lambda: _accepted(first)),
            ("a restart from another subject", lambda: app.restart(second, subject="caller-9")),
            ("an unparseable description", lambda: app.restart(third, sdp=_UNPARSEABLE_SDP)),
            (
                "an identifier without a restart request",
                lambda: app.post(subject=first.subject, sid=first.sid, pc_id=first.peer.pc_id),
            ),
            (
                "an identifier no call holds",
                lambda: app.post(
                    subject="caller-4", sid="lease-4", pc_id=_pipecat_pc_id(), restart=True
                ),
            ),
            ("another accepted restart", lambda: _accepted(second)),
        ]
        for what, offer in offers:
            await offer()
            assert app.registry.active_session_count() == 3, (
                f"after {what}, the live-call count was {app.registry.active_session_count()}"
            )
            await _settle()
            assert sorted(app.registry.active_session_ids()) == live, (
                f"after {what}, the live calls were {sorted(app.registry.active_session_ids())}"
            )
            assert app.reporter.reports == [], f"{what} ended a call"
            assert not any(call.task.cancelled for call in calls), f"{what} tore a call down"
    finally:
        await app.aclose()


async def test_tc033b_the_21st_restart_ends_only_its_own_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-001 (TC-033): the one exception — FR-078's 21st restart ends exactly its own call: of
    3 live calls, the count drops to 2 and the other two are untouched."""
    app = _VoiceApp(monkeypatch)
    try:
        calls = [await app.start_call(subject=f"caller-{n}", sid=f"lease-{n}") for n in (1, 2, 3)]
        capped, *others = calls
        await app.replace(capped, _RESTART_CAP)
        assert app.registry.active_session_count() == 3

        response = await app.restart(capped)
        await _settle()

        assert app.registry.active_session_count() == 2, (
            f"the 21st restart left {app.registry.active_session_count()} live calls, not 2"
        )
        assert response.status_code == 410, response.text
        assert sorted(app.registry.active_session_ids()) == sorted(c.sid for c in others)
        assert capped.task.cancelled
        assert not any(call.task.cancelled for call in others)
        assert [r.session_id for r in app.reporter.reports] == [capped.sid]
        assert len(app.peers) == 3
    finally:
        await app.aclose()
