"""T-3 (#187): an offer naming a call that is gone, or a malformed offer, is refused distinctly.

A restart offer is Pipecat's own wire: the offer body names the media path's connection identifier
(``pc_id``) and asks for a new peer (``restart_pc: true``). Two refusals are proven here, each as
the contract table states it: ``410 call_ended`` for a restart offer naming no live call, and
``400 bad_offer`` for a malformed body or a connection identifier sent without a restart request.
A refusal names its code in the response body's ``detail`` (the shape every existing refusal of
the offer route uses).

Everything runs through the voice service's real app, its real offer route, Pipecat's real
``SmallWebRTCRequestHandler`` and the real ``_run_voice_session``; only the peer connection, the
pipeline under it and the brain bridge are doubles. The doubles behave like the vendor's: a
``renegotiate(restart_pc=True)`` closes the old peer and mints a NEW connection identifier. An
unhandled error in the route comes back as the 500 a caller would see, not as a test crash.
Nothing reaches the network.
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
_OTHER_CALLER = "caller-2"
_OTHER_LEASE = "lease-2"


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
    """A fresh, really signed permission for one offer, as the client presents with each."""
    return {
        "X-Voice-Permission": mint_test_artifact(subject=subject, sid=sid, jti=uuid.uuid4().hex)
    }


_PEER_NUMBERS = itertools.count(1)


def _pipecat_pc_id() -> str:
    """The shape Pipecat mints: ``f"{self.name}-{uuid4().hex}"``, its name carrying a ``#``."""
    return f"SmallWebRTCConnection#{next(_PEER_NUMBERS)}-{uuid.uuid4().hex}"


def _refusal_body(response: httpx.Response) -> Any:
    """The refusal's body; the contract carries its code as exactly ``{"detail": "<code>"}``."""
    try:
        return response.json()
    except ValueError:
        return None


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
    """Records every lease release (a session-end report) the service sends."""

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
        # An unhandled error in the route reaches the caller as a 500, as it does in production.
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app, raise_app_exceptions=False),
            base_url="http://voice.test",
        )

    async def post_body(
        self, body: Any, *, subject: str = _CALLER, sid: str = _LEASE
    ) -> httpx.Response:
        return await self.client.post(
            "/webrtc/offer", json=body, headers=_permission(subject=subject, sid=sid)
        )

    async def post_raw(
        self, content: bytes, *, subject: str = _CALLER, sid: str = _LEASE
    ) -> httpx.Response:
        headers = {"Content-Type": "application/json", **_permission(subject=subject, sid=sid)}
        return await self.client.post("/webrtc/offer", content=content, headers=headers)

    async def start_call(self, *, subject: str = _CALLER, sid: str = _LEASE) -> _Peer:
        """A first offer, its pipeline running and its media path connected."""
        response = await self.post_body(
            {"sdp": "offer-sdp", "type": "offer"}, subject=subject, sid=sid
        )
        assert response.status_code == 200, response.text
        peer = self.peers[-1]
        await _until(lambda: len(self.ran) == len(self.peers))
        await peer.fire("connected")
        return peer

    async def end_call(self) -> None:
        """Every call's pipeline stops: every ending path runs from here."""
        for task in self.tasks:
            task.ended.set()
        ours = self._runner_module._SESSION_TASKS - self._sessions_before
        await asyncio.wait_for(asyncio.gather(*ours), timeout=5.0)

    async def aclose(self) -> None:
        """Stop every call this test started, including one an offer started in error and that
        may still be in setup (no pipeline task yet): end what runs, cancel what never will."""
        ours = self._runner_module._SESSION_TASKS - self._sessions_before
        for _ in range(40):  # ~2s
            for task in self.tasks:
                task.ended.set()
            if all(session.done() for session in ours):
                break
            await asyncio.sleep(0.05)
        for session in ours:
            session.cancel()
        await asyncio.gather(*ours, return_exceptions=True)
        await self.client.aclose()


def _restart_body(pc_id: str) -> dict[str, Any]:
    return {"sdp": "offer-sdp", "type": "offer", "pc_id": pc_id, "restart_pc": True}


def _assert_live_call_untouched(app: _VoiceApp, peer: _Peer, pc_id: str) -> None:
    """The live call goes on exactly as it was: its media path not renegotiated nor replaced, no
    second call started, its pipeline running, its session tracked, its lease not released."""
    assert peer.renegotiations == 0, "the live call's media path was renegotiated"
    assert peer.pc_id == pc_id, "the live call's media path was replaced"
    assert peer.disconnects == 0, "the live call's media path was closed"
    assert len(app.peers) == 1, "a second media path was created"
    assert len(app.stages) == 1, "a second call was started"
    assert not any(task.cancelled for task in app.tasks), "the live call's pipeline was ended"
    assert app.registry.active_session_count() == 1, "the live call is no longer tracked"
    assert [r.session_id for r in app.reporter.reports if r.session_id == _LEASE] == [], (
        "the live call's lease was released"
    )


# --- FR-011 -------------------------------------------------------------------------------------


async def test_tc011a_restart_naming_an_ended_call_is_refused_call_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-011 (TC-011): a call that has ended (its pipeline stopped, its session released, its
    media path closed), when a restart offer names its connection identifier, is refused 410
    ``call_ended``; no new call is started and no lease is released."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        pc_id = peer.pc_id
        await app.end_call()
        await peer.disconnect()
        assert app.registry.active_session_count() == 0
        reports_before = list(app.reporter.reports)

        response = await app.post_body(_restart_body(pc_id))

        assert response.status_code == 410, response.text
        assert _refusal_body(response) == {"detail": "call_ended"}, response.text
        assert len(app.peers) == 1, "a new media path was created for a call that is gone"
        assert len(app.stages) == 1, "a new call was started for a call that is gone"
        assert app.registry.active_session_count() == 0, "a new call was started"
        assert peer.renegotiations == 0, "the ended call's media path was renegotiated"
        assert app.reporter.reports == reports_before, "the refusal released a lease"
    finally:
        await app.aclose()


async def test_tc011b_restart_naming_an_ended_call_the_media_stack_still_lists_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-011 (TC-011): a call that has ended while its media path was never closed (the media
    stack still lists the connection identifier), when a restart offer names it, is refused 410
    ``call_ended`` — the media path is not renegotiated back to life for a call that is gone."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        pc_id = peer.pc_id
        await app.end_call()
        assert app.registry.active_session_count() == 0
        reports_before = list(app.reporter.reports)

        response = await app.post_body(_restart_body(pc_id))

        assert response.status_code == 410, response.text
        assert _refusal_body(response) == {"detail": "call_ended"}, response.text
        assert peer.renegotiations == 0, "the ended call's media path was renegotiated"
        assert len(app.peers) == 1, "a new media path was created for a call that is gone"
        assert len(app.stages) == 1, "a new call was started for a call that is gone"
        assert app.reporter.reports == reports_before, "the refusal released a lease"
    finally:
        await app.aclose()


async def test_tc011c_restart_naming_an_identifier_no_call_ever_held_is_refused_call_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-011 (TC-011): a restart offer naming a connection identifier no call on this instance
    ever held is refused 410 ``call_ended`` instead of starting a new call; no lease is released
    (the offer's own lease is not this refusal's to release)."""
    app = _VoiceApp(monkeypatch)
    try:
        response = await app.post_body(_restart_body(_pipecat_pc_id()))

        assert response.status_code == 410, response.text
        assert _refusal_body(response) == {"detail": "call_ended"}, response.text
        assert app.peers == [], "a media path was created for a call that does not exist"
        assert app.stages == [], "a new call was started"
        assert app.registry.active_session_count() == 0, "a new call was started"
        assert app.reporter.reports == [], "the refusal released a lease"
    finally:
        await app.aclose()


# --- FR-033 / EC-015 ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "restart_field",
    [pytest.param({}, id="restart_pc_absent"), pytest.param({"restart_pc": False}, id="false")],
)
async def test_tc044a_own_connection_identifier_without_restart_is_bad_offer(
    monkeypatch: pytest.MonkeyPatch, restart_field: dict[str, Any]
) -> None:
    """FR-033 (TC-044): an offer from the live call's own subject naming that call's connection
    identifier without asking for its media path to be replaced is refused 400 ``bad_offer``; the
    call is untouched and its media path not replaced."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        pc_id = peer.pc_id

        response = await app.post_body(
            {"sdp": "offer-sdp", "type": "offer", "pc_id": pc_id, **restart_field}
        )

        assert response.status_code == 400, response.text
        assert _refusal_body(response) == {"detail": "bad_offer"}, response.text
        _assert_live_call_untouched(app, peer, pc_id)
    finally:
        await app.aclose()


@pytest.mark.parametrize(
    "restart_field",
    [pytest.param({}, id="restart_pc_absent"), pytest.param({"restart_pc": False}, id="false")],
)
async def test_tc044b_another_callers_connection_identifier_without_restart_is_bad_offer(
    monkeypatch: pytest.MonkeyPatch, restart_field: dict[str, Any]
) -> None:
    """EC-015 (TC-044): an offer from another subject naming a live call's connection identifier
    without asking for a restart is refused 400 ``bad_offer``; that caller's call is untouched and
    its media path not replaced."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call(subject=_CALLER, sid=_LEASE)
        pc_id = peer.pc_id

        response = await app.post_body(
            {"sdp": "offer-sdp", "type": "offer", "pc_id": pc_id, **restart_field},
            subject=_OTHER_CALLER,
            sid=_OTHER_LEASE,
        )

        assert response.status_code == 400, response.text
        assert _refusal_body(response) == {"detail": "bad_offer"}, response.text
        _assert_live_call_untouched(app, peer, pc_id)
    finally:
        await app.aclose()


# --- EC-009 -------------------------------------------------------------------------------------


async def test_tc041a_restart_offer_with_unknown_body_keys_is_bad_offer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-009 (TC-041): a restart offer for the live call whose body carries a key the offer wire
    does not define is refused 400 ``bad_offer`` (not a 500); the live call is untouched."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        pc_id = peer.pc_id

        response = await app.post_body({**_restart_body(pc_id), "replace_everything": True})

        assert response.status_code == 400, response.text
        assert _refusal_body(response) == {"detail": "bad_offer"}, response.text
        _assert_live_call_untouched(app, peer, pc_id)
    finally:
        await app.aclose()


_MALFORMED: list[Any] = [
    pytest.param(lambda pc_id: {"type": "offer", "pc_id": pc_id, "restart_pc": True}, id="no_sdp"),
    pytest.param(
        lambda pc_id: {"sdp": "offer-sdp", "pc_id": pc_id, "restart_pc": True}, id="no_type"
    ),
    pytest.param(
        lambda pc_id: {**_restart_body(pc_id), "restart_pc": "yes"}, id="restart_not_bool"
    ),
    pytest.param(lambda pc_id: {**_restart_body(pc_id), "pc_id": [pc_id]}, id="pc_id_not_a_string"),
    pytest.param(lambda pc_id: [_restart_body(pc_id)], id="body_not_an_object"),
]


@pytest.mark.parametrize("make_body", _MALFORMED)
async def test_tc041b_malformed_restart_offer_body_is_bad_offer(
    monkeypatch: pytest.MonkeyPatch, make_body: Any
) -> None:
    """EC-009 (TC-041): a restart offer for the live call whose body is malformed (a required
    field missing, a field of the wrong type, not an object) is refused 400 ``bad_offer`` (not a
    500, and never a new call); the live call is untouched."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        pc_id = peer.pc_id

        response = await app.post_body(make_body(pc_id))

        assert response.status_code == 400, response.text
        assert _refusal_body(response) == {"detail": "bad_offer"}, response.text
        _assert_live_call_untouched(app, peer, pc_id)
    finally:
        await app.aclose()


async def test_tc041c_restart_offer_body_that_is_not_json_is_bad_offer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-009 (TC-041): an offer body that is not JSON at all is refused 400 ``bad_offer`` (not a
    500); the live call is untouched."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        pc_id = peer.pc_id

        response = await app.post_raw(b'{"pc_id": "' + pc_id.encode() + b'", "restart_pc": tr')

        assert response.status_code == 400, response.text
        assert _refusal_body(response) == {"detail": "bad_offer"}, response.text
        _assert_live_call_untouched(app, peer, pc_id)
    finally:
        await app.aclose()
