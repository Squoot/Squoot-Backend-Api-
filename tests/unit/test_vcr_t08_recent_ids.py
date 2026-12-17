"""T-8 (#192): a restart reaches the call by any of its 5 most recent connection identifiers, and
every identifier a call held is released when it ends.

A restart offer is Pipecat's own wire: the offer body names a connection identifier (``pc_id``)
and asks for a new peer (``restart_pc: true``). Pipecat answers it by closing the old peer and
minting a NEW connection identifier on the same ``SmallWebRTCConnection`` object
(``connection.py`` ``renegotiate``), and its request handler files the connection under every
answer's ``pc_id`` in ``_pcs_map`` while its ``closed`` handler pops only the current one
(``request_handler.py``). The doubles below do exactly that, so an identifier left behind is the
vendor's real leak, not an artefact of the fake.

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


def _assert_untouched(app: _VoiceApp, peer: _Peer, *, restarts: int, renegotiations: int) -> None:
    """The call a refused restart named is exactly as it was: same peer, no renegotiation, its
    pipeline running, its lease held and not released, no brain end, no second call."""
    assert peer.restarts == restarts, "a refused restart must never reach the call's connection"
    assert peer.renegotiations == renegotiations
    assert peer.disconnects == 0
    assert len(app.peers) == 1, "a refused restart must not start a second call"
    assert not app.tasks[0].cancelled
    assert not app.tasks[0].ended.is_set()
    assert app.registry.active_session_ids() == [_LEASE]
    assert app.reporter.reports == []
    assert app.bridge.ended == []


# --- FR-005 -------------------------------------------------------------------------------------


async def test_tc005b_a_restart_naming_an_id_older_than_the_5_most_recent_is_refused_410(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-005 (TC-005): a call replaced 6 times (ids A…G) accepts a restart naming C on the same
    call, then refuses one naming A with 410 ``call_ended`` — and the call is untouched: the
    refusal never reaches its connection, and its current id still restarts it."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        await app.replace(peer, 6)
        a, _b, c, *_rest = peer.pc_ids
        assert len(peer.pc_ids) == 7

        named_c = await app.restart(c)
        assert named_c.status_code == 200, named_c.text
        assert peer.restarts == 7, "the restart naming C must reach the call's own connection"
        await peer.fire("connected")
        restarts, renegotiations = peer.restarts, peer.renegotiations

        named_a = await app.restart(a)

        assert named_a.status_code == 410, (
            f"a restart naming A, older than the call's 5 most recent ids, was answered "
            f"{named_a.status_code}: {named_a.text}"
        )
        assert named_a.json()["detail"] == "call_ended"
        _assert_untouched(app, peer, restarts=restarts, renegotiations=renegotiations)

        current = await app.restart(peer.pc_id)
        assert current.status_code == 200, "the refusal must leave the call restartable"
        assert peer.restarts == restarts + 1
    finally:
        await app.aclose()


async def test_tc005c_the_sixth_most_recent_id_is_refused_410(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-005 (TC-005): the boundary — a call replaced 6 times (ids A…G) refuses a restart naming
    B, its sixth most recent id, with 410 ``call_ended``, and the call is untouched."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        await app.replace(peer, 6)
        b = peer.pc_ids[1]
        restarts, renegotiations = peer.restarts, peer.renegotiations

        named_b = await app.restart(b)

        assert named_b.status_code == 410, (
            f"a restart naming B, the call's sixth most recent id, was answered "
            f"{named_b.status_code}: {named_b.text}"
        )
        assert named_b.json()["detail"] == "call_ended"
        _assert_untouched(app, peer, restarts=restarts, renegotiations=renegotiations)
    finally:
        await app.aclose()


# --- INV-006 ------------------------------------------------------------------------------------


async def _assert_every_id_released(app: _VoiceApp, peer: _Peer) -> None:
    held = list(peer.pc_ids)
    leaked = [pc_id for pc_id in held if pc_id in app.pcs_map]
    assert leaked == [], (
        f"{len(leaked)} of the {len(held)} connection ids the ended call held are still in the "
        f"handler map"
    )

    for pc_id in held:
        before = peer.renegotiations
        await app.restart(pc_id)
        assert peer.renegotiations == before, (
            f"a restart naming id #{held.index(pc_id) + 1} of {len(held)} still reached the "
            f"ended call's connection"
        )


async def test_tc038_every_id_a_call_held_is_released_when_it_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-006 (TC-038): a call that held three connection identifiers, when it ends, leaves none
    of them in the handler map, and a restart naming any of them reaches nothing of it."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        await app.replace(peer, 2)
        assert len(set(peer.pc_ids)) == 3

        await app.end_call(peer)
        assert app.registry.active_session_ids() == []

        await _assert_every_id_released(app, peer)
    finally:
        await app.aclose()


async def test_tc038b_ids_beyond_the_5_most_recent_are_released_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-006 (TC-038): a call replaced 6 times (seven ids, two older than its 5 most recent),
    when it ends, leaves none of the seven in the handler map and none of them routes."""
    app = _VoiceApp(monkeypatch)
    try:
        peer = await app.start_call()
        await app.replace(peer, 6)
        assert len(set(peer.pc_ids)) == 7

        await app.end_call(peer)
        assert app.registry.active_session_ids() == []

        await _assert_every_id_released(app, peer)
    finally:
        await app.aclose()
