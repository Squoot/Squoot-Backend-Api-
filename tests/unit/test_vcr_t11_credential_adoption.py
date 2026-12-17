"""T-11 (#195): a restart adopts the restart permission's brain credential.

A long call's network switch arrives as a restart offer carrying a fresh permission, minted by the
backend with a fresh ``act`` (the bearer token the brain authenticates every turn against). The
call takes that token as its own, so a call that outlives its dial-time token keeps reaching the
brain (FR-044). A call whose brain credential expires while it has no media path ends as expired,
silently: nobody is there to hear a notice (EC-016).

Everything runs through the voice service's real app, its real offer route, Pipecat's real
``SmallWebRTCRequestHandler``, real ``Settings``, the real permission verifier and the real
``_run_voice_session``; only the peer connection, the pipeline under it and the brain bridge are
doubles. Nothing reaches the network.

"The next brain request" is observed in the two places the call actually makes one: every turn
reads the bearer from the credential the call handed its pipeline (``realtime_stages``'
``credential``), and the call's end tells the brain over the bridge with that same bearer.

Time: ``time.monotonic`` is replaced with real time plus an offset the test advances, so the event
loop's clock and the call's credential clock see the same jump. ``t`` is virtual seconds from the
row's mark. A brain credential's expiry is its own ``exp`` (POSIX seconds), which the verifier
re-bases onto that clock when the permission is presented.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import jwt
import pytest
from fastapi import FastAPI
from pipecat.frames.frames import CancelFrame, EndFrame

from concierge.config import get_settings
from concierge.transport.capacity import HeartbeatOutcome, SessionEndReport
from concierge.transport.credentials import CredentialExpired
from concierge.transport.runner import create_app
from concierge.transport.session import VoiceSessionRegistry

from ._helpers import mint_test_artifact, permission_verifier_for_tests

_CALLER = "caller-1"
_LEASE = "lease-1"
_CREDENTIAL_EXPIRED = "credential_expired"
_GRACE_ENV = "CONCIERGE_VOICE_GRACE_WINDOW_SECONDS"


@pytest.fixture(autouse=True)
def _clear_settings_cache(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.delenv(_GRACE_ENV, raising=False)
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


def _brain_token(name: str, *, lives_for: float) -> str:
    """A brain bearer token shaped like the backend's: a JWT whose ``exp`` the verifier reads to
    bound the call's credential. ``name`` keeps C1 and C2 tellable apart."""
    return jwt.encode(
        {"sub": _CALLER, "name": name, "exp": time.time() + lives_for},
        "brain-signing-key-not-checked-by-voice",
        algorithm="HS256",
    )


def _permission(*, access_token: str, subject: str = _CALLER, sid: str = _LEASE) -> dict[str, str]:
    """A fresh, really signed permission for one offer, carrying ``access_token`` as its brain
    credential (``act``). A restart offer presents its own, as the client does."""
    return {
        "X-Voice-Permission": mint_test_artifact(
            subject=subject, access_token=access_token, sid=sid, jti=uuid.uuid4().hex
        )
    }


_PEER_NUMBERS = itertools.count(1)


def _pipecat_pc_id() -> str:
    """The shape Pipecat mints: ``f"{self.name}-{uuid4().hex}"``, its name carrying a ``#``."""
    return f"SmallWebRTCConnection#{next(_PEER_NUMBERS)}-{uuid.uuid4().hex}"


class _DataChannel:
    def __init__(self) -> None:
        self.readyState = "connecting"


class _Peer:
    """A ``SmallWebRTCConnection`` double that behaves like the vendor's: several handlers per
    event; ``renegotiate(restart_pc=True)`` fires ``disconnected``, drops the old path and mints a
    new pc_id; a path that closes fires ``closed``; a path that comes up fires ``connected``."""

    def __init__(self) -> None:
        self.pc_id = _pipecat_pc_id()
        self.pc_ids = [self.pc_id]
        self._handlers: dict[str, list[Any]] = {}
        self._connected = False
        self._data_channel = _DataChannel()
        self.restarts = 0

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
            self.restarts += 1
            await self.fire("disconnected")
            self._connected = False
            self._data_channel = _DataChannel()
            self.pc_id = _pipecat_pc_id()
            self.pc_ids.append(self.pc_id)

    def get_answer(self) -> dict[str, str]:
        return {"sdp": "answer-sdp", "type": "answer", "pc_id": self.pc_id}

    async def come_up(self) -> None:
        """The media path connects with its data channel open."""
        self._connected = True
        self._data_channel.readyState = "open"
        await self.fire("connected")

    async def drop(self) -> None:
        """The media path closes with no hang-up message (a network loss)."""
        self._connected = False
        self._data_channel.readyState = "closed"
        await self.fire("closed")

    async def disconnect(self) -> None:
        await self.drop()


class _PipelineTask:
    """A pipeline task double: ``cancel`` releases the runner waiting on it, like a real one, and
    every frame queued on it (anything the call would speak) is kept."""

    def __init__(self) -> None:
        self.cancelled = False
        self.ended = asyncio.Event()
        self.queued: list[Any] = []

    async def cancel(self) -> None:
        self.cancelled = True
        self.ended.set()

    async def queue_frame(self, frame: Any) -> None:
        self.queued.append(frame)


class _Reporter:
    def __init__(self) -> None:
        self.reports: list[SessionEndReport] = []

    async def report_ended(self, report: SessionEndReport) -> None:
        self.reports.append(report)

    async def report_heartbeat(self, session_id: str) -> HeartbeatOutcome:
        return HeartbeatOutcome.RENEWED


class _Bridge:
    """The brain bridge: records the bearer every end-of-call brain request presented."""

    def __init__(self) -> None:
        self.bearers: list[str] = []

    async def end_session(self, session_id: str, *, bearer_token: str) -> None:
        self.bearers.append(bearer_token)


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
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://voice.test"
        )

    async def post(
        self, *, access_token: str, pc_id: str | None = None, subject: str = _CALLER
    ) -> httpx.Response:
        body: dict[str, Any] = {"sdp": "offer-sdp", "type": "offer"}
        if pc_id is not None:
            body["pc_id"] = pc_id
            body["restart_pc"] = True
        return await self.client.post(
            "/webrtc/offer",
            json=body,
            headers=_permission(access_token=access_token, subject=subject),
        )

    async def start_call(self, *, access_token: str) -> _Peer:
        """A first offer carrying ``access_token``, its pipeline running, its path connected."""
        response = await self.post(access_token=access_token)
        assert response.status_code == 200, response.text
        await _until(lambda: len(self.ran) == len(self.peers) == 1)
        peer = self.peers[0]
        await peer.come_up()
        await _settle()
        return peer

    async def restart(
        self, peer: _Peer, *, access_token: str, subject: str = _CALLER
    ) -> httpx.Response:
        """A restart offer naming the call's newest connection identifier."""
        return await self.post(access_token=access_token, pc_id=peer.pc_id, subject=subject)

    def turn_bearer(self) -> str:
        """The bearer the call's next brain turn presents: what the credential it handed its
        pipeline yields now. A credential already expired fails the turn, so it fails the test."""
        try:
            return str(self.stages[0]["credential"].bearer_token())
        except CredentialExpired as exc:
            raise AssertionError("the next brain turn has only an expired credential") from exc

    def assert_live(self, when: str) -> None:
        assert self.reporter.reports == [], f"the call ended {when}: {self.reported()}"
        assert self.registry.active_session_ids() == [_LEASE], f"the call is not live {when}"
        assert len(self.ran) == 1 and not self.tasks[0].cancelled, f"pipeline torn down {when}"

    def reported(self) -> list[tuple[str, str]]:
        return [(r.session_id, str(r.reason)) for r in self.reporter.reports]

    async def hang_up(self) -> None:
        """The caller hangs up: the pipeline ends on its own, and the call's end runs."""
        self.tasks[0].ended.set()
        await _until(lambda: bool(self.reporter.reports))
        await _settle()

    async def aclose(self) -> None:
        """Every caller hangs up, including a call still in setup when the test stopped."""
        for _ in range(500):  # ~5s
            ours = self._runner_module._SESSION_TASKS - self._sessions_before
            if not ours:
                break
            for task in self.tasks:
                task.ended.set()
            await asyncio.sleep(0.01)
        await self.client.aclose()


def _spoken(frames: list[Any]) -> list[Any]:
    """Every queued frame other than a pipeline-control frame: anything the call would say."""
    return [f for f in frames if not isinstance(f, EndFrame | CancelFrame)]


# --- FR-044 -------------------------------------------------------------------------------------


async def test_tc056a_the_next_turn_uses_the_restart_permissions_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-044 (TC-056): a call dialled with credential C1 accepts a restart offer whose permission
    carries C2; the next brain turn presents C2, not C1 (C1 still valid, so this is adoption, not
    a fallback after expiry)."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    c1 = _brain_token("C1", lives_for=900.0)
    c2 = _brain_token("C2", lives_for=900.0)
    try:
        peer = await app.start_call(access_token=c1)
        assert app.turn_bearer() == c1
        clock.mark()

        await clock.at(5.0)
        response = await app.restart(peer, access_token=c2)
        assert response.status_code == 200, response.text
        assert peer.restarts == 1, "the restart must reach the call's own connection"
        await peer.come_up()
        await _settle()

        assert len(app.stages) == 1, "a second pipeline was built: the call did not survive"
        assert app.turn_bearer() == c2, "the next brain turn still presents the dial-time C1"
    finally:
        await app.aclose()


async def test_tc056b_a_call_past_its_dial_time_expiry_still_reaches_the_brain_with_c2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-044 (TC-056): C1 expires at t=60 s; a restart offer at t=10 s carries C2, good for
    30 min. At t=90 s the call is live, its next brain turn presents C2, and the brain request the
    call's end makes carries C2 — a network switch does not leave the call on an expired token."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    c1 = _brain_token("C1", lives_for=60.0)
    try:
        peer = await app.start_call(access_token=c1)
        clock.mark()

        await clock.at(10.0)
        c2 = _brain_token("C2", lives_for=1800.0)
        response = await app.restart(peer, access_token=c2)
        assert response.status_code == 200, response.text
        await clock.at(11.0)
        await peer.come_up()
        await _settle()

        await clock.at(90.0)
        app.assert_live("at t=90 s, restored at t=11 s")
        assert app.turn_bearer() == c2

        await app.hang_up()
        assert app.bridge.bearers == [c2], (
            "the end-of-call brain request did not carry C2 "
            f"(made {len(app.bridge.bearers)} request(s))"
        )
    finally:
        await app.aclose()


# --- EC-016 -------------------------------------------------------------------------------------


async def test_tc057a_credential_expiring_after_the_path_closed_ends_the_call_silently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-016 (TC-057): a call's media path closes (no hang-up) at t=0, starting its 120 s grace
    window; its brain credential expires at t=40 s. The call is live at t=35 s and has ended as
    expired by t=45 s — once, its lease released, its pipeline torn down — and nothing was queued
    to speak after the path went down."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    c1 = _brain_token("C1", lives_for=40.0)
    try:
        peer = await app.start_call(access_token=c1)
        clock.mark()
        queued_before = len(app.tasks[0].queued)
        await peer.drop()
        await _settle()

        await clock.at(35.0)
        app.assert_live("in its grace window, before its credential expired (t=35 s)")

        await clock.at(45.0)
        with contextlib.suppress(AssertionError):
            await _until(lambda: bool(app.reporter.reports))
        assert app.reported() == [(_LEASE, _CREDENTIAL_EXPIRED)], (
            f"credential expired in the grace window at t=40 s; reported {app.reported()}"
        )
        assert app.registry.active_session_ids() == []
        assert app.tasks[0].cancelled, "the call's pipeline must be torn down"
        assert _spoken(app.tasks[0].queued[queued_before:]) == [], (
            "something was queued to speak to a caller with no media path"
        )
    finally:
        await app.aclose()


async def test_tc057b_credential_expiring_after_an_unrestored_restart_ends_the_call_silently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-016 (TC-057): an accepted restart offer at t=0 starts the grace window, and its new path
    never connects. The brain credential (C2, from that restart's permission) expires at t=40 s:
    the call is live at t=35 s and has ended as expired by t=45 s, with nothing queued to speak."""
    clock = _Clock(monkeypatch)
    app = _VoiceApp(monkeypatch)
    c1 = _brain_token("C1", lives_for=900.0)
    try:
        peer = await app.start_call(access_token=c1)
        clock.mark()
        queued_before = len(app.tasks[0].queued)
        c2 = _brain_token("C2", lives_for=40.0)
        response = await app.restart(peer, access_token=c2)
        assert response.status_code == 200, response.text
        await _settle()

        await clock.at(35.0)
        app.assert_live("in its grace window, before its credential expired (t=35 s)")

        await clock.at(45.0)
        with contextlib.suppress(AssertionError):
            await _until(lambda: bool(app.reporter.reports))
        assert app.reported() == [(_LEASE, _CREDENTIAL_EXPIRED)], (
            f"credential C2 expired in the grace window at t=40 s; reported {app.reported()}"
        )
        assert app.registry.active_session_ids() == []
        assert app.tasks[0].cancelled, "the call's pipeline must be torn down"
        assert _spoken(app.tasks[0].queued[queued_before:]) == [], (
            "something was queued to speak to a caller with no media path"
        )
    finally:
        await app.aclose()
