"""T-13 (#197): a live lost call that a new call of the same caller names ends as resumed
elsewhere, recorded once; a call of another caller that names it never touches it.

A first offer names a lost call with the header ``X-Voice-Resume-From: <lost call's session id>``.
A lost call is one in its grace window or that ended within the last 10 minutes, and also a live
call (whatever its media path's state) that a new call of the same caller names. Naming it ends it
with close cause ``resumed_elsewhere``. The same lost call can also be evicted by a newer line of
its caller (``replaced``, the newest line wins) or have its backend lease reported evicted (a
heartbeat 404); whichever is seen first decides its one close cause (INV-005).

Every row drives the real voice app through its real offer route, Pipecat's real
``SmallWebRTCRequestHandler``, real ``Settings``, the real registry and the real
``_run_voice_session``; only the peer connection, the pipeline under it, the capacity reporter and
the brain behind the bridge are doubles. Nothing reaches the network. The close cause is read from
the end report the capacity reporter receives, the one record every ending path makes.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame

from concierge.config import get_settings
from concierge.transport.capacity import HeartbeatOutcome, SessionEndReport
from concierge.transport.runner import create_app

from ._helpers import mint_test_artifact, permission_verifier_for_tests

_CALLER = "caller-7f3a"
_OTHER_CALLER = "caller-91c2"
_LOST_SID = "vs_01JA7K2M9QX4R8T6Y3N5B0C1D2"
_NEW_SID = "vs_01JA7K9Z3WQ5E8R1T4Y7U0I2O6"
_NEWER_SID = "vs_01JA7KD5F7G9H1J3K5L7M9N1P3"
_OTHER_SID = "vs_01JA7KR2S4T6V8W0X2Y4Z6A8B0"
_RESUME_FROM = "X-Voice-Resume-From"
"""The header a first offer names a lost call with: that call's session id (API contract)."""
_RESUMED_ELSEWHERE = "resumed_elsewhere"
_REPLACED = "replaced"
_CONTEXT_RESTORED = "context_restored"

_LOST_EXCHANGES = ("Book me a haircut on Friday.", "Make it the afternoon instead.")

_pc_counter = itertools.count()


def _pipecat_pc_id() -> str:
    """A connection identifier shaped like Pipecat's own (``f"{self.name}-{uuid4().hex}"``)."""
    return f"SmallWebRTCConnection#{next(_pc_counter)}-{uuid.uuid4().hex}"


def _bearer_for(caller: str) -> str:
    return f"bearer-for-{caller}"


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


async def _settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0.01)


def _as_object(message: Any) -> Any:
    if hasattr(message, "model_dump"):
        message = message.model_dump()
    if isinstance(message, bytes | bytearray):
        message = message.decode("utf-8", "replace")
    if isinstance(message, str):
        try:
            return json.loads(message)
        except ValueError:
            return message
    return message


def _rtvi_type(message: Any) -> str | None:
    obj = _as_object(message)
    if not isinstance(obj, dict) or obj.get("label") != "rtvi-ai":
        return None
    kind = obj.get("type")
    return kind if isinstance(kind, str) else None


def _restored(message: Any) -> bool | str | None:
    """What a ``context_restored`` RTVI server message says, or ``None`` if ``message`` is not one
    (T-12's wire: ``data`` names it as ``type`` or ``t``, bool ``restored`` in ``data``, ``d`` or
    ``data.data``)."""
    obj = _as_object(message)
    if _rtvi_type(obj) != "server-message":
        return None
    data = obj.get("data")
    if not isinstance(data, dict) or data.get("type", data.get("t")) != _CONTEXT_RESTORED:
        return None
    for body in (data, data.get("d"), data.get("data")):
        if isinstance(body, dict) and isinstance(body.get("restored"), bool):
            return bool(body["restored"])
    return "malformed"


def _mentions_context_restored(message: Any) -> bool:
    obj = _as_object(message)
    text = obj if isinstance(obj, str) else json.dumps(obj, default=str)
    return _CONTEXT_RESTORED in text


class _DataChannel:
    def __init__(self, peer: _Peer) -> None:
        self.readyState = "connecting"
        self._peer = peer

    def send(self, message: Any) -> None:
        self._peer.sent.append((message, self.readyState == "open"))


class _Peer:
    """A ``SmallWebRTCConnection`` double that behaves like the vendor's."""

    def __init__(self, **_kwargs: Any) -> None:
        self.pc_id = _pipecat_pc_id()
        self.pc_ids = [self.pc_id]
        self.sent: list[tuple[Any, bool]] = []
        """Every message sent toward the client, and whether its data channel was open then."""
        self._handlers: dict[str, list[Any]] = {}
        self._connected = False
        self._data_channel = _DataChannel(self)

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
            await self.fire("disconnected")
            self._connected = False
            self._data_channel = _DataChannel(self)
            self.pc_id = _pipecat_pc_id()
            self.pc_ids.append(self.pc_id)

    def get_answer(self) -> dict[str, str]:
        return {"sdp": "answer-sdp", "type": "answer", "pc_id": self.pc_id}

    def send_app_message(self, message: Any) -> None:
        self.sent.append((message, self._data_channel.readyState == "open"))

    async def come_up(self) -> None:
        """The media path connects with its data channel open."""
        self._connected = True
        self._data_channel.readyState = "open"
        await self.fire("connected")

    async def drop(self) -> None:
        """The media path closes with no hang-up message."""
        self._connected = False
        self._data_channel.readyState = "closed"
        await self.fire("closed")

    async def disconnect(self) -> None:
        await self.drop()


class _Rtvi:
    """Pipecat's ``RTVIProcessor`` as the client sees it: what it sends crosses the call's own
    connection as an RTVI envelope."""

    def __init__(self, peer: _Peer) -> None:
        self._peer = peer
        self._handlers: dict[str, list[Any]] = {}

    def event_handler(self, name: str) -> Any:
        def _register(fn: Any) -> Any:
            self._handlers.setdefault(name, []).append(fn)
            return fn

        return _register

    async def client_ready(self) -> None:
        for handler in list(self._handlers.get("on_client_ready", [])):
            await handler(self)

    async def set_bot_ready(self, about: Any = None) -> None:
        self._peer.send_app_message(
            {"label": "rtvi-ai", "type": "bot-ready", "data": {"version": "1.0.0"}}
        )

    async def send_server_message(self, data: Any) -> None:
        self._peer.send_app_message({"label": "rtvi-ai", "type": "server-message", "data": data})


@dataclass
class _Stages:
    connection: _Peer


class _PipelineTask:
    """A pipeline task double: ``cancel`` releases the runner waiting on it, like a real one, and
    its ``rtvi`` answers ``client-ready`` with ``bot-ready`` the way ``PipelineTask`` wires it."""

    def __init__(self, peer: _Peer) -> None:
        self.peer = peer
        self.cancelled = False
        self.ended = asyncio.Event()
        self.rtvi = _Rtvi(peer)

        @self.rtvi.event_handler("on_client_ready")
        async def _on_client_ready(rtvi: _Rtvi) -> None:
            await rtvi.set_bot_ready()

    async def cancel(self) -> None:
        self.cancelled = True
        self.ended.set()

    async def queue_frame(self, frame: Any) -> None:
        if isinstance(frame, RTVIServerMessageFrame):
            await self.rtvi.send_server_message(frame.data)


class _Reporter:
    """The backend's lease bookkeeping as the voice service reaches it: end reports, and
    heartbeats answered 404 once a lease is evicted."""

    def __init__(self) -> None:
        self.reports: list[SessionEndReport] = []
        self.heartbeats: list[str] = []
        self.evicted: set[str] = set()

    async def report_ended(self, report: SessionEndReport) -> None:
        self.reports.append(report)

    async def report_heartbeat(self, session_id: str) -> HeartbeatOutcome:
        self.heartbeats.append(session_id)
        if session_id in self.evicted:
            return HeartbeatOutcome.LEASE_LOST
        return HeartbeatOutcome.RENEWED

    def causes(self, session_id: str) -> list[str]:
        """Every close cause reported for ``session_id``, in order."""
        return [str(r.reason) for r in self.reports if r.session_id == session_id]


class _Brain:
    """The brain behind ``/v1/chat``: a turn lands on the thread of (caller, session id), the
    caller derived from the bearer token, never from anything the call says."""

    def __init__(self) -> None:
        self.threads: dict[tuple[str, str], list[tuple[str, str]]] = {}

    async def iter_turn(
        self, session_id: str, *, bearer_token: str, message: str | None = None, **_: Any
    ) -> AsyncIterator[dict[str, str]]:
        caller = bearer_token.removeprefix("bearer-for-")
        reply = f"(reply to: {message})"
        self.threads.setdefault((caller, session_id), []).append((str(message), reply))
        yield {"type": "message", "text": reply}

    async def end_session(self, session_id: str, *, bearer_token: str) -> None:
        return None

    def history(self, caller: str, session_id: str) -> list[tuple[str, str]]:
        return list(self.threads.get((caller, session_id), []))


class _VoiceService:
    """One voice instance as a caller, the backend and the brain see it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import concierge.transport.runner as runner_module

        self.peers: list[_Peer] = []
        self.tasks: list[_PipelineTask] = []
        self.ran: list[_PipelineTask] = []
        self.stage_kwargs: list[dict[str, Any]] = []
        """What each call's pipeline was built with, in order."""
        self.reporter = _Reporter()
        self.brain = _Brain()
        service = self

        def _peer(**kwargs: Any) -> _Peer:
            peer = _Peer(**kwargs)
            service.peers.append(peer)
            return peer

        async def _realtime_stages(**kwargs: Any) -> _Stages:
            service.stage_kwargs.append(kwargs)
            return _Stages(connection=kwargs["webrtc_connection"])

        def _task(pipeline: _Stages, *_args: Any, **_kwargs: Any) -> _PipelineTask:
            task = _PipelineTask(pipeline.connection)
            service.tasks.append(task)
            return task

        class _Runner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            async def run(self, task: _PipelineTask) -> None:
                service.ran.append(task)
                await task.ended.wait()

        monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
        monkeypatch.setattr(
            "pipecat.transports.smallwebrtc.request_handler.SmallWebRTCConnection", _peer
        )
        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stages)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda stages: stages)
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", _task)
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _Runner)
        self._runner_module = runner_module
        self._sessions_before = set(runner_module._SESSION_TASKS)
        self.app = create_app(
            lifespan_=_noop_lifespan,
            permission_verifier=permission_verifier_for_tests(),
            capacity_reporter=self.reporter,
        )
        self.app.state.brain_bridge = self.brain
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://voice.test"
        )

    def active(self) -> list[str]:
        return list(self.app.state.voice_sessions.active_session_ids())

    async def offer(
        self, *, sid: str, caller: str = _CALLER, resume_from: str | None = None
    ) -> httpx.Response:
        """A first offer with a fresh permission for ``caller`` and ``sid``."""
        headers = {
            "X-Voice-Permission": mint_test_artifact(
                subject=caller,
                sid=sid,
                access_token=_bearer_for(caller),
                jti=uuid.uuid4().hex,
            )
        }
        if resume_from is not None:
            headers[_RESUME_FROM] = resume_from
        response = await self.client.post(
            "/webrtc/offer", json={"sdp": "offer-sdp", "type": "offer"}, headers=headers
        )
        assert response.status_code == 200, response.text
        return response

    async def call(self, *, sid: str, caller: str = _CALLER, resume_from: str | None = None) -> int:
        """A first offer, answered, its pipeline running; returns the call's index."""
        before = len(self.ran)
        response = await self.offer(sid=sid, caller=caller, resume_from=resume_from)
        await _until(lambda: len(self.ran) == before + 1, "the call's pipeline ran")
        return self.index_of(response)

    def index_of(self, response: httpx.Response) -> int:
        pc_id = response.json()["pc_id"]
        return next(
            i for i, kw in enumerate(self.stage_kwargs) if kw["webrtc_connection"].pc_id == pc_id
        )

    def peer(self, call: int) -> _Peer:
        connection = self.stage_kwargs[call]["webrtc_connection"]
        assert isinstance(connection, _Peer)
        return connection

    def task(self, call: int) -> _PipelineTask:
        peer = self.peer(call)
        return next(task for task in self.tasks if task.peer is peer)

    def brain_session_id(self, call: int) -> str:
        return str(self.stage_kwargs[call]["session_id"])

    async def exchange(self, call: int, words: str) -> None:
        kwargs = self.stage_kwargs[call]
        async for _ in self.brain.iter_turn(
            kwargs["session_id"],
            bearer_token=kwargs["credential"].bearer_token(),
            message=words,
        ):
            pass

    async def lost_call(self, *, state: str) -> int:
        """Call L of ``_CALLER`` with session id ``_LOST_SID`` and two exchanges, left
        ``grace`` — its path closed with no hang-up — or ``live`` — its path still up."""
        lost = await self.call(sid=_LOST_SID)
        await self.peer(lost).come_up()
        for words in _LOST_EXCHANGES:
            await self.exchange(lost, words)
        if state == "grace":
            await self.peer(lost).drop()
        await _settle()
        return lost

    async def ready(self, call: int) -> None:
        await self.peer(call).come_up()
        await _settle()
        await self.task(call).rtvi.client_ready()
        await _settle()

    async def aclose(self) -> None:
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


async def _assert_ended_once(service: _VoiceService, lost: int, cause: str) -> None:
    """L ended, its pipeline torn down, and exactly one close cause recorded for it: ``cause``."""
    await _until(lambda: bool(service.reporter.causes(_LOST_SID)), "the lost call ended")
    await _settle()
    assert service.reporter.causes(_LOST_SID) == [cause], (
        f"lost call L must be recorded ended once, as {cause!r}; "
        f"recorded: {service.reporter.causes(_LOST_SID)!r}"
    )
    assert service.task(lost).cancelled, "L's pipeline must be torn down"
    assert _LOST_SID not in service.active()


async def _assert_untouched(service: _VoiceService, lost: int) -> None:
    """L is still a call: nothing recorded for it, its pipeline still running, still active."""
    await _settle()
    assert service.reporter.causes(_LOST_SID) == [], (
        f"lost call L must be untouched; recorded: {service.reporter.causes(_LOST_SID)!r}"
    )
    assert not service.task(lost).cancelled, "L's pipeline must still be running"
    assert _LOST_SID in service.active(), "L must still be a live call"


def _assert_nothing_carried(service: _VoiceService, lost: int, new: int) -> None:
    assert service.brain_session_id(new) != service.brain_session_id(lost), (
        "a call of another caller must never be given the lost call's brain session id"
    )
    built_with = repr(service.stage_kwargs[new])
    assert not any(words in built_with for words in _LOST_EXCHANGES)


async def test_tc049_a_new_call_naming_a_lost_call_in_its_grace_window_ends_it_resumed_elsewhere(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-038 (TC-049): given lost call L of subject S inside its grace window, a new call for S
    with a new session id that names L ends L, with close cause ``resumed_elsewhere``, once."""
    service = _VoiceService(monkeypatch)
    try:
        lost = await service.lost_call(state="grace")

        new = await service.call(sid=_NEW_SID, resume_from=_LOST_SID)

        await _assert_ended_once(service, lost, _RESUMED_ELSEWHERE)
        assert not service.task(new).cancelled, "the naming call itself must keep running"
        assert _NEW_SID in service.active()
    finally:
        await service.aclose()


async def test_tc064_a_call_of_another_subject_naming_a_lost_call_leaves_it_in_its_grace_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-019 / FR-038 (TC-064): given lost call L of subject S inside its grace window, a new call
    for subject T naming L leaves L in its grace window (not ended, nothing recorded) and carries
    nothing of L's conversation. Then a new call for S naming L does end it, as resumed elsewhere:
    the naming was heard, and only the subject check kept T's call from acting on it."""
    service = _VoiceService(monkeypatch)
    try:
        lost = await service.lost_call(state="grace")

        other = await service.call(sid=_OTHER_SID, caller=_OTHER_CALLER, resume_from=_LOST_SID)

        await _assert_untouched(service, lost)
        _assert_nothing_carried(service, lost, other)

        await service.call(sid=_NEW_SID, resume_from=_LOST_SID)

        await _assert_ended_once(service, lost, _RESUMED_ELSEWHERE)
    finally:
        await service.aclose()


async def test_tc065a_naming_offer_before_a_newer_lines_eviction_records_resumed_elsewhere_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-018 (TC-065): given lost call L of subject S, a new call for S naming L arrives and, in
    the same second, a newer line of S that names nothing evicts L. With the naming offer first,
    L is recorded ended once (INV-005), as resumed elsewhere, never as replaced."""
    service = _VoiceService(monkeypatch)
    try:
        lost = await service.lost_call(state="live")
        before = len(service.ran)
        started = time.monotonic()

        await service.offer(sid=_NEW_SID, resume_from=_LOST_SID)
        await service.offer(sid=_NEWER_SID)

        assert time.monotonic() - started < 1.0, "both offers must land in the same second"
        await _until(lambda: len(service.ran) >= before + 1, "a new call's pipeline ran")
        await _assert_ended_once(service, lost, _RESUMED_ELSEWHERE)
    finally:
        await service.aclose()


async def test_tc090_a_lease_eviction_after_the_naming_offer_does_not_change_resumed_elsewhere(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-068 (TC-090): given lost call L of subject S in its grace window, a first offer for S
    with a new session id names L, and afterwards L's lease is reported evicted (its heartbeat
    answers 404). L is recorded ended once, as resumed elsewhere — not replaced, not lease lost."""
    monkeypatch.setenv("CONCIERGE_VOICE_LEASE_HEARTBEAT_SECONDS", "0.02")
    service = _VoiceService(monkeypatch)
    try:
        lost = await service.call(sid=_LOST_SID)
        await service.peer(lost).come_up()
        for words in _LOST_EXCHANGES:
            await service.exchange(lost, words)
        await _until(
            lambda: _LOST_SID in service.reporter.heartbeats,
            "L's lease is being renewed, so an eviction would reach it",
        )
        await service.peer(lost).drop()
        await _settle()

        await service.call(sid=_NEW_SID, resume_from=_LOST_SID)
        service.reporter.evicted.add(_LOST_SID)
        await asyncio.sleep(0.3)  # 15 heartbeat intervals

        await _assert_ended_once(service, lost, _RESUMED_ELSEWHERE)
    finally:
        await service.aclose()


async def test_tc102a_a_live_call_named_by_its_own_subject_is_carried_and_ends_resumed_elsewhere(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """glossary lost call (TC-102): call L of subject S with its media path up is a lost call once
    a new call for S names it: the new call carries L's conversation (``context_restored`` true)
    and L ends as resumed elsewhere, once."""
    service = _VoiceService(monkeypatch)
    try:
        lost = await service.lost_call(state="live")
        assert service.peer(lost).is_connected(), "L's media path must still be up"

        new = await service.call(sid=_NEW_SID, resume_from=_LOST_SID)

        await _assert_ended_once(service, lost, _RESUMED_ELSEWHERE)
        assert service.brain_session_id(new) == service.brain_session_id(lost), (
            "the new call must carry L's conversation (its brain session id)"
        )
        await service.ready(new)
        told = [
            (_restored(message), delivered)
            for message, delivered in service.peer(new).sent
            if _mentions_context_restored(message)
        ]
        assert told == [(True, True)], f"context_restored true once; sent: {told!r}"
    finally:
        await service.aclose()


async def test_tc102b_a_live_call_named_by_another_subject_is_untouched_and_not_carried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """glossary lost call / EC-019 (TC-102): call L of subject S with its media path up; a new call
    for subject T naming L carries nothing and leaves L untouched. Then a new call for S naming L
    ends it as resumed elsewhere: the naming was heard, and only the subject check kept T's call
    from acting on it."""
    service = _VoiceService(monkeypatch)
    try:
        lost = await service.lost_call(state="live")

        other = await service.call(sid=_OTHER_SID, caller=_OTHER_CALLER, resume_from=_LOST_SID)

        await _assert_untouched(service, lost)
        _assert_nothing_carried(service, lost, other)
        assert service.peer(lost).is_connected()

        await service.call(sid=_NEW_SID, resume_from=_LOST_SID)

        await _assert_ended_once(service, lost, _RESUMED_ELSEWHERE)
    finally:
        await service.aclose()
