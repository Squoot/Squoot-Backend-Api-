"""T-12 (#196): a new call that names a lost call of the same caller starts with that call's
conversation, and tells the caller's client whether it was carried.

A first offer names a lost call with the header ``X-Voice-Resume-From: <lost call's session id>``
(the lease id in its permission, never a connection identifier). A call's conversation is its brain
thread: the brain keys a thread by the caller it verifies from the bearer token and the session id
the call's brain tools send with every turn (``BrainBridge``, ``memory.thread_id``). So a carried
conversation is a new call whose brain tools send the lost call's brain session id: its first turn
lands on the thread that already holds the lost call's exchanges. A call of another caller never
gets that id.

Whether it was carried reaches the client as an RTVI server message ``context_restored``
``{restored: bool}``, once, after the call is ready (the RTVI ``bot-ready`` Pipecat's own
``PipelineTask`` sends when the client says ``client-ready``). Carrying is per instance: a lost call
this instance never held is reported ``restored: false``.

Every row drives the real voice app through its real offer route, Pipecat's real
``SmallWebRTCRequestHandler``, real ``Settings`` and the real ``_run_voice_session``; only the peer
connection, the pipeline under it and the brain behind the bridge are doubles. Nothing reaches the
network. The peer double behaves like Pipecat's: several handlers per event, a path that comes up
fires ``connected`` with its data channel open, a path that closes fires ``closed``, and
``send_app_message`` only delivers while the data channel is open. The pipeline task double carries
an RTVI processor like Pipecat's: ``client-ready`` sends ``bot-ready``, and a server message — sent
through it, queued as an ``RTVIServerMessageFrame`` or sent on the connection — crosses the call's
own data channel.
"""

from __future__ import annotations

import asyncio
import itertools
import json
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
_UNKNOWN_SID = "vs_01JA7KQ4H8N2M6B0V3C7X1Z5L9"
_RESUME_FROM = "X-Voice-Resume-From"
"""The header a first offer names a lost call with: that call's session id (API contract)."""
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


_MALFORMED = "malformed"


def _restored(message: Any) -> bool | str | None:
    """What a ``context_restored`` RTVI server message says, or ``None`` if ``message`` is not one.

    An RTVI server message is ``{"label": "rtvi-ai", "type": "server-message", "data": ...}``; its
    ``data`` names ``context_restored`` as ``type`` (or ``t``) and carries the bool ``restored``
    directly or in its ``d``/``data`` body. One with no bool ``restored`` reads as ``"malformed"``.
    """
    obj = _as_object(message)
    if _rtvi_type(obj) != "server-message":
        return None
    data = obj.get("data")
    if not isinstance(data, dict) or data.get("type", data.get("t")) != _CONTEXT_RESTORED:
        return None
    for body in (data, data.get("d"), data.get("data")):
        if isinstance(body, dict) and isinstance(body.get("restored"), bool):
            return bool(body["restored"])
    return _MALFORMED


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
    connection as an RTVI envelope (``push_transport_message`` → ``send_app_message``)."""

    def __init__(self, peer: _Peer) -> None:
        self._peer = peer
        self._handlers: dict[str, list[Any]] = {}

    def event_handler(self, name: str) -> Any:
        def _register(fn: Any) -> Any:
            self._handlers.setdefault(name, []).append(fn)
            return fn

        return _register

    async def client_ready(self) -> None:
        """The client's RTVI ``client-ready`` arrives (``RTVIProcessor.set_client_ready``)."""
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
    def __init__(self) -> None:
        self.reports: list[SessionEndReport] = []

    async def report_ended(self, report: SessionEndReport) -> None:
        self.reports.append(report)

    async def report_heartbeat(self, session_id: str) -> HeartbeatOutcome:
        return HeartbeatOutcome.RENEWED


class _Brain:
    """The brain behind ``/v1/chat`` as the voice service reaches it through ``BrainBridge``.

    A turn lands on the thread of (caller, session id): the brain derives the caller from the
    bearer token it verifies, never from anything the call says (``memory.thread_id``).
    """

    def __init__(self) -> None:
        self.threads: dict[tuple[str, str], list[tuple[str, str]]] = {}
        self.ended: list[str] = []

    async def iter_turn(
        self, session_id: str, *, bearer_token: str, message: str | None = None, **_: Any
    ) -> AsyncIterator[dict[str, str]]:
        caller = bearer_token.removeprefix("bearer-for-")
        reply = f"(reply to: {message})"
        self.threads.setdefault((caller, session_id), []).append((str(message), reply))
        yield {"type": "message", "text": reply}

    async def end_session(self, session_id: str, *, bearer_token: str) -> None:
        self.ended.append(session_id)

    def history(self, caller: str, session_id: str) -> list[tuple[str, str]]:
        return list(self.threads.get((caller, session_id), []))


class _VoiceService:
    """The voice app as a caller, the backend and the brain see it. ``instance()`` adds another
    voice instance (its own app) behind the same doubles."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import concierge.transport.runner as runner_module

        self.peers: list[_Peer] = []
        self.tasks: list[_PipelineTask] = []
        self.ran: list[_PipelineTask] = []
        self.stage_kwargs: list[dict[str, Any]] = []
        """What each call's pipeline was built with, in order: its brain session id and credential
        are what its brain tools send with every turn."""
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
        self._clients: list[httpx.AsyncClient] = []
        self.client = self.instance()

    def instance(self) -> httpx.AsyncClient:
        """A voice instance: its own app and registry, the same backend and brain."""
        app = create_app(
            lifespan_=_noop_lifespan,
            permission_verifier=permission_verifier_for_tests(),
            capacity_reporter=self.reporter,
        )
        app.state.brain_bridge = self.brain
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://voice.test"
        )
        self._clients.append(client)
        return client

    async def call(
        self,
        *,
        sid: str,
        caller: str = _CALLER,
        resume_from: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> int:
        """A first offer, answered, its pipeline running; returns the call's index."""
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
        before = len(self.ran)
        response = await (client or self.client).post(
            "/webrtc/offer", json={"sdp": "offer-sdp", "type": "offer"}, headers=headers
        )
        assert response.status_code == 200, response.text
        await _until(lambda: len(self.ran) == before + 1, "the call's pipeline ran")
        index = len(self.stage_kwargs) - 1
        assert self.stage_kwargs[index]["webrtc_connection"].pc_id == response.json()["pc_id"]
        return index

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
        """One exchange on ``call``, as its brain tools make it: a turn sent with the brain session
        id and the credential the call's pipeline was built with."""
        kwargs = self.stage_kwargs[call]
        async for _ in self.brain.iter_turn(
            kwargs["session_id"],
            bearer_token=kwargs["credential"].bearer_token(),
            message=words,
        ):
            pass

    async def lost_call(self, *, state: str) -> int:
        """Call L of ``_CALLER`` with session id ``_LOST_SID`` and two exchanges, left lost:
        ``grace`` — its path closed with no hang-up; ``ended`` — the caller hung up;
        ``live`` — its path still up."""
        lost = await self.call(sid=_LOST_SID)
        await self.peer(lost).come_up()
        for words in _LOST_EXCHANGES:
            await self.exchange(lost, words)
        assert len(self.brain.history(_CALLER, self.brain_session_id(lost))) == 2
        if state == "grace":
            await self.peer(lost).drop()
        elif state == "ended":
            self.task(lost).ended.set()  # the pipeline ends on its own: a hang-up
            await self.peer(lost).drop()
            await _until(lambda: bool(self.reporter.reports), "the lost call ended")
        await _settle()
        return lost

    async def ready(self, call: int) -> None:
        """The call's path comes up and its client says ``client-ready``."""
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
        for client in self._clients:
            await client.aclose()
        assert not leftover, "a session task never finished"


def _assert_told_once(peer: _Peer, restored: bool) -> None:
    """The client received exactly one ``context_restored`` saying ``restored``, after bot-ready."""
    told = [
        (index, _restored(message), delivered)
        for index, (message, delivered) in enumerate(peer.sent)
        if _mentions_context_restored(message)
    ]
    assert [(value, delivered) for _, value, delivered in told] == [(restored, True)], (
        f"the client must receive context_restored {{restored: {restored}}} exactly once over "
        f"its open data channel; sent: {peer.sent!r}"
    )
    ready_at = [i for i, (m, _) in enumerate(peer.sent) if _rtvi_type(m) == "bot-ready"]
    assert ready_at, "the call never became ready"
    assert told[0][0] > ready_at[0], "context_restored must follow the call being ready"


async def _assert_carried(service: _VoiceService, lost: int, new: int) -> None:
    lost_brain_id = service.brain_session_id(lost)
    assert service.brain_session_id(new) == lost_brain_id, (
        "the new call's brain tools must send the lost call's brain session id, so its turns land "
        "on the lost call's conversation"
    )
    await service.exchange(new, "Is that still booked?")
    history = service.brain.history(_CALLER, service.brain_session_id(new))
    assert [words for words, _ in history[:2]] == list(_LOST_EXCHANGES), (
        f"the new call's conversation must start with the lost call's two exchanges: {history!r}"
    )
    assert [words for words, _ in history[2:]] == ["Is that still booked?"]


async def test_tc047a_a_call_naming_a_lost_call_in_its_grace_window_starts_with_its_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-036 (TC-047): lost call L of subject S (in its grace window) had two exchanges; a new
    call for S naming L (``X-Voice-Resume-From``) starts with L's two exchanges."""
    service = _VoiceService(monkeypatch)
    try:
        lost = await service.lost_call(state="grace")

        new = await service.call(sid=_NEW_SID, resume_from=_LOST_SID)

        await _assert_carried(service, lost, new)
    finally:
        await service.aclose()


async def test_tc047b_a_call_naming_a_lost_call_that_just_ended_starts_with_its_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-036 (TC-047): lost call L of subject S ended moments ago (inside the 10 minutes a call
    stays lost) after two exchanges; a new call for S naming L starts with L's two exchanges."""
    service = _VoiceService(monkeypatch)
    try:
        lost = await service.lost_call(state="ended")

        new = await service.call(sid=_NEW_SID, resume_from=_LOST_SID)

        await _assert_carried(service, lost, new)
    finally:
        await service.aclose()


async def test_tc047c_a_call_naming_a_live_call_of_its_caller_starts_with_its_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-036 (TC-047): a live call of S that a new call of S names is a lost call whatever its
    path's state; the new call starts with its two exchanges."""
    service = _VoiceService(monkeypatch)
    try:
        lost = await service.lost_call(state="live")

        new = await service.call(sid=_NEW_SID, resume_from=_LOST_SID)

        await _assert_carried(service, lost, new)
    finally:
        await service.aclose()


async def test_tc048a_a_carried_conversation_is_reported_restored_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-037 (TC-048): given TC-047, once the new call is ready its client receives
    ``context_restored`` ``{restored: true}``, once."""
    service = _VoiceService(monkeypatch)
    try:
        await service.lost_call(state="grace")
        new = await service.call(sid=_NEW_SID, resume_from=_LOST_SID)

        await service.ready(new)

        _assert_told_once(service.peer(new), restored=True)
    finally:
        await service.aclose()


async def test_tc048b_naming_an_unknown_call_is_reported_restored_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-037 (TC-048): a new call naming a call no one knows starts with no carried conversation,
    and once ready its client receives ``context_restored`` ``{restored: false}``, once."""
    service = _VoiceService(monkeypatch)
    try:
        new = await service.call(sid=_NEW_SID, resume_from=_UNKNOWN_SID)
        await service.exchange(new, "Hello again.")
        assert service.brain.history(_CALLER, service.brain_session_id(new)) == [
            ("Hello again.", "(reply to: Hello again.)")
        ]

        await service.ready(new)

        _assert_told_once(service.peer(new), restored=False)
    finally:
        await service.aclose()


async def test_tc048c_naming_a_lost_call_another_instance_held_is_reported_restored_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-037 (TC-048): carrying is per instance (A12). Lost call L of S was held by another voice
    instance; a new call for S naming L on this instance carries nothing and its client receives
    ``context_restored`` ``{restored: false}``, once."""
    service = _VoiceService(monkeypatch)
    try:
        lost = await service.lost_call(state="grace")
        elsewhere = service.instance()

        new = await service.call(sid=_NEW_SID, resume_from=_LOST_SID, client=elsewhere)
        await service.ready(new)

        assert service.brain_session_id(new) != service.brain_session_id(lost)
        _assert_told_once(service.peer(new), restored=False)
    finally:
        await service.aclose()


async def test_tc055_a_call_of_another_caller_never_receives_the_lost_calls_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-007 (TC-055): lost call L of subject S; a new call for subject T naming L gets no
    conversation from L, and its client receives ``context_restored`` ``{restored: false}``."""
    service = _VoiceService(monkeypatch)
    try:
        lost = await service.lost_call(state="grace")
        lost_brain_id = service.brain_session_id(lost)

        new = await service.call(sid=_NEW_SID, caller=_OTHER_CALLER, resume_from=_LOST_SID)
        await service.exchange(new, "What did I book?")
        await service.ready(new)

        assert service.brain_session_id(new) != lost_brain_id, (
            "a call of another caller must never be given the lost call's brain session id"
        )
        built_with = repr(service.stage_kwargs[new])
        assert not any(words in built_with for words in _LOST_EXCHANGES)
        assert service.brain.history(_OTHER_CALLER, service.brain_session_id(new)) == [
            ("What did I book?", "(reply to: What did I book?)")
        ]
        assert [w for w, _ in service.brain.history(_CALLER, lost_brain_id)] == list(
            _LOST_EXCHANGES
        ), "the lost call's conversation must not receive the other caller's turn"
        _assert_told_once(service.peer(new), restored=False)
    finally:
        await service.aclose()
