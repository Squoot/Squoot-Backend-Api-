"""T-14 (#198): speech played in a gap, or during a client-reported audio interruption, is unheard.

A **sign of life** is the client's keep-alive on the call's data channel (a text message starting
``ping``, once a second); a path that had one and then none for 3 s is **declared dead**, a
media-down moment (T-5, #189). A sign of life arriving again on that path **restores** it, with no
restart offer (FR-079). A reply, or the confirmation question of an open hold, whose playback fell
in any part between the call's last sign of life before a media-down moment and the restore that
follows was not heard: the heard ledger (``ReplyPlayback``, whose reports the next brain turn
carries as ``X-Replies-Heard``) records it as such, and a "yes" to such a question never commits.
Speech that played while the caller's client reported an audio interruption (RTVI client message
``audio_interruption`` ``{state: "began"}``) was not heard either.

Everything runs through the voice service's real app, its real offer route, Pipecat's real
``SmallWebRTCRequestHandler``, real ``Settings``, the real ``_run_voice_session``, the real
``realtime_stages`` and ``build_pipeline`` and Pipecat's real pipeline task and runner, over the
real ``/v1/chat`` brain app and graph with a scripted model. The media path is Pipecat's own
``SmallWebRTCConnection`` class with its real listeners and real ``is_connected``; only its SDP
negotiation is stood in for. A ping and every client message arrive as the data channel's
``message`` event, so Pipecat's own handler is what stamps or forwards them. The vendor's websocket
is a double; nothing reaches the network. Playback is the one fake: the bot's start and stop are
pushed where the output transport reports them.

Time is real: the client pings every half second while its path is live, and a gap is the client
going quiet for longer than 3 s.

Out of scope here (#200): what a restore re-speaks of a reply. A gate question re-stated in answer
to an unheard "yes" is the brain's existing restatement, asserted only as far as TC-018 needs.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InputAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.realtime import events as realtime_events
from pipecat.transports.smallwebrtc.connection import (
    SmallWebRTCConnection as _VendorConnection,
)
from pydantic import Field
from pyee.asyncio import AsyncIOEventEmitter

from concierge.api import create_app as create_brain_app
from concierge.brain.graph import build_graph
from concierge.config import get_settings
from concierge.tools.backend import StubBackend
from concierge.tools.principal import Principal
from concierge.transport.bridge import BrainBridge
from concierge.transport.capacity import HeartbeatOutcome, SessionEndReport
from concierge.transport.delegation import ASK_THE_CONCIERGE_TOOL_NAME
from concierge.transport.gate_answer import GATE_ANSWER_TOOL_NAME
from concierge.transport.runner import create_app

from ._helpers import mint_test_artifact, permission_verifier_for_tests

_CALLER = "caller-1"
_LEASE = "lease-1"
_SAMPLE_RATE = 16_000
_TURN_AUDIO = b"\x09\x00" * 8_000
"""0.5 s at 16 kHz: enough for the release to commit."""
_PING_EVERY = 0.5
_DEAD_AFTER = 3.0
_SLACK = 0.75

_GATE_NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
_GATE_SLOT = datetime(2026, 7, 17, 15, 0, tzinfo=UTC)
_GATE_HOLD_CALL = {
    "name": "hold_create_booking",
    "args": {
        "business_id": "biz_salon_1",
        "service": "Men's Haircut",
        "staff_name": "Geoffrey",
        "start_at": _GATE_SLOT.isoformat(),
        "location_id": "loc_bne_valley",
    },
    "id": "call_hold_1",
    "type": "tool_call",
}

REPLY = "One option is Sharp and Co at three. It costs forty-five pounds."
LATER = "They also have a slot at four."


@pytest.fixture(autouse=True)
def _settings(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
    monkeypatch.setenv("CONCIERGE_REALTIME_API_KEY", "rt-key")
    monkeypatch.setenv("CONCIERGE_VOICE_CONNECT_GREETING", "")
    monkeypatch.setenv("CONCIERGE_VOICE_STUN_SERVERS", "")  # no STUN: never reach the network
    monkeypatch.delenv("CONCIERGE_VOICE_GRACE_WINDOW_SECONDS", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@asynccontextmanager
async def _noop_lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield


async def _until(predicate: Callable[[], bool], what: str, *, seconds: float = 5.0) -> None:
    for _ in range(int(seconds / 0.01)):
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"never happened: {what}")


async def _settle(seconds: float = 0.2) -> None:
    await asyncio.sleep(seconds)


def _jwt(sub: str = "u1") -> str:
    """The unsigned dev JWT the real ``/v1/chat`` app accepts: the artifact's ``act``."""
    import base64

    def b64(d: dict[str, Any]) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    return f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': sub})}.sig"


def _permission() -> dict[str, str]:
    """A fresh, really signed permission for one offer; its access token reaches the brain."""
    return {
        "X-Voice-Permission": mint_test_artifact(
            subject=_CALLER,
            sid=_LEASE,
            jti=uuid.uuid4().hex,
            access_token=_jwt("u1"),
            expires_in=3600.0,
        )
    }


_OFFER_SDP: list[str] = []


async def _offer_sdp() -> str:
    """A real, parseable offer (audio + data channel) from a throwaway aiortc peer with no ICE
    servers, made once per module."""
    if not _OFFER_SDP:
        from aiortc import RTCConfiguration, RTCPeerConnection

        pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        try:
            pc.addTransceiver("audio", direction="sendrecv")
            pc.createDataChannel("chat")
            await pc.setLocalDescription(await pc.createOffer())
            _OFFER_SDP.append(pc.localDescription.sdp)
        finally:
            await pc.close()
    return _OFFER_SDP[0]


class _Answer:
    def __init__(self) -> None:
        self.sdp = "v=0\r\n"
        self.type = "answer"


class _DataChannel(AsyncIOEventEmitter):
    """An aiortc ``RTCDataChannel`` as Pipecat sees it: an event emitter with a ``readyState``."""

    def __init__(self, ready_state: str) -> None:
        super().__init__()
        self.label = "chat"
        self.readyState = ready_state
        self.sent: list[str] = []

    def send(self, message: str) -> None:
        self.sent.append(message)


class SmallWebRTCConnection(_VendorConnection):
    """Pipecat's own connection class, real in everything but SDP negotiation: real listeners on a
    real aiortc peer connection, real ``is_connected`` (false once the last ping is 3 s old, when
    client messages are queued rather than forwarded)."""

    async def _create_answer(self, sdp: str, type: str) -> None:
        self._answer = _Answer()  # type: ignore[assignment]

    async def _state(self, state: str) -> None:
        self._pc._RTCPeerConnection__connectionState = state  # type: ignore[attr-defined]
        await self._handle_new_connection_state()

    async def come_up(self) -> None:
        """The caller's data channel arrives open, then the media path connects."""
        self._pc.emit("datachannel", _DataChannel("open"))
        await asyncio.sleep(0.01)
        await self._state("connected")
        await asyncio.sleep(0.01)

    async def ping(self) -> None:
        """One sign of life on the data channel."""
        assert self._data_channel is not None, "a ping needs the data channel"
        self._data_channel.emit("message", "ping")
        for _ in range(5):
            await asyncio.sleep(0)

    async def client_message(self, message_type: str, data: dict[str, Any] | None = None) -> None:
        """The client's RTVI ``client-message``, as text on the data channel."""
        assert self._data_channel is not None, "a client message needs the data channel"
        envelope = {
            "label": "rtvi-ai",
            "type": "client-message",
            "id": uuid.uuid4().hex,
            "data": {"t": message_type, "d": data or {}},
        }
        self._data_channel.emit("message", json.dumps(envelope))
        await asyncio.sleep(0.05)

    async def quiesce(self) -> None:
        """Cancel the vendor's own timers so none outlives the test."""
        self._cancel_monitoring_connecting_state()
        self._cancel_data_channel_timeout()


class _Pings:
    """The client's keep-alive: a sign of life every half second while it runs."""

    def __init__(self, peer: SmallWebRTCConnection) -> None:
        self._peer = peer
        self._task: asyncio.Task[None] | None = None
        self.last = 0.0

    def start(self) -> None:
        assert self._task is None, "already pinging"
        self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while True:
            await self._peer.ping()
            self.last = time.monotonic()
            await asyncio.sleep(_PING_EVERY)

    async def resume(self) -> None:
        """The path's signs of life come back: it is restored."""
        self.start()
        await _until(lambda: time.monotonic() - self.last < _PING_EVERY, "a ping sent")
        await _settle(0.5)

    async def stop(self) -> float:
        """The client goes quiet; returns when its last sign of life was."""
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        return self.last

    async def declared_dead(self) -> None:
        """Quiet until well past the 3 s that declare the path dead."""
        await self.stop()
        remaining = self.last + _DEAD_AFTER + _SLACK - time.monotonic()
        if remaining > 0:
            await asyncio.sleep(remaining)


class _HearingModel(BaseChatModel):
    """A scripted chat model that streams its replies as a live one does (text in pieces, a tool
    call as ``tool_call_chunks``), so the voice stage receives each reply's text."""

    replies: list[AIMessage]
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "hearing-scripted"

    @property
    def calls(self) -> int:
        return len(self.seen)

    def _next(self, messages: list[BaseMessage]) -> AIMessage:
        self.seen.append(list(messages))
        return self.replies.pop(0) if self.replies else AIMessage(content="Anything else?")

    def _generate(self, messages: list[BaseMessage], *a: Any, **k: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next(messages))])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        reply = self._next(messages)
        if reply.tool_calls:
            chunks = [
                {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i}
                for i, c in enumerate(reply.tool_calls)
            ]
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=chunks))
            return
        text = str(reply.content)
        middle = len(text) // 2
        for piece in (text[:middle], text[middle:]):
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))


class _RecordingASGITransport(httpx.ASGITransport):
    """The brain's own app in-process; every request the voice stage sends it is kept."""

    def __init__(self, app: Any, requests: list[httpx.Request]) -> None:
        super().__init__(app=app)
        self._requests = requests

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self._requests.append(request)
        return await super().handle_async_request(request)


class _FakeVendorSocket:
    """One vendor websocket: the receive loop iterates server events until the socket closes."""

    def __init__(self) -> None:
        self._inbox: asyncio.Queue[str | None] = asyncio.Queue()

    async def send(self, _data: str) -> None:
        return None

    async def close(self) -> None:
        self._inbox.put_nowait(None)

    def __aiter__(self) -> _FakeVendorSocket:
        return self

    async def __anext__(self) -> str:
        message = await self._inbox.get()
        if message is None:
            raise StopAsyncIteration
        return message

    def emit(self, event: dict[str, Any]) -> None:
        self._inbox.put_nowait(json.dumps(event))


class _FakeVendor:
    """Each connect opens a socket that announces and confirms its session, like OpenAI does."""

    def __init__(self) -> None:
        self.sockets: list[_FakeVendorSocket] = []

    async def connect(self, *_args: Any, **_kwargs: Any) -> _FakeVendorSocket:
        socket = _FakeVendorSocket()
        number = len(self.sockets) + 1
        session = {"type": "realtime"}
        socket.emit({"type": "session.created", "event_id": f"c{number}", "session": session})
        socket.emit({"type": "session.updated", "event_id": f"u{number}", "session": session})
        self.sockets.append(socket)
        return socket


class _FakeProbeConnection:
    async def __aenter__(self) -> _FakeProbeConnection:
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        return None

    async def close(self) -> None:
        return None


class _Reporter:
    def __init__(self) -> None:
        self.reports: list[SessionEndReport] = []

    async def report_ended(self, report: SessionEndReport) -> None:
        self.reports.append(report)

    async def report_heartbeat(self, session_id: str) -> HeartbeatOutcome:
        return HeartbeatOutcome.RENEWED


def _vendor_calls_function(
    socket: _FakeVendorSocket, call_id: str, name: str, arguments: dict[str, Any], response_id: str
) -> None:
    socket.emit(
        {
            "type": "conversation.item.added",
            "event_id": f"added-{call_id}",
            "item": {
                "id": f"item-{call_id}",
                "type": "function_call",
                "call_id": call_id,
                "name": name,
                "arguments": "",
            },
        }
    )
    socket.emit(
        {
            "type": "response.function_call_arguments.done",
            "event_id": f"args-{call_id}",
            "response_id": response_id,
            "item_id": f"item-{call_id}",
            "output_index": 0,
            "call_id": call_id,
            "arguments": json.dumps(arguments),
        }
    )


def _vendor_response_done(socket: _FakeVendorSocket, response_id: str) -> None:
    socket.emit(
        {
            "type": "response.done",
            "event_id": f"done-{response_id}",
            "response": {
                "id": response_id,
                "object": "realtime.response",
                "status": "completed",
                "status_details": None,
                "output": [],
                "usage": {
                    "total_tokens": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "input_token_details": {},
                    "output_token_details": {},
                },
            },
        }
    )


def _caller_audio_item(socket: _FakeVendorSocket, item_id: str) -> None:
    """The vendor adding a committed caller turn to its conversation."""
    socket.emit(
        {
            "type": "conversation.item.added",
            "event_id": f"added-{item_id}",
            "item": {
                "id": item_id,
                "type": "message",
                "role": "user",
                "content": [{"type": "input_audio", "transcript": None}],
            },
        }
    )


def _caller_transcript(socket: _FakeVendorSocket, item_id: str, words: str) -> None:
    socket.emit(
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "event_id": f"transcript-{item_id}",
            "item_id": item_id,
            "content_index": 0,
            "transcript": words,
        }
    )


def _sent_tool_result_texts(sent_events: list[Any]) -> list[tuple[str, str]]:
    """``(call_id, spoken_text)`` for every function result the realtime service sent the vendor."""
    results = []
    for event in sent_events:
        item = getattr(event, "item", None)
        if item is not None and getattr(item, "type", None) == "function_call_output":
            output = item.output
            try:
                text = json.loads(output) if isinstance(output, str) else output
            except ValueError:
                text = output
            results.append((item.call_id, text))
    return results


class _Call:
    """One call through the voice app's real offer endpoint and the real pipeline under it, its
    brain the real ``/v1/chat`` app over the real graph."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, model: _HearingModel) -> None:
        import pipecat.pipeline.task as pipecat_task

        import concierge.transport.pipeline as pipeline_module
        import concierge.transport.runner as runner_module

        self.model = model
        self.peers: list[SmallWebRTCConnection] = []
        self.stages: list[Any] = []
        self.tasks: list[Any] = []
        self.sent: list[Any] = []
        self.brain_requests: list[httpx.Request] = []
        self.vendor = _FakeVendor()
        self.reporter = _Reporter()
        self.pings: _Pings | None = None
        self._runner_module = runner_module
        self._sessions_before = set(runner_module._SESSION_TASKS)
        harness = self
        real_realtime_stages = pipeline_module.realtime_stages
        real_task = pipecat_task.PipelineTask

        def _peer(**kwargs: Any) -> SmallWebRTCConnection:
            peer = SmallWebRTCConnection(**kwargs)
            harness.peers.append(peer)
            return peer

        async def _recording_realtime_stages(**kwargs: Any) -> Any:
            stages = await real_realtime_stages(**kwargs)

            async def _record(event: Any) -> None:
                harness.sent.append(event)

            stages.realtime_llm.send_client_event = _record
            harness.stages.append(stages)
            return stages

        class _RecordingTask(real_task):  # type: ignore[misc, valid-type]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                harness.tasks.append(self)

        monkeypatch.setattr(
            "pipecat.transports.smallwebrtc.request_handler.SmallWebRTCConnection", _peer
        )
        monkeypatch.setattr(
            "websockets.asyncio.client.connect", lambda *_a, **_k: _FakeProbeConnection()
        )
        monkeypatch.setattr(
            "pipecat.services.openai.realtime.llm.websocket_connect", self.vendor.connect
        )
        monkeypatch.setattr(pipeline_module, "realtime_stages", _recording_realtime_stages)
        monkeypatch.setattr(pipecat_task, "PipelineTask", _RecordingTask)

        backend = StubBackend(now=_GATE_NOW)
        graph = build_graph(
            backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
        )
        self.brain = create_brain_app(graph=graph, backend=backend)
        self._brain_client = httpx.AsyncClient(
            transport=_RecordingASGITransport(self.brain, self.brain_requests),
            base_url="http://brain.test",
        )
        self.app = create_app(
            lifespan_=_noop_lifespan,
            permission_verifier=permission_verifier_for_tests(),
            capacity_reporter=self.reporter,
        )
        self.app.state.brain_bridge = BrainBridge("http://brain.test", client=self._brain_client)
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://voice.test"
        )

    @property
    def peer(self) -> SmallWebRTCConnection:
        return self.peers[0]

    @property
    def socket(self) -> _FakeVendorSocket:
        return self.vendor.sockets[-1]

    async def start(self) -> _Pings:
        """A first offer, answered; its media path connected with its data channel open, the
        vendor session ready, and the client pinging."""
        response = await self.client.post(
            "/webrtc/offer",
            json={"sdp": await _offer_sdp(), "type": "offer"},
            headers=_permission(),
        )
        assert response.status_code == 200, response.text
        await _until(lambda: bool(self.stages) and bool(self.tasks), "the call's pipeline built")
        await _until(
            lambda: any(isinstance(e, realtime_events.SessionUpdateEvent) for e in self.sent),
            "the vendor session configured",
        )
        await _until(lambda: self.peer._connect_invoked, "the transport connected its peer")
        await self.peer.come_up()
        self.pings = _Pings(self.peer)
        self.pings.start()
        await _settle(0.3)
        assert self.peer.is_connected()
        return self.pings

    async def _caller_says(self, call_id: str, words: str) -> str:
        """The caller presses, speaks and releases; the vendor commits and transcribes the turn."""
        commits = self._commits()
        await self.peer.client_message("push_to_talk_start")
        await (
            self.stages[0]
            .transport.input()
            .push_audio_frame(
                InputAudioRawFrame(_TURN_AUDIO, sample_rate=_SAMPLE_RATE, num_channels=1)
            )
        )
        await _settle(0.1)
        await self.peer.client_message("push_to_talk_stop")
        # The vendor answers a turn only once it is committed, and the commit comes at the end of
        # the release's tail (turn_signal.RELEASE_TAIL_SECONDS), not with the stop message itself.
        await _until(lambda: self._commits() > commits, "the caller's turn committed")
        item = f"caller-{call_id}"
        _caller_audio_item(self.socket, item)
        _caller_transcript(self.socket, item, words)
        return item

    def _commits(self) -> int:
        return sum(isinstance(e, realtime_events.InputAudioBufferCommitEvent) for e in self.sent)

    async def ask(self, call_id: str, request: str) -> str:
        """A caller turn the agent delegates to the brain; returns the result handed over."""
        await self._caller_says(call_id, request)
        _vendor_calls_function(
            self.socket, call_id, ASK_THE_CONCIERGE_TOOL_NAME, {"request": request}, f"r-{call_id}"
        )
        _vendor_response_done(self.socket, f"r-{call_id}")
        return await self.result(call_id)

    async def answer(self, call_id: str, words: str) -> str:
        """The caller answers the gate; the agent submits it; returns the result handed over."""
        await self._caller_says(call_id, words)
        _vendor_calls_function(
            self.socket, call_id, GATE_ANSWER_TOOL_NAME, {"answer": words}, f"r-{call_id}"
        )
        _vendor_response_done(self.socket, f"r-{call_id}")
        return await self.result(call_id)

    async def result(self, call_id: str) -> str:
        await _until(
            lambda: call_id in dict(_sent_tool_result_texts(self.sent)),
            f"the result of {call_id} handed to the vendor",
            seconds=10.0,
        )
        await _settle(0.1)
        return str(dict(_sent_tool_result_texts(self.sent))[call_id])

    async def bot_started(self, response_id: str) -> None:
        """The agent starts saying the result; the vendor has finished generating it (speech is
        generated faster than it plays)."""
        await self.stages[0].realtime_llm.push_frame(
            BotStartedSpeakingFrame(), FrameDirection.UPSTREAM
        )
        _vendor_response_done(self.socket, f"said-{response_id}")
        await _settle(0.1)

    async def bot_stopped(self) -> None:
        """The agent's speech ends uncut."""
        await self.stages[0].realtime_llm.push_frame(
            BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM
        )
        await _settle(0.1)

    def turn_ids(self) -> list[str]:
        """The turn id of every brain turn the voice stage sent, in order."""
        return [
            r.headers["X-Turn-Id"]
            for r in self.brain_requests
            if r.url.path == "/v1/chat" and "X-Turn-Id" in r.headers
        ]

    def read_ledger(self) -> dict[str, int]:
        """The heard ledger's reports — ``{turn id: characters heard}`` for each reply the caller
        did not hear to the end — read without consuming them."""
        playback = self.stages[0].gate_answer_transcript_capture._tracker.replies
        reports = playback.reports()
        playback.restore(reports)
        return dict(reports)

    async def bookings(self) -> list[Any]:
        return list(await self.brain.state.backend.my_bookings(Principal(user_id="u1")))

    async def aclose(self) -> None:
        if self.pings is not None:
            await self.pings.stop()
        for _ in range(500):  # ~5s
            ours = self._runner_module._SESSION_TASKS - self._sessions_before
            if not ours:
                break
            for task in self.tasks:
                with contextlib.suppress(Exception):
                    await task.cancel()
            await asyncio.sleep(0.01)
        for peer in self.peers:
            with contextlib.suppress(Exception):
                await peer.quiesce()
        await self.client.aclose()
        await self._brain_client.aclose()


# --- FR-017 -------------------------------------------------------------------------------------


def _quiet_long_enough_to_be_dead(call: _Call) -> bool:
    """Whether the call's last sign of life is the 3 s old that has the runner declare it dead.

    Not ``is_connected()``: the voice service makes that follow the peer connection's state (audit
    N1), and a path whose pings stop is declared dead by the runner's sign-of-life watcher."""
    age = call._runner_module._sign_of_life_age(call.peer)
    return age is not None and age >= _DEAD_AFTER


async def test_tc017_a_reply_ending_after_the_last_sign_of_life_is_not_heard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-017 (TC-017): a reply whose playback ended 2 s after the call's last sign of life, the
    path then declared dead, is recorded in the heard ledger as not heard when it is read before
    any restore; a reply played entirely after the restore is recorded as heard."""
    model = _HearingModel(replies=[AIMessage(content=REPLY), AIMessage(content=LATER)])
    call = _Call(monkeypatch, model)
    try:
        pings = await call.start()
        assert await call.ask("tc1", "what is free this afternoon?") == REPLY
        [reply_turn] = call.turn_ids()

        await call.bot_started("tc1")  # the reply starts playing over a live path
        last_sign_of_life = await pings.stop()
        await asyncio.sleep(max(0.0, last_sign_of_life + 2.0 - time.monotonic()))
        await call.bot_stopped()  # ...and ends 2 s after the last sign of life
        await pings.declared_dead()
        assert _quiet_long_enough_to_be_dead(call), (
            "the path was never quiet long enough to be dead"
        )

        ledger = call.read_ledger()
        assert reply_turn in ledger, (
            f"a reply that played after the last sign of life was recorded as heard: {ledger}"
        )
        assert ledger[reply_turn] < len(REPLY)

        await pings.resume()  # restored (FR-079)
        assert await call.ask("tc2", "anything later?") == LATER
        later_turn = call.turn_ids()[-1]
        assert later_turn != reply_turn
        await call.bot_started("tc2")
        await call.bot_stopped()
        assert later_turn not in call.read_ledger(), "a reply played after the restore was heard"
        assert model.calls == 2
    finally:
        await call.aclose()


# --- FR-018 -------------------------------------------------------------------------------------


async def test_tc018_a_yes_to_a_question_that_played_into_a_gap_never_commits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-018 (TC-018): a confirmation question whose playback ended after the last sign of life
    before a media-down moment was not heard: a "yes" after the restore does not commit and the
    question is said again; a "yes" after the re-said question was heard in full commits once."""
    model = _HearingModel(replies=[AIMessage(content="", tool_calls=[_GATE_HOLD_CALL])])
    call = _Call(monkeypatch, model)
    try:
        pings = await call.start()
        question = await call.ask("tc1", "Book me a haircut with Geoffrey at three.")
        assert "Geoffrey" in question, f"no hold was proposed: {question!r}"
        assert model.calls == 1

        await call.bot_started("tc1")  # the question starts playing over a live path
        last_sign_of_life = await pings.stop()
        await asyncio.sleep(max(0.0, last_sign_of_life + 1.0 - time.monotonic()))
        await call.bot_stopped()  # ...and ends 1 s after the last sign of life
        await pings.declared_dead()
        await pings.resume()  # restored

        said_again = await call.answer("tg1", "Yes.")
        assert await call.bookings() == [], "a yes to a question played into a gap committed"
        assert "Geoffrey" in said_again, f"the question was not said again: {said_again!r}"
        assert model.calls == 1, "the yes reached the model as an answer to the gate"

        await call.bot_started("tg1")  # the question again, in full over a live path
        await call.bot_stopped()
        await call.answer("tg2", "Yes.")
        await _until(lambda: model.calls == 2, "the booking's confirmation turn ran")
        assert len(await call.bookings()) == 1, "a yes to a question heard in full must commit"
    finally:
        await call.aclose()


# --- FR-042 -------------------------------------------------------------------------------------


async def test_tc053_a_reply_playing_through_a_client_audio_interruption_is_not_heard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-042 (TC-053): a reply is playing when the client reports an audio interruption began
    (RTVI client message ``audio_interruption`` ``{state: "began"}``); read before the interruption
    ends, the heard ledger records the reply as not heard."""
    model = _HearingModel(replies=[AIMessage(content=REPLY)])
    call = _Call(monkeypatch, model)
    try:
        await call.start()
        assert await call.ask("tc1", "what is free this afternoon?") == REPLY
        [reply_turn] = call.turn_ids()

        await call.bot_started("tc1")
        await call.peer.client_message("audio_interruption", {"state": "began"})
        await _settle(0.3)
        await call.bot_stopped()  # the rest of the reply played into the interruption
        assert call.peer.is_connected(), "the path itself stayed live throughout"

        ledger = call.read_ledger()
        assert reply_turn in ledger, (
            f"a reply played while the client reported an interruption was recorded as heard: "
            f"{ledger}"
        )
        assert ledger[reply_turn] < len(REPLY)
    finally:
        await call.aclose()


# --- INV-004 ------------------------------------------------------------------------------------


async def test_tc036_a_question_played_only_in_a_gap_is_never_answered_yes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-004 (TC-036): a confirmation question played only during a gap — after the path was
    declared dead, before it was restored — was never heard, so a "yes" after the restore, before
    the question is heard, commits nothing and leaves the hold open."""
    model = _HearingModel(replies=[AIMessage(content="", tool_calls=[_GATE_HOLD_CALL])])
    call = _Call(monkeypatch, model)
    try:
        pings = await call.start()
        question = await call.ask("tc1", "Book me a haircut with Geoffrey at three.")
        assert "Geoffrey" in question, f"no hold was proposed: {question!r}"

        await pings.declared_dead()
        await call.bot_started("tc1")  # the whole question plays into the dead path
        await call.bot_stopped()
        await pings.resume()  # restored

        reply = await call.answer("tg1", "Yes.")
        assert await call.bookings() == [], "a yes to a question played only in a gap committed"
        assert model.calls == 1, "the yes reached the model as an answer to the gate"
        assert "Geoffrey" in reply, f"the hold was not left open and asked again: {reply!r}"
    finally:
        await call.aclose()
