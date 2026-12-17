"""T-16 (#200) regression guard: what already holds before #200 and must keep holding after it.

With every reply heard, the end of a client-reported audio interruption speaks nothing (FR-071,
TC-093's second half). The harness is the one ``test_vcr_t16_respeak_unheard.py`` uses, copied: the
voice service's real app, offer route, pipeline and ``/v1/chat`` brain, Pipecat's real
``SmallWebRTCConnection`` with only SDP negotiation stood in for, a vendor websocket double, and
speech requests observed as ``TTSSpeakFrame``s in the pipeline and vendor ``response.create``s.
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
    TTSSpeakFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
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
_RESPEAK_WAIT = 3.0
"""How long a restore or an interruption's end is given to ask for the re-speak."""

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
LATER = "They also have a slot at four with Geoffrey, for the same price."
SIDE = "They close at six o'clock today."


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


async def _eventually(predicate: Callable[[], bool], *, seconds: float) -> bool:
    for _ in range(int(seconds / 0.01)):
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return predicate()


async def _settle(seconds: float = 0.2) -> None:
    await asyncio.sleep(seconds)


def _norm(text: str) -> str:
    return " ".join(text.split())


def _strings(value: Any) -> list[str]:
    """Every string inside a vendor event's fields."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list | tuple):
        return [s for v in value for s in _strings(v)]
    if hasattr(value, "model_dump"):
        return _strings(value.model_dump())
    return []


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


class _SpeakObserver(BaseObserver):
    """Every ``TTSSpeakFrame`` pushed anywhere in the call's pipeline, once each."""

    def __init__(self, spoken: list[str]) -> None:
        super().__init__()
        self._spoken = spoken
        self._seen: set[int] = set()

    async def on_push_frame(self, data: FramePushed) -> None:
        frame = data.frame
        if isinstance(frame, TTSSpeakFrame) and frame.id not in self._seen:
            self._seen.add(frame.id)
            self._spoken.append(frame.text)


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


def _is_function_result(event: Any) -> bool:
    item = getattr(event, "item", None)
    return item is not None and getattr(item, "type", None) == "function_call_output"


def _sent_tool_result_texts(sent_events: list[Any]) -> list[tuple[str, str]]:
    """``(call_id, spoken_text)`` for every function result the realtime service sent the vendor."""
    results = []
    for event in sent_events:
        if _is_function_result(event):
            output = event.item.output
            try:
                text = json.loads(output) if isinstance(output, str) else output
            except ValueError:
                text = output
            results.append((event.item.call_id, text))
    return results


class _Mark:
    def __init__(self, sent: int, spoken: int) -> None:
        self.sent = sent
        self.spoken = spoken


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
        self.spoken: list[str] = []
        """The text of every ``TTSSpeakFrame`` the call's pipeline carried, in order."""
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
                self.add_observer(_SpeakObserver(harness.spoken))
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

    async def _caller_says(self, call_id: str, words: str, *, over_speech: bool) -> str:
        """The caller presses, speaks and releases; the vendor commits and transcribes the turn.
        ``over_speech``: the press lands while the agent is speaking and cuts it off."""
        await self.peer.client_message("push_to_talk_start")
        if over_speech:
            await self.bot_stopped()
        await (
            self.stages[0]
            .transport.input()
            .push_audio_frame(
                InputAudioRawFrame(_TURN_AUDIO, sample_rate=_SAMPLE_RATE, num_channels=1)
            )
        )
        await _settle(0.1)
        await self.peer.client_message("push_to_talk_stop")
        item = f"caller-{call_id}"
        _caller_audio_item(self.socket, item)
        _caller_transcript(self.socket, item, words)
        return item

    async def ask(self, call_id: str, request: str, *, over_speech: bool = False) -> str:
        """A caller turn the agent delegates to the brain; returns the result handed over."""
        await self._caller_says(call_id, request, over_speech=over_speech)
        _vendor_calls_function(
            self.socket, call_id, ASK_THE_CONCIERGE_TOOL_NAME, {"request": request}, f"r-{call_id}"
        )
        _vendor_response_done(self.socket, f"r-{call_id}")
        return await self.result(call_id)

    async def answer(self, call_id: str, words: str, *, over_speech: bool = False) -> str:
        """The caller answers the gate; the agent submits it; returns the result handed over."""
        await self._caller_says(call_id, words, over_speech=over_speech)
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
        """The agent starts saying something; the vendor has finished generating it (speech is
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

    def mark(self) -> _Mark:
        """Now: what is asked to be spoken from here on is counted from this mark."""
        return _Mark(len(self.sent), len(self.spoken))

    def _vendor_utterances(self, since: _Mark) -> list[str]:
        """The text each vendor ``response.create`` since ``since`` asked to be spoken: its own
        fields and any conversation item sent since the response before it. Function results
        (a brain turn's own delivery), audio and the session's configuration are not speech."""
        utterances: list[str] = []
        pending: list[str] = []
        for event in self.sent[since.sent :]:
            if _is_function_result(event) or isinstance(
                event,
                realtime_events.SessionUpdateEvent | realtime_events.InputAudioBufferAppendEvent,
            ):
                continue
            pending.extend(_strings(event))
            if isinstance(event, realtime_events.ResponseCreateEvent):
                utterances.append(_norm(" ".join(pending)))
                pending = []
        return utterances

    def times_spoken(self, text: str, since: _Mark) -> int:
        """How many times ``text`` was asked to be spoken in full since ``since``, through either
        way the service has to say a fixed text (module docstring). A text split into several
        ``TTSSpeakFrame`` segments counts once; one utterance reaching both ways counts once."""
        wanted = _norm(text)
        frames = _norm(" ".join(self.spoken[since.spoken :])).count(wanted)
        responses = sum(wanted in u for u in self._vendor_utterances(since))
        return max(frames, responses)

    def anything_spoken(self, since: _Mark) -> list[str]:
        """Every speech request since ``since``: frame texts and vendor utterances."""
        return [*self.spoken[since.spoken :], *self._vendor_utterances(since)]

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


async def _respoken(call: _Call, text: str, since: _Mark) -> int:
    """Wait for ``text`` to be asked to be spoken since ``since``, then a little longer so a second
    request would show; returns how many times it was."""
    await _eventually(lambda: call.times_spoken(text, since) >= 1, seconds=_RESPEAK_WAIT)
    await _settle(1.0)
    return call.times_spoken(text, since)


def _quiet_long_enough_to_be_dead(call: _Call) -> bool:
    """Whether the call's last sign of life is the 3 s old that has the runner declare it dead.

    Not ``is_connected()``: the voice service makes that follow the peer connection's state (audit
    N1), and a path whose pings stop is declared dead by the runner's sign-of-life watcher."""
    age = call._runner_module._sign_of_life_age(call.peer)
    return age is not None and age >= _DEAD_AFTER


async def _gap_then_restore(pings: _Pings, call: _Call, response_id: str) -> None:
    """The path is declared dead, the agent's speech ``response_id`` plays wholly into the gap,
    then signs of life resume: restored."""
    await pings.declared_dead()
    assert _quiet_long_enough_to_be_dead(call), "the path was never quiet long enough to be dead"
    await call.bot_started(response_id)
    await call.bot_stopped()
    await pings.resume()


# --- FR-071 -------------------------------------------------------------------------------------


async def test_tc093b_with_every_reply_heard_an_interruptions_end_speaks_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-071 (TC-093): a reply heard in full before the client reports an audio interruption;
    when the client reports the interruption ended, nothing is spoken."""
    model = _HearingModel(replies=[AIMessage(content=REPLY)])
    call = _Call(monkeypatch, model)
    try:
        await call.start()
        assert await call.ask("tc1", "what is free this afternoon?") == REPLY
        await call.bot_started("tc1")
        await call.bot_stopped()  # heard in full over a live path

        mark = call.mark()
        await call.peer.client_message("audio_interruption", {"state": "began"})
        await _settle(0.5)
        await call.peer.client_message("audio_interruption", {"state": "ended"})
        await _settle(_RESPEAK_WAIT)
        assert call.anything_spoken(mark) == [], (
            f"something was spoken at the end of an interruption with every reply heard: "
            f"{call.anything_spoken(mark)}"
        )
        assert model.calls == 1
    finally:
        await call.aclose()
