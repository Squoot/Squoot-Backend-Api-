"""T-17 (#201): a re-spoken reply is said in the exact words it was first delivered in, and on the
realtime pipeline the call records whether the re-speak's own spoken transcript differs from them.

A **reply** is a brain turn's spoken answer; it is **heard** once it played to the caller over a
live media path, to the end. A path that had a sign of life (the client's ``ping``) and then none
for 3 s is **declared dead**; a sign of life arriving again on it **restores** it (FR-079, T-5).
A reply that played wholly into that gap was not heard, and the restore re-speaks it (#200, T-16).

The realtime pipeline is the only one this service has (#183 removed the speech-to-text and
text-to-speech cascade), so TC-072's cascade half has no pipeline to run on; its realtime half is
proved here. On realtime the reply is first delivered by the vendor's model, which reports what it
said as its output audio transcript (``response.output_audio_transcript.delta`` / ``.done``): that
is the reply's recorded spoken text, ``X``. Here ``X`` is exactly the text the brain handed over, so
"the words first delivered" means one thing whichever record the service keeps. The model hears a
re-speak as a vendor ``response.create`` (with any conversation item sent since the response before
it): ``X`` must be in that request verbatim, under an instruction not to reword it.

The restore record is a call-flow step on the ``concierge.call_flow`` logger, ``reply_respoken``,
written once the re-speak's own response is done: ``transcript_mismatch=true`` when the transcript
the vendor reported for the re-speak differs from ``X``, and no such flag when it matches.

Everything runs through the voice service's real app, its real offer route, Pipecat's real
``SmallWebRTCRequestHandler``, real ``Settings``, the real ``_run_voice_session``, the real
``realtime_stages`` and ``build_pipeline`` and Pipecat's real pipeline task and runner, over the
real ``/v1/chat`` brain app and graph with a scripted model. The media path is Pipecat's own
``SmallWebRTCConnection`` class with its real listeners and real ``is_connected``; only its SDP
negotiation is stood in for. Pings and client messages arrive as the data channel's ``message``
event. The vendor's websocket is a double; nothing reaches the network. Playback is the one fake:
the bot's start and stop are pushed where the output transport reports them. Time is real.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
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
from concierge.transport.bridge import BrainBridge
from concierge.transport.capacity import HeartbeatOutcome, SessionEndReport
from concierge.transport.delegation import ASK_THE_CONCIERGE_TOOL_NAME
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
"""How long a restore is given to ask for the re-speak."""
_RECORD_WAIT = 3.0
"""How long the re-speak's response ending is given to be recorded."""

REPLY = "One option is Sharp and Co at three. It costs forty-five pounds."
REWORDED = "Sharp and Co has an opening at 3, and it's 45 pounds."
"""What a speech-to-speech model says when it paraphrases ``REPLY``."""

_NO_PARAPHRASE = re.compile(
    r"verbatim|word for word|word-for-word|exactly|paraphras|reword|unchanged", re.IGNORECASE
)
"""How this codebase words an instruction not to reword a text (the wait ack's "Say exactly this",
the delegation result's "verbatim, word for word — never paraphrase")."""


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
    real aiortc peer connection, real ``is_connected`` (false once the last ping is 3 s old)."""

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


class _ScriptedModel(BaseChatModel):
    """A scripted chat model that streams its replies as a live one does (text in pieces)."""

    replies: list[AIMessage]
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "word-for-word-scripted"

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
        text = str(self._next(messages).content)
        middle = len(text) // 2
        for piece in (text[:middle], text[middle:]):
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))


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


_USAGE = {
    "total_tokens": 0,
    "input_tokens": 0,
    "output_tokens": 0,
    "input_token_details": {},
    "output_token_details": {},
}


def _vendor_response_done(
    socket: _FakeVendorSocket, response_id: str, output: list[dict[str, Any]] | None = None
) -> None:
    socket.emit(
        {
            "type": "response.done",
            "event_id": f"done-{response_id}",
            "response": {
                "id": response_id,
                "object": "realtime.response",
                "status": "completed",
                "status_details": None,
                "output": output or [],
                "usage": _USAGE,
            },
        }
    )


def _vendor_says(socket: _FakeVendorSocket, response_id: str, transcript: str) -> None:
    """The vendor's model speaking one response, reporting what it said as OpenAI does: the
    response opens, its output audio transcript streams in pieces and completes, the response ends
    carrying the same transcript on its assistant item."""
    item_id = f"item-{response_id}"
    socket.emit(
        {
            "type": "response.created",
            "event_id": f"created-{response_id}",
            "response": {
                "id": response_id,
                "object": "realtime.response",
                "status": "in_progress",
                "status_details": None,
                "output": [],
                "usage": None,
            },
        }
    )
    middle = len(transcript) // 2
    for n, piece in enumerate((transcript[:middle], transcript[middle:])):
        socket.emit(
            {
                "type": "response.output_audio_transcript.delta",
                "event_id": f"delta-{response_id}-{n}",
                "response_id": response_id,
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "delta": piece,
            }
        )
    socket.emit(
        {
            "type": "response.output_audio_transcript.done",
            "event_id": f"transcript-done-{response_id}",
            "response_id": response_id,
            "item_id": item_id,
            "output_index": 0,
            "content_index": 0,
            "transcript": transcript,
        }
    )
    _vendor_response_done(
        socket,
        response_id,
        [
            {
                "id": item_id,
                "object": "realtime.item",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_audio", "transcript": transcript}],
            }
        ],
    )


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


def _flow_steps(caplog: pytest.LogCaptureFixture, event: str) -> list[dict[str, str]]:
    """Every ``concierge.call_flow`` line for ``event``, as its ``key=value`` fields."""
    steps = []
    for record in caplog.records:
        if record.name != "concierge.call_flow":
            continue
        message = record.getMessage()
        fields = dict(part.split("=", 1) for part in message.split() if "=" in part)
        if fields.get("event") == event:
            steps.append(fields | {"_line": message})
    return steps


class _Call:
    """One call through the voice app's real offer endpoint and the real pipeline under it, its
    brain the real ``/v1/chat`` app over the real graph."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, model: _ScriptedModel) -> None:
        import concierge.transport.pipeline as pipeline_module
        import concierge.transport.runner as runner_module

        self.model = model
        self.peers: list[SmallWebRTCConnection] = []
        self.stages: list[Any] = []
        self.sent: list[Any] = []
        """Every event the realtime service sent the vendor, in order."""
        self.vendor = _FakeVendor()
        self.reporter = _Reporter()
        self.pings: _Pings | None = None
        self._runner_module = runner_module
        self._sessions_before = set(runner_module._SESSION_TASKS)
        self._tasks: list[Any] = []
        harness = self
        real_realtime_stages = pipeline_module.realtime_stages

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

        import pipecat.pipeline.task as pipecat_task

        real_task = pipecat_task.PipelineTask

        class _KeptTask(real_task):  # type: ignore[misc, valid-type]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                harness._tasks.append(self)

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
        monkeypatch.setattr(pipecat_task, "PipelineTask", _KeptTask)

        backend = StubBackend()
        graph = build_graph(
            backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
        )
        self.brain = create_brain_app(graph=graph, backend=backend)
        self._brain_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.brain), base_url="http://brain.test"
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
        await _until(lambda: bool(self.stages) and bool(self._tasks), "the call's pipeline built")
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

    async def ask(self, call_id: str, request: str) -> str:
        """A caller turn the agent delegates to the brain; returns the result handed over."""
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
        _caller_transcript(self.socket, item, request)
        _vendor_calls_function(
            self.socket, call_id, ASK_THE_CONCIERGE_TOOL_NAME, {"request": request}, f"r-{call_id}"
        )
        _vendor_response_done(self.socket, f"r-{call_id}")
        await _until(
            lambda: call_id in dict(_sent_tool_result_texts(self.sent)),
            f"the result of {call_id} handed to the vendor",
            seconds=10.0,
        )
        await _settle(0.1)
        return str(dict(_sent_tool_result_texts(self.sent))[call_id])

    def _commits(self) -> int:
        return sum(isinstance(e, realtime_events.InputAudioBufferCommitEvent) for e in self.sent)

    async def says(self, response_id: str, transcript: str) -> None:
        """The agent says ``transcript`` and its playback runs to the end: the vendor generates it
        (faster than it plays) and the output transport reports the bot starting and stopping."""
        await self.stages[0].realtime_llm.push_frame(
            BotStartedSpeakingFrame(), FrameDirection.UPSTREAM
        )
        _vendor_says(self.socket, response_id, transcript)
        await _settle(0.1)
        await self.stages[0].realtime_llm.push_frame(
            BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM
        )
        await _settle(0.1)

    def mark(self) -> int:
        """Now: vendor requests are counted from this mark."""
        return len(self.sent)

    def requests(self, since: int) -> list[str]:
        """The text each vendor ``response.create`` since ``since`` carried: its own fields and any
        conversation item sent since the response before it, joined unaltered. Function results
        (a brain turn's own delivery), audio and the session's configuration are not a request."""
        requests: list[str] = []
        pending: list[str] = []
        for event in self.sent[since:]:
            if _is_function_result(event) or isinstance(
                event,
                realtime_events.SessionUpdateEvent | realtime_events.InputAudioBufferAppendEvent,
            ):
                continue
            pending.extend(_strings(event))
            if isinstance(event, realtime_events.ResponseCreateEvent):
                requests.append(" ".join(pending))
                pending = []
        return requests

    def respeaks(self, text: str, since: int) -> list[str]:
        """Every vendor request since ``since`` that carries ``text`` verbatim."""
        return [r for r in self.requests(since) if text in r]

    async def aclose(self) -> None:
        if self.pings is not None:
            await self.pings.stop()
        for _ in range(500):  # ~5s
            ours = self._runner_module._SESSION_TASKS - self._sessions_before
            if not ours:
                break
            for task in self._tasks:
                with contextlib.suppress(Exception):
                    await task.cancel()
            await asyncio.sleep(0.01)
        for peer in self.peers:
            with contextlib.suppress(Exception):
                await peer.quiesce()
        await self.client.aclose()
        await self._brain_client.aclose()


def _quiet_long_enough_to_be_dead(call: _Call) -> bool:
    """Whether the call's last sign of life is the 3 s old that has the runner declare it dead.

    Not ``is_connected()``: the voice service makes that follow the peer connection's state (audit
    N1), and a path whose pings stop is declared dead by the runner's sign-of-life watcher."""
    age = call._runner_module._sign_of_life_age(call.peer)
    return age is not None and age >= _DEAD_AFTER


async def _reply_lost_in_a_gap(call: _Call, pings: _Pings) -> int:
    """The brain answers with ``REPLY``; the vendor's model says it, word for word, wholly into a
    gap; then the path is restored. Returns the mark taken before the restore."""
    assert await call.ask("tc1", "what is free this afternoon?") == REPLY
    await pings.declared_dead()
    assert _quiet_long_enough_to_be_dead(call), "the path was never quiet long enough to be dead"
    await call.says("said-tc1", REPLY)  # the first delivery: its recorded spoken text is REPLY
    mark = call.mark()
    await pings.resume()
    return mark


async def _the_respeak(call: _Call, mark: int) -> str:
    """Wait for the one request that re-speaks ``REPLY`` and return it."""
    await _eventually(lambda: bool(call.respeaks(REPLY, mark)), seconds=_RESPEAK_WAIT)
    await _settle(1.0)
    found = call.respeaks(REPLY, mark)
    assert len(found) == 1, (
        f"the reply played into the gap was not asked of the model again, word for word, exactly "
        f"once, on the restore: {call.requests(mark)}"
    )
    return found[0]


# --- FR-055 -------------------------------------------------------------------------------------


async def test_tc072_the_model_receives_the_reply_word_for_word_under_a_no_paraphrase_instruction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-055 (TC-072): a reply X, said by the vendor's model word for word and played wholly into
    a gap, is unheard; on the restore the realtime model receives X exactly as it was first
    spoken, in one request, under an instruction not to reword it, and the brain is not asked to
    say it again."""
    model = _ScriptedModel(replies=[AIMessage(content=REPLY)])
    call = _Call(monkeypatch, model)
    try:
        pings = await call.start()
        mark = await _reply_lost_in_a_gap(call, pings)

        request = await _the_respeak(call, mark)
        assert _NO_PARAPHRASE.search(request.replace(REPLY, "")), (
            f"the re-speak reached the model without an instruction not to paraphrase it: "
            f"{request!r}"
        )
        assert model.calls == 1, "the re-speak went back to the brain's model to be said again"
    finally:
        await call.aclose()


# --- FR-076 -------------------------------------------------------------------------------------


async def test_tc098a_a_re_speak_whose_transcript_differs_is_flagged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """FR-076 (TC-098): the realtime model says the re-spoken reply in other words than X; the
    call's record of that re-speak flags the mismatch, and carries no words."""
    caplog.set_level(logging.INFO, logger="concierge.call_flow")
    model = _ScriptedModel(replies=[AIMessage(content=REPLY)])
    call = _Call(monkeypatch, model)
    try:
        pings = await call.start()
        mark = await _reply_lost_in_a_gap(call, pings)
        await _the_respeak(call, mark)
        assert _flow_steps(caplog, "bot_speech_end"), "the call's flow is not being recorded"

        await call.says("respeak", REWORDED)  # the model paraphrases the re-speak

        await _eventually(lambda: bool(_flow_steps(caplog, "reply_respoken")), seconds=_RECORD_WAIT)
        steps = _flow_steps(caplog, "reply_respoken")
        assert len(steps) == 1, f"the re-speak was not recorded exactly once: {steps}"
        assert steps[0].get("transcript_mismatch") == "true", (
            f"a re-speak said in other words than it was first spoken in is not flagged: "
            f"{steps[0]['_line']!r}"
        )
        assert "Sharp" not in steps[0]["_line"] and "pounds" not in steps[0]["_line"], (
            "the record carries the reply's words"
        )
    finally:
        await call.aclose()


async def test_tc098b_a_re_speak_whose_transcript_matches_carries_no_flag(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """FR-076 (TC-098): the realtime model says the re-spoken reply exactly as X; the call's record
    of that re-speak carries no mismatch flag."""
    caplog.set_level(logging.INFO, logger="concierge.call_flow")
    model = _ScriptedModel(replies=[AIMessage(content=REPLY)])
    call = _Call(monkeypatch, model)
    try:
        pings = await call.start()
        mark = await _reply_lost_in_a_gap(call, pings)
        await _the_respeak(call, mark)
        assert _flow_steps(caplog, "bot_speech_end"), "the call's flow is not being recorded"

        await call.says("respeak", REPLY)  # said word for word

        await _eventually(lambda: bool(_flow_steps(caplog, "reply_respoken")), seconds=_RECORD_WAIT)
        steps = _flow_steps(caplog, "reply_respoken")
        assert len(steps) == 1, f"the re-speak was not recorded exactly once: {steps}"
        assert steps[0].get("transcript_mismatch", "false") == "false", (
            f"a re-speak said word for word is flagged as a mismatch: {steps[0]['_line']!r}"
        )
    finally:
        await call.aclose()
