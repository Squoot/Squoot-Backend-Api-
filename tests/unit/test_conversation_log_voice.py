"""The voice stage's part of the conversation log (``concierge-pii-egress-controls`` FR-014/
FR-017/FR-020): the caller's transcript, the agent's spoken text, and every function call with its
arguments and result — recorded by an observer, never by a stage in the frame path.

The observer is driven on the REAL assembled realtime pipeline (``realtime_stages`` +
``build_pipeline``), with the vendor's own frame-producing methods standing in for its websocket,
and the delegation answered by the REAL ``/v1/chat`` app over the real graph — so one test shows a
voice call and the brain turns it delegated landing in one log, under one session id. The runner
tests then pin that ``_run_voice_session`` attaches the observer and brackets the session.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from pipecat.frames.frames import (
    EndFrame,
    FunctionCallCancelFrame,
    FunctionCallFromLLM,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
)
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.workers.runner import WorkerRunner

import concierge.observability.conversation_log as conversation_log_module
from concierge.api import create_app
from concierge.brain.graph import build_graph
from concierge.config import get_settings
from concierge.observability.conversation_log import ConversationRecorder
from concierge.tools.backend import StubBackend
from concierge.transport.bridge import BrainBridge
from concierge.transport.conversation_log import ConversationLogObserver
from concierge.transport.delegation import ASK_THE_CONCIERGE_TOOL_NAME
from concierge.transport.gate_answer import GATE_ANSWER_TOOL_NAME
from concierge.transport.permission import VoicePermissionArtifact
from concierge.transport.pipeline import build_pipeline
from concierge.transport.session import VoiceSessionRegistry
from tests.unit._helpers import RecordingConversationLog, binding_for_tests

CALLER_ASKS = "I need a haircut tomorrow afternoon"
AGENT_SAYS = ["Sure, ", "let me look."]
BRAIN_ANSWERS = "Sharp and Co has a 3pm with Geoffrey."


class _StreamingModel(BaseChatModel):
    replies: list[str]

    @property
    def _llm_type(self) -> str:
        return "streaming-scripted"

    def _generate(self, messages: list[BaseMessage], *a: Any, **k: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.replies[0]))])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        yield ChatGenerationChunk(message=AIMessageChunk(content=self.replies.pop(0)))


def _jwt(sub: str = "u1") -> str:
    def b64(d: dict[str, Any]) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    return f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': sub})}.sig"


def _brain(replies: list[str]) -> BrainBridge:
    """A bridge to the REAL ``/v1/chat`` app over the real graph — the brain side of the call."""
    model = _StreamingModel(replies=replies)
    backend = StubBackend(now=datetime(2026, 7, 17, 12, 0, tzinfo=UTC))
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    app = create_app(graph=graph, backend=backend)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://brain.test")
    return BrainBridge("http://brain.test", client=client)


async def _realtime_worker(
    monkeypatch: pytest.MonkeyPatch, observer: ConversationLogObserver, bridge: BrainBridge
) -> tuple[Any, PipelineWorker, list[Any]]:
    """Real ``realtime_stages`` + ``build_pipeline`` with the observer attached the way the runner
    attaches it (``observers=``), the vendor's probe and websocket stubbed and its outbound wire
    events recorded."""
    from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

    from concierge.transport.pipeline import realtime_stages

    class _Probe:
        async def __aenter__(self) -> _Probe:
            return self

        async def __aexit__(self, *_exc: Any) -> None:
            return None

        async def close(self) -> None:
            return None

    monkeypatch.setattr("websockets.asyncio.client.connect", lambda *_a, **_k: _Probe())
    stages = await realtime_stages(
        session_id="s1",
        credential=binding_for_tests(_jwt("u1"), subject="u1"),
        realtime_api_key="rt-key",
        realtime_base_url="",
        realtime_model="gpt-realtime-2.1",
        bridge=bridge,
        webrtc_connection=MagicMock(spec=SmallWebRTCConnection),
    )
    sent: list[Any] = []

    async def _record(event: Any) -> None:
        sent.append(event)

    stages.realtime_llm.send_client_event = _record
    stages.realtime_llm._connect = AsyncMock()  # noqa: SLF001
    stages.realtime_llm._disconnect = AsyncMock()  # noqa: SLF001
    worker = PipelineWorker(
        build_pipeline(stages),
        cancel_on_idle_timeout=False,
        params=PipelineParams(),
        observers=[observer],
    )
    return stages, worker, sent


async def _until(predicate: Callable[[], bool], *, seconds: float = 5.0) -> None:
    async with asyncio.timeout(seconds):
        while not predicate():  # noqa: ASYNC110 - polling a plain list, no event exists
            await asyncio.sleep(0.01)


async def _caller_says(realtime_llm: Any, text: str) -> None:
    """The vendor's own handler for a finished caller transcript (pushes it UPSTREAM)."""
    await realtime_llm.handle_evt_input_audio_transcription_completed(
        SimpleNamespace(item_id=f"item-{text[:8]}", transcript=text)
    )


async def _agent_says(realtime_llm: Any, pieces: list[str]) -> None:
    """One response, framed and transcribed the way the vendor service frames its audio replies."""
    await realtime_llm.push_frame(LLMFullResponseStartFrame())
    for piece in pieces:
        await realtime_llm._push_output_transcript_text_frames(piece)  # noqa: SLF001
    await realtime_llm.push_frame(LLMFullResponseEndFrame())


async def _agent_calls(realtime_llm: Any, name: str, call_id: str, args: dict[str, Any]) -> None:
    """A function call dispatched the way the vendor's arguments-done event dispatches one."""
    await realtime_llm.run_function_calls(
        [
            FunctionCallFromLLM(
                function_name=name, tool_call_id=call_id, arguments=args, context=None
            )
        ]
    )


async def _run(worker: PipelineWorker, drive: Callable[[], Any]) -> None:
    """Run the pipeline while ``drive`` plays the call, and end it however ``drive`` ends.

    Not ``asyncio.gather``: when ``drive`` raises, gather returns at once and leaves the pipeline
    running, so a failed wait hung the test run at loop teardown instead of failing the test."""
    runner = WorkerRunner()
    await runner.add_workers(worker)
    running = asyncio.create_task(runner.run())
    try:
        await drive()
    finally:
        await worker.queue_frame(EndFrame())
        try:
            async with asyncio.timeout(10):
                await asyncio.shield(running)
        except TimeoutError:
            await worker.cancel()
            async with asyncio.timeout(10):
                await running


def _function_outputs(sent: list[Any]) -> list[str]:
    return [
        e.item.call_id
        for e in sent
        if getattr(getattr(e, "item", None), "type", None) == "function_call_output"
    ]


@pytest.fixture
def log(monkeypatch: pytest.MonkeyPatch) -> RecordingConversationLog:
    """Installed as the process's log, so the brain app behind the bridge writes to it too."""
    recording = RecordingConversationLog()
    monkeypatch.setattr(conversation_log_module, "_log", recording)
    return recording


async def test_a_voice_call_and_the_turns_it_delegated_are_one_conversation(
    monkeypatch: pytest.MonkeyPatch, log: RecordingConversationLog
) -> None:
    recorder = ConversationRecorder(
        log, service="voice", channel="voice", session_id="s1", user_id="u1"
    )
    observer = ConversationLogObserver(recorder)
    bridge = _brain([BRAIN_ANSWERS, "Done — you're all set."])
    stages, worker, sent = await _realtime_worker(monkeypatch, observer, bridge)
    llm = stages.realtime_llm

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await _caller_says(llm, CALLER_ASKS)
        await _agent_says(llm, AGENT_SAYS)
        await _agent_calls(llm, ASK_THE_CONCIERGE_TOOL_NAME, "tc-1", {"request": CALLER_ASKS})
        await _until(lambda: bool(log.events(service="voice", event="tool_result")))
        # The gate-answer tool, and any other function, are recorded the same way.
        await _caller_says(llm, "yes please")
        await _until(lambda: len(log.events(service="voice", event="user_turn")) >= 2)
        await _agent_calls(llm, GATE_ANSWER_TOOL_NAME, "tc-2", {"answer": "yes please"})
        await _until(lambda: len(log.events(service="voice", event="tool_result")) >= 2)
        # A call the agent abandons.
        await llm.broadcast_frame(
            FunctionCallCancelFrame, function_name=ASK_THE_CONCIERGE_TOOL_NAME, tool_call_id="tc-3"
        )
        await _until(lambda: len(log.events(service="voice", event="tool_result")) >= 3)

    await _run(worker, _drive)

    voice = log.events(service="voice")
    assert [(r["event"], r.get("tool")) for r in voice] == [
        ("user_turn", None),
        ("assistant_turn", None),
        ("tool_call", ASK_THE_CONCIERGE_TOOL_NAME),
        ("tool_result", ASK_THE_CONCIERGE_TOOL_NAME),
        ("user_turn", None),
        ("tool_call", GATE_ANSWER_TOOL_NAME),
        ("tool_result", GATE_ANSWER_TOOL_NAME),
        ("tool_result", ASK_THE_CONCIERGE_TOOL_NAME),
    ]
    assert voice[0]["text"] == CALLER_ASKS
    assert voice[1]["text"] == "Sure, let me look."
    assert voice[2]["tool_call_id"] == "tc-1" and voice[2]["args"] == {"request": CALLER_ASKS}
    # The brain greets a new voice conversation itself, so its answer arrives with a hello first.
    assert voice[3]["tool_call_id"] == "tc-1" and voice[3]["result"].endswith(BRAIN_ANSWERS)
    assert voice[5]["args"] == {"answer": "yes please"}
    assert voice[6]["result"] == "Done — you're all set."
    assert voice[7]["tool_call_id"] == "tc-3" and voice[7]["result"] == {"cancelled": True}
    assert {(r["channel"], r["session_id"], r["user_id"]) for r in voice} == {("voice", "s1", "u1")}

    # The brain wrote its side under the same session: what the agent asked it, and its answers.
    brain = log.events(service="agents")
    assert [r["text"] for r in brain if r["event"] == "user_turn"] == [CALLER_ASKS, "yes please"]
    assert [r["text"] for r in brain if r["event"] == "assistant_turn"] == [
        voice[3]["result"],
        voice[6]["result"],
    ], "what the brain answered is what the agent was handed"
    assert {(r["channel"], r["session_id"], r["thread_id"]) for r in brain} == {
        ("voice", "s1", "u1:s1")
    }

    # Recording took nothing from the caller: the delegation's result still went to the vendor to
    # be said. (The gate answer's waits behind the response that one asked for — no fake vendor
    # here ever ends it; ``transport/realtime.py`` point 4.)
    assert _function_outputs(sent)[0] == "tc-1"


async def test_a_failing_recorder_never_reaches_the_pipeline(
    monkeypatch: pytest.MonkeyPatch, log: RecordingConversationLog
) -> None:
    class _Exploding(ConversationRecorder):
        def user_turn(self, text: str | None) -> None:
            raise RuntimeError("recorder bug")

    recorder = _Exploding(log, service="voice", channel="voice", session_id="s1")
    stages, worker, sent = await _realtime_worker(
        monkeypatch, ConversationLogObserver(recorder), _brain([BRAIN_ANSWERS])
    )
    llm = stages.realtime_llm

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await _caller_says(llm, CALLER_ASKS)
        await _agent_calls(llm, ASK_THE_CONCIERGE_TOOL_NAME, "tc-1", {"request": CALLER_ASKS})
        await _until(lambda: bool(_function_outputs(sent)))
        await _until(lambda: bool(log.events(service="voice", event="tool_result")))

    await _run(worker, _drive)

    assert _function_outputs(sent) == ["tc-1"], "the delegation's result still reached the vendor"
    assert [r["event"] for r in log.events(service="voice")] == ["tool_call", "tool_result"], (
        "the observer kept recording after the failure"
    )


async def test_the_brand_word_the_caller_said_is_spelled_right_downstream(
    monkeypatch: pytest.MonkeyPatch, log: RecordingConversationLog
) -> None:
    """The transcription model heard "Hey Squoot" as "Hey squid". The TranscriptionFrame the app's
    chat, the gate and the log all read carries the brand word (``transport/brand_name.py``)."""
    recorder = ConversationRecorder(log, service="voice", channel="voice", session_id="s1")
    stages, worker, _sent = await _realtime_worker(
        monkeypatch, ConversationLogObserver(recorder), _brain([BRAIN_ANSWERS])
    )
    llm = stages.realtime_llm

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await _caller_says(llm, "Hey squid, I need a haircut")
        await _caller_says(llm, "I want a squat class")
        await _until(lambda: len(log.events(service="voice", event="user_turn")) >= 2)

    await _run(worker, _drive)

    assert [r["text"] for r in log.events(service="voice", event="user_turn")] == [
        "Hey Squoot, I need a haircut",
        "I want a squat class",
    ]


def test_a_response_cut_short_is_recorded_up_to_the_cut() -> None:
    """A barge-in ends a response with its end frame; a response that never got one (the session
    ended mid-sentence) is recorded when the session finishes."""
    log = RecordingConversationLog()
    observer = ConversationLogObserver(
        ConversationRecorder(log, service="voice", channel="voice", session_id="s1")
    )
    from pipecat.frames.frames import TTSTextFrame
    from pipecat.processors.frame_processor import FrameDirection

    frame = TTSTextFrame("Your booking is for", aggregated_by="sentence")
    observer._observe(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)  # noqa: SLF001
    observer._observe(frame, FrameDirection.DOWNSTREAM)  # noqa: SLF001
    observer.finish()

    assert [r["text"] for r in log.events(event="assistant_turn")] == ["Your booking is for"]


# --- the runner attaches the observer and brackets the session ---------------------------------


class _FakeConnection:
    pc_id = "pc-abc"

    def __init__(self) -> None:
        self.handlers: dict[str, Any] = {}
        self.disconnect = AsyncMock()

    def event_handler(self, name: str) -> Any:
        def _register(fn: Any) -> Any:
            self.handlers[name] = fn
            return fn

        return _register


async def _run_session(
    monkeypatch: pytest.MonkeyPatch, *, hang_up_during_setup: bool = False
) -> tuple[dict[str, Any], list[Any]]:
    import concierge.transport.runner as runner_module

    get_settings.cache_clear()
    connection = _FakeConnection()
    task_kwargs: dict[str, Any] = {}
    ran: list[Any] = []

    class _Task:
        cancel = AsyncMock()

        async def queue_frame(self, *_a: Any, **_k: Any) -> None:
            return None

    def _task(*_a: Any, **kwargs: Any) -> _Task:
        task_kwargs.update(kwargs)
        return _Task()

    class _Runner:
        def __init__(self, **_k: Any) -> None:
            pass

        async def run(self, task: Any) -> None:
            ran.append(task)

    async def _stages(**_k: Any) -> object:
        if hang_up_during_setup:
            await connection.handlers["closed"](connection)
        return object()

    def _default_stages(**_k: Any) -> object:
        return object()

    monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _default_stages)
    monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _stages)
    monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
    monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", _task)
    monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _Runner)

    await runner_module._run_voice_session(
        connection,
        VoicePermissionArtifact(
            subject="user-1", access_token="tok", expires_at=time.monotonic() + 10_000.0
        ),
        VoiceSessionRegistry(voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0),
        object(),
        object(),
    )
    get_settings.cache_clear()
    return task_kwargs, ran


async def test_a_session_is_observed_and_bracketed_by_start_and_end(
    monkeypatch: pytest.MonkeyPatch, log: RecordingConversationLog
) -> None:
    task_kwargs, ran = await _run_session(monkeypatch)

    assert ran, "the pipeline ran"
    [observer] = task_kwargs["observers"]
    assert isinstance(observer, ConversationLogObserver)
    assert [r["event"] for r in log.records] == ["session_start", "session_end"]
    for record in log.records:
        assert record["service"] == "voice" and record["channel"] == "voice"
        assert record["session_id"] == "pc-abc", "the id the brain is given for this session"
        assert record["user_id"] == "user-1"
    stream = f"voice/{datetime.now(UTC).date().isoformat()}/pc-abc"
    assert set(log.streams) == {stream}
    assert stream in log.flushes, "the session's end asks for its records to go out"


async def test_with_the_log_off_nothing_is_attached_or_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    off = RecordingConversationLog(enabled=False)
    monkeypatch.setattr(conversation_log_module, "_log", off)

    task_kwargs, ran = await _run_session(monkeypatch)

    assert ran
    assert task_kwargs["observers"] is None
    assert off.records == [] and off.flushes == []


async def test_a_session_that_never_ran_records_nothing(
    monkeypatch: pytest.MonkeyPatch, log: RecordingConversationLog
) -> None:
    _task_kwargs, ran = await _run_session(monkeypatch, hang_up_during_setup=True)

    assert not ran
    assert log.records == []


async def test_a_session_after_write_access_was_revoked_attaches_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once the kill switch has refused this process a write, a new call is not observed at all."""
    from concierge.observability.conversation_log import CloudWatchConversationLog
    from tests.unit.test_conversation_log import GROUP, FakeLogsClient

    client = FakeLogsClient(deny_everything=True)
    revoked = CloudWatchConversationLog(GROUP, client_factory=lambda: client)
    revoked.write("voice/x/s0", {"v": 1, "event": "session_start"}, timestamp_ms=1)
    revoked.flush(timeout_seconds=3.0)
    assert not revoked.enabled
    monkeypatch.setattr(conversation_log_module, "_log", revoked)

    task_kwargs, ran = await _run_session(monkeypatch)
    revoked.close()

    assert ran, "the call itself ran"
    assert task_kwargs["observers"] is None
    assert client.attempts == 1
