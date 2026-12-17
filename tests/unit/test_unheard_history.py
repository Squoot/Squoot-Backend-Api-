"""Problem 10 (2026-10-09): the brain's history holds only what the caller heard.

A voice reply reached the brain's checkpoint as the model generated it — the sentences
``_strip_deliberation`` kept off the wire, the remainder a barge-in cut off, and the whole of a
reply whose turn ran on after its caller left (``api/turns.py``). The next model call then assumed
the caller had heard all of it: the price they never heard, a question they were never asked.

(Problem 14, a gate answer said over a question still playing, was the STT/TTS cascade's: the
realtime path has told the two apart by playback since #170, and the cascade was removed on
2026-10-12. Its realtime tests are in ``test_transport_pipeline.py``.)

Every test here runs the real assembly: the real ``/v1/chat`` app over the real graph and a
scripted model, reached through the realtime pipeline's real brain tools, or through the real
bridge they send their turns on. Playback is the one fake: the bot's start and stop are pushed
where the output transport reports them.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from typing import Any

import httpx
import pytest
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
)
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameDirection
from pipecat.workers.runner import WorkerRunner
from pydantic import Field

import concierge.observability.conversation_log as conversation_log_module
from concierge.api import create_app
from concierge.brain.graph import build_graph
from concierge.tools.backend import StubBackend
from concierge.tools.principal import Principal
from concierge.transport.bridge import BrainBridge
from concierge.transport.delegation import ASK_THE_CONCIERGE_TOOL_NAME
from concierge.transport.heard import ReplyPlayback
from tests.unit._helpers import RecordingConversationLog, binding_for_tests
from tests.unit.test_transport_pipeline import (
    _GATE_HOLD_CALL,
    _GATE_NOW,
    _TURN_AUDIO,
    _caller_audio,
    _caller_audio_item,
    _caller_transcript,
    _FakeVendor,
    _gate_jwt,
    _pushed_to_talk,
    _realtime_pipeline_worker,
    _realtime_worker_with_vendor,
    _run_ask_the_concierge,
    _sent_tool_result_texts,
    _session_ready,
    _vendor_calls_function,
    _vendor_response_done,
)

UNHEARD_REST = "[The caller did not hear the rest of this reply.]"
UNHEARD_ALL = "[The caller did not hear this reply.]"

FIRST = "One option is Sharp and Co at three."
PRICE = "It costs forty-five pounds."
ASK = "Shall I hold it for you?"
REPLY = f"{FIRST} {PRICE} {ASK}"


class _HearingModel(BaseChatModel):
    """A scripted chat model that streams its replies as a live one does (text in pieces, a tool
    call as ``tool_call_chunks``) and keeps every list of messages it was called with — what the
    model was told the caller heard. ``hold`` blocks the call with that index until released."""

    replies: list[AIMessage]
    seen: list[list[BaseMessage]] = Field(default_factory=list)
    hold: dict[int, Any] = Field(default_factory=dict)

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
        index = len(self.seen)
        reply = self._next(messages)
        if index in self.hold:
            await self.hold[index].wait()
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


def _told(model: _HearingModel, call: int) -> list[BaseMessage]:
    """The conversation the model was given on call ``call``, system prompt left out."""
    return [m for m in model.seen[call] if isinstance(m, AIMessage | HumanMessage | ToolMessage)]


def _last_reply(model: _HearingModel, call: int) -> str:
    """What the model was told it last said to the caller before call ``call``'s message."""
    replies = [m for m in _told(model, call) if isinstance(m, AIMessage) and not m.tool_calls]
    assert replies, "the model was told of no earlier reply at all"
    return replies[-1].text


def _assert_every_tool_call_answered_once(messages: list[BaseMessage]) -> None:
    """Bedrock's Converse API refuses a thread whose tool calls are not each answered exactly once
    (``brain/graph.py``'s module docstring) — a reply rewritten in place must leave that intact."""
    answers: dict[str, int] = {}
    for message in messages:
        if isinstance(message, ToolMessage):
            answers[message.tool_call_id] = answers.get(message.tool_call_id, 0) + 1
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                assert answers.get(call["id"]) == 1, f"tool call {call['id']} answered wrongly"


def _brain(model: _HearingModel) -> tuple[BrainBridge, Any]:
    """The real ``/v1/chat`` app over the real graph, with ``model`` behind it."""
    backend = StubBackend(now=_GATE_NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    app = create_app(graph=graph, backend=backend)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://brain.test")
    return BrainBridge("http://brain.test", client=client), app


def _followed() -> conversation_log_module.ConversationRecorder:
    """The call's recorder, as the runner builds one for every call it serves: a call it follows
    sends its turn ids, which the brain keeps each reply under."""
    return conversation_log_module.ConversationRecorder(
        conversation_log_module.conversation_log(),
        service="voice",
        channel="voice",
        session_id="s1",
    )


async def _bookings(app: Any) -> list[Any]:
    return list(await app.state.backend.my_bookings(Principal(user_id="u1")))


async def _until(check: Callable[[], bool], *, seconds: float = 5.0) -> None:
    async with asyncio.timeout(seconds):
        while not check():  # noqa: ASYNC110 - polling plain state, no event exists
            await asyncio.sleep(0.01)


async def _run(worker: PipelineWorker, drive: Callable[[], Awaitable[None]]) -> None:
    """Run ``worker``'s pipeline while ``drive`` plays the call, then end it — and never leave it
    running when ``drive`` fails."""
    runner = WorkerRunner()
    await runner.add_workers(worker)
    running = asyncio.ensure_future(runner.run())
    try:
        await asyncio.sleep(0.05)
        await drive()
        await asyncio.sleep(0.05)
        await worker.queue_frame(EndFrame())
        await asyncio.wait_for(running, 10)
    finally:
        if not running.done():
            running.cancel()
            with contextlib.suppress(BaseException):
                await running


# --- the realtime path ---------------------------------------------------------------------------


async def test_a_delegation_reply_cut_off_on_the_realtime_path_is_not_saved_as_heard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The realtime agent speaks the brain's reply; the caller presses over it at once and asks
    again. The next model call must not be told the caller heard the price."""
    model = _HearingModel(replies=[AIMessage(content=REPLY), AIMessage(content=PRICE)])
    bridge, _app = _brain(model)
    stages, worker, _sent = await _realtime_pipeline_worker(
        monkeypatch,
        bridge=bridge,
        credential=binding_for_tests(_gate_jwt("u1")),
        call_flow=_followed(),
    )

    async def drive() -> None:
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)
        await _run_ask_the_concierge(worker, stages.realtime_llm, tool_call_id="tc1")
        await _until(lambda: model.calls == 1)
        await asyncio.sleep(0.2)
        # The agent starts speaking the result, and the caller presses over it.
        await stages.realtime_llm.push_frame(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)
        await asyncio.sleep(0.02)
        await worker.queue_frame(_pushed_to_talk("push_to_talk_start", "m1"))
        await asyncio.sleep(0.05)
        await _run_ask_the_concierge(
            worker, stages.realtime_llm, tool_call_id="tc2", request="how much is it?"
        )
        await _until(lambda: model.calls == 2)

    await _run(worker, drive)

    told = _last_reply(model, 1)
    assert "forty-five" not in told
    assert told == UNHEARD_ALL or (
        told.endswith(UNHEARD_REST) and REPLY.startswith(told.removesuffix(UNHEARD_REST).strip())
    )


async def test_an_abandoned_delegation_reply_is_not_saved_as_said(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller closes the sheet while a delegation runs. The brain's run finishes without them
    (``api/turns.py``) and its reply is never spoken, so the next model call is told so."""
    model = _HearingModel(replies=[AIMessage(content=REPLY), AIMessage(content="Tuesday it is.")])
    model.hold[0] = asyncio.Event()
    bridge, _app = _brain(model)
    stages, worker, _sent = await _realtime_pipeline_worker(
        monkeypatch,
        bridge=bridge,
        credential=binding_for_tests(_gate_jwt("u1")),
        call_flow=_followed(),
    )

    async def drive() -> None:
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)
        await _run_ask_the_concierge(worker, stages.realtime_llm, tool_call_id="tc1")
        await _until(lambda: model.calls == 1)
        await worker.queue_frame(_pushed_to_talk("push_to_talk_cancel", "m1"))
        await asyncio.sleep(0.1)
        model.hold[0].set()
        await asyncio.sleep(0.1)
        # The caller opens the sheet again and asks for something else.
        await worker.queue_frame(_pushed_to_talk("push_to_talk_start", "m2"))
        await asyncio.sleep(0.05)
        await _run_ask_the_concierge(
            worker, stages.realtime_llm, tool_call_id="tc2", request="make it Tuesday instead"
        )
        await _until(lambda: model.calls == 2)

    await _run(worker, drive)

    assert _last_reply(model, 1) == UNHEARD_ALL


# --- the realtime path: a vendor stall is not the end of a reply (#178) --------------------------


async def _vendor_call(
    monkeypatch: pytest.MonkeyPatch, model: _HearingModel
) -> tuple[Any, PipelineWorker, list[Any], Any]:
    """The realtime pipeline against a fake vendor socket, the real ``/v1/chat`` app behind it: the
    vendor's own ``response.done`` says when what the bot plays has all been generated."""
    bridge, _app = _brain(model)
    vendor = _FakeVendor()
    stages, worker, sent, _errors = await _realtime_worker_with_vendor(
        monkeypatch,
        vendor,
        bridge=bridge,
        credential=binding_for_tests(_gate_jwt("u1")),
        call_flow=_followed(),
    )
    return stages, worker, sent, vendor


async def _ask(
    stages: Any, worker: PipelineWorker, sent: list[Any], socket: Any, index: int, request: str
) -> None:
    """The caller presses, speaks and releases; the agent delegates ``request``, and its result
    goes to the vendor to be said."""
    await worker.queue_frame(
        _pushed_to_talk("push_to_talk_start", f"t{index}-start"), FrameDirection.DOWNSTREAM
    )
    await asyncio.sleep(0.05)
    await _caller_audio(stages, _TURN_AUDIO)
    await worker.queue_frame(
        _pushed_to_talk("push_to_talk_stop", f"t{index}-stop"), FrameDirection.DOWNSTREAM
    )
    await asyncio.sleep(0.05)
    _caller_audio_item(socket, f"caller-{index}")
    _caller_transcript(socket, f"caller-{index}", request)
    _vendor_calls_function(
        socket, f"tc{index}", ASK_THE_CONCIERGE_TOOL_NAME, {"request": request}, f"r-{index}"
    )
    _vendor_response_done(socket, f"r-{index}")
    await _until(lambda: f"tc{index}" in dict(_sent_tool_result_texts(sent)))


async def _bot(stages: Any, frame: type[BotStartedSpeakingFrame | BotStoppedSpeakingFrame]) -> None:
    await stages.realtime_llm.push_frame(frame(), FrameDirection.UPSTREAM)
    await asyncio.sleep(0.05)


async def test_a_reply_the_vendor_stalled_in_is_not_heard_past_the_stall(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The vendor stalls part-way through the reply, long enough for the output transport to report
    the bot stopped while the response is still being generated (#178). That stop is not the
    reply's end: the caller presses in the stall's silence and asks again, so the rest was never
    played, and the next model call must not be told the caller heard the price."""
    model = _HearingModel(replies=[AIMessage(content=REPLY), AIMessage(content=PRICE)])
    stages, worker, sent, vendor = await _vendor_call(monkeypatch, model)

    async def drive() -> None:
        await _session_ready(sent)
        socket = vendor.sockets[-1]
        await _ask(stages, worker, sent, socket, 0, "find me a haircut")
        await _bot(stages, BotStartedSpeakingFrame)
        await _bot(stages, BotStoppedSpeakingFrame)  # the stall: the vendor is not done
        await _ask(stages, worker, sent, socket, 1, "how much is it?")
        await _until(lambda: model.calls == 2)

    await _run(worker, drive)

    told = _last_reply(model, 1)
    assert "forty-five" not in told, told
    assert told == UNHEARD_ALL or told.endswith(UNHEARD_REST), told


async def test_a_reply_the_vendor_stalled_in_is_heard_in_full_once_the_vendor_is_done(
    monkeypatch: pytest.MonkeyPatch, log: RecordingConversationLog
) -> None:
    """The same stall, then the vendor finishes with nothing more to play: the reply did end at
    the stall, and was heard in full — settled when the vendor says it is done, never before."""
    model = _HearingModel(replies=[AIMessage(content=REPLY), AIMessage(content=PRICE)])
    stages, worker, sent, vendor = await _vendor_call(monkeypatch, model)

    async def drive() -> None:
        await _session_ready(sent)
        socket = vendor.sockets[-1]
        await _ask(stages, worker, sent, socket, 0, "find me a haircut")
        await _bot(stages, BotStartedSpeakingFrame)
        await _bot(stages, BotStoppedSpeakingFrame)  # the stall
        assert not log.events(event="reply_played"), (
            "settled at a stop the vendor was not done with"
        )
        _vendor_response_done(socket, "r-said-0")
        await _until(lambda: bool(log.events(event="reply_played")))
        await _ask(stages, worker, sent, socket, 1, "how much is it?")
        await _until(lambda: model.calls == 2)

    await _run(worker, drive)

    [played] = log.events(event="reply_played")
    assert played["completed"] is True
    assert played["heard_chars"] == played["received_chars"] > 0
    assert _last_reply(model, 1) == REPLY


@pytest.mark.parametrize(("resumed", "heard"), [(False, 20), (True, 30)])
def test_the_silence_of_a_stall_is_never_counted_as_heard(resumed: bool, heard: int) -> None:
    """How much of a cut reply was heard is estimated by how long it played: a stall's silence
    played nothing, whether the press comes during it or after the rest resumed."""
    now = [0.0]
    playback = ReplyPlayback(clock=lambda: now[0], chars_per_second=10)
    playback.begun("t1")
    playback.received("t1", "x" * 100)
    playback.handed_over("t1")
    playback.bot_started()
    now[0] = 2.0
    playback.bot_stopped(stalled=True)
    now[0] = 7.0
    if resumed:
        playback.bot_started()  # the rest of the reply plays from here
        now[0] = 8.0
    playback.interrupted()

    assert playback.reports() == {"t1": heard}


# --- the brain's side: a cut history is still a valid Converse thread -----------------------------


async def _turn(bridge: BrainBridge, message: str, turn_id: str, **kwargs: Any) -> None:
    """One voice turn through the real bridge the voice stage sends its turns on, read to its end."""
    async for _event in bridge.iter_turn(
        session_id="s1",
        bearer_token=_gate_jwt("u1"),
        message=message,
        voice_greeted=True,
        call_flow=_followed(),
        turn_id=turn_id,
        **kwargs,
    ):
        pass


async def test_a_reply_cut_after_a_commit_keeps_every_tool_call_answered_once() -> None:
    """The history a cut rewrites still pairs every tool call with one answer, ``confirm`` still
    the held call's only answerer, and the model is called exactly as often as the turns need.

    The booking's confirmation is reported unheard — the caller pressed over it at once — on the
    next turn, as :class:`ReplyPlayback` reports it."""
    booked = "You're booked in with Geoffrey at three. See you then. Anything else?"
    model = _HearingModel(
        replies=[
            AIMessage(content="", tool_calls=[_GATE_HOLD_CALL]),
            AIMessage(content=booked),
            AIMessage(content="Bye."),
        ]
    )
    bridge, app = _brain(model)

    await _turn(bridge, "book me the three o'clock haircut", "t1")
    await _turn(bridge, "yes", "t2")
    await _turn(bridge, "no thanks", "t3", replies_heard={"t2": 0})

    assert model.calls == 3
    assert len(await _bookings(app)) == 1
    assert _last_reply(model, 2) == UNHEARD_ALL
    _assert_every_tool_call_answered_once(_told(model, 2))


# --- the conversation log ------------------------------------------------------------------------


@pytest.fixture
def log(monkeypatch: pytest.MonkeyPatch) -> Iterator[RecordingConversationLog]:
    recording = RecordingConversationLog()
    monkeypatch.setattr(conversation_log_module, "_log", recording)
    yield recording


async def test_the_log_records_what_was_played_beside_what_was_generated(
    monkeypatch: pytest.MonkeyPatch,
    log: RecordingConversationLog,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The conversation log says what the caller heard of each reply against what the model wrote,
    joined on the turn id both services stamp; the application log's copy carries only counts.

    The realtime agent speaks the brain's reply, and the caller presses once its first sentence has
    played. Playback's clock is the test's, at one character a second, so how much was heard is
    exact rather than a race against the wall clock."""
    thinking = "Let me check what the user wanted."
    model = _HearingModel(
        replies=[AIMessage(content=f"{thinking} {REPLY}"), AIMessage(content=PRICE)]
    )
    bridge, _app = _brain(model)
    stages, worker, _sent = await _realtime_pipeline_worker(
        monkeypatch,
        bridge=bridge,
        credential=binding_for_tests(_gate_jwt("u1")),
        call_flow=_followed(),
    )
    now = [0.0]
    playback = stages.gate_answer_transcript_capture._tracker.replies  # noqa: SLF001
    playback.clock = lambda: now[0]
    playback.chars_per_second = 1.0

    async def drive() -> None:
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)
        await _run_ask_the_concierge(worker, stages.realtime_llm, tool_call_id="tc1")
        await _until(lambda: model.calls == 1)
        await asyncio.sleep(0.2)
        await stages.realtime_llm.push_frame(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)
        await asyncio.sleep(0.02)
        now[0] = len(FIRST) + 0.5  # the first sentence has played, and no more
        await worker.queue_frame(_pushed_to_talk("push_to_talk_start", "m1"))
        await asyncio.sleep(0.05)
        await _run_ask_the_concierge(
            worker, stages.realtime_llm, tool_call_id="tc2", request="how much is it?"
        )
        await _until(lambda: model.calls == 2)

    with caplog.at_level(logging.INFO, logger="concierge.call_flow"):
        await _run(worker, drive)

    spoken = log.events(event="reply_spoken")
    assert spoken, "the brain did not record what it spoke against what it generated"
    assert spoken[0]["generated"] == f"{thinking} {REPLY}"
    assert spoken[0]["text"] == REPLY
    heard = log.events(event="reply_heard")
    assert len(heard) == 1
    assert heard[0]["text"] == FIRST
    assert heard[0]["reply_turn_id"] == spoken[0]["turn_id"]
    assert heard[0]["heard_chars"] == len(FIRST)
    # And the history itself: the next model call is told it said what the caller heard — never
    # the deliberation kept off the wire, never the price cut off.
    assert _last_reply(model, 1) == f"{FIRST} {UNHEARD_REST}"
    # The voice stage's side of the same reply, on the same turn id: what it was sent (the
    # deliberation already kept off the wire, and no greeting — the realtime agent greets) against
    # what played before the press.
    played = [p for p in log.events(event="reply_played") if p["turn_id"] == spoken[0]["turn_id"]]
    assert len(played) == 1
    assert played[0]["received_chars"] == len(REPLY)
    assert played[0]["heard_chars"] == len(FIRST)
    assert played[0]["completed"] is True
    lines = [r.getMessage() for r in caplog.records if r.name == "concierge.call_flow"]
    reply_lines = [line for line in lines if "event=reply_" in line]
    assert reply_lines, "no reply step reached the application log"
    for line in reply_lines:
        assert "Sharp" not in line and "forty" not in line and "Let me" not in line
