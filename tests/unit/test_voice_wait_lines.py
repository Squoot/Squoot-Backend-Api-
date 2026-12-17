"""The brain's voice wait lines (voice-gateway-relay-only FR-020, FR-021; TC-014, TC-015).

The relay gateway says only what the brain sends, so a caller waiting on a voice turn is spoken to
by the brain: one short `say` wait line when no reply text has come by 1.5 s, one check-in at 30 s,
nothing more. Time is driven by an injected fake clock; no test sleeps for seconds. The timing tests
drive ThreadRuns.stream with a WaitLines and a stamped clock; the rest drive the real app over the real graph, with a
model that spends fake seconds before it answers.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGenerationChunk
from langgraph.checkpoint.memory import InMemorySaver

import concierge.observability.conversation_log as conversation_log_module
from concierge.api import create_app
from concierge.api.events import EventType, sse
from concierge.api.turns import ThreadRuns
from concierge.api.wait_lines import CHECK_IN_LINE, WAIT_LINE, WaitLines
from concierge.brain.graph import build_graph
from concierge.config import Settings, get_settings
from concierge.tools.backend import StubBackend
from concierge.voice_greeting import InMemoryVoiceGreetings, reset_voice_greetings
from tests.unit._helpers import RecordingConversationLog
from tests.unit.test_api import HOLD_CALL, NOW, _events, _jwt
from tests.unit.test_conversation_log_agents import StreamingScriptedModel

VOICE = {"Authorization": f"Bearer {_jwt()}", "X-Modality": "voice"}
TEXT = {"Authorization": f"Bearer {_jwt()}"}


class FakeClock:
    """Time that moves only when a test moves it. ``sleep`` is the injected timer."""

    def __init__(self) -> None:
        self.now = 0.0
        self.started = 0
        self._timers: list[tuple[float, asyncio.Future[None]]] = []

    @property
    def pending(self) -> int:
        return len(self._timers)

    async def sleep(self, delay: float) -> None:
        self.started += 1
        entry = (self.now + delay, asyncio.get_running_loop().create_future())
        self._timers.append(entry)
        try:
            await entry[1]
        finally:
            self._timers.remove(entry)

    async def settle(self) -> None:
        """Let everything runnable run, so timers are set at the time they were asked for."""
        for _ in range(20):
            await asyncio.sleep(0)

    async def advance(self, seconds: float) -> None:
        """Move time on in half-second steps, letting everything due run at each step."""
        for _ in range(round(seconds / 0.5)):
            self.now += 0.5
            for due, future in list(self._timers):
                if due <= self.now and not future.done():
                    future.set_result(None)
            await self.settle()


def _token(text: str) -> dict[str, str]:
    return sse(EventType.TOKEN, {"text": text})


def _kinds(events: list[tuple[float, dict[str, str]]]) -> list[tuple[float, str, str]]:
    out = []
    for at, event in events:
        data = json.loads(event["data"])
        out.append((at, event["event"], data.get("text") or data.get("message") or ""))
    return out


def _stream(
    clock: FakeClock,
    source: AsyncIterator[dict[str, str]],
    runs: ThreadRuns | None = None,
    **kw: Any,
) -> AsyncIterator[dict[str, str]]:
    """The events of one voice turn over ``source``, as the chat route streams them."""
    wait_lines = WaitLines(sleep=clock.sleep, **kw)
    return (runs or ThreadRuns()).stream("t1", lambda _unheard: source, wait_lines=wait_lines)  # type: ignore[arg-type,return-value]


async def _drive(
    clock: FakeClock, source: AsyncIterator[dict[str, str]], **kwargs: Any
) -> list[tuple[float, dict[str, str]]]:
    """Run the turn over ``source`` to its end, stamping each event with the fake time."""
    got: list[tuple[float, dict[str, str]]] = []

    async def consume() -> None:
        async for event in _stream(clock, source, **kwargs):
            got.append((clock.now, event))

    task = asyncio.ensure_future(consume())
    await clock.settle()
    for _ in range(400):
        if task.done():
            break
        await clock.advance(0.5)
    await task
    return got


def _slow_source(
    clock: FakeClock, seconds: float, *events: dict[str, str]
) -> AsyncIterator[dict[str, str]]:
    async def source() -> AsyncIterator[dict[str, str]]:
        await clock.sleep(seconds)
        for event in events:
            yield event

    return source()


DONE = sse(EventType.DONE, {})
TIMES = {"wait_after": 1.5, "check_in_after": 30.0}


# --- TC-015: the timing --------------------------------------------------------------------------


def test_a_four_second_turn_gets_one_wait_line_at_one_and_a_half_seconds() -> None:
    async def scenario() -> list[tuple[float, str, str]]:
        clock = FakeClock()
        got = await _drive(clock, _slow_source(clock, 4.0, _token("Here you go."), DONE), **TIMES)
        assert clock.pending == 0
        return _kinds(got)

    assert asyncio.run(scenario()) == [
        (1.5, "say", WAIT_LINE),
        (4.0, "token", "Here you go."),
        (4.0, "done", ""),
    ]


def test_a_thirty_five_second_turn_gets_the_wait_line_and_one_check_in_at_thirty() -> None:
    async def scenario() -> list[tuple[float, str, str]]:
        clock = FakeClock()
        got = await _drive(clock, _slow_source(clock, 35.0, _token("Done."), DONE), **TIMES)
        assert clock.pending == 0
        return _kinds(got)

    assert asyncio.run(scenario()) == [
        (1.5, "say", WAIT_LINE),
        (30.0, "say", CHECK_IN_LINE),
        (35.0, "token", "Done."),
        (35.0, "done", ""),
    ]


def test_a_turn_longer_than_that_still_gets_only_those_two_lines() -> None:
    async def scenario() -> list[str]:
        clock = FakeClock()
        got = await _drive(clock, _slow_source(clock, 120.0, _token("Done."), DONE), **TIMES)
        return [kind for _, kind, _ in _kinds(got)]

    assert asyncio.run(scenario()) == ["say", "say", "token", "done"]


def test_a_reply_that_starts_before_one_and_a_half_seconds_gets_no_say() -> None:
    async def scenario() -> list[tuple[float, str, str]]:
        clock = FakeClock()
        got = await _drive(clock, _slow_source(clock, 1.0, _token("Quick."), DONE), **TIMES)
        assert clock.pending == 0, "the timers are cancelled once the reply starts"
        return _kinds(got)

    assert asyncio.run(scenario()) == [(1.0, "token", "Quick."), (1.0, "done", "")]


def test_a_reply_after_the_wait_line_cancels_the_check_in() -> None:
    async def scenario() -> list[str]:
        clock = FakeClock()
        got = await _drive(clock, _slow_source(clock, 10.0, _token("Done."), DONE), **TIMES)
        await clock.advance(40.0)
        assert clock.pending == 0
        return [kind for _, kind, _ in _kinds(got)]

    assert asyncio.run(scenario()) == ["say", "token", "done"]


def test_a_blank_token_or_a_card_is_not_reply_text_but_a_confirm_question_is() -> None:
    async def scenario() -> list[str]:
        clock = FakeClock()
        source = _slow_source(
            clock,
            2.0,
            _token("   "),
            sse(EventType.ACTION, {"type": "a2ui", "data": {"messages": []}}),
            sse(EventType.TOOL_ACTIVITY, {"name": "x"}),
            sse(EventType.CONFIRM, {"summary": "Book it?"}),
            DONE,
        )
        return [kind for _, kind, _ in _kinds(await _drive(clock, source, **TIMES))]

    # The wait line comes at 1.5 s (nothing spoken yet); the blank token, card and tool activity
    # arrive at 2.0 s and are not reply text; the confirm question is, and ends the timers.
    assert asyncio.run(scenario()) == ["say", "token", "action", "tool_activity", "confirm", "done"]


def _two_stage(
    clock: FakeClock, first: dict[str, str], later_at: float, later: dict[str, str]
) -> AsyncIterator[dict[str, str]]:
    async def source() -> AsyncIterator[dict[str, str]]:
        await clock.sleep(1.0)
        yield first
        await clock.sleep(later_at - 1.0)
        yield later
        yield DONE

    return source()


@pytest.mark.parametrize(
    "first",
    [
        _token("Let me look."),
        sse(EventType.CONFIRM, {"summary": "Book it?"}),
        sse(EventType.ERROR, {"message": "Sorry."}),
    ],
)
def test_reply_text_that_has_started_ends_the_timers_even_if_the_turn_goes_on(
    first: dict[str, str],
) -> None:
    async def scenario() -> list[str]:
        clock = FakeClock()
        source = _two_stage(clock, first, 40.0, _token("More."))
        return [kind for _, kind, _ in _kinds(await _drive(clock, source, **TIMES))]

    assert "say" not in asyncio.run(scenario())


def test_a_blank_token_is_not_reply_text_so_the_wait_goes_on() -> None:
    async def scenario() -> list[tuple[float, str]]:
        clock = FakeClock()
        source = _two_stage(clock, _token("  "), 40.0, _token("Real."))
        return [(at, kind) for at, kind, _ in _kinds(await _drive(clock, source, **TIMES))]

    assert asyncio.run(scenario()) == [
        (1.0, "token"),
        (1.5, "say"),
        (30.0, "say"),
        (40.0, "token"),
        (40.0, "done"),
    ]


def test_an_error_message_is_reply_text() -> None:
    async def scenario() -> list[str]:
        clock = FakeClock()
        source = _slow_source(clock, 1.0, sse(EventType.ERROR, {"message": "Sorry."}), DONE)
        got = await _drive(clock, source, **TIMES)
        assert clock.pending == 0
        return [kind for _, kind, _ in _kinds(got)]

    assert asyncio.run(scenario()) == ["error", "done"]


def test_a_timer_set_to_zero_is_off() -> None:
    async def scenario() -> list[str]:
        clock = FakeClock()
        got = await _drive(
            clock, _slow_source(clock, 35.0, _token("Done."), DONE), wait_after=0, check_in_after=30
        )
        return [kind + ":" + text for _, kind, text in _kinds(got)]

    assert asyncio.run(scenario()) == [f"say:{CHECK_IN_LINE}", "token:Done.", "done:"]


# --- no leaked task ------------------------------------------------------------------------------


def _wrapper_tasks() -> set[asyncio.Task[Any]]:
    return {t for t in asyncio.all_tasks() if t is not asyncio.current_task()}


def test_closing_the_stream_early_cancels_the_timers_and_leaks_nothing() -> None:
    """The client left: no timer is left, and the turn (which outlives its client by design) is
    left to finish on its own, after which nothing is running."""

    async def scenario() -> None:
        clock = FakeClock()
        runs = ThreadRuns()
        wait_lines = WaitLines(sleep=clock.sleep, **TIMES)

        async def source() -> AsyncIterator[dict[str, str]]:
            await clock.sleep(100.0)
            yield DONE

        stream = runs.stream("t1", lambda _u: source(), wait_lines=wait_lines)  # type: ignore[arg-type]
        first = asyncio.ensure_future(anext(stream))
        await clock.settle()
        await clock.advance(2.0)
        assert json.loads((await first)["data"])["text"] == WAIT_LINE
        await stream.aclose()  # type: ignore[attr-defined]
        await clock.settle()
        assert wait_lines._tasks == []
        assert clock.pending == 1, "only the turn's own 100 s sleep remains, not the check-in"
        await clock.advance(100.0)
        assert clock.pending == 0
        assert runs.busy == 0
        assert _wrapper_tasks() == set()

    asyncio.run(scenario())


def test_a_turn_that_raises_stops_the_timers_and_ends_the_stream() -> None:
    """ThreadRuns ends the stream when a turn dies (the error is the run task's, as before); the
    wait line must not outlive it."""

    async def scenario() -> list[str]:
        clock = FakeClock()

        async def source() -> AsyncIterator[dict[str, str]]:
            await clock.sleep(1.0)
            raise RuntimeError("boom")
            yield  # pragma: no cover

        got = await _drive(clock, source(), **TIMES)
        await clock.settle()
        assert clock.pending == 0
        assert _wrapper_tasks() == set()
        return [kind for _, kind, _ in _kinds(got)]

    assert asyncio.run(scenario()) == []


def test_cancelling_the_consumer_mid_wait_leaks_nothing() -> None:
    async def scenario() -> None:
        clock = FakeClock()
        got: list[Any] = []

        async def consume() -> None:
            async for event in _stream(clock, _slow_source(clock, 100.0, DONE), **TIMES):
                got.append(event)

        task = asyncio.ensure_future(consume())
        await clock.settle()
        await clock.advance(2.0)
        assert len(got) == 1  # the wait line
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert clock.pending == 1, "only the detached turn's own sleep remains"
        await clock.advance(100.0)
        assert clock.pending == 0
        assert _wrapper_tasks() == set()

    asyncio.run(scenario())


def test_a_normal_end_leaves_no_task_behind() -> None:
    async def scenario() -> None:
        clock = FakeClock()
        await _drive(clock, _slow_source(clock, 35.0, _token("Done."), DONE), **TIMES)
        await asyncio.sleep(0)
        assert clock.pending == 0
        assert _wrapper_tasks() == set()

    asyncio.run(scenario())


# --- the real app --------------------------------------------------------------------------------


class SlowModel(StreamingScriptedModel):
    """A model that spends ``spend`` fake seconds before it answers, as a slow tool run would."""

    clock: Any = None
    spend: float = 0.0

    async def _astream(  # type: ignore[override]
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        if self.spend:
            await self.clock.advance(self.spend)
        async for chunk in super()._astream(messages, stop, run_manager, **kwargs):
            yield chunk


def _app(
    clock: FakeClock, replies: list[AIMessage], spend: float
) -> tuple[TestClient, SlowModel, Any]:
    model = SlowModel(replies=replies, clock=clock, spend=spend)
    backend = StubBackend(now=NOW)
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    app = create_app(graph=graph, backend=backend)
    app.state.wait_sleep = clock.sleep
    return TestClient(app), model, app


def _turn(
    client: TestClient, headers: dict[str, str], words: str = "hello", session: str = "s1"
) -> list[tuple[str, dict]]:
    return _events(client, headers, {"session_id": session, "message": words})


def _says(events: list[tuple[str, dict]]) -> list[str]:
    return [d["text"] for e, d in events if e == "say"]


def _order(events: list[tuple[str, dict]]) -> list[str]:
    return [e for e, _ in events]


def test_a_slow_voice_turn_gets_one_say_before_the_reply_tokens() -> None:
    clock = FakeClock()
    client, _, _ = _app(clock, [AIMessage(content="Here you go.")], spend=4.0)
    events = _turn(client, VOICE)
    assert _says(events) == [WAIT_LINE]
    order = _order(events)
    assert order.index("say") < order.index("token")
    assert "".join(d["text"] for e, d in events if e == "token").endswith("Here you go.")
    assert clock.pending == 0


def test_a_thirty_five_second_voice_turn_gets_the_wait_line_then_one_check_in() -> None:
    clock = FakeClock()
    client, _, _ = _app(clock, [AIMessage(content="Done.")], spend=35.0)
    events = _turn(client, VOICE)
    assert _says(events) == [WAIT_LINE, CHECK_IN_LINE]
    assert max(i for i, e in enumerate(_order(events)) if e == "say") < _order(events).index(
        "token"
    )
    assert clock.pending == 0


def test_a_voice_turn_whose_reply_starts_in_time_gets_no_say() -> None:
    clock = FakeClock()
    client, _, _ = _app(clock, [AIMessage(content="Quick.")], spend=1.0)
    events = _turn(client, VOICE)
    assert "say" not in _order(events)
    assert clock.pending == 0


def test_a_text_turn_never_gets_a_say_and_starts_no_timer() -> None:
    clock = FakeClock()
    client, _, _ = _app(clock, [AIMessage(content="Done.")], spend=35.0)
    for headers in (TEXT, TEXT | {"X-Modality": "text"}):
        events = _turn(client, headers, session="t-" + str(len(headers)))
        assert "say" not in _order(events)
    assert clock.started == 0


def test_the_wait_line_is_not_reply_text_in_the_conversation_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log = RecordingConversationLog()
    monkeypatch.setattr(conversation_log_module, "_log", log)
    clock = FakeClock()
    client, _, _ = _app(clock, [AIMessage(content="Here you go.")], spend=35.0)
    assert _says(_turn(client, VOICE)) == [WAIT_LINE, CHECK_IN_LINE]
    written = json.dumps(log.__dict__, default=str)
    assert "Here you go." in written
    assert WAIT_LINE not in written
    assert CHECK_IN_LINE not in written


def test_the_transcription_failed_ask_is_reply_text_and_needs_no_wait_line() -> None:
    clock = FakeClock()
    client, model, _ = _app(clock, [AIMessage(content="never asked")], spend=35.0)
    events = _events(
        client,
        VOICE | {"X-Transcription-Failed": "true"},
        {"session_id": "s1", "message": ""},
    )
    assert _order(events) == ["token", "done"]
    assert clock.pending == 0


def test_a_failed_transcription_turn_starts_no_wait_line_timer() -> None:
    """Nothing was heard, so there is no work to wait for: the ask to repeat is the whole turn, and
    a wait line spoken over it, or just before it, would be two lines for one empty turn (#270)."""
    clock = FakeClock()
    client, _, _ = _app(clock, [AIMessage(content="never asked")], spend=35.0)
    events = _events(
        client,
        VOICE | {"X-Transcription-Failed": "true"},
        {"session_id": "s1", "message": ""},
    )
    assert "say" not in _order(events)
    assert clock.started == 0


# --- TC-014: every line is a brain SSE event -----------------------------------------------------


def test_greeting_wait_line_and_confirm_question_each_arrive_as_brain_events() -> None:
    reset_voice_greetings(InMemoryVoiceGreetings(1800))
    clock = FakeClock()
    client, model, _ = _app(
        clock,
        [AIMessage(content="One option came up."), AIMessage(content="", tool_calls=[HOLD_CALL])],
        spend=2.0,
    )
    headers = VOICE | {"X-Call-Id": "call-1"}
    first = _turn(client, headers, "a haircut in London, UK")
    second = _turn(client, headers, "book a Men's Haircut at 3pm", session="s1")

    spoken = "".join(d["text"] for e, d in first if e == "token")
    assert spoken.startswith("Hi") and spoken.endswith("One option came up.")
    assert _says(first) == [WAIT_LINE]
    assert _says(second) == [WAIT_LINE]
    confirm = next(d for e, d in second if e == "confirm")
    assert confirm.get("summary") or confirm.get("assistant_reply")
    assert _order(second).index("say") < _order(second).index("confirm")
    # Everything the caller hears came down the stream as one of the brain's own events.
    allowed = {"token", "say", "confirm", "action", "done", "tool_activity"}
    assert {e for e, _ in first + second} <= allowed


# --- the wording and the settings ----------------------------------------------------------------


def test_the_timings_are_settings_with_the_specified_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings()
    assert settings.voice_wait_line_after_seconds == 1.5
    assert settings.voice_check_in_after_seconds == 30.0
    monkeypatch.setenv("CONCIERGE_VOICE_WAIT_LINE_AFTER_SECONDS", "2.5")
    monkeypatch.setenv("CONCIERGE_VOICE_CHECK_IN_AFTER_SECONDS", "20")
    changed = Settings()
    assert (changed.voice_wait_line_after_seconds, changed.voice_check_in_after_seconds) == (
        2.5,
        20,
    )


def test_the_app_reads_the_timings_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """The route is wired to the settings, not to constants: a 5 s wait line means a 4 s turn
    gets none."""
    monkeypatch.setenv("CONCIERGE_VOICE_WAIT_LINE_AFTER_SECONDS", "5")
    get_settings.cache_clear()
    try:
        clock = FakeClock()
        client, _, _ = _app(clock, [AIMessage(content="Done.")], spend=4.0)
        assert "say" not in _order(_turn(client, VOICE))
    finally:
        get_settings.cache_clear()


def test_the_lines_are_short_and_say_nothing_about_the_work() -> None:
    for line in (WAIT_LINE, CHECK_IN_LINE):
        assert len(line.split()) <= 8
        assert line.strip() == line
