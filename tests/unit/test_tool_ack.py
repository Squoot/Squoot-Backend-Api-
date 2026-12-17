"""No instant ack: a voice turn that reaches for a tool says nothing before its reply (#282).

#279 made a voice turn say "On it." the moment the model's first tool call showed. Nearly every
turn calls a tool, so the caller heard it after almost everything they said; it is gone. A turn
that calls a tool is now treated like any other: the brain's one wait line (``api/wait_lines.py``,
voice-gateway-relay-only FR-021) goes out only when no reply text has come by 1.5 s, and the
check-in at 30 s. The model's own words beside a tool call are still never spoken or saved.

Every test drives the real app over the real graph; time is a fake clock that never moves unless a
test moves it.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage

import concierge.api.wait_lines as wait_lines_module
from concierge.api.wait_lines import CHECK_IN_LINE, WAIT_LINE, WaitLines
from concierge.conversation_history import CLIENT, CONCIERGE
from tests.unit.test_api import READ_CALL
from tests.unit.test_voice_history import _Brain, history_on  # noqa: F401 -- the fixture
from tests.unit.test_voice_wait_lines import TEXT, VOICE, FakeClock, _app, _order, _says, _turn

FINAL = "Sharp and Co. can do three o'clock."
PREAMBLE = "Let me search for barbers near you first."


def _search(call_id: str, words: str = "") -> AIMessage:
    """A model step that writes words beside a search, as live models do."""
    return AIMessage(content=words, tool_calls=[{**READ_CALL, "id": call_id}])


TWO_SEARCHES_THEN_ANSWER = [
    _search("call_a", PREAMBLE),
    _search("call_b", "Nothing yet, trying again."),
    AIMessage(content=FINAL),
]


def _spoken(events: list[tuple[str, dict]]) -> str:
    return "".join(d["text"] for e, d in events if e == "token").removeprefix("Hi, ")


def test_the_tool_ack_is_gone() -> None:
    assert not hasattr(wait_lines_module, "TOOL_ACK_LINE")
    assert not hasattr(WaitLines, "tools_started")


def test_a_fast_voice_turn_that_calls_tools_says_nothing_before_its_reply() -> None:
    clock = FakeClock()
    client, _, _ = _app(clock, list(TWO_SEARCHES_THEN_ANSWER), spend=0.0)
    events = _turn(client, VOICE, "a haircut tomorrow around midday")

    assert "say" not in _order(events)
    assert _order(events).count("tool_activity") == 2
    # One reply: the final one. The words beside the tool calls are never spoken.
    assert _spoken(events) == FINAL
    assert PREAMBLE not in str(events)
    assert clock.pending == 0


def test_a_slow_voice_turn_that_calls_tools_still_gets_the_one_moment_wait_line() -> None:
    """Each model step takes 2 s: no reply text by 1.5 s, so the one wait line goes out, once."""
    clock = FakeClock()
    client, _, _ = _app(clock, list(TWO_SEARCHES_THEN_ANSWER), spend=2.0)
    events = _turn(client, VOICE, "a haircut tomorrow around midday")
    assert _says(events) == [WAIT_LINE]
    assert WAIT_LINE == "One moment, I'm on it."
    assert _spoken(events) == FINAL


def test_a_very_slow_voice_turn_that_calls_tools_gets_the_wait_line_then_the_check_in() -> None:
    clock = FakeClock()
    client, _, _ = _app(clock, list(TWO_SEARCHES_THEN_ANSWER), spend=17.5)
    events = _turn(client, VOICE, "a haircut tomorrow around midday")
    assert _says(events) == [WAIT_LINE, CHECK_IN_LINE]
    assert _spoken(events) == FINAL


def test_a_slow_answer_without_tools_still_gets_the_one_moment_wait_line() -> None:
    clock = FakeClock()
    client, _, _ = _app(clock, [AIMessage(content="What would you like to book?")], spend=4.0)
    assert _says(_turn(client, VOICE, "hello")) == [WAIT_LINE]


def test_a_quick_answer_without_tools_gets_no_wait_line() -> None:
    clock = FakeClock()
    client, _, _ = _app(clock, [AIMessage(content="What would you like to book?")], spend=0.5)
    events = _turn(client, VOICE, "hello")
    assert "say" not in _order(events)


def test_a_text_turn_that_calls_tools_gets_no_wait_line() -> None:
    clock = FakeClock()
    client, _, _ = _app(clock, list(TWO_SEARCHES_THEN_ANSWER), spend=0.0)
    events = _turn(client, TEXT, "a haircut tomorrow around midday")
    assert "say" not in _order(events)
    assert _spoken(events) == FINAL
    assert clock.started == 0


def test_a_tool_turn_is_two_history_rows_and_says_nothing(history_on: None) -> None:  # noqa: F811
    clock = FakeClock()
    with _Brain(list(TWO_SEARCHES_THEN_ANSWER)) as brain:
        brain.app.state.wait_sleep = clock.sleep
        events = brain.say("a haircut tomorrow around midday")
        brain.settle()
    assert _says(events) == []
    assert len(brain.history.stored(CLIENT)) == 1
    replies = brain.history.stored(CONCIERGE)
    assert [r["text"].removeprefix("Hi, ") for r in replies] == [FINAL]
    assert not any("On it." == r["text"] for r in brain.history.rows.values())
