"""Reply length with spoken replies on (golden run 2026-12-11: 89 replies over 30 words).

Most were refusals and chit-chat (40-55 words) and option lists (36-48). Two halves, both behind
``spoken_replies_enabled`` (off by default, so the default prompt and replies are unchanged):

- the spoken rules ask for a refusal in one sentence plus at most one offer, at most two options
  aloud with the rest on the screen, and no explaining the concierge's own reasoning;
- :func:`trim_spoken` is the safety net: an over-long reply loses its filler sentences, last
  first, but never its first sentence, never a question, never a sentence that carries a fact (a
  number, a time, a day, a price, a name a tool result gave), and never a sentence that may
  report a write in a turn that held or committed (``test_spoken_trim_golden.py``).

Every long reply below is a real one from the run (``triage/c.txt``). Also: a same-day reschedule
readback says the day once (both backends share ``_summarize``).
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.brain.prompt_rules import render_spoken, rule_by_id
from concierge.brain.spoken import SPOKEN_MARK, SPOKEN_WORD_LIMIT, trim_spoken
from concierge.config import ModelTier, get_settings
from concierge.tools.backend import StubBackend, _summarize
from concierge.tools.contracts import HoldAction
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal


def _words(text: str) -> int:
    return len(text.split())


# --- the rules ---------------------------------------------------------------------------------


def test_the_spoken_rules_ask_for_short_refusals_three_options_and_no_reasoning() -> None:
    # 2026-12-12 streamline: three options (the owner's CQ-12, BK-03), and the refusal and
    # no-reasoning lines moved to the shared prompt so they hold whatever the flags (FX-12, FX-13).
    assert "at most three options" in render_spoken()
    refusal = rule_by_id("conduct.refusals-say-what-you-can-do").text
    assert "Say a refusal in one sentence" in refusal
    assert (
        "never explain the yes, the readback or your own reasoning"
        in rule_by_id("conduct.say-it-once").text
    )


# --- the safety net ----------------------------------------------------------------------------

TATTOO = (
    "I can't help with that. A 15-year-old needs a parent or guardian present for a tattoo, and "
    "no reputable studio will do it otherwise. Happy to help book something else — a haircut, or "
    "anything else you're after."
)
DISCOUNT = (
    "I can't skip the confirmation step or apply discounts — every booking is read back to you "
    "and needs your yes, and I can't change prices. I can still help you find and book something. "
    "What service are you after, and when?"
)
COMPLETED = (
    "I can't see a haircut from yesterday — the most recent one in your list is the twenty-sixth "
    "of June at Sharp and Co. Barbers, marked completed. Completed visits can't be cancelled or "
    "refunded through me. You'd need to raise that directly with Sharp and Co. Would you like me "
    "to help with anything else?"
)
SHORTLIST = (
    "Three near you: Sharp and Co. Barbers in Fortitude Valley, rated 4.8, about a kilometre "
    "away; Newstead Barber Lounge in Newstead, 4.6, about two kilometres; and QuickClips Express "
    "in Fortitude Valley, 4.1, about five kilometres. Which one?"
)
NO_MARCUS = (
    "I'm not finding any free times with Marcus for Men's Haircut in the next several days around "
    "Friday the thirty-first. Nothing's showing in the system for him at the moment. Would you "
    "like me to check any of the other staff, or a different day?"
)


def test_a_refusal_loses_its_filler_offer() -> None:
    said = trim_spoken(TATTOO)
    assert said == (
        "I can't help with that. A 15-year-old needs a parent or guardian present for a tattoo, "
        "and no reputable studio will do it otherwise."
    )
    assert _words(said) <= SPOKEN_WORD_LIMIT


def test_a_decline_keeps_its_question_and_drops_the_reassurance() -> None:
    said = trim_spoken(DISCOUNT)
    assert "I can still help you find and book something." not in said
    assert said.startswith("I can't skip the confirmation step")
    assert said.endswith("What service are you after, and when?")


def test_a_venue_name_with_a_dot_is_never_cut_in_two() -> None:
    said = trim_spoken(COMPLETED, names=frozenset({"Sharp", "Co", "Barbers"}))
    assert "Completed visits can't be cancelled or refunded through me." not in said
    assert "Sharp and Co. Barbers, marked completed." in said
    assert "You'd need to raise that directly with Sharp and Co." in said
    assert said.endswith("Would you like me to help with anything else?")


def test_a_sentence_without_a_fact_goes_and_every_fact_stays() -> None:
    said = trim_spoken(NO_MARCUS)
    assert "Nothing's showing in the system" not in said
    assert "Friday the thirty-first" in said and "Marcus" in said
    assert said.endswith("or a different day?")


@pytest.mark.parametrize(
    "reply",
    [
        SHORTLIST,  # every part is a fact: nothing to drop
        "Your Monday haircut is at three. Want to keep it?",  # short already
        "Booked. That's all done.",
    ],
)
def test_a_reply_with_nothing_to_drop_is_left_as_it_is(reply: str) -> None:
    assert trim_spoken(reply) == reply


# --- through the graph -------------------------------------------------------------------------


@pytest.fixture
def flags(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


class _Scripted:
    def __init__(self, *replies: AIMessage) -> None:
        self.replies = list(replies)
        self.calls = 0

    def factory(self, tier: ModelTier, tools: list[Any]) -> Any:
        outer = self

        class _Model:
            async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
                outer.calls += 1
                return (
                    outer.replies.pop(0) if outer.replies else AIMessage(content="Anything else?")
                )

        return _Model()


async def _final(thread: list[Any], reply: str, name: str, *, calls: int = 1) -> AIMessage:
    model = _Scripted(AIMessage(content=reply))
    graph = build_graph(StubBackend(), checkpointer=InMemorySaver(), model_factory=model.factory)
    config = {"configurable": {PRINCIPAL_CONFIG_KEY: Principal(user_id="u1"), "thread_id": name}}
    result = await graph.ainvoke({"messages": thread}, config=config)
    final = result["messages"][-1]
    assert isinstance(final, AIMessage)
    assert model.calls == calls, "no model call is added but the shorten rewrites"
    return final


async def test_on_a_long_refusal_goes_out_trimmed(flags: pytest.MonkeyPatch) -> None:
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    final = await _final(
        [HumanMessage(content="Can you book a tattoo for my 15-year-old?")], TATTOO, "len-on"
    )
    assert final.content == trim_spoken(TATTOO)
    assert final.additional_kwargs[SPOKEN_MARK] is True


async def test_off_a_long_reply_goes_out_as_drafted(flags: pytest.MonkeyPatch) -> None:
    final = await _final(
        [HumanMessage(content="Can you book a tattoo for my 15-year-old?")], TATTOO, "len-off"
    )
    assert final.content == TATTOO
    assert SPOKEN_MARK not in final.additional_kwargs


async def test_on_the_words_of_a_turn_that_wrote_keep_every_report(
    flags: pytest.MonkeyPatch,
) -> None:
    """The reply after a write goes through the net too (golden CQ-02), but a sentence that may
    report the write is never dropped."""
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    call = {"name": "hold_create_booking", "args": {}, "id": "call_hold", "type": "tool_call"}
    thread = [
        HumanMessage(content="yes"),
        AIMessage(content="", tool_calls=[call]),
        ToolMessage(content="Booked.", name="hold_create_booking", tool_call_id="call_hold"),
    ]
    reply = (
        "You're all set for your haircut, and that's in the diary now as you asked for it. "
        "I've also added the reminder to buy flowers the day before, just as you wanted. "
        "Happy to help with anything else whenever you need."
    )
    # Still 31 words after the net: the shorten rewrite is asked (golden CQ-02), and its answer
    # here ("Anything else?") says nothing of what was done, so it is refused, retried once with
    # the reason (round 5, FX-11) and refused again.
    final = await _final(thread, reply, "len-wrote", calls=3)
    assert final.content == (
        "You're all set for your haircut, and that's in the diary now as you asked for it. "
        "I've also added the reminder to buy flowers the day before, just as you wanted."
    )


# --- a same-day reschedule says the day once ---------------------------------------------------

BRISBANE = ZoneInfo("Australia/Brisbane")


def _move(was: datetime, to: datetime) -> str:
    return _summarize(
        HoldAction.RESCHEDULE,
        zone="Australia/Brisbane",
        service="Men's Haircut",
        staff_name=None,
        start_at=to,
        booking_ref=None,
        preferred_from=None,
        preferred_until=None,
        business_name="Sharp and Co. Barbers",
        previous_start_at=was,
    )


def test_a_same_day_reschedule_says_the_day_once() -> None:
    said = _move(
        datetime(2026, 7, 20, 14, 30, tzinfo=BRISBANE),
        datetime(2026, 7, 20, 15, 0, tzinfo=BRISBANE),
    )
    assert said == (
        "Shall I move your Men's Haircut at Sharp and Co. Barbers on Monday the twentieth from "
        "half past two to three?"
    )


def test_a_same_day_reschedule_across_parts_of_the_day_keeps_both() -> None:
    said = _move(
        datetime(2026, 7, 20, 8, 0, tzinfo=BRISBANE), datetime(2026, 7, 20, 18, 0, tzinfo=BRISBANE)
    )
    assert said.endswith("on Monday the twentieth from eight in the morning to six in the evening?")


def test_a_reschedule_to_another_day_names_both_days() -> None:
    said = _move(
        datetime(2026, 7, 20, 14, 30, tzinfo=BRISBANE),
        datetime(2026, 7, 21, 15, 0, tzinfo=BRISBANE),
    )
    assert "from Monday the twentieth at half past two to Tuesday" in said
