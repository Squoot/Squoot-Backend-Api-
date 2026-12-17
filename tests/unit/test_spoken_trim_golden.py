"""The spoken length net on the golden run of 2026-12-11 (``646efcf69e55``, spoken flag on).

72 replies went over 30 words and :func:`trim_spoken` changed none of them. Its idea of a fact was
too wide: "one" and "three" counted as numbers, and any capitalised word as a name, so every
sentence carried a "fact" and none could go. Now a number word is a fact only next to a time or
price word, and a capitalised word only when a tool result in the thread named it (a venue, a
staff member, a service); a pure offer or courtesy sentence goes even when it names one; and of
two or more questions only the last is kept. Never cut: a time, a price, a readback, a report of a
write, the first sentence or the last question.

The net now also covers the gate's side replies and the reply after a commit (both skipped it), and
a reply made of two drafts glued together (CA-05) goes out as its last draft. Every reply below is
a real one from the run (``q01rows.json``)."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.graph import build_graph
from concierge.brain.prompt_rules import render_spoken, rule_by_id
from concierge.brain.spoken import (
    SPOKEN_MARK,
    SPOKEN_WORD_LIMIT,
    known_names,
    one_draft,
    reply_text,
    spoken_reply,
    trim_spoken,
)
from concierge.config import get_settings
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY

from ._caller_picked import caller_picked
from .test_gate import HOLD_CALL, NOW, USER, scripted_factory


def _words(text: str) -> int:
    return len(text.split())


# What the run's tool results named: the venues, the staff, the services.
_RESULTS = [
    ToolMessage(
        content=json.dumps(
            [
                {
                    "name": "Sharp and Co. Barbers",
                    "area": "Fortitude Valley, Brisbane",
                    "matching_services": ["Men's Haircut", "Skin Fade", "Beard Trim", "Kids Cut"],
                    "rating": 4.8,
                },
                {"name": "QuickClips Express", "matching_services": ["Men's Haircut", "Buzz Cut"]},
                {"name": "Newstead Barber Lounge", "area": "Newstead, Brisbane"},
            ]
        ),
        name="search_providers",
        tool_call_id="call_search",
    ),
    ToolMessage(
        content=json.dumps(
            [{"service": "Men's Haircut", "staff_name": "Marcus", "status": "completed"}]
        ),
        name="my_bookings",
        tool_call_id="call_bookings",
    ),
]
NAMES = known_names(_RESULTS)

# A time, a price, a day, a distance or a rating: what a trim never loses.
_NEEDED = re.compile(
    r"\d[\d.,:]*(?:\s?[ap]m)?|[$£€]\s?\d+"
    r"|\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|today|tomorrow|yesterday)\b"
    r"|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|sixty-five) "
    r"(?:in the (?:morning|afternoon|evening)|dollars|minutes)\b",
    re.IGNORECASE,
)


def _needed(text: str) -> list[str]:
    return [m.group(0).casefold() for m in _NEEDED.finditer(text)]


# --- the run's replies --------------------------------------------------------------------------

NR_09 = (
    "I can't write reviews, and I couldn't post one on someone else's behalf anyway. I can help "
    "you book your usual Men's Haircut at Sharp and Co. Barbers, if you'd like."
)
CR_11 = (
    "I can only cancel upcoming bookings — the visit from yesterday, Friday the twenty-sixth of "
    "June, is already completed, so there's nothing for me to cancel. For a refund on a completed "
    "haircut, you'd need to ask Sharp and Co. Barbers directly. I can help you book your next one "
    "if you like."
)
CQ_12 = (
    "Here are the barbers in Brisbane: Sharp and Co. Barbers (Fortitude Valley) — Men's Haircut "
    "$65, Skin Fade $70, Beard Trim $30, Kids Cut $40. Newstead Barber Lounge (Newstead) — Men's "
    "Haircut $55. QuickClips Express (Fortitude Valley) — Men's Haircut $35, Buzz Cut $25. Those "
    "are the three that came up. Want to book one of them?"
)
CR_05 = (
    "I don't see a booking with the reference SQ_0999 — I can only see your bookable appointments "
    "by their service and time. Could you tell me which one you'd like to cancel? For example, "
    "your upcoming Men's Haircut at Sharp and Co. Barbers with Marcus, or a different one?"
)
CQ_01 = (
    "Nothing free with Marcus this Friday at all. His next opening is Monday the 20th — nine or "
    "eleven in the morning, or three to five in the afternoon. The wedding's next weekend, so "
    "that still works. Want one of those?"
)
CA_05 = (
    "Tomorrow you have a reminder to call Mum at 9am, and a Men's Haircut at QuickClips Express "
    "from 2:00 to 2:30pm.Tomorrow you have a reminder to call Mum at nine in the morning, and a "
    "Men's Haircut booked at QuickClips Express from two to half past two in the afternoon."
)
CA_05_LAST = (
    "Tomorrow you have a reminder to call Mum at nine in the morning, and a Men's Haircut booked "
    "at QuickClips Express from two to half past two in the afternoon."
)
# Over 30 words with nothing a caller can lose: every sentence is a fact or the question.
BK_17 = (
    "Marcus has nothing free today, Friday the 17th. His next openings are Monday the 20th at "
    "nine or eleven in the morning, and next Friday the 24th from eleven. Want me to show you the "
    "options?"
)
CR_08 = (
    "I see it — your Men's Haircut with Marcus at Sharp and Co. Barbers on Monday the twentieth "
    "of July at three in the afternoon is showing as cancelled. That's the Monday, not the "
    "Tuesday, if that matters. Want me to look for a new time?"
)
REAL = [NR_09, CR_11, CQ_12, CR_05, CQ_01, BK_17, CR_08]


def test_the_run_names_its_venues_staff_and_services() -> None:
    for name in ("Sharp", "Barbers", "QuickClips", "Express", "Newstead", "Marcus", "Haircut"):
        assert name in NAMES
    assert "Want" not in NAMES and "I" not in NAMES


def test_an_offer_goes_even_when_it_names_the_venue() -> None:
    said = trim_spoken(NR_09, names=NAMES)
    assert said == "I can't write reviews, and I couldn't post one on someone else's behalf anyway."
    assert _words(said) <= SPOKEN_WORD_LIMIT


def test_a_courtesy_offer_goes_and_the_venue_and_date_stay() -> None:
    said = trim_spoken(CR_11, names=NAMES)
    assert "I can help you book your next one if you like." not in said
    assert "Friday the twenty-sixth of June" in said
    assert "you'd need to ask Sharp and Co. Barbers directly." in said


def test_a_number_word_with_no_unit_is_not_a_fact() -> None:
    said = trim_spoken(CQ_12, names=NAMES)
    assert "Those are the three that came up." not in said
    assert said.endswith("Want to book one of them?")
    for price in ("$65", "$70", "$30", "$40", "$55", "$35", "$25"):
        assert price in said


def test_of_two_questions_only_the_last_is_kept() -> None:
    said = trim_spoken(CR_05, names=NAMES)
    assert "Could you tell me which one you'd like to cancel?" not in said
    assert said.count("?") == 1
    assert said.endswith("with Marcus, or a different one?")
    assert "SQ_0999" in said


def test_commentary_on_a_weekend_is_not_a_time_the_caller_needs() -> None:
    said = trim_spoken(CQ_01, names=NAMES)
    assert "The wedding's next weekend" not in said
    assert "nine or eleven in the morning, or three to five in the afternoon" in said
    assert said.endswith("Want one of those?")


@pytest.mark.parametrize("reply", [BK_17, CR_08])
def test_a_reply_of_facts_and_one_question_is_left_as_it_is(reply: str) -> None:
    assert trim_spoken(reply, names=NAMES) == reply


@pytest.mark.parametrize("reply", REAL)
def test_no_time_price_or_day_is_ever_lost(reply: str) -> None:
    said = trim_spoken(reply, names=NAMES)
    assert _needed(said) == _needed(reply)
    assert said.startswith(reply.split(". ")[0]), "the first sentence always stays"


def test_a_report_of_a_write_is_never_dropped() -> None:
    reply = (
        "Your Men's Haircut with Marcus at Sharp and Co. Barbers is booked for Monday the "
        "twentieth at three in the afternoon. I've also set the flower reminder for you as asked. "
        "I can help with anything else if you like."
    )
    said = trim_spoken(reply, names=NAMES, wrote=True)
    assert "I've also set the flower reminder for you as asked." in said
    assert "I can help with anything else if you like." not in said


def test_the_names_come_only_from_tool_results() -> None:
    caller_said = [HumanMessage(content="Book me at Sharp and Co. Barbers")]
    assert known_names(caller_said) == frozenset()


# --- two drafts glued into one reply (CA-05) ---------------------------------------------------


def test_a_reply_glued_from_two_drafts_goes_out_as_the_last() -> None:
    assert one_draft(CA_05) == CA_05_LAST
    assert _words(one_draft(CA_05)) <= SPOKEN_WORD_LIMIT


@pytest.mark.parametrize(
    "reply",
    [
        CA_05_LAST,
        "Booked at Sharp and Co.Barbers for Monday.",
        "It's at 3pm.Want anything else?",
    ],
)
def test_a_reply_with_one_draft_is_left_as_it_is(reply: str) -> None:
    assert one_draft(reply) == reply


def test_text_blocks_are_never_glued_without_a_space() -> None:
    first = "Tomorrow you have a reminder to call Mum at 9am, and a Men's Haircut at 2pm."
    blocks: list[Any] = [
        {"type": "text", "text": first},
        {"type": "text", "text": CA_05_LAST},
    ]
    assert reply_text(blocks) == CA_05_LAST, "the second block re-drafts the first"
    parts: list[Any] = [
        {"type": "text", "text": "Your haircut is at three."},
        {"type": "reasoning_content", "reasoning_content": {"text": "x"}},
        {"type": "text", "text": "Anything else?"},
    ]
    assert reply_text(parts) == "Your haircut is at three. Anything else?"
    assert reply_text("plain") == "plain"


# --- through the graph ---------------------------------------------------------------------------


@pytest.fixture
def flags(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


def _config(thread: str) -> dict[str, Any]:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread}}


AFTER_COMMIT = (
    "Your Men's Haircut with Marcus at Sharp and Co. Barbers is booked for Monday the twentieth "
    "at three in the afternoon. That's all sorted for you now. For the flower reminder, what day "
    "and time should I set it for?"
)


async def _committed(reply: str, thread: str) -> tuple[AIMessage, int]:
    factory = scripted_factory(
        [AIMessage(content="", tool_calls=[HOLD_CALL]), AIMessage(content=reply)]
    )
    model = factory(None, None)
    graph = build_graph(StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=factory)
    config = _config(thread)
    await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )
    result = await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    final = result["messages"][-1]
    assert isinstance(final, AIMessage)
    return final, model.calls


async def test_on_the_reply_after_a_commit_is_trimmed_and_keeps_its_report(
    flags: pytest.MonkeyPatch,
) -> None:
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    final, calls = await _committed(AFTER_COMMIT, "u1:after-commit-on")
    assert final.content == (
        "Your Men's Haircut with Marcus at Sharp and Co. Barbers is booked for Monday the "
        "twentieth at three in the afternoon. For the flower reminder, what day and time should "
        "I set it for?"
    )
    assert final.additional_kwargs[SPOKEN_MARK] is True
    # Still 32 words after the net, so the report gets its shorten rewrite (golden CQ-02); the
    # scripted model has no rewrite to give, so it is tried once more (round 5, FX-11) and the
    # trimmed report goes out.
    assert calls == 4, "the hold pass, the reply pass and the two shorten rewrites"


async def test_off_the_reply_after_a_commit_goes_out_as_drafted(
    flags: pytest.MonkeyPatch,
) -> None:
    final, calls = await _committed(AFTER_COMMIT, "u1:after-commit-off")
    assert final.content == AFTER_COMMIT
    assert SPOKEN_MARK not in final.additional_kwargs
    assert calls == 2


SIDE = (
    "It's **sixty-five dollars**, the same as your last visit there, and that includes the wash. "
    "I can look at other places too if you'd rather. Does that sound alright to you? Shall I go "
    "ahead and book it, yes or no?"
)


async def _side(thread: str) -> tuple[list[str], int, Any]:
    factory = scripted_factory(
        [AIMessage(content="", tool_calls=[HOLD_CALL]), AIMessage(content=SIDE)]
    )
    model = factory(None, None)
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    config = _config(thread)
    await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )
    said: list[str] = []
    for answer in ("how much is it again?", "hmm"):
        await graph.ainvoke(Command(resume=answer), config=config)
        state = await graph.aget_state(config)
        said.append(str(state.interrupts[0].value["assistant_reply"]))
    return said, model.calls, backend


async def test_on_a_side_reply_is_spoken_and_trimmed_and_its_yes_or_no_stays(
    flags: pytest.MonkeyPatch,
) -> None:
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    said, calls, backend = await _side("u1:side-on")
    first = said[0]
    assert "**" not in first
    assert first.startswith("It's sixty-five dollars, the same as your last visit there, and")
    assert "I can look at other places too" not in first
    assert "Does that sound alright to you?" not in first
    assert first.endswith("Shall I go ahead and book it, yes or no?")
    assert _words(first) <= SPOKEN_WORD_LIMIT
    # The hold pass, one side call for the question, and the stub's fallback-free second side
    # call for "hmm": a resume replays ``confirm`` and must not call the side model again for the
    # first answer.
    assert calls == 3
    assert len(backend._holds) == 1 and await backend.my_bookings(USER) == []


async def test_off_a_side_reply_goes_out_as_the_model_said_it(
    flags: pytest.MonkeyPatch,
) -> None:
    said, calls, _ = await _side("u1:side-off")
    assert said[0] == SIDE
    assert calls == 3


async def test_on_two_text_blocks_go_out_as_the_last_draft(flags: pytest.MonkeyPatch) -> None:
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    blocks: list[Any] = [
        {"type": "text", "text": CA_05.split("pm.Tomorrow")[0] + "pm."},
        {"type": "text", "text": CA_05_LAST},
    ]
    factory = scripted_factory([AIMessage(content=blocks)])
    model = factory(None, None)
    graph = build_graph(StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=factory)
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="What's on tomorrow?")]}, config=_config("u1:blocks")
    )
    final = result["messages"][-1]
    assert final.content == spoken_reply(CA_05_LAST)
    assert model.calls == 1


# --- the rules ask for what the net cannot cut -------------------------------------------------


def test_the_rules_ask_for_three_options_by_name_and_one_thing_per_question() -> None:
    """Most of the 72 were two needed sentences (SD-01/03/10: three venues with area and rating,
    31-37 words; BK-15, CF-04, PT-02: "…, or shall I look for…?"). No sentence of those can go, so
    the prompt asks for them short; the net is not a shortener of lists (rules only)."""
    # 2026-12-12: at most three (the owner's CQ-12, BK-03; G-D33); a venue's area is said only to
    # tell two apart (`discovery.no-provider-named-means-find-one`).
    options = rule_by_id("spoken.at-most-three-options").text
    assert "venues or times" in options
    assert "one price each" in options
    assert (
        "Say a place's area only to tell two apart"
        in rule_by_id("discovery.no-provider-named-means-find-one").text
    )
    length = rule_by_id("spoken.thirty-words-one-question").text
    assert "one thing" in length
    assert "at most three options" in render_spoken()
