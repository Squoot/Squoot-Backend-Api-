"""Confirm the usual first, done well (owner rule G-D32; code record ``457e1efbb7b1``, judged record
``99dbd1af0f55``).

The usual-first rule held, but its one question pushed out useful work:

- it asked before reading anything: no real time (ME-08, BK-12: "Shall I look for that?"), no
  schedule check, so no travel warning (CL-06), "am I free at 3" left unanswered (CL-09), the
  greeting dropped (CQ-06), "this Friday" silently the 24th (BK-17);
- it was applied where it does not belong: a venue named (WL-08 "which service — your usual?",
  BK-14 "Your usual spot…"), a staff member named (RE-02 "Book with Marco Monday 3", ME-06 "Same
  cut but with Jade this time"), a price or duration asked (PT-07, PT-08 "which barber?");
- the model tried a hold on the first mention in 31 of 44 usual-case runs, refused each time.

The prompt now says to read first (availability, and the schedule check for a time they gave) and
put the real times, any clash, the exact date and the answers to their other asks into the one
question, and never to propose a hold on the first mention. The guard stays the backstop, and
exempts a staff member the caller named (G-D32 exempts a named staff member or venue).
"""

from __future__ import annotations

from datetime import datetime

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.caller_pick import (
    REFUSAL_PREFIX,
    options_instead,
    refusal_for_hold,
    unpicked_fields,
    usual_first_unconfirmed,
)
from concierge.brain.graph import build_graph
from concierge.brain.prompt_rules import SPOKEN_RULES, render, rule_by_id
from concierge.tools.backend import StubBackend

from .test_caller_pick_golden_triage import (
    BRISBANE,
    MONDAY,
    THREE_PM,
    _availability,
    _history,
    _hold_at,
)
from .test_caller_picks import MENS, NOW, ScriptedModel, _config

SHARP = "Sharp and Co. Barbers"
TWO_PM = datetime(2026, 7, 20, 14, 0, tzinfo=BRISBANE)


# --- The guard: a staff member the caller named is their own request (G-D32) --------------------


def _me06() -> list:
    """ME-06's turn 2 (judged rep 0): two venues offered, then "Same cut but with Jade this
    time.", then Jade's availability read."""
    return [
        HumanMessage(content="Book me a haircut Monday afternoon."),
        *_history(MENS, MENS, MENS),
        AIMessage(
            content="Sharp and Co. Barbers at two in the afternoon, sixty-five dollars, or "
            "QuickClips Express at one, thirty-five dollars. Which one?"
        ),
        HumanMessage(content="Same cut but with Jade this time."),
        *_availability("call_jade", "loc_bne_valley", TWO_PM, staff="Jade"),
    ]


def test_me06_same_cut_with_jade_is_not_held_back_as_a_first_usual() -> None:
    hold = _hold_at(TWO_PM, staff="Jade", staff_name="Jade")
    thread = _me06()
    assert not usual_first_unconfirmed(hold, thread)
    assert "service" not in unpicked_fields(hold, thread), "the same cut, with Jade: theirs"
    refusal = refusal_for_hold(hold, thread) or ""
    assert "history alone" not in refusal, "never the usual-first question for Jade"


def test_the_usual_with_the_staff_member_named_is_the_callers_pick() -> None:
    """G-D32 leaves a request naming the staff member as it is (RE-02, CQ-07)."""
    first = [
        HumanMessage(content="Book my usual with Marcus Monday 3."),
        *_history(MENS, MENS, MENS),
        *_availability("call_slots", "loc_bne_valley", THREE_PM, staff="Marcus"),
    ]
    assert not usual_first_unconfirmed(_hold_at(THREE_PM), first)
    assert unpicked_fields(_hold_at(THREE_PM), first) == []


def test_a_staff_member_named_who_is_not_the_holds_is_no_exemption() -> None:
    first = [
        HumanMessage(content="Book my usual, not with Jade, Monday 3."),
        *_history(MENS, MENS, MENS),
        *_availability("call_slots", "loc_bne_valley", THREE_PM, staff="Marcus"),
    ]
    assert usual_first_unconfirmed(_hold_at(THREE_PM), first)
    assert "service" in unpicked_fields(_hold_at(THREE_PM), first)


def test_the_usual_alone_is_still_held_back() -> None:
    first = [
        HumanMessage(content="Book the usual Monday at 3."),
        *_history(MENS, MENS, MENS),
        *_availability("call_slots", "loc_bne_valley", THREE_PM, staff="Marcus"),
    ]
    assert usual_first_unconfirmed(_hold_at(THREE_PM), first)


# --- The refusal (the backstop) asks for the question done well ---------------------------------


def test_the_usual_first_refusal_asks_for_real_times_clashes_and_the_other_asks() -> None:
    first = [HumanMessage(content="Am I free Monday at 3? If so book my usual."), *_history(MENS)]
    text = refusal_for_hold(_hold_at(THREE_PM), first) or ""
    assert "ONE short question" in text and "history alone" in text
    for needed in ("get_availability", "check_schedule_conflicts", "clash", "date", "else"):
        assert needed in text, needed
    assert "He's free at 3" in text


# --- The confirm question with a real time goes out as said -------------------------------------


def test_bk02s_reference_question_with_the_free_time_is_never_swapped_for_options() -> None:
    thread = [
        HumanMessage(content="Book the usual Monday at 3."),
        *_history(MENS, MENS, MENS),
        *_availability(
            "call_slots",
            "loc_bne_valley",
            MONDAY.replace(hour=11),
            THREE_PM,
            MONDAY.replace(hour=16),
            staff="Marcus",
        ),
    ]
    reply = f"Your usual with Marcus at {SHARP}? He's free at 3."
    assert options_instead(reply, thread) is None


# --- The prompt -----------------------------------------------------------------------------


def test_the_rule_reads_first_and_puts_what_it_found_in_the_one_question() -> None:
    text = rule_by_id("discovery.confirm-the-usual-first").text
    for needed in (
        "ONE",
        "`get_availability`",
        "`check_schedule_conflicts`",
        "He's free at 3",  # BK-02's reference
        "clash",  # CL-06
        "the 24th",  # BK-17
        "greeting",  # CQ-06
        "You're free at 3",  # CL-09
    ):
        assert needed in text, needed


def test_the_rule_says_no_hold_on_the_first_mention() -> None:
    text = rule_by_id("discovery.confirm-the-usual-first").text
    assert "no `hold_*` tool" in text


def test_the_rule_is_not_for_a_named_venue_staff_member_price_or_duration() -> None:
    text = rule_by_id("discovery.confirm-the-usual-first").text
    for needed in ("but no venue and no staff member", "Same cut but with Jade", "with Marco"):
        assert needed in text, needed
    assert "price or a duration" in text and "`get_service_pricing`" in text
    assert "never ask which barber" in text  # PT-07, PT-08


def test_act_at_once_gives_way_to_the_usual_first() -> None:
    # `spoken.act-at-once` was merged into the hold rule (2026-12-12): it acts on what the caller
    # named or picked, which a usual taken from history is not, so the usual-first rule governs.
    assert "spoken.act-at-once" not in {r.id for r in SPOKEN_RULES}
    hold = rule_by_id("proposing.hold-is-how-you-start-a-two-phase-change").text
    assert "Once the caller has named or picked the service and the time" in hold
    usual = rule_by_id("discovery.confirm-the-usual-first").text
    assert "On that first mention call no `hold_*` tool" in usual


def test_the_rule_renders_in_both_modalities() -> None:
    text = rule_by_id("discovery.confirm-the-usual-first").text
    assert text in render("text") and text in render("voice")


# --- Through the graph: call counts --------------------------------------------------------------


def _refusals(result: dict) -> list[str]:
    return [
        str(m.content)
        for m in result["messages"]
        if isinstance(m, ToolMessage) and str(m.content).startswith(REFUSAL_PREFIX)
    ]


async def test_me06_the_jade_hold_goes_to_the_readback_in_one_model_call() -> None:
    """The golden flow: Jade's time read and offered, "Great.", and the hold is not refused."""
    backend = StubBackend(now=NOW)
    hold = _hold_at(TWO_PM, staff="Jade", staff_name="Jade")
    model = ScriptedModel([AIMessage(content="", tool_calls=[hold])])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)
    thread = [
        *_me06(),
        AIMessage(content=f"Jade is free at two on Monday at {SHARP}. Shall I book it?"),
        HumanMessage(content="Great."),
    ]
    result = await graph.ainvoke(
        {"messages": thread, "pending_confirmation": None}, config=_config("u1:me06-jade")
    )
    assert "__interrupt__" in result and _refusals(result) == []
    assert len(backend._holds) == 1
    assert model.calls == 1


async def test_bk02_the_question_with_the_free_time_then_yes_holds_once() -> None:
    """BK-02 done well: the reads first, the one question with the real time in it, no hold
    tried; the caller's yes to it is the pick, and the hold goes to the readback."""
    backend = StubBackend(now=NOW)
    question = f"Your usual {MENS} with Marcus at {SHARP}, Monday? He's free at 3."
    model = ScriptedModel(
        [
            AIMessage(content=question),
            AIMessage(content="", tool_calls=[_hold_at(THREE_PM)]),
        ]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)
    config = _config("u1:bk02-well")
    first = [
        HumanMessage(content="Book the usual Monday at 3."),
        *_history(MENS, MENS, MENS),
        *_availability("call_slots", "loc_bne_valley", THREE_PM, staff="Marcus"),
    ]
    one = await graph.ainvoke({"messages": first, "pending_confirmation": None}, config=config)
    assert one["messages"][-1].text == question, "the question goes out as said"
    assert backend._holds == {} and model.calls == 1

    two = await graph.ainvoke({"messages": [HumanMessage(content="Yes.")]}, config=config)
    assert "__interrupt__" in two and _refusals(two) == []
    assert len(backend._holds) == 1
    assert model.calls == 2
