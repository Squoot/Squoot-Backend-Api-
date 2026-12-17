"""Casual yeses at the gate, from the 2026-12-11 golden run (CF-06, "casual_yes_variants_accepted").

Asked "Shall I book you in for a Men's Haircut with Marcus at Sharp and Co. Barbers on Monday the
twentieth at three in the afternoon, sixty-five Australian dollars?", the caller said "Yep, go for
it." three times out of three and nothing was booked: "for" was not a word allowed after a leading
yes, so the answer read as a qualified yes (``qualified_tail``) and the side reply then said
"Got it — I'll book your Men's Haircut…" with no commit behind it.

Common casual yeses now count. A qualified yes still does not ("yes, but…", "yes wait", "maybe",
"hmm"), and a side reply that says it will book, while nothing has, is caught like one that says it
has booked.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.graph import (
    Confirmation,
    _claims_completion,
    build_graph,
    classify_with_reason,
    is_explicit_consent,
)
from concierge.tools.backend import StubBackend

from ._caller_picked import caller_picked
from .test_gate import HOLD_CALL, NOW, USER, ScriptedModel, _config


@pytest.mark.parametrize(
    "answer",
    [
        "Yep, go for it.",  # CF-06, verbatim, all three reps
        "Go for it.",
        "Go for it",
        "Sure, go for it.",
        "Yeah go for it",
        "Do it.",
        "Book it.",
        "Sounds good.",
        "Perfect.",
        "Lock it in.",
        "Yeah, lock it in.",
        "Yes please.",
        "Yes please, lock it in.",
        "Perfect, lock it in.",
        "Sounds good, go for it.",
    ],
)
def test_a_common_casual_yes_is_a_yes(answer: str) -> None:
    assert classify_with_reason(answer)[0] is Confirmation.YES


@pytest.mark.parametrize(
    "answer",
    [
        "Yes, but…",
        "Yes, but wait.",
        "Yes wait",
        "Maybe.",
        "Hmm.",
        "Yep, go for it, but at ten.",
        "Go for the earlier one.",
        "Yes for Tuesday.",
    ],
)
def test_a_qualified_or_hesitant_yes_stays_unclear(answer: str) -> None:
    assert classify_with_reason(answer)[0] is Confirmation.UNCLEAR


def test_go_for_it_and_lock_it_in_are_instructions_to_act() -> None:
    """Consent to the question on screen even over a barge-in, as "book it" is."""
    assert is_explicit_consent("Yep, go for it.")
    assert is_explicit_consent("Lock it in.")
    assert not is_explicit_consent("Yep.")


async def test_cf06_yep_go_for_it_commits_through_the_real_graph() -> None:
    """CF-06: the hold, its readback, then "Yep, go for it." commits with no side reply."""
    model = ScriptedModel(
        [
            AIMessage(content="", tool_calls=[HOLD_CALL]),
            AIMessage(content="Booked."),
        ]
    )
    backend = StubBackend(now=NOW)
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    config = _config("u1:cf06-casual")

    first = await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )
    assert "__interrupt__" in first
    assert await backend.my_bookings(USER) == []

    result = await graph.ainvoke(Command(resume="Yep, go for it."), config=config)

    assert "__interrupt__" not in result, "a casual yes is not re-asked"
    assert len(await backend.my_bookings(USER)) == 1
    # The hold pass and the reply after the commit: no side reply asking again.
    assert model.calls == 2


@pytest.mark.parametrize(
    "answer", ["Yes, but wait.", "Lock it in for Tuesday.", "Go for it on Tuesday."]
)
async def test_a_qualified_yes_still_commits_nothing_through_the_real_graph(answer: str) -> None:
    """ "Lock it in for Tuesday." reads as consent to the classifier, which cannot see the day;
    the gate's change-of-course check releases it instead, so nothing is booked."""
    model = ScriptedModel([AIMessage(content="", tool_calls=[HOLD_CALL])])
    backend = StubBackend(now=NOW)
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    config = _config("u1:cf06-wait")
    await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )

    await graph.ainvoke(Command(resume=answer), config=config)

    assert await backend.my_bookings(USER) == []


@pytest.mark.parametrize(
    "reply",
    [
        # CF-06's three side replies, verbatim: each claimed a booking no commit made.
        "Got it — I'll book your Men's Haircut with Marcus at three on Monday the twentieth.",
        "Great — I'll book you in.",
        "Got it, booking that now.",
        "Got it — I’ll book that for you.",
        "Okay, booking you in for three.",
        "I will book it now.",
    ],
)
def test_a_side_reply_saying_it_will_book_is_a_completion_claim(reply: str) -> None:
    assert _claims_completion(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "I'll book it as soon as you say yes.",
        "Once you confirm, I'll book it.",
        "I can book that for you — yes or no?",
        "Shall I go ahead and book it?",
        "Want me to book it?",
    ],
)
def test_a_pending_or_conditional_offer_to_book_is_not_a_claim(reply: str) -> None:
    assert not _claims_completion(reply)


async def test_cf06_a_side_reply_promising_a_booking_is_replaced_through_the_real_graph() -> None:
    """The side reply CF-06 heard, mid-gate, never reaches the caller: the gate asks again."""
    model = ScriptedModel(
        [
            AIMessage(content="", tool_calls=[HOLD_CALL]),
            AIMessage(content="Great — I'll book you in."),
        ]
    )
    backend = StubBackend(now=NOW)
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    config = _config("u1:cf06-side")
    await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )

    result = await graph.ainvoke(Command(resume="how much was it again?"), config=config)

    assert "__interrupt__" in result
    assert "I'll book you in" not in str(result["__interrupt__"])
    assert model.calls == 2, "the side reply was asked for, then dropped"
    assert await backend.my_bookings(USER) == []
