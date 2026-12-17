"""#273: the caller-pick guard after the final review.

A guard that refuses a real caller is an outage, and one that waves a proposal through is a hole.
Both directions are covered: a day the caller named two messages ago does not refuse the day they
were then OFFERED, a day named in the same message still does, and a refused proposal is let
through again only when the caller has spoken since the refusal.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.caller_pick import (
    REFUSAL_PREFIX,
    repeats_refused_proposal,
    unpicked_fields,
)
from concierge.brain.graph import build_graph
from concierge.tools.backend import StubBackend

from .test_agent_ui_cards import NOW
from .test_caller_picks import (
    BEARD,
    MENS,
    SLOT_CALL,
    WEDNESDAY,
    ScriptedModel,
    _asked,
    _config,
    _held,
    _hold,
    _refusal,
)
from .test_caller_picks_real_callers import _at, _slots_at

# --- the day a caller named earlier is not the day they were offered -----------------------------


def _offered_wednesday(*, asked: str) -> list[Any]:
    return [
        HumanMessage(content=asked),
        *_asked(SLOT_CALL, _slots_at((9, 0), (10, 0), (14, 0))),
        AIMessage(content="Tuesday is full. Wednesday I have nine, ten or two."),
    ]


@pytest.mark.parametrize(
    "pick", ["10 then.", "Ten please.", "OK, 10 works", "tomorrow at 10", "the ten o'clock"]
)
def test_a_time_picked_from_the_day_that_was_offered_is_the_callers(pick: str) -> None:
    thread = [*_offered_wednesday(asked=f"A {MENS} on Tuesday?"), HumanMessage(content=pick)]

    assert unpicked_fields(_at(10), thread) == []


def test_a_day_named_in_the_same_message_as_the_time_still_wins() -> None:
    thread = [
        *_offered_wednesday(asked=f"A {MENS} on Tuesday?"),
        HumanMessage(content="Thursday at 10 then"),
    ]

    assert unpicked_fields(_at(10), thread) == ["time"], "Wednesday is not the Thursday they said"


def test_a_day_the_latest_read_did_not_offer_is_not_the_callers() -> None:
    """Ten fits, but the hold is for a Thursday nobody offered or named."""
    thursday = _hold(start_at=(WEDNESDAY.replace(hour=10) + timedelta(days=1)).isoformat())
    thread = [
        *_offered_wednesday(asked=f"A {MENS} on Tuesday?"),
        HumanMessage(content="10 then."),
    ]

    assert unpicked_fields(thursday, thread) == ["time"]


def test_with_no_availability_read_the_day_named_earlier_still_binds() -> None:
    thread = [
        HumanMessage(content=f"A {MENS} on Tuesday at ten?"),
        AIMessage(content="Let me look."),
        HumanMessage(content="ten"),
    ]

    assert unpicked_fields(_at(10), thread) == ["time"], "a Wednesday ten is not Tuesday's"


# --- a refusal is repeated through only after the caller has spoken ------------------------------


async def test_the_models_instant_reproposal_is_refused_again() -> None:
    """No caller words came between the refusal and the repeat: nothing was read or picked."""
    backend = StubBackend(now=NOW)
    held = _hold(service=MENS)
    again = {**held, "id": "call_hold_again"}
    model = ScriptedModel(
        [
            AIMessage(content="", tool_calls=[held]),
            AIMessage(content="", tool_calls=[again]),
            AIMessage(content="The options are on your screen."),
        ]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="book me something")], "pending_confirmation": None},
        config=_config("u1:instant-repeat"),
    )

    assert not _held(result) and backend._holds == {}
    assert _refusal(result, "call_hold_again").startswith(REFUSAL_PREFIX)


def _refused_thread(call: dict[str, Any]) -> list[Any]:
    return [
        HumanMessage(content="book me something"),
        AIMessage(content="", tool_calls=[call]),
        ToolMessage(
            content=f"{REFUSAL_PREFIX}service and time in this proposal...", tool_call_id=call["id"]
        ),
    ]


def test_a_repeat_is_let_through_once_the_caller_has_spoken() -> None:
    held = _hold(service=MENS)
    again = {**held, "id": "call_hold_again"}
    thread = _refused_thread(held)

    assert not repeats_refused_proposal(again, thread)
    assert repeats_refused_proposal(again, [*thread, HumanMessage(content="yes that one")])


def test_a_different_service_at_the_same_time_is_not_a_repeat() -> None:
    """The service is part of what was refused: the same time for another service is a new
    proposal and meets the guard afresh."""
    refused = _hold(service=MENS)
    other = {**_hold(service=BEARD), "id": "call_other"}
    thread = [*_refused_thread(refused), HumanMessage(content="yes that one")]

    assert repeats_refused_proposal(refused, thread)
    assert not repeats_refused_proposal(other, thread)
