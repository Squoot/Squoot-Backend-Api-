"""CR-09 "Leave it then." (golden round 4, ``a67790e``): a reply saying the caller's own booking
stays is a report, never an offer to book.

"Move my Monday haircut to Tuesday" found Tuesday full and offered Wednesday at three or Friday.
The caller said "Leave it then." and the model answered "No problem, your Monday 3pm with Marcus
stays as it is." The caller-pick check (FR-031) read "3pm" as one free time of several, put to
the caller as the plan ("…as it is." matched an offer to book), and swapped the reply for "Which
time suits you: Monday at nine, eleven or three?". A time that is the start of a booking the
caller already has (``my_bookings``), on its day, is that booking, not a choice made for them.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.caller_pick import OPTIONS_INSTEAD_MARK, options_instead
from concierge.brain.graph import build_graph
from concierge.tools.backend import StubBackend

from .test_caller_pick_golden_triage import MONDAY, SHARP, _slot
from .test_caller_picks import MENS, NOW, ScriptedModel, _config

THREE_PM = MONDAY.replace(hour=15)
WEDNESDAY = MONDAY + timedelta(days=2)
FRIDAY = MONDAY + timedelta(days=4)
STAYS = "No problem, your Monday 3pm with Marcus stays as it is."


def _call(name: str, call_id: str, **args: Any) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def _thread(*, status: str = "confirmed") -> list[Any]:
    booking = {
        "booking_ref": "h_ref_monday",
        "business_id": "biz_salon_1",
        "business_name": SHARP,
        "location_id": "loc_bne_valley",
        "service": MENS,
        "staff_name": "Marcus",
        "start_at": THREE_PM.isoformat(),
        "end_at": (THREE_PM + timedelta(minutes=45)).isoformat(),
        "status": status,
        "timezone": "Australia/Brisbane",
    }
    days: list[tuple[datetime, list[int]]] = [
        (MONDAY, [9, 11, 15]),
        (WEDNESDAY, [15]),
        (FRIDAY, [11, 15]),
    ]
    availability = {
        "timezone": "Australia/Brisbane",
        "location_id": "loc_bne_valley",
        "days": [
            {
                "day": f"{day:%A} {day:%Y-%m-%d}",
                "slots": [_slot(day.replace(hour=h), "Marcus") for h in hours],
            }
            for day, hours in days
        ],
    }
    return [
        HumanMessage(content="Move my Monday haircut to Tuesday."),
        _call("my_bookings", "c_mine"),
        ToolMessage(content=json.dumps([booking]), name="my_bookings", tool_call_id="c_mine"),
        _call("get_availability", "c_slots", business_id="biz_salon_1", service=MENS),
        ToolMessage(
            content=json.dumps(availability), name="get_availability", tool_call_id="c_slots"
        ),
        AIMessage(
            content="Tuesday has nothing free with Marcus. The closest are Wednesday at three, "
            "or Friday at eleven or three. Which would you like?"
        ),
        HumanMessage(content="Leave it then."),
    ]


def test_cr09_the_booking_staying_is_not_swapped_for_the_options() -> None:
    assert options_instead(STAYS, _thread()) is None
    assert options_instead("Okay, Monday at three stays.", _thread()) is None


def test_a_single_time_put_as_the_plan_on_another_day_is_still_swapped() -> None:
    """Positive control: the same clock, on a day the caller has no booking, is a pick made for
    them, and the options go out in its place as before."""
    instead = options_instead("How about Friday at 3pm for you?", _thread())
    assert instead is not None and instead.kind == "time"


def test_a_cancelled_booking_at_that_time_is_no_report() -> None:
    instead = options_instead("How about Monday at 3pm for you?", _thread(status="cancelled"))
    assert instead is not None and instead.kind == "time"


async def test_cr09_through_the_graph_the_reply_goes_out_as_said_in_one_call() -> None:
    model = ScriptedModel([AIMessage(content=STAYS)])
    graph = build_graph(
        StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=lambda t, x: model
    )
    result = await graph.ainvoke(
        {"messages": _thread(), "pending_confirmation": None}, config=_config("u1:cr09")
    )
    final = result["messages"][-1]
    assert final.text == STAYS
    assert OPTIONS_INSTEAD_MARK not in final.additional_kwargs
    assert model.calls == 1
