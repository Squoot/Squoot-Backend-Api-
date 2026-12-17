"""FX-24 round-8 follow-up: closed/booked-out/hours replies kept (BK-14, PT-04) and
slot_taken fires even without _OFFER_TO_BOOK (BK-04).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from concierge.brain.caller_pick import options_instead
from concierge.tools.refusals import SLOT_TAKEN_PHRASE

AEST = timezone(timedelta(hours=10))
MONDAY = datetime(2026, 7, 20, 0, 0, tzinfo=AEST)


def _avail(call_id: str, *starts: datetime, staff: str = "Marcus") -> list[Any]:
    call = {
        "id": call_id,
        "name": "get_availability",
        "args": {
            "business_id": "biz_salon_1",
            "location_id": "loc_bne_valley",
            "service": "Men's Haircut",
            "staff_name": staff,
        },
        "type": "tool_call",
    }
    body: Any
    if not starts:
        body = []
    else:
        by_day: dict[str, list[dict[str, Any]]] = {}
        for start in starts:
            by_day.setdefault(start.date().isoformat(), []).append(
                {
                    "start_at": start.isoformat(),
                    "end_at": (start + timedelta(minutes=45)).isoformat(),
                    "location_id": "loc_bne_valley",
                    "staff_name": staff,
                }
            )
        body = {
            "timezone": "Australia/Brisbane",
            "location_id": "loc_bne_valley",
            "days": [{"day": day, "slots": slots} for day, slots in by_day.items()],
        }
    return [
        AIMessage(content="", tool_calls=[call]),
        ToolMessage(content=json.dumps(body), name="get_availability", tool_call_id=call_id),
    ]


# --- Item 1: closed / booked-out / opening-hours replies are kept (BK-14, PT-04) -----------------


@pytest.mark.parametrize(
    "reply",
    [
        "Sharp and Co. is closed tomorrow, Sunday. Marcus is free Monday at nine, eleven or three. Which suits?",
        "They are closed on Sundays, so how about Monday at nine?",
        "Saturday is fully booked, though Monday at nine is free — would that work?",
        "They're booked out on Sunday, so how about Monday at eleven?",
        "Sharp and Co. is open nine to six Monday to Saturday — Monday at nine is free if you want it.",
        "Opening hours are 9am to 6pm; Monday at nine is free.",
        "Their hours are nine to six, and Monday at eleven is available.",
    ],
)
def test_closed_booked_out_or_opening_hours_reply_is_never_replaced(reply: str) -> None:
    thread = [
        HumanMessage(content="Can I book with Marcus on Sunday?"),
        *_avail(
            "c_av",
            MONDAY.replace(hour=9),
            MONDAY.replace(hour=11),
            MONDAY.replace(hour=15),
        ),
    ]
    assert options_instead(reply, thread) is None


def test_ordinary_single_slot_offer_still_replaced() -> None:
    thread = [
        HumanMessage(content="Book me with Marcus on Monday."),
        *_avail(
            "c_av",
            MONDAY.replace(hour=9),
            MONDAY.replace(hour=11),
            MONDAY.replace(hour=15),
        ),
    ]
    result = options_instead("Monday at nine is free — shall I book that for you?", thread)
    assert result is not None
    assert result.kind == "time"


# --- Item 2: slot_taken fires even without _OFFER_TO_BOOK (BK-04) --------------------------------


def _slot_taken_thread() -> list[Any]:
    taken = MONDAY.replace(hour=15)
    return [
        HumanMessage(content="Book Marcus on Monday at 3pm."),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "c_hold",
                    "name": "hold_create_booking",
                    "args": {
                        "business_id": "biz_salon_1",
                        "location_id": "loc_bne_valley",
                        "service": "Men's Haircut",
                        "staff_name": "Marcus",
                        "start_at": taken.isoformat(),
                    },
                    "type": "tool_call",
                }
            ],
        ),
        HumanMessage(content="[Taps Confirm]"),
        ToolMessage(
            content=f"Nothing was booked. The reason: that time was {SLOT_TAKEN_PHRASE}.",
            tool_call_id="c_hold",
        ),
        *_avail(
            "c_av2",
            MONDAY.replace(hour=11),
            MONDAY.replace(hour=14),
            MONDAY.replace(hour=16),
        ),
    ]


@pytest.mark.parametrize(
    "reply",
    [
        "Marcus has Monday at 11am.",
        "Next slot on Monday: 11am.",
        "Monday at 11am?",
    ],
)
def test_bk04_slot_taken_fires_without_offer_to_book(reply: str) -> None:
    result = options_instead(reply, _slot_taken_thread())
    assert result is not None
    assert result.kind == "time"
    assert "was just taken" in result.sentence
    assert "3pm" in result.sentence.casefold() or "three" in result.sentence.casefold()


def test_without_slot_taken_non_offer_reply_is_still_kept() -> None:
    thread = [
        HumanMessage(content="What times does Marcus have on Monday?"),
        *_avail(
            "c_av",
            MONDAY.replace(hour=11),
            MONDAY.replace(hour=14),
            MONDAY.replace(hour=16),
        ),
    ]
    assert options_instead("Marcus has Monday at 11am.", thread) is None
