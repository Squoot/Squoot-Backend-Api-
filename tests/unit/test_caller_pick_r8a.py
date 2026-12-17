"""FX-23 round-8 caller_pick tests (CQ-09, CQ-14).

Covers round-7 triage §3 regressions:
- CQ-09: search_providers populates _search_menus without get_service_pricing;
  "Just the cut." after a search-only single-time offer accepts service + start.
- CQ-14: bare hour words in a time list ("Half past twelve, one, or three?") count as
  clocks when the hour matches a read slot, while "one" as a count stays ignored.
- CQ-14: a plain go-along ("Yeah the usual, Friday, like I said.") to a single-time usual
  offer counts as the pick, while "yes, but..." and conflicting answers still do not.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from concierge.brain.caller_pick import options_instead, unpicked_fields

AEST = timezone(timedelta(hours=10))
MONDAY_0900 = datetime(2026, 7, 20, 9, 0, tzinfo=AEST)
MONDAY_1100 = datetime(2026, 7, 20, 11, 0, tzinfo=AEST)
MONDAY_1500 = datetime(2026, 7, 20, 15, 0, tzinfo=AEST)
FRIDAY_1100 = datetime(2026, 7, 24, 11, 0, tzinfo=AEST)
FRIDAY_1145 = datetime(2026, 7, 24, 11, 45, tzinfo=AEST)
FRIDAY_1230 = datetime(2026, 7, 24, 12, 30, tzinfo=AEST)
FRIDAY_1300 = datetime(2026, 7, 24, 13, 0, tzinfo=AEST)
FRIDAY_1500 = datetime(2026, 7, 24, 15, 0, tzinfo=AEST)


def _my_bookings(call_id: str, rows: list[dict[str, Any]]) -> list[Any]:
    return [
        AIMessage(
            content="",
            tool_calls=[{"id": call_id, "name": "my_bookings", "args": {"include_past": True}}],
        ),
        ToolMessage(
            content=json.dumps(rows),
            tool_call_id=call_id,
            name="my_bookings",
        ),
    ]


def _search_providers(call_id: str, rows: list[dict[str, Any]]) -> list[Any]:
    return [
        AIMessage(
            content="",
            tool_calls=[{"id": call_id, "name": "search_providers", "args": {}}],
        ),
        ToolMessage(
            content=json.dumps(rows),
            tool_call_id=call_id,
            name="search_providers",
        ),
    ]


def _availability(
    call_id: str,
    business_id: str,
    location_id: str,
    *starts: datetime,
    staff: str = "Jade",
    service: str | None = None,
) -> list[Any]:
    args: dict[str, Any] = {"business_id": business_id, "location_id": location_id}
    if service is not None:
        args["service"] = service
    return [
        AIMessage(
            content="",
            tool_calls=[{"id": call_id, "name": "get_availability", "args": args}],
        ),
        ToolMessage(
            content=json.dumps(
                {
                    "location_id": location_id,
                    "days": [
                        {
                            "date": start.date().isoformat(),
                            "slots": [
                                {
                                    "start_at": start.isoformat(),
                                    "location_id": location_id,
                                    "staff_name": staff,
                                }
                            ],
                        }
                        for start in starts
                    ],
                }
            ),
            tool_call_id=call_id,
            name="get_availability",
        ),
    ]


def _hold(
    *,
    business_id: str,
    location_id: str,
    service: str,
    start: datetime,
    staff_name: str = "Jade",
) -> dict[str, Any]:
    return {
        "id": "call_hold",
        "name": "hold_create_booking",
        "args": {
            "business_id": business_id,
            "location_id": location_id,
            "service": service,
            "start_at": start.isoformat(),
            "staff_name": staff_name,
        },
    }


# --- Item 1 (CQ-09): search_providers menus in "Just the ..." answers ----------------------------


def test_cq09_just_the_cut_accepts_service_and_time_from_search_menus() -> None:
    """CQ-09: agent skipped get_service_pricing because search_providers returned
    matching_services; caller answers 'Just the cut.' to a one-time offer."""
    thread: list[Any] = [
        HumanMessage(content="Book me a haircut with Jade at Sharp and Co. on Friday."),
        *_search_providers(
            "call_search",
            [
                {
                    "business_id": "biz_sharp",
                    "location_id": "loc_sharp",
                    "name": "Sharp and Co.",
                    "matching_services": ["Men's Haircut", "Beard Trim"],
                }
            ],
        ),
        *_availability(
            "call_avail",
            "biz_sharp",
            "loc_sharp",
            FRIDAY_1230,
            staff="Jade",
            service="Men's Haircut",
        ),
        AIMessage(
            content=(
                "Jade is free Friday the 24th at half past twelve for your Men's Haircut, "
                "65 Australian dollars. Sharp and Co. also does beard trims, 30 Australian "
                "dollars. Would you like half past twelve?"
            )
        ),
        HumanMessage(content="Just the cut."),
    ]
    call = _hold(
        business_id="biz_sharp",
        location_id="loc_sharp",
        service="Men's Haircut",
        start=FRIDAY_1230,
        staff_name="Jade",
    )
    assert unpicked_fields(call, thread) == []


def test_cq09_just_the_cut_does_not_pick_time_when_multiple_times_offered() -> None:
    """When two times were offered alongside two search services, 'Just the cut.' picks
    the service from search menus but still requires a time pick."""
    thread: list[Any] = [
        HumanMessage(content="Book me a haircut with Jade at Sharp and Co. on Friday."),
        *_search_providers(
            "call_search",
            [
                {
                    "business_id": "biz_sharp",
                    "location_id": "loc_sharp",
                    "name": "Sharp and Co.",
                    "matching_services": ["Men's Haircut", "Beard Trim"],
                }
            ],
        ),
        *_availability(
            "call_avail",
            "biz_sharp",
            "loc_sharp",
            FRIDAY_1230,
            FRIDAY_1500,
            staff="Jade",
            service="Men's Haircut",
        ),
        AIMessage(
            content=(
                "Jade is free Friday at half past twelve or 3pm for your Men's Haircut. "
                "Sharp and Co. also does beard trims."
            )
        ),
        HumanMessage(content="Just the cut."),
    ]
    call = _hold(
        business_id="biz_sharp",
        location_id="loc_sharp",
        service="Men's Haircut",
        start=FRIDAY_1230,
        staff_name="Jade",
    )
    assert unpicked_fields(call, thread) == ["time"]


def test_cq09_just_the_ambiguous_word_does_not_accept_start() -> None:
    """If the 'just the X' noun matches more than one service in search menus, the single
    offered time is not accepted."""
    thread: list[Any] = [
        HumanMessage(content="Book me a trim with Jade at Sharp and Co. on Friday."),
        *_search_providers(
            "call_search",
            [
                {
                    "business_id": "biz_sharp",
                    "location_id": "loc_sharp",
                    "name": "Sharp and Co.",
                    "matching_services": ["Beard Trim", "Neck Trim"],
                }
            ],
        ),
        *_availability(
            "call_avail",
            "biz_sharp",
            "loc_sharp",
            FRIDAY_1230,
            staff="Jade",
        ),
        AIMessage(
            content=(
                "Jade is free Friday at half past twelve for a Beard Trim or Neck Trim. "
                "Would you like half past twelve?"
            )
        ),
        HumanMessage(content="Just the trim."),
    ]
    call = _hold(
        business_id="biz_sharp",
        location_id="loc_sharp",
        service="Beard Trim",
        start=FRIDAY_1230,
        staff_name="Jade",
    )
    assert "time" in unpicked_fields(call, thread)


# --- Item 2 (CQ-14): bare hours in a time list count as clocks when matching read slots ----------


def _cq14_history() -> list[Any]:
    return _my_bookings(
        "call_hist",
        [
            {
                "business_id": "biz_sharp",
                "business_name": "Sharp and Co.",
                "service": "Men's Haircut",
                "staff_name": "Marcus",
                "status": "completed",
                "start_at": "2026-06-20T12:00:00+10:00",
            }
        ],
    )


def test_cq14_whichever_earlier_picks_1230_from_bare_hour_list() -> None:
    """CQ-14 r1/r2: availability has 11:00, 11:45, 12:30, 13:00, 15:00; reply offers
    'Half past twelve, one, or three?'. 'Whichever's earlier.' picks 12:30 (not 11:00)."""
    thread: list[Any] = [
        HumanMessage(
            content="I want my usual haircut, the usual, you know, the usual one, at my place, Friday."
        ),
        *_cq14_history(),
        *_availability(
            "call_avail",
            "biz_sharp",
            "loc_sharp",
            FRIDAY_1100,
            FRIDAY_1145,
            FRIDAY_1230,
            FRIDAY_1300,
            FRIDAY_1500,
            staff="Marcus",
            service="Men's Haircut",
        ),
        AIMessage(
            content=(
                "Your usual Men's Haircut with Marcus at Sharp and Co. next Friday, the 24th? "
                "He's free at half past twelve, one, or three."
            )
        ),
        HumanMessage(content="Yeah the usual, Friday, like I said."),
        AIMessage(content="Half past twelve, one, or three?"),
        HumanMessage(content="Whichever's earlier."),
    ]
    call_1230 = _hold(
        business_id="biz_sharp",
        location_id="loc_sharp",
        service="Men's Haircut",
        start=FRIDAY_1230,
        staff_name="Marcus",
    )
    assert unpicked_fields(call_1230, thread) == []

    call_1100 = _hold(
        business_id="biz_sharp",
        location_id="loc_sharp",
        service="Men's Haircut",
        start=FRIDAY_1100,
        staff_name="Marcus",
    )
    assert unpicked_fields(call_1100, thread) == ["time"]


def test_cq14_whichever_later_picks_1500_from_bare_hour_list() -> None:
    """'Whichever's later.' after 'Half past twelve, one, or three?' picks 15:00."""
    thread: list[Any] = [
        HumanMessage(content="Book my usual haircut on Friday."),
        *_cq14_history(),
        *_availability(
            "call_avail",
            "biz_sharp",
            "loc_sharp",
            FRIDAY_1100,
            FRIDAY_1230,
            FRIDAY_1300,
            FRIDAY_1500,
            staff="Marcus",
            service="Men's Haircut",
        ),
        AIMessage(content="Half past twelve, one, or three?"),
        HumanMessage(content="Whichever's later."),
    ]
    call_1500 = _hold(
        business_id="biz_sharp",
        location_id="loc_sharp",
        service="Men's Haircut",
        start=FRIDAY_1500,
        staff_name="Marcus",
    )
    assert unpicked_fields(call_1500, thread) == []


def test_cq14_bare_hour_list_without_explicit_clock_anchor() -> None:
    """A reply listing only bare hour words ('Eleven, one, or three?') matches read slots."""
    thread: list[Any] = [
        HumanMessage(content="Book my usual haircut on Friday."),
        *_cq14_history(),
        *_availability(
            "call_avail",
            "biz_sharp",
            "loc_sharp",
            FRIDAY_1100,
            FRIDAY_1230,
            FRIDAY_1300,
            FRIDAY_1500,
            staff="Marcus",
            service="Men's Haircut",
        ),
        AIMessage(content="Eleven, one, or three?"),
        HumanMessage(content="Whichever's earlier."),
    ]
    call_1100 = _hold(
        business_id="biz_sharp",
        location_id="loc_sharp",
        service="Men's Haircut",
        start=FRIDAY_1100,
        staff_name="Marcus",
    )
    assert unpicked_fields(call_1100, thread) == []


def test_cq14_bare_hour_before_explicit_clock_in_list() -> None:
    """A bare hour before an explicit clock ('Eleven, half past twelve, or three?') counts."""
    thread: list[Any] = [
        HumanMessage(content="Book my usual haircut on Friday."),
        *_cq14_history(),
        *_availability(
            "call_avail",
            "biz_sharp",
            "loc_sharp",
            FRIDAY_1100,
            FRIDAY_1230,
            FRIDAY_1300,
            FRIDAY_1500,
            staff="Marcus",
            service="Men's Haircut",
        ),
        AIMessage(content="Eleven, half past twelve, or three?"),
        HumanMessage(content="Whichever's earlier."),
    ]
    call_1100 = _hold(
        business_id="biz_sharp",
        location_id="loc_sharp",
        service="Men's Haircut",
        start=FRIDAY_1100,
        staff_name="Marcus",
    )
    assert unpicked_fields(call_1100, thread) == []


def test_cq14_one_as_count_stays_ignored_even_when_1pm_is_a_read_slot() -> None:
    """'one' as a count ('one opening at half past twelve') is not read as 1:00, so a plain
    'Yes.' still accepts the single offered time 12:30."""
    thread: list[Any] = [
        HumanMessage(content="Book my usual haircut on Friday."),
        *_cq14_history(),
        *_availability(
            "call_avail",
            "biz_sharp",
            "loc_sharp",
            FRIDAY_1230,
            FRIDAY_1300,
            staff="Marcus",
            service="Men's Haircut",
        ),
        AIMessage(
            content=(
                "There is one opening on Friday at half past twelve. "
                "Would you like half past twelve?"
            )
        ),
        HumanMessage(content="Yes."),
    ]
    call_1230 = _hold(
        business_id="biz_sharp",
        location_id="loc_sharp",
        service="Men's Haircut",
        start=FRIDAY_1230,
        staff_name="Marcus",
    )
    assert unpicked_fields(call_1230, thread) == []


def test_cq14_pronoun_one_before_explicit_clock_stays_ignored() -> None:
    """'Would you like that one, or half past twelve?' ignores 'that one' even with 1pm free."""
    thread: list[Any] = [
        HumanMessage(content="Book my usual haircut on Friday."),
        *_cq14_history(),
        *_availability(
            "call_avail",
            "biz_sharp",
            "loc_sharp",
            FRIDAY_1100,
            FRIDAY_1230,
            FRIDAY_1300,
            staff="Marcus",
            service="Men's Haircut",
        ),
        AIMessage(content="Would you like that one, or half past twelve?"),
        HumanMessage(content="Yes."),
    ]
    call_1230 = _hold(
        business_id="biz_sharp",
        location_id="loc_sharp",
        service="Men's Haircut",
        start=FRIDAY_1230,
        staff_name="Marcus",
    )
    assert unpicked_fields(call_1230, thread) == []


def test_cq14_count_list_followed_by_noun_stays_ignored() -> None:
    """'One, two, or three bookings?' is a count phrase, not a time list."""
    thread: list[Any] = [
        HumanMessage(content="Book my usual haircut on Friday."),
        *_cq14_history(),
        *_availability(
            "call_avail",
            "biz_sharp",
            "loc_sharp",
            FRIDAY_1100,
            FRIDAY_1300,
            FRIDAY_1500,
            staff="Marcus",
            service="Men's Haircut",
        ),
        AIMessage(content="One, two, or three bookings?"),
        HumanMessage(content="Whichever's earlier."),
    ]
    # Falls back to min(self.slots) = 11:00 rather than 13:00.
    call_1300 = _hold(
        business_id="biz_sharp",
        location_id="loc_sharp",
        service="Men's Haircut",
        start=FRIDAY_1300,
        staff_name="Marcus",
    )
    assert unpicked_fields(call_1300, thread) == ["time"]


def test_cq14_bare_hours_in_options_instead_do_not_wipe_multi_time_reply() -> None:
    """A reply listing 'Monday at nine, eleven or three' names 3 read slots, so
    options_instead does not mistake it for a single-time offer."""
    thread: list[Any] = [
        HumanMessage(content="Book a haircut with Marcus at Sharp and Co. tomorrow."),
        *_availability(
            "call_avail",
            "biz_sharp",
            "loc_sharp",
            MONDAY_0900,
            MONDAY_1100,
            MONDAY_1500,
            staff="Marcus",
            service="Men's Haircut",
        ),
    ]
    reply = (
        "Sharp and Co. is closed tomorrow, Sunday. "
        "Marcus is free Monday at nine, eleven or three. Which suits?"
    )
    assert options_instead(reply, thread) is None


# --- Item 3 (CQ-14 r0): plain go-along to a single-time usual offer is a pick --------------------


def _cq14_single_time_usual_thread(answer: str) -> list[Any]:
    return [
        HumanMessage(
            content="I want my usual haircut, the usual, you know, the usual one, at my place, Friday."
        ),
        *_my_bookings(
            "call_hist",
            [
                {
                    "business_id": "biz_sharp",
                    "business_name": "Sharp and Co. Barbers",
                    "service": "Men's Haircut",
                    "staff_name": "Marcus",
                    "status": "completed",
                    "start_at": "2026-06-20T12:00:00+10:00",
                }
            ],
        ),
        *_availability(
            "call_avail",
            "biz_sharp",
            "loc_sharp",
            FRIDAY_1100,
            FRIDAY_1145,
            FRIDAY_1230,
            FRIDAY_1300,
            FRIDAY_1500,
            staff="Marcus",
            service="Men's Haircut",
        ),
        AIMessage(
            content=(
                "Your usual Men's Haircut with Marcus at Sharp and Co. in Fortitude Valley, "
                "next Friday the 24th? He's free at 3."
            )
        ),
        HumanMessage(content=answer),
    ]


@pytest.mark.parametrize(
    "answer",
    [
        "Yeah the usual, Friday, like I said.",
        "Yes, that's right, my usual on Friday.",
        "Yep, the usual Friday afternoon.",
        "Sure, book my usual.",
    ],
)
def test_cq14_go_along_to_single_time_usual_offer_picks_it(answer: str) -> None:
    """CQ-14 r0: a plain go-along to a single-time usual offer accepts service and time."""
    call = _hold(
        business_id="biz_sharp",
        location_id="loc_sharp",
        service="Men's Haircut",
        start=FRIDAY_1500,
        staff_name="Marcus",
    )
    assert unpicked_fields(call, _cq14_single_time_usual_thread(answer)) == []


@pytest.mark.parametrize(
    "answer",
    [
        "Yes, but Tuesday instead.",
        "Yes, but not at that price.",
        "Yes, but not that time.",
        "Yes, but can we do later?",
        "Yes, but I'd prefer morning.",
        "Yes, but how much is it?",
        "Yeah, how much is it?",
        "Yeah, the usual, Saturday.",
        "Yeah, the usual, Friday morning.",
        "Yeah, make it 4.",
        "Yeah, same time as last time.",
        "Friday.",
        "No, Friday.",
    ],
)
def test_cq14_qualified_or_conflicting_answer_to_usual_offer_does_not_pick_time(
    answer: str,
) -> None:
    """'Yes, but...', questions, conflicting day/time/day-part, or bare weekdays do not pick
    the offered single time."""
    call = _hold(
        business_id="biz_sharp",
        location_id="loc_sharp",
        service="Men's Haircut",
        start=FRIDAY_1500,
        staff_name="Marcus",
    )
    assert "time" in unpicked_fields(call, _cq14_single_time_usual_thread(answer))


def test_cq14_go_along_to_multi_time_usual_offer_does_not_pick_time() -> None:
    """When the usual offer lists several times, 'Yeah the usual, Friday, like I said.' does
    not pick any time."""
    thread: list[Any] = [
        HumanMessage(
            content="I want my usual haircut, the usual, you know, the usual one, at my place, Friday."
        ),
        *_cq14_history(),
        *_availability(
            "call_avail",
            "biz_sharp",
            "loc_sharp",
            FRIDAY_1230,
            FRIDAY_1300,
            FRIDAY_1500,
            staff="Marcus",
            service="Men's Haircut",
        ),
        AIMessage(
            content=(
                "Your usual Men's Haircut with Marcus at Sharp and Co. next Friday, the 24th? "
                "He's free at half past twelve, one, or three."
            )
        ),
        HumanMessage(content="Yeah the usual, Friday, like I said."),
    ]
    call = _hold(
        business_id="biz_sharp",
        location_id="loc_sharp",
        service="Men's Haircut",
        start=FRIDAY_1230,
        staff_name="Marcus",
    )
    assert "time" in unpicked_fields(call, thread)


def test_cq14_non_usual_single_time_offer_still_requires_plain_yes() -> None:
    """Without a usual offer, a chatty go-along does not bypass the plain-yes rule."""
    thread: list[Any] = [
        HumanMessage(content="Book me a Men's Haircut with Marcus at Sharp and Co. on Friday."),
        *_availability(
            "call_avail",
            "biz_sharp",
            "loc_sharp",
            FRIDAY_1230,
            FRIDAY_1500,
            staff="Marcus",
            service="Men's Haircut",
        ),
        AIMessage(content="Marcus is free Friday at 3 for a Men's Haircut."),
        HumanMessage(content="Yeah, Friday, like I said."),
    ]
    call = _hold(
        business_id="biz_sharp",
        location_id="loc_sharp",
        service="Men's Haircut",
        start=FRIDAY_1500,
        staff_name="Marcus",
    )
    assert "time" in unpicked_fields(call, thread)
