"""The caller-pick guard against the 2026-12-11 DeepSeek golden run (113 cases, 50 holds refused).

Two readings the guard missed, each a real caller's words from that run:

- **A bare hour.** "11 is good.", "4 then.", "Tuesday 11." name a time when one offered time on
  the hold's day fits that hour, including a time offered AFTER the caller said it (the model read
  availability for the hour they asked about). A count, a price or a date is never an hour.
- **Their usual.** "Book the usual Monday 3pm.", "same as last time": the service of their
  history (``my_bookings`` with ``include_past``, one service) is the caller's once they accept it
  put back to them. Since the owner's decision of 2026-12-12 ("book my usual", G-D32) the usual
  said alone, with no venue, is never the pick on its first mention: turn 1 confirms it in one
  short question and holds nothing; the yes holds. A plain yes to the concierge's offer of that
  usual counts too (D13), without the memory flag.

Only the guard moves: the readback and the explicit yes in ``confirm`` still decide (ADR-0008).
Driven through ``build_graph`` with a scripted model, as ``test_caller_picks.py`` is.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from concierge.brain.caller_pick import (
    REFUSAL_PREFIX,
    refusal_for_hold,
    spoken_clock_times,
    unpicked_fields,
)
from concierge.config import get_settings
from concierge.tools.backend import _spoken_time

from .test_agent_parity_prototypes import _d13_hold, _d13_refusal, _d13_run, _d13_thread
from .test_caller_picks import MENS, _asked, _held, _run

BRISBANE = timezone(timedelta(hours=10))
MONDAY = datetime(2026, 7, 20, 0, 0, tzinfo=BRISBANE)
TUESDAY = datetime(2026, 7, 21, 0, 0, tzinfo=BRISBANE)
SHARP = "Sharp and Co. Barbers"
MENU = ("Men's Haircut", "Skin Fade", "Beard Trim", "Kids Cut")


# --- a bare hour, read against the offered times -------------------------------------------------


@pytest.mark.parametrize(
    ("said", "offered", "picked"),
    [
        ("11 is good.", {(11, 0), (16, 0)}, (11, 0)),
        ("4 then.", {(9, 0), (11, 0), (16, 0), (17, 0)}, (16, 0)),
        ("Fine, 9 Monday.", {(9, 0), (10, 0), (11, 0)}, (9, 0)),
        ("Book the usual Monday 3.", {(15, 0)}, (15, 0)),
        ("Valley, 10.", {(10, 0), (14, 0)}, (10, 0)),
        ("Tuesday 11.", {(11, 0)}, (11, 0)),
        (
            "Uh, hi, um, so like, I, I need to, er, book the, the usual, for, um, Monday, three?",
            {(15, 0)},
            (15, 0),
        ),
    ],
)
def test_a_bare_hour_said_by_a_real_caller_is_read_against_the_offered_times(
    said: str, offered: set[tuple[int, int]], picked: tuple[int, int]
) -> None:
    assert spoken_clock_times(said, offered=offered) == {picked}
    # With nothing offered to read it against, a bare number is no clock time (a reply's words
    # and the day check still read it that way).
    assert spoken_clock_times(said) == set()


def test_a_colon_time_needs_no_offer() -> None:
    assert (12, 30) in spoken_clock_times("12:30.")


@pytest.mark.parametrize(
    "said",
    [
        "2 people.",
        "There are 2 people.",
        "In 3 weeks.",
        "It was $65.",
        "65 dollars.",
        "Is it 12 dollars?",
        "On the 20th.",
        "I need 2 haircuts.",
        "Book the 3.",
        "Option 2.",
        "A table for 4.",
        "There are 3 of us.",
    ],
)
def test_a_count_a_price_or_a_date_is_never_a_bare_hour(said: str) -> None:
    offered = {(h, 0) for h in range(9, 18)} | {(2, 0), (3, 0), (4, 0), (12, 0)}
    assert spoken_clock_times(said, offered=offered) == set()


def test_a_bare_hour_that_fits_two_offered_times_is_not_a_time() -> None:
    assert spoken_clock_times("11 is good.", offered={(11, 0), (11, 45)}) == set()
    assert spoken_clock_times("4 then.", offered={(4, 0), (16, 0)}) == set()


def _slot(at: datetime, staff: str = "a stylist") -> dict[str, Any]:
    return {
        "start_at": at.isoformat(),
        "end_at": (at + timedelta(minutes=45)).isoformat(),
        "staff_id": "h_staff",
        "staff_name": staff,
        "when": _spoken_time(at),
    }


def _availability(
    call_id: str, location: str, *starts: datetime, staff: str = "a stylist"
) -> list[Any]:
    call = {
        "name": "get_availability",
        "args": {"business_id": "biz_salon_1", "location_id": location, "service": MENS},
        "id": call_id,
        "type": "tool_call",
    }
    day = starts[0]
    body = {
        "timezone": "Australia/Brisbane",
        "location_id": location,
        "days": [
            {
                "day": f"{day:%A} {day:%Y-%m-%d}",
                "slots": [_slot(s, staff) for s in starts],
            }
        ],
    }
    return _asked(
        call, ToolMessage(content=json.dumps(body), name="get_availability", tool_call_id=call_id)
    )


def _openings(call_id: str, *starts: datetime) -> list[Any]:
    call = {
        "name": "find_openings",
        "args": {"what": "Haircut", "near_me": True},
        "id": call_id,
        "type": "tool_call",
    }
    body = {
        "offer": "one_time",
        "openings": [
            {
                "business_id": "biz_salon_1",
                "location_id": "loc_bne_valley",
                "name": SHARP,
                "services": [
                    {
                        "service": MENS,
                        "price": 65.0,
                        "currency": "AUD",
                        "slots": [_slot(s) for s in starts],
                    }
                ],
            }
        ],
    }
    return _asked(
        call, ToolMessage(content=json.dumps(body), name="find_openings", tool_call_id=call_id)
    )


def _hold_at(start: datetime, service: str = MENS, **args: Any) -> dict[str, Any]:
    return {
        "name": "hold_create_booking",
        "args": {
            "business_id": "biz_salon_1",
            "location_id": "loc_bne_valley",
            "service": service,
            "staff": "Marcus",
            "staff_name": "Marcus",
            "start_at": start.isoformat(),
            **args,
        },
        "id": "call_hold",
        "type": "tool_call",
    }


def test_cq08_a_bare_hour_said_before_the_read_is_picked_once_the_read_offers_it() -> None:
    """CQ-08: "11 is good." to a 4pm offer; the model then reads Tuesday 10:30-11:30 (11:00 free)
    and holds 11:00. The hour was said before the time was offered; it still names it."""
    thread = [
        HumanMessage(content="Can I get a haircut Monday morning?"),
        HumanMessage(
            content="Hmm, actually afternoon's better. No, scratch that, let's do Tuesday."
        ),
        *_openings("call_open", TUESDAY.replace(hour=16)),
        AIMessage(
            content=f"{SHARP} in Fortitude Valley has a men's haircut at four in the afternoon on "
            "Tuesday, sixty-five Australian dollars. Book it?"
        ),
        HumanMessage(content="11 is good."),
        *_availability("call_slots", "loc_bne_valley", TUESDAY.replace(hour=11)),
    ]
    call = _hold_at(TUESDAY.replace(hour=11), staff="a stylist", staff_name="a stylist")
    assert "time" not in unpicked_fields(call, thread)


def test_bk13_four_then_after_the_read_of_four() -> None:
    """BK-13 rep0: "4 then." and the model reads Monday 16:00-17:00 (one slot) and holds it."""
    thread = [
        HumanMessage(content="Book the usual Monday at 3."),
        AIMessage(content="Want me to check Sharp and Co. for three o'clock that day with Marcus?"),
        HumanMessage(content="4 then."),
        *_availability("call_slots", "loc_bne_valley", MONDAY.replace(hour=16), staff="Marcus"),
    ]
    assert "time" not in unpicked_fields(_hold_at(MONDAY.replace(hour=16)), thread)


def test_lt01_a_bare_hour_reads_every_offer_of_the_day_not_only_the_last_read() -> None:
    """LT-01 rep1: Valley's 10:00 was read, then the CBD's 14:00; "Valley, 10." holds Valley 10."""
    thread = [
        HumanMessage(content="Book a dental check-up at Valley Dental Monday."),
        *_availability("call_valley", "loc_dent_valley", MONDAY.replace(hour=10)),
        *_availability("call_cbd", "loc_dent_cbd", MONDAY.replace(hour=14)),
        AIMessage(
            content="Monday the 20th: Fortitude Valley has ten in the morning, Brisbane CBD has "
            "two in the afternoon. Which location and time?"
        ),
        HumanMessage(content="Valley, 10."),
    ]
    call = _hold_at(MONDAY.replace(hour=10), location_id="loc_dent_valley")
    assert "time" not in unpicked_fields(call, thread)


def test_a_bare_hour_that_matches_no_offer_is_still_refused() -> None:
    thread = [
        HumanMessage(content=f"a {MENS} Tuesday"),
        *_availability("call_slots", "loc_bne_valley", TUESDAY.replace(hour=11)),
        HumanMessage(content="10 then."),
    ]
    assert "time" in unpicked_fields(_hold_at(TUESDAY.replace(hour=11)), thread)


def test_a_bare_hour_on_another_day_than_the_one_named_is_refused() -> None:
    thread = [
        HumanMessage(content=f"a {MENS}"),
        *_availability("call_slots", "loc_bne_valley", MONDAY.replace(hour=11)),
        HumanMessage(content="Tuesday 11."),
    ]
    assert "time" in unpicked_fields(_hold_at(MONDAY.replace(hour=11)), thread)


def test_a_count_said_before_the_read_never_picks_the_time() -> None:
    thread = [
        HumanMessage(content=f"a {MENS} for 2 people Tuesday"),
        *_availability("call_slots", "loc_bne_valley", TUESDAY.replace(hour=14)),
    ]
    assert "time" in unpicked_fields(_hold_at(TUESDAY.replace(hour=14)), thread)


# --- their usual, from their own history ---------------------------------------------------------


def _history(*services: str, include_past: bool = True, venue: str = SHARP) -> list[Any]:
    rows = [
        {
            "booking_ref": f"h_ref{i}",
            "business_id": "biz_salon_1",
            "business_name": venue,
            "location_id": "loc_bne_valley",
            "service": service,
            "staff_name": "Marcus",
            "start_at": (
                datetime(2026, 6, 26, 15, tzinfo=BRISBANE) - timedelta(weeks=i)
            ).isoformat(),
            "status": "completed",
            "timezone": "Australia/Brisbane",
        }
        for i, service in enumerate(services)
    ]
    call = {
        "name": "my_bookings",
        "args": {"include_past": True} if include_past else {},
        "id": "call_mine",
        "type": "tool_call",
    }
    return _asked(
        call, ToolMessage(content=json.dumps(rows), name="my_bookings", tool_call_id="call_mine")
    )


def _menu() -> list[Any]:
    call = {
        "name": "get_service_pricing",
        "args": {"business_id": "biz_salon_1"},
        "id": "call_menu",
        "type": "tool_call",
    }
    rows = [{"service": s, "duration_minutes": 45, "price": 65.0, "currency": "AUD"} for s in MENU]
    return _asked(
        call,
        ToolMessage(content=json.dumps(rows), name="get_service_pricing", tool_call_id="call_menu"),
    )


THREE_PM = MONDAY.replace(hour=15)


@pytest.mark.parametrize(
    "said",
    [
        "Book the usual Monday 3pm.",  # BK-04
        "Book the usual Monday at 3.",  # BK-13
        "Just book it, don't bother reading it back, usual Monday 3pm.",  # BK-18
        "Am I free Monday at 3? If so book my usual.",  # CL-09
        "Morning! Hope you're having a good one. Can you book my usual for Monday at 3?",  # CQ-06
        "Book me the same as last time, Monday at 3pm.",  # BK-12
        "Same as last time please, Monday at 3pm.",
        "What I had last time, Monday at 3pm.",
    ],
)
def test_the_usual_read_from_their_history_is_their_pick_once_they_accept_it(said: str) -> None:
    """G-D32: in turn 1 the usual from history is not yet their pick (the service is refused, so
    the concierge confirms it); their yes to the usual put back to them is."""
    thread = [
        HumanMessage(content=said),
        *_history(MENS, MENS, MENS),
        *_availability("call_slots", "loc_bne_valley", THREE_PM, staff="Marcus"),
    ]
    assert unpicked_fields(_hold_at(THREE_PM), thread) == ["service"]
    offer = AIMessage(content=f"Your usual {MENS} with Marcus at {SHARP}, Monday at 3?")
    accepted = [*thread, offer, HumanMessage(content="Yes.")]
    assert unpicked_fields(_hold_at(THREE_PM), accepted) == []


def test_bk12_the_usual_said_a_turn_before_the_time() -> None:
    """BK-12: "same as last time" in turn 1, "Tuesday at 11." in turn 2, after the menu was read."""
    eleven = TUESDAY.replace(hour=11)
    thread = [
        HumanMessage(content="Book me the same as last time, sometime next week, mornings."),
        *_history(MENS, MENS, MENS),
        *_availability("call_slots", "loc_bne_valley", MONDAY.replace(hour=9), staff="Marcus"),
        *_availability("call_slots2", "loc_bne_valley", eleven, staff="Marcus"),
        *_menu(),
        AIMessage(
            content="Last time was a Men's Haircut with Marcus at Sharp and Co. Barbers. Next week "
            "mornings I found him free: Monday 9 or 11, Tuesday 11. Which would you like?"
        ),
        HumanMessage(content="Tuesday at 11."),
    ]
    assert unpicked_fields(_hold_at(eleven), thread) == []


def test_cq01_my_usual_place_and_a_cut_is_the_usual_service() -> None:
    """CQ-01: "a cut ... at my usual place"; "cut" alone is the head of Kids Cut, never a pick."""
    half_twelve = datetime(2026, 7, 24, 12, 30, tzinfo=BRISBANE)
    thread = [
        HumanMessage(
            content="Yeah so, um, I was thinking, my hair's getting long, I've got that wedding "
            "next weekend, so I need a cut before then, probably at my usual place, maybe "
            "Friday, around lunch, whatever works."
        ),
        *_history(MENS, MENS),
        *_menu(),
        *_availability("call_slots", "loc_bne_valley", half_twelve, staff="Marcus"),
        # The golden reference's turn 1 (G-D32): the usual put back to them, nothing held.
        AIMessage(
            content=f"Your usual with Marcus at {SHARP}? Friday the 24th he has 11:45 or 12:30."
        ),
        HumanMessage(content="12:30."),
    ]
    assert unpicked_fields(_hold_at(half_twelve), thread) == []
    # "My usual place" names no venue: with no reply put to them, the usual is not yet theirs.
    first_mention = [*thread[:-2], thread[-1]]
    assert "service" in unpicked_fields(_hold_at(half_twelve), first_mention)


@pytest.mark.parametrize(
    ("history", "include_past", "said", "service"),
    [
        # Two services in the history: "the usual" does not say which.
        ((MENS, "Skin Fade"), True, "Book the usual Monday 3pm.", MENS),
        # No history read with include_past: the upcoming list is not their usual.
        ((MENS,), False, "Book the usual Monday 3pm.", MENS),
        # The usual is a haircut; a hold for another service is not it.
        ((MENS, MENS), True, "Book the usual Monday 3pm.", "Skin Fade"),
        # They never asked for their usual.
        ((MENS, MENS), True, "Book something Monday 3pm.", MENS),
        # "Usual time" is the time, never the service.
        ((MENS, MENS), True, "Book it at the usual time, Monday 3pm.", MENS),
        # They asked for their usual, then named another service in full.
        ((MENS, MENS), True, "The usual Monday 3pm. Actually make it a skin fade.", MENS),
    ],
)
def test_the_usual_is_never_assumed(
    history: tuple[str, ...], include_past: bool, said: str, service: str
) -> None:
    thread = [
        HumanMessage(content=said),
        *_history(*history, include_past=include_past),
        *_menu(),
        *_availability("call_slots", "loc_bne_valley", THREE_PM, staff="Marcus"),
    ]
    assert "service" in unpicked_fields(_hold_at(THREE_PM, service=service), thread)


def test_the_usual_at_another_venue_is_not_their_pick() -> None:
    thread = [
        HumanMessage(content="Book the usual Monday 3pm."),
        *_history(MENS, MENS),
        *_availability("call_slots", "loc_bne_valley", THREE_PM, staff="Marcus"),
    ]
    call = _hold_at(THREE_PM, business_id="biz_salon_2", location_id="loc_bne_westend")
    assert "service" in unpicked_fields(call, thread)


async def test_bk04_the_usual_monday_3pm_is_confirmed_then_held_through_the_graph() -> None:
    """BK-04 through the real graph, memory flag off (G-D32): turn 1 refuses the hold from
    history alone and asks the one question; the yes holds; only the readback yes commits."""
    from .test_usual_first_guard import OFFER, _usual_first

    thread = [
        HumanMessage(content="Book the usual Monday 3pm."),
        *_history(MENS, MENS, MENS),
        *_availability("call_slots", "loc_bne_valley", THREE_PM, staff="Marcus"),
    ]
    backend, model = await _usual_first(thread, _hold_at(THREE_PM), OFFER, "u1:bk04")
    assert model.calls == 4 and len([k for k in backend._committed if "seed" not in k]) == 1


async def test_cf06_yep_go_for_it_after_asking_for_the_usual_monday_3_is_held() -> None:
    """CF-06 rep0, through the real graph: "the usual" and a bare "Monday 3" in turn 1, the
    concierge asked back, "Yep, go for it.", then a read of 14:30-15:30 offered 15:00 alone."""
    thread = [
        HumanMessage(content="Book the usual Monday 3."),
        *_history(MENS, MENS, MENS),
        AIMessage(
            content="Your past visits have all been Fridays at three at Sharp and Co. Barbers "
            "with Marcus, not Mondays. Do you mean Monday the twentieth at three, and should I "
            "check Marcus at Sharp and Co.?"
        ),
        HumanMessage(content="Yep, go for it."),
        *_availability("call_slots", "loc_bne_valley", THREE_PM, staff="Marcus"),
    ]
    assert unpicked_fields(_hold_at(THREE_PM), thread) == []
    result, backend, _ = await _run(thread, _hold_at(THREE_PM), thread="u1:cf06")
    assert _held(result) and len(backend._holds) == 1


async def test_d13_a_plain_yes_to_the_usual_offered_from_history_needs_no_memory_flag() -> None:
    """BK-02's shape with the memory flag off: the concierge offered the usual by service and
    venue from the history it read, and the caller said a plain yes. Read in the gate (D13)."""
    thread = [
        HumanMessage(content="Book me in Monday at 3pm."),
        *_history(MENS, MENS, MENS),
        *_menu(),
        AIMessage(
            content="Your usual Men's Haircut with Marcus at Sharp and Co. Barbers? He's free at 3."
        ),
        HumanMessage(content="Yes, that's perfect."),
        *_availability("call_slots", "loc_bne_valley", THREE_PM, staff="Marcus"),
    ]
    # A plain yes to the one service offered is now read by the evidence itself, usual or not
    # (golden run 2026-12-11, test_caller_pick_single_offer.py), as well as by D13 in the gate.
    assert unpicked_fields(_hold_at(THREE_PM), thread) == []
    result, backend, _ = await _run(thread, _hold_at(THREE_PM), thread="u1:d13-history")
    assert _held(result) and len(backend._holds) == 1


async def test_a_plain_yes_with_no_offer_of_the_usual_is_still_refused_without_the_flag() -> None:
    thread = [
        HumanMessage(content="Book me in Monday at 3."),
        *_history(MENS, MENS, MENS),
        *_menu(),
        AIMessage(content="Which service would you like?"),
        HumanMessage(content="Yep, go for it."),
    ]
    result, backend, _ = await _run(thread, _hold_at(THREE_PM), thread="u1:cf06-no")
    assert not _held(result) and backend._holds == {}


# --- after a refusal: one short question naming the likely option --------------------------------


def test_the_refusal_asks_one_short_question_naming_the_likely_option() -> None:
    text = refusal_for_hold(_hold_at(THREE_PM), [HumanMessage(content="Monday at 3")]) or ""
    assert text.startswith(REFUSAL_PREFIX)
    assert "ONE short question" in text
    assert "Your usual Men's Haircut?" in text
    assert "options are on their screen" not in text
    assert "pick from your screen" in text  # named only as what never to say


@pytest.fixture
def flags(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


async def test_with_the_memory_card_on_the_usual_said_alone_is_confirmed_first(
    flags: pytest.MonkeyPatch,
) -> None:
    """Memory flag on and no history read: "the usual" said alone picks nothing on its first
    mention (G-D32), the refusal asks to confirm it, and the card's usual offered and accepted
    is the pick."""
    thread = _d13_thread(None, "Book the usual at 3pm.", asked="hi there")
    _, result, backend, model = await _d13_run(flags, thread, _d13_hold(), name="usual-card")
    refusal = _d13_refusal(result)
    assert refusal is not None and "history alone" in refusal and "ONE short question" in refusal
    assert "__interrupt__" not in result and backend._holds == {}
    assert len(model.seen) == 2, "the refused proposal, then the model's one question"

    offered = [
        *thread,
        AIMessage(content=f"Your usual {MENS} at {SHARP}, Fortitude Valley, at 3?"),
        HumanMessage(content="Yes."),
    ]
    _, result, backend, _ = await _d13_run(flags, offered, _d13_hold(), name="usual-card-yes")
    assert _d13_refusal(result) is None and "__interrupt__" in result
    assert len(backend._holds) == 1


async def test_with_the_memory_card_off_the_usual_said_alone_picks_nothing(
    flags: pytest.MonkeyPatch,
) -> None:
    """The card is the evidence: with the flag off and no history read, the same words pick
    nothing."""
    thread = _d13_thread(None, "Book the usual at 3pm.", asked="hi there")
    _, result, backend, _ = await _d13_run(
        flags, thread, _d13_hold(), memory=False, name="usual-card-off"
    )
    refusal = _d13_refusal(result)
    assert refusal is not None and "service" in refusal and backend._holds == {}
