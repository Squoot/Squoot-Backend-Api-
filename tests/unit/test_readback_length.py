"""Code-authored spoken text within 30 words (golden run 2026-12-11, ``646efcf69e55``).

Unflagged: these sentences are the backend's own words, shared by the stub and the HTTP backend
(``_summarize``), and by the conflict check and the caller-pick line.

- CR-03: the reschedule readback with its staff member was 31 words. A time inside business hours
  now reads without "in the afternoon": nobody books a haircut at three in the morning.
- WL-01, WL-02, WL-07: a waitlist window was read "between midnight and eleven fifty-nine in the
  evening". A whole day is "any time", a window to the end of the day is "after two".
- CL-06: the travel warning plus the readback was 51 words; the warning is now at most 12.
- CL-07: the options line said the day before every time ("Monday at three in the afternoon,
  Monday at four in the afternoon or ..."); the day is said once.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo

import pytest
from langchain_core.messages import HumanMessage

from concierge.tools.backend import _summarize
from concierge.tools.conflicts import derive_neighbours, travel_warning
from concierge.tools.contracts import HoldAction

from .test_caller_picks import MENS, SLOT_CALL, _answer, _asked, _slots_result
from .test_schedule_conflicts import FOUR_KM_NORTH, HERE, NOON, SLOT_END, _check, visit

BRISBANE = ZoneInfo("Australia/Brisbane")
MONDAY_3PM = datetime(2026, 7, 20, 15, 0, tzinfo=BRISBANE)
TUESDAY_11AM = datetime(2026, 7, 21, 11, 0, tzinfo=BRISBANE)
LIMIT = 30


def _words(text: str) -> int:
    return len(text.split())


def _say(
    action: HoldAction,
    *,
    service: str = "Men's Haircut",
    staff: str | None = "Marcus",
    business: str | None = "Sharp and Co. Barbers",
    start: datetime | None = MONDAY_3PM,
    was: datetime | None = None,
    window: tuple[datetime, datetime] | None = None,
    price: float | None = None,
    price_kind: Literal["fixed", "from", "free"] = "fixed",
    move_fee: float | None = None,
) -> str:
    return _summarize(
        action,
        zone="Australia/Brisbane",
        service=service,
        staff_name=staff,
        start_at=start,
        booking_ref="SQ_0001",
        preferred_from=window[0] if window else None,
        preferred_until=window[1] if window else None,
        price=price,
        currency="AUD",
        business_name=business,
        price_kind=price_kind,
        previous_start_at=was,
        move_fee=move_fee,
    )


# --- CR-03: the reschedule readback ---------------------------------------------------------------


def test_cr03_the_reschedule_readback_keeps_every_fact_in_30_words() -> None:
    said = _say(HoldAction.RESCHEDULE, start=TUESDAY_11AM, was=MONDAY_3PM)
    assert said == (
        "Shall I move your Men's Haircut with Marcus at Sharp and Co. Barbers from Monday the "
        "twentieth at three to Tuesday the twenty-first at eleven?"
    )
    assert _words(said) <= LIMIT


def test_a_same_day_reschedule_says_the_day_once_and_no_part_of_the_day() -> None:
    said = _say(
        HoldAction.RESCHEDULE,
        start=datetime(2026, 7, 20, 15, 0, tzinfo=BRISBANE),
        was=datetime(2026, 7, 20, 14, 30, tzinfo=BRISBANE),
    )
    assert said.endswith("on Monday the twentieth from half past two to three?")


@pytest.mark.parametrize(
    ("hour", "minute", "said"),
    [
        (9, 0, "at nine"),
        (11, 45, "at quarter to twelve"),
        (12, 0, "at midday"),
        (12, 30, "at half past twelve"),
        (17, 30, "at half past five"),
        # Outside business hours the part of the day stays: seven or eight could be either.
        (7, 0, "at seven in the morning"),
        (8, 30, "at half past eight in the morning"),
        (18, 0, "at six in the evening"),
        (19, 15, "at quarter past seven in the evening"),
    ],
)
def test_the_part_of_the_day_is_said_only_outside_business_hours(
    hour: int, minute: int, said: str
) -> None:
    start = datetime(2026, 7, 20, hour, minute, tzinfo=BRISBANE)
    assert _say(HoldAction.CREATE, start=start).endswith(f"on Monday the twentieth {said}?")


# --- create and cancel, with the v3 world's longest names --------------------------------------


def test_cl05_the_create_readback_and_the_overlap_fit_30_words() -> None:
    """With the overlap sentence, which names the event and its time in words, ahead of it
    (owner decision 2026-12-12: spoken once, so only the first readback carries it)."""
    said = _say(HoldAction.CREATE, price=65.0)
    assert said == (
        "Shall I book a Men's Haircut with Marcus at Sharp and Co. Barbers on Monday the "
        "twentieth at three, sixty-five Australian dollars?"
    )
    overlap = 'Overlaps "Team standup" at three.'
    assert _words(f"{overlap} {said}") <= LIMIT


def test_a_create_readback_with_no_service_says_an_appointment() -> None:
    said = _say(HoldAction.CREATE, service="", staff=None)
    assert said.startswith("Shall I book an appointment at Sharp and Co. Barbers on Monday")


# The v3 world's longest service and venue names, crossed.
LONGEST = [
    ("Check-up and Clean", "Sharp and Co. Barbers"),
    ("Check-up and Clean", "Newstead Barber Lounge"),
    ("Men's Haircut", "Sharp and Co. Barbers"),
]
LATE = datetime(2026, 7, 22, 10, 45, tzinfo=BRISBANE)  # "Wednesday the twenty-second at quarter to"


@pytest.mark.parametrize(("service", "business"), LONGEST)
def test_every_readback_fits_30_words_for_the_longest_names(service: str, business: str) -> None:
    said = [
        _say(HoldAction.CREATE, service=service, business=business, start=LATE, price=180.0),
        _say(HoldAction.CREATE, service=service, business=business, start=LATE, price=65.0),
        _say(HoldAction.CANCEL, service=service, business=business, was=LATE),
        _say(
            HoldAction.RESCHEDULE,
            service=service,
            business=business,
            start=LATE + timedelta(days=7, hours=3, minutes=30),  # quarter past two
            was=LATE,
        ),
        # A free move says so, unless that would take it past 30 words (golden CR-03).
        _say(
            HoldAction.RESCHEDULE,
            service=service,
            business=business,
            start=LATE + timedelta(days=7, hours=3, minutes=30),
            was=LATE,
            move_fee=0.0,
        ),
        _say(
            HoldAction.JOIN_WAITLIST,
            service=service,
            business=business,
            window=(LATE, LATE.replace(hour=23, minute=59)),
        ),
    ]
    for readback in said:
        assert _words(readback) <= LIMIT, readback


# --- the waitlist window ----------------------------------------------------------------------

SATURDAY = datetime(2026, 7, 18, 0, 0, tzinfo=BRISBANE)


@pytest.mark.parametrize(
    ("start", "end", "window"),
    [
        ((0, 0), (23, 59), "on Saturday the eighteenth, any time"),
        ((14, 0), (23, 59), "on Saturday the eighteenth after two"),
        ((18, 0), (23, 59), "on Saturday the eighteenth after six in the evening"),
        ((0, 0), (12, 0), "on Saturday the eighteenth before midday"),
        ((10, 0), (14, 0), "on Saturday the eighteenth between ten and two"),
    ],
)
def test_wl_a_waitlist_window_reads_as_a_person_says_it(
    start: tuple[int, int], end: tuple[int, int], window: str
) -> None:
    said = _say(
        HoldAction.JOIN_WAITLIST,
        staff=None,
        start=None,
        window=(
            SATURDAY.replace(hour=start[0], minute=start[1]),
            SATURDAY.replace(hour=end[0], minute=end[1]),
        ),
    )
    assert said == (
        f"Shall I put you on the waitlist for a Men's Haircut at Sharp and Co. Barbers {window}?"
    )
    assert "fifty-nine" not in said and "midnight" not in said


def test_a_window_ending_at_the_next_midnight_is_the_same_whole_day() -> None:
    said = _say(
        HoldAction.JOIN_WAITLIST,
        staff=None,
        start=None,
        window=(SATURDAY, SATURDAY + timedelta(days=1)),
    )
    assert said.endswith("on Saturday the eighteenth, any time?")


def test_a_window_over_several_days_still_names_both_days() -> None:
    said = _say(
        HoldAction.JOIN_WAITLIST,
        staff=None,
        start=None,
        window=(SATURDAY, SATURDAY + timedelta(days=2, hours=23, minutes=59)),
    )
    assert said.endswith("between Saturday the eighteenth and Monday the twentieth?")


# --- CL-06: the travel warning ----------------------------------------------------------------


def test_cl06_the_travel_warning_is_at_most_12_words() -> None:
    before = visit(
        "b", NOON - timedelta(minutes=70), 60, location=FOUR_KM_NORTH, business="Valley Dental"
    )
    warning = travel_warning(_check([before], derive_neighbours([before], NOON, SLOT_END, HERE)))
    assert warning == "Heads up: ten minutes after Valley Dental, about eleven minutes away."
    assert _words(warning) <= 12


def test_the_travel_warning_after_the_slot_says_before() -> None:
    after = visit("a", NOON + timedelta(minutes=50), 60, location=FOUR_KM_NORTH, business="Cutters")
    warning = travel_warning(_check([after], derive_neighbours([after], NOON, SLOT_END, HERE)))
    assert warning == "Heads up: five minutes before Cutters, about eleven minutes away."


# --- CL-07: the options line says the day once ---------------------------------------------------


async def test_cl07_the_options_line_says_the_day_once() -> None:
    thread: list[Any] = [
        HumanMessage(content=f"I want a {MENS} on Wednesday"),
        *_asked(SLOT_CALL, _slots_result(14, 15, 16)),
    ]
    final, model = await _answer(thread, "How about Wednesday at three?")
    assert final.content == "Which time suits you: Wednesday at two, three or four?"
    assert model.calls == 1
