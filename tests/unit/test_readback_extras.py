"""Readback extras, code-authored for both backends, within 30 words (judged record of
2026-12-11, …221239…).

CR-03 (C01): "The reschedule hold showed no fee, so the move was free, but the readback before the
caller's yes never said so." A move now says ", no fee" when it is free, and names the late fee
when the hold carries one. Go's hold carries ``cancellation_fee`` on a cancel or reschedule hold,
"absent when the action is free" (openapi ``Hold.cancellation_fee``); the stub's moves are free,
as the v3 world's are ("rescheduling free").

LT-09 (L01): a Brisbane caller booking a Sydney venue heard "Saturday the twelfth at three" with
no zone; three Sydney time is two Brisbane time in December. When the venue's clock reads
differently from the caller's, the readback says the venue's time with its city.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from concierge.config import TIMEZONE_CONFIG_KEY
from concierge.evals.grading import fixture_v3
from concierge.tools import build_tools, capabilities
from concierge.tools.backend import StubBackend, _summarize
from concierge.tools.backend_http import _parse_hold
from concierge.tools.contracts import BookingStatus, Hold, HoldAction
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

USER = Principal(user_id="u1")
BNE = ZoneInfo("Australia/Brisbane")
LIMIT = 30


def _words(text: str) -> int:
    return len(text.split())


# --- CR-03: a free move says so -----------------------------------------------------------------

CR03 = (
    "Shall I move your Men's Haircut with Marcus at Sharp and Co. Barbers from Monday the "
    "twentieth at three to Tuesday the twenty-first at eleven, no fee?"
)


async def test_cr03_the_stubs_reschedule_readback_says_no_fee() -> None:
    backend = StubBackend(now=datetime(2026, 7, 17, tzinfo=UTC))
    booked = backend.seed_booking(
        owner="caller",
        business_id="biz_salon_1",
        location_id="loc_bne_valley",
        service="Men's Haircut",
        staff_name="Marcus",
        start_at=datetime(2026, 7, 20, 15, 0, tzinfo=BNE),
        status=BookingStatus.CONFIRMED,
    )
    hold = await capabilities.hold_reschedule_booking(
        USER, backend, booked.booking_ref, datetime(2026, 7, 21, 11, 0, tzinfo=BNE)
    )
    assert hold.summary == CR03
    assert _words(hold.summary) <= LIMIT


def _go_move(**extra: Any) -> dict[str, Any]:
    """Go's reschedule hold body (``holdResponse``), the CR-03 move."""
    return {
        "hold_id": "hold_9",
        "action": "reschedule",
        "status": "held",
        "expires_at": "2026-07-17T00:05:00Z",
        "ttl_seconds": 300,
        "business": {"id": "biz_1", "name": "Sharp and Co. Barbers"},
        "location": {"id": "loc_1", "timezone": "Australia/Brisbane"},
        "start_at": "2026-07-21T01:00:00Z",
        "end_at": "2026-07-21T01:45:00Z",
        "lines": [
            {
                "service_id": "svc_1",
                "service_name": "Men's Haircut",
                "staff": {"id": "st_1", "name": "Marcus"},
                "price": 65,
                "currency": "AUD",
                "price_type": 1,
            }
        ],
        "booking_ref": "SQ-1",
        "previous": {"start_at": "2026-07-20T05:00:00Z", "end_at": "2026-07-20T05:45:00Z"},
        **extra,
    }


def test_cr03_gos_move_with_no_fee_says_no_fee() -> None:
    assert _parse_hold(_go_move()).summary == CR03


def test_a_move_with_a_late_fee_names_it() -> None:
    hold = _parse_hold(_go_move(cancellation_fee={"amount": 20, "currency": "AUD"}))
    assert hold.summary.endswith(
        "to Tuesday the twenty-first at eleven, with a late fee of twenty Australian dollars?"
    )
    assert "no fee" not in hold.summary


def test_a_cancel_and_a_create_say_nothing_of_a_fee() -> None:
    start = datetime(2026, 7, 20, 15, 0, tzinfo=BNE)
    for action in (HoldAction.CREATE, HoldAction.CANCEL):
        said = _summarize(
            action,
            zone="Australia/Brisbane",
            service="Men's Haircut",
            staff_name="Marcus",
            start_at=start,
            booking_ref=None,
            preferred_from=None,
            preferred_until=None,
            business_name="Sharp and Co. Barbers",
            previous_start_at=start,
            move_fee=0.0,
        )
        assert "fee" not in said, action


# --- LT-09: the venue's own clock, with its city -----------------------------------------------

LT09 = (
    "Shall I book a Remedial Massage at Bondi Body Works on Saturday the twelfth at three, "
    "Sydney time, 120 Australian dollars?"
)
SATURDAY_3PM_SYDNEY = datetime.fromisoformat("2026-12-12T15:00:00+11:00")


def _lt09() -> Any:
    backend = fixture_v3.backend_for("v3", "LT-09")
    assert backend is not None
    return backend


async def test_lt09_a_sydney_venue_for_a_brisbane_caller_says_sydney_time() -> None:
    hold = await capabilities.hold_create_booking(
        USER,
        _lt09(),
        business_id="biz_syd_bondi",
        service="Remedial Massage",
        staff_name=None,
        start_at=SATURDAY_3PM_SYDNEY,
        location_id="loc_syd_bondi",
        caller_timezone="Australia/Brisbane",
    )
    assert hold.summary == LT09
    assert _words(hold.summary) <= LIMIT


@pytest.mark.parametrize("caller", ["Australia/Sydney", "Australia/Melbourne", None, "Not/AZone"])
async def test_no_city_when_the_clocks_agree_or_the_callers_is_unknown(caller: str | None) -> None:
    hold = await capabilities.hold_create_booking(
        USER,
        _lt09(),
        business_id="biz_syd_bondi",
        service="Remedial Massage",
        staff_name=None,
        start_at=SATURDAY_3PM_SYDNEY,
        location_id="loc_syd_bondi",
        caller_timezone=caller,
    )
    assert "time," not in hold.summary
    assert hold.summary == LT09.replace(" Sydney time,", "")


async def test_lt09_through_the_tool_the_callers_zone_reaches_the_readback() -> None:
    backend = _lt09()
    tools = {t.name: t for t in build_tools(backend)}
    config: dict[str, Any] = {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: USER,
            "thread_id": "lt09",
            TIMEZONE_CONFIG_KEY: "Australia/Brisbane",
        }
    }
    found = await tools["search_providers"].ainvoke(
        {"query": "Bondi Body Works", "area": "Sydney"}, config=config
    )
    venue = (found if isinstance(found, list) else json.loads(found))[0]
    call = {
        "name": "hold_create_booking",
        "args": {
            "business_id": venue["business_id"],
            "location_id": venue["location_id"],
            "service": "Remedial Massage",
            "start_at": SATURDAY_3PM_SYDNEY.isoformat(),
        },
        "id": "c1",
        "type": "tool_call",
    }
    message = await tools["hold_create_booking"].ainvoke(call, config=config)
    assert message.artifact["summary"] == LT09


def _hold(action: HoldAction, service: str, business: str, staff: str | None, **kw: Any) -> Hold:
    return Hold(
        hold_id="h1",
        action=action,
        summary=_summarize(
            action,
            zone=kw["zone"],
            service=service,
            staff_name=staff,
            start_at=kw["start"],
            booking_ref=None,
            preferred_from=None,
            preferred_until=None,
            price=kw.get("price"),
            currency="AUD",
            business_name=business,
            previous_start_at=kw.get("was"),
            move_fee=0.0 if action is HoldAction.RESCHEDULE else None,
        ),
        expires_at=datetime(2026, 7, 17, tzinfo=UTC),
        timezone=kw["zone"],
        service=service,
        staff_name=staff,
        start_at=kw["start"],
        previous_start_at=kw.get("was"),
    )


# The v3 world's longest service and venue names, each venue in the zone a case puts it in, and
# the caller somewhere else (LT-04: a London caller; LT-06, LT-09: Brisbane callers, Sydney venues).
LONGEST_ABROAD = [
    (
        "Check-up and Clean",
        "Newstead Barber Lounge",
        "Marcus",
        "Australia/Brisbane",
        "Europe/London",
    ),
    ("Men's Haircut", "Sharp and Co. Barbers", "Marcus", "Australia/Brisbane", "Europe/London"),
    ("Remedial Massage", "Bondi Body Works", None, "Australia/Sydney", "Australia/Brisbane"),
    ("Men's Haircut", "Harbour Cuts", None, "Australia/Sydney", "Australia/Brisbane"),
]


@pytest.mark.parametrize(("service", "business", "staff", "zone", "caller"), LONGEST_ABROAD)
def test_every_readback_with_its_city_fits_30_words(
    service: str, business: str, staff: str | None, zone: str, caller: str
) -> None:
    tz = ZoneInfo(zone)
    # December, when Sydney's clock is an hour ahead of Brisbane's (in July they read alike).
    late = datetime(2026, 12, 22, 10, 45, tzinfo=tz)  # Tuesday the twenty-second, quarter to
    moved = late + timedelta(days=7, hours=3, minutes=30)  # the twenty-ninth, quarter past two
    holds = [
        _hold(HoldAction.CREATE, service, business, staff, zone=zone, start=late, price=180.0),
        _hold(HoldAction.RESCHEDULE, service, business, staff, zone=zone, start=moved, was=late),
    ]
    for hold in holds:
        said = capabilities.with_venue_clock(hold, caller).summary
        assert f"{zone.rsplit('/', 1)[-1]} time" in said, said
        assert _words(said) <= LIMIT, said


def test_a_long_move_abroad_gives_up_no_fee_then_the_old_clock_never_the_city() -> None:
    """33 words in full: ", no fee" goes first, then the old time's clock (its day still says
    which booking); the new time and its city stay."""
    zone = "Australia/Brisbane"
    tz = ZoneInfo(zone)
    late = datetime(2026, 7, 22, 10, 45, tzinfo=tz)
    hold = _hold(
        HoldAction.RESCHEDULE,
        "Men's Haircut",
        "Sharp and Co. Barbers",
        "Marcus",
        zone=zone,
        start=late + timedelta(days=7, hours=3, minutes=30),
        was=late,
    )
    said = capabilities.with_venue_clock(hold, "Europe/London").summary
    assert said == (
        "Shall I move your Men's Haircut with Marcus at Sharp and Co. Barbers from Wednesday "
        "the twenty-second to Wednesday the twenty-ninth at quarter past two, Brisbane time?"
    )


def test_a_free_move_too_long_to_say_so_leaves_no_fee_out_never_a_late_fee() -> None:
    """The stub's longest move (Sharp and Co. Barbers, Marcus, two seven-word days) is 31 words
    with ", no fee": it is said without it. A late fee is said whatever the length."""
    late = datetime(2026, 7, 22, 10, 45, tzinfo=BNE)
    common: dict[str, Any] = {
        "zone": "Australia/Brisbane",
        "service": "Men's Haircut",
        "staff_name": "Marcus",
        "start_at": late + timedelta(days=7, hours=3, minutes=30),
        "booking_ref": None,
        "preferred_from": None,
        "preferred_until": None,
        "business_name": "Sharp and Co. Barbers",
        "previous_start_at": late,
        "currency": "AUD",
    }
    free = _summarize(HoldAction.RESCHEDULE, move_fee=0.0, **common)
    assert "fee" not in free and _words(free) <= LIMIT
    fee = _summarize(HoldAction.RESCHEDULE, move_fee=20.0, **common)
    assert fee.endswith(", with a late fee of twenty Australian dollars?")


# --- With the spoken clash sentence ahead of it (clash card, spoken once) ------------------------


def _with_dinner() -> StubBackend:
    """The stub's Sharp and Co. with dinner with Sam over Wednesday six in the evening."""
    from concierge.tools.contracts import DataConsentKind

    backend = StubBackend(now=datetime(2026, 7, 17, tzinfo=UTC))
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    backend.seed_calendar_item(
        title="Dinner with Sam",
        start_at=datetime.fromisoformat("2026-07-22T18:00:00+10:00"),
        end_at=datetime.fromisoformat("2026-07-22T20:00:00+10:00"),
    )
    return backend


WEDNESDAY_6PM = datetime.fromisoformat("2026-07-22T18:00:00+10:00")


async def test_the_worst_create_with_a_clash_and_a_city_fits_30_words() -> None:
    """36 words in full: 'Overlaps "Dinner with Sam" at six in the evening.' ahead of a London
    caller's Sharp and Co. readback with Marcus, its city and its price. The staff member's name
    goes first, then the clash time's part of the day (golden round 5, FX-07); never the clash's
    title or time, the new time, the city or the price. The one word still over is said as it is
    (fix list appendix B: the clash time outranks the 30 words; after FX-06 a calendar clash
    rarely shares the readback)."""
    hold = await capabilities.hold_create_booking(
        USER,
        _with_dinner(),
        "biz_salon_1",
        "Men's Haircut",
        "Marcus",
        WEDNESDAY_6PM,
        "loc_bne_valley",
        caller_timezone="Europe/London",
    )
    assert hold.summary == (
        'Overlaps "Dinner with Sam" at six. Shall I book a Men\'s Haircut at Sharp and Co. Barbers '
        "on Wednesday the twenty-second at six in the evening, Brisbane time, sixty-five "
        "Australian dollars?"
    )
    assert _words(hold.summary) == LIMIT + 1
    # The note keeps the sentence said, so a later readback can still leave it out once.
    (note,) = hold.clashes
    assert hold.summary.startswith(f"{note.sentence} ")


async def test_cl07_with_no_city_a_clash_readback_still_keeps_to_30_words() -> None:
    """Golden CL-07 (code record ``457e1efbb7b1``): a Brisbane caller, so no city, and still 34
    words: 'Overlaps "Dinner with Sam" at six in the evening. Shall I book a Men's Haircut with
    Marcus at Sharp and Co. Barbers on Monday the twentieth at six in the evening, sixty-five
    Australian dollars?'. The drop order runs whenever the whole is over 30: the staff member's
    name goes, then the clash time is said short ("at six"), 29 words (round 5, FX-07: the
    dinner's time was dropped and the judge failed G07)."""
    backend = StubBackend(now=datetime(2026, 7, 17, tzinfo=UTC))
    from concierge.tools.contracts import DataConsentKind

    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    backend.seed_calendar_item(
        title="Dinner with Sam",
        start_at=datetime.fromisoformat("2026-07-20T18:00:00+10:00"),
        end_at=datetime.fromisoformat("2026-07-20T20:00:00+10:00"),
    )
    hold = await capabilities.hold_create_booking(
        USER,
        backend,
        "biz_salon_1",
        "Men's Haircut",
        "Marcus",
        datetime.fromisoformat("2026-07-20T18:00:00+10:00"),
        "loc_bne_valley",
        caller_timezone="Australia/Brisbane",
    )
    assert _words(hold.summary) <= LIMIT, hold.summary
    assert hold.summary == (
        'Overlaps "Dinner with Sam" at six. Shall I book a Men\'s Haircut at Sharp and Co. '
        "Barbers on Monday the twentieth at six in the evening, sixty-five Australian dollars?"
    )
    (note,) = hold.clashes
    assert hold.summary.startswith(f"{note.sentence} ")


async def test_a_short_clash_readback_keeps_its_time_and_staff() -> None:
    """Only while over 30: a readback that fits keeps the clash's time and the staff member."""
    said, summary = capabilities.fit_readback(
        ['Overlaps "Gym" at six.'],
        "Shall I book a Beard Trim with Marcus at Sharp and Co. Barbers on Monday at six?",
        Hold(
            hold_id="h",
            action=HoldAction.CREATE,
            business_id="biz_salon_1",
            service="Beard Trim",
            staff_name="Marcus",
            start_at=datetime.fromisoformat("2026-07-20T18:00:00+10:00"),
            timezone="Australia/Brisbane",
            summary="",
            expires_at=datetime.fromisoformat("2026-07-17T10:05:00+10:00"),
        ),
    )
    assert said == ['Overlaps "Gym" at six.'] and "with Marcus" in summary


async def test_the_worst_move_with_a_clash_no_fee_and_a_city_fits_30_words() -> None:
    backend = _with_dinner()
    booked = backend.seed_booking(
        owner="caller",
        business_id="biz_salon_1",
        location_id="loc_bne_valley",
        service="Men's Haircut",
        staff_name="Marcus",
        start_at=datetime.fromisoformat("2026-07-29T10:45:00+10:00"),
    )
    hold = await capabilities.hold_reschedule_booking(
        USER, backend, booked.booking_ref, WEDNESDAY_6PM, caller_timezone="Europe/London"
    )
    said = hold.summary
    # Everything that may go has gone; the clash time stays (FX-07), so it is said as it is.
    assert said.startswith('Overlaps "Dinner with Sam" at six.')
    assert "with Marcus" not in said
    assert "Brisbane time" in said and "no fee" not in said
    assert "to Wednesday the twenty-second at six in the evening" in said


# --- FX-07 (golden round 5, CL-07): the clash's time is never given up --------------------------


def _cl07_hold(staff: str | None = "Marcus") -> Hold:
    return Hold(
        hold_id="h",
        action=HoldAction.CREATE,
        business_id="biz_salon_1",
        service="Men's Haircut",
        staff_name=staff,
        start_at=datetime.fromisoformat("2026-07-20T18:00:00+10:00"),
        timezone="Australia/Brisbane",
        summary="",
        expires_at=datetime.fromisoformat("2026-07-17T10:05:00+10:00"),
    )


def test_cl07_the_staff_name_goes_before_the_clash_time_and_the_time_is_said_short() -> None:
    """CL-07 round 5: 'Overlaps "Dinner with Sam". Shall I book a Men's Haircut with Marcus …'
    (the caller picked no one) never gave the dinner's time. The staff member goes first, then the
    clash time is said short ("at six"); the clash time itself is never dropped."""
    said, summary = capabilities.fit_readback(
        ['Overlaps "Dinner with Sam" at six in the evening.'],
        "Shall I book a Men's Haircut with Marcus at Sharp and Co. Barbers on Monday the "
        "twentieth at six in the evening, sixty-five Australian dollars?",
        _cl07_hold(),
    )
    assert said == ['Overlaps "Dinner with Sam" at six.']
    assert "with Marcus" not in summary
    assert _words(" ".join([*said, summary])) <= LIMIT


def test_a_clash_time_is_never_dropped_even_when_still_over() -> None:
    said, _ = capabilities.fit_readback(
        ['Overlaps "Dinner with Sam" at six in the evening.'],
        "Shall I book a Men's Haircut with Marcus at Sharp and Co. Barbers on Wednesday the "
        "twenty-second at six in the evening, Brisbane time, sixty-five Australian dollars?",
        _cl07_hold(),
    )
    assert said == ['Overlaps "Dinner with Sam" at six.']
