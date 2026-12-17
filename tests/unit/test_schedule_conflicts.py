"""TC-034/036/076/077/078 (FR-034, FR-036, EC-001..003): the pure clash logic and its message.

Half-open intervals compared as instants; only active bookings count; the refusal speaks the
clashing booking in its own location's zone and carries no identifier (INV-003).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from concierge.tools import capabilities
from concierge.tools.backend import BackendError, StubBackend, _spoken_year
from concierge.tools.conflicts import (
    ScheduleConflict,
    _spoken_duration,
    clash_message,
    derive_neighbours,
    overlapping,
    overlapping_pairs,
    schedule_note,
    spoken_span,
    travel_estimate,
    travel_warning,
)
from concierge.tools.contracts import (
    Booking,
    BookingStatus,
    ScheduleBusiness,
    ScheduleCheck,
    ScheduledService,
    ScheduledVisit,
    ScheduleLocation,
    ScheduleNeighbour,
    ScheduleSlot,
    TravelEstimate,
)
from concierge.tools.principal import Principal

BNE = ZoneInfo("Australia/Brisbane")
DXB = ZoneInfo("Asia/Dubai")


def visit(
    id_: str,
    start: datetime,
    minutes: int = 60,
    *,
    status: BookingStatus = BookingStatus.CONFIRMED,
    tz: str = "Australia/Brisbane",
    service: str = "Men's Haircut",
    business: str = "Sharp and Co. Barbers",
    location: ScheduleLocation | None = None,
) -> ScheduledVisit:
    return ScheduledVisit(
        id=id_,
        status=status,
        business=ScheduleBusiness(id="biz_salon_1", name=business),
        location=location or ScheduleLocation(id="loc_bne_valley", name="Valley", timezone=tz),
        start_at=start,
        end_at=start + timedelta(minutes=minutes),
        duration_minutes=minutes,
        services=[ScheduledService(service_id="svc_1", name=service, duration_minutes=minutes)],
    )


def test_tc034_the_clash_names_service_business_time_and_three_fixes() -> None:
    clash = visit("v1", datetime(2026, 7, 20, 14, 0, tzinfo=BNE), 45)

    text = clash_message(clash, now=NOW)

    assert "Men's Haircut" in text
    assert "Sharp and Co. Barbers" in text
    # Spoken in the booking's own zone, in words, never a digit clock; the month always.
    assert "Monday the twentieth of July at two in the afternoon" in text
    assert "14:00" not in text
    lowered = text.lower()
    assert "another time" in lowered
    assert "move the existing booking" in lowered
    assert "cancel the existing booking" in lowered
    # INV-003: no identifier in vendor-bound text.
    for identifier in ("v1", "biz_salon_1", "loc_bne_valley", "SQ_"):
        assert identifier not in text


def test_tc034_the_time_is_spoken_in_the_clashing_bookings_zone_not_the_slots() -> None:
    # 14:00 Dubai is 20:00 Brisbane; the message must say the Dubai reading.
    clash = visit("v1", datetime(2026, 7, 20, 14, 0, tzinfo=DXB), tz="Asia/Dubai")

    assert "two in the afternoon" in clash_message(clash, now=NOW)


def test_tc034_the_clash_names_the_year_only_when_it_is_not_this_year_there() -> None:
    # 15:00 UTC on New Year's Eve: already 2027 in Brisbane, still 2026 in London.
    now = datetime(2026, 12, 31, 15, 0, tzinfo=UTC)
    brisbane = visit("v1", datetime(2027, 1, 4, 9, 0, tzinfo=BNE))
    london = visit(
        "v2", datetime(2027, 1, 4, 9, 0, tzinfo=ZoneInfo("Europe/London")), tz="Europe/London"
    )

    assert "on Monday the fourth of January at nine in the morning." in clash_message(
        brisbane, now=now
    )
    assert "on Monday the fourth of January twenty twenty-seven at nine" in clash_message(
        london, now=now
    )


def test_tc040_a_clash_time_names_its_month() -> None:
    start = datetime(2026, 10, 20, 14, 0, tzinfo=BNE)
    now = datetime(2026, 10, 9, 12, 0, tzinfo=UTC)

    spoken = spoken_span(start, start + timedelta(minutes=45), "Australia/Brisbane", now=now)

    assert spoken == (
        "Tuesday the twentieth of October, from two in the afternoon until quarter to three in "
        "the afternoon, Brisbane time"
    )


def test_tc040_the_month_is_the_one_on_the_bookings_own_clock() -> None:
    # 23:30 UTC on the thirty-first of October is half past nine on the first of November in
    # Brisbane: the month the caller hears is the venue's.
    start = datetime(2026, 10, 31, 23, 30, tzinfo=UTC)
    now = datetime(2026, 10, 9, 12, 0, tzinfo=UTC)

    spoken = spoken_span(start, start + timedelta(minutes=30), "Australia/Brisbane", now=now)

    assert spoken.startswith("Sunday the first of November, from half past nine in the morning")


def test_tc040_the_year_is_named_only_when_it_is_not_this_year_where_the_booking_is() -> None:
    # 15:00 UTC on New Year's Eve: already 2027 in Brisbane, still 2026 in London.
    now = datetime(2026, 12, 31, 15, 0, tzinfo=UTC)
    brisbane = datetime(2027, 1, 4, 9, 0, tzinfo=BNE)
    london = datetime(2027, 1, 4, 9, 0, tzinfo=ZoneInfo("Europe/London"))

    this_year = spoken_span(brisbane, brisbane + timedelta(minutes=30), BNE.key, now=now)
    next_year = spoken_span(london, london + timedelta(minutes=30), "Europe/London", now=now)

    assert this_year.startswith("Monday the fourth of January, from nine in the morning")
    assert next_year.startswith("Monday the fourth of January twenty twenty-seven, from nine")


@pytest.mark.parametrize(
    ("year", "spoken"),
    [
        (2027, "twenty twenty-seven"),
        (2030, "twenty thirty"),
        (2000, "two thousand"),
        (2005, "two thousand and five"),
        (2105, "two thousand one hundred and five"),
    ],
)
def test_a_year_is_spoken_as_a_person_says_it(year: int, spoken: str) -> None:
    assert _spoken_year(year) == spoken


def test_a_schedule_conflict_is_a_backend_error() -> None:
    assert issubclass(ScheduleConflict, BackendError)


def test_tc036_only_pending_confirmed_and_in_progress_clash() -> None:
    start = datetime(2026, 7, 20, 10, 0, tzinfo=BNE)
    visits = [visit(s.name, start, status=s) for s in BookingStatus]

    found = overlapping(visits, start, start + timedelta(minutes=30))

    # UNKNOWN (a status this client cannot read) clashes too: it fails safe.
    assert {v.id for v in found} == {
        "UNKNOWN",
        "PENDING",
        "CONFIRMED",
        "IN_PROGRESS",
        "PAYMENT_PENDING",
    }


def test_tc076_end_equal_to_start_is_not_a_clash() -> None:
    booking = visit("v1", datetime(2026, 7, 20, 9, 0, tzinfo=BNE), 60)  # ends 10:00
    slot_start = datetime(2026, 7, 20, 10, 0, tzinfo=BNE)

    assert overlapping([booking], slot_start, slot_start + timedelta(minutes=30)) == []
    # Positive control: one minute earlier it does clash.
    earlier = slot_start - timedelta(minutes=1)
    assert overlapping([booking], earlier, earlier + timedelta(minutes=30)) == [booking]
    # And the mirror: a slot ending exactly when the booking starts.
    before = datetime(2026, 7, 20, 8, 30, tzinfo=BNE)
    assert overlapping([booking], before, datetime(2026, 7, 20, 9, 0, tzinfo=BNE)) == []


def test_tc077_instants_clash_across_zones_and_wall_clock_alone_does_not() -> None:
    # 10:00 Brisbane (UTC+10) is 04:00 Dubai (UTC+4): the same instant.
    brisbane = visit("v1", datetime(2026, 7, 20, 10, 0, tzinfo=BNE), 60)
    same_instant = datetime(2026, 7, 20, 4, 0, tzinfo=DXB)
    assert overlapping([brisbane], same_instant, same_instant + timedelta(minutes=30)) == [brisbane]

    # The same wall-clock reading, 10:00, in Dubai is six hours later: no clash.
    same_wall_clock = datetime(2026, 7, 20, 10, 0, tzinfo=DXB)
    assert overlapping([brisbane], same_wall_clock, same_wall_clock + timedelta(minutes=30)) == []


def test_tc078_a_cancelled_booking_never_clashes() -> None:
    start = datetime(2026, 7, 20, 10, 0, tzinfo=UTC)
    cancelled = visit("v1", start, status=BookingStatus.CANCELLED)

    assert overlapping([cancelled], start, start + timedelta(minutes=30)) == []
    # Positive control: the same booking, active, does clash.
    assert overlapping(
        [cancelled.model_copy(update={"status": BookingStatus.PENDING})],
        start,
        start + timedelta(minutes=30),
    )


def test_exclude_skips_the_named_booking_and_a_repeat_counts_once() -> None:
    start = datetime(2026, 7, 20, 10, 0, tzinfo=UTC)
    a, b = visit("a", start), visit("b", start)

    assert overlapping([a, b], start, start + timedelta(minutes=30), exclude="a") == [b]
    assert overlapping([a, a, b], start, start + timedelta(minutes=30)) == [a, b]


def test_overlapping_pairs_reports_exactly_the_overlapping_active_pairs() -> None:
    nine = datetime(2026, 7, 20, 9, 0, tzinfo=UTC)
    a = visit("a", nine, 60)
    b = visit("b", nine + timedelta(minutes=30), 60)  # overlaps a
    c = visit("c", nine + timedelta(minutes=90), 60)  # touches b's end: no clash with b
    cancelled = visit("d", nine, 60, status=BookingStatus.CANCELLED)

    assert overlapping_pairs([a, b, c, cancelled]) == [(a, b)]
    assert overlapping_pairs([a, c]) == []
    assert overlapping_pairs([a, a]) == []


@pytest.mark.parametrize("count", [0, 1])
def test_overlapping_pairs_needs_two_bookings(count: int) -> None:
    items = [visit("a", datetime(2026, 7, 20, 9, 0, tzinfo=UTC))][:count]

    assert overlapping_pairs(items) == []


# --- W-2 (#145): reschedule exclusion, travel, the stub's schedule check -----------------------

KM_PER_DEGREE = 111.19492664455873  # one degree of latitude on a 6371 km sphere
USER = Principal(user_id="u1")
NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)


def place(id_: str, lat: float | None = -27.4570, lon: float | None = 153.0350) -> ScheduleLocation:
    return ScheduleLocation(
        id=id_, name=id_, timezone="Australia/Brisbane", latitude=lat, longitude=lon
    )


HERE = place("here")
FOUR_KM_NORTH = place("north", lat=-27.4570 + 4.0 / KM_PER_DEGREE)
NOWHERE = place("nowhere", lat=None, lon=None)
NOON = datetime(2026, 7, 20, 12, 0, tzinfo=BNE)
SLOT_END = NOON + timedelta(minutes=45)


def _check(
    day: list[ScheduledVisit],
    neighbours: tuple[ScheduleNeighbour | None, ScheduleNeighbour | None],
) -> ScheduleCheck:
    return ScheduleCheck(
        slot=ScheduleSlot(
            start_at=NOON, end_at=SLOT_END, timezone="Australia/Brisbane", location=HERE
        ),
        day=day,
        previous=neighbours[0],
        next=neighbours[1],
    )


def test_tc050_travel_is_the_straight_line_times_one_point_three_at_stated_speeds() -> None:
    # 4 km straight line -> 5.2 km: walking 62.4 min -> 63, driving 10.4 min -> 11 (rounded up).
    assert travel_estimate(HERE, FOUR_KM_NORTH) == (63, 11)
    assert travel_estimate(FOUR_KM_NORTH, HERE) == (63, 11)


def test_tc039_travel_is_unknown_when_either_end_lacks_coordinates() -> None:
    assert travel_estimate(HERE, NOWHERE) == (None, None)
    assert travel_estimate(NOWHERE, HERE) == (None, None)


def test_derive_neighbours_picks_the_nearest_active_visit_each_side() -> None:
    far_before = visit("far", NOON - timedelta(hours=4), 60, location=HERE)
    near_before = visit("near", NOON - timedelta(hours=2), 60, location=HERE)  # ends 11:00
    cancelled = visit(
        "x", NOON - timedelta(minutes=45), 30, status=BookingStatus.CANCELLED, location=HERE
    )
    after = visit("after", NOON + timedelta(hours=2), 60, location=HERE)  # slot ends 12:45
    later = visit("later", NOON + timedelta(hours=5), 60, location=HERE)

    previous, following = derive_neighbours(
        [later, after, cancelled, far_before, near_before], NOON, SLOT_END, HERE
    )

    assert previous is not None
    assert (previous.appointment_id, previous.gap_minutes) == ("near", 60)
    assert following is not None
    assert (following.appointment_id, following.gap_minutes) == ("after", 75)


def test_a_visit_overlapping_the_slot_is_not_a_neighbour() -> None:
    clashing = visit("c", NOON - timedelta(minutes=15), 60, location=HERE)  # ends 12:45

    assert derive_neighbours([clashing], NOON, SLOT_END, HERE) == (None, None)


def test_a_visit_touching_the_slot_is_a_neighbour_with_no_gap() -> None:
    touching = visit("t", NOON - timedelta(minutes=60), 60, location=HERE)

    previous, _ = derive_neighbours([touching], NOON, SLOT_END, HERE)

    assert previous is not None and previous.gap_minutes == 0


def test_the_excluded_visit_is_never_a_neighbour() -> None:
    mine = visit("mine", NOON - timedelta(minutes=60), 60, location=HERE)

    assert derive_neighbours([mine], NOON, SLOT_END, HERE, exclude="mine") == (None, None)


def test_a_shortfall_is_travel_plus_the_margin_minus_the_gap() -> None:
    before = visit("b", NOON - timedelta(minutes=70), 60, location=FOUR_KM_NORTH)  # gap 10

    previous, _ = derive_neighbours([before], NOON, SLOT_END, HERE)

    assert previous is not None and not previous.same_location
    assert previous.walking is not None and previous.driving is not None
    assert previous.driving.travel_minutes == 11
    assert previous.driving.shortfall_minutes == 16  # 11 + 15 - 10
    assert previous.walking.shortfall_minutes == 68  # 63 + 15 - 10


def test_a_generous_gap_has_no_shortfall_never_negative() -> None:
    before = visit("b", NOON - timedelta(hours=3), 60, location=FOUR_KM_NORTH)

    previous, _ = derive_neighbours([before], NOON, SLOT_END, HERE)

    assert previous is not None and previous.driving is not None
    assert previous.driving.shortfall_minutes == 0


def test_the_same_location_needs_neither_travel_nor_margin() -> None:
    before = visit("b", NOON - timedelta(minutes=60), 60, location=HERE)  # back to back

    previous, _ = derive_neighbours([before], NOON, SLOT_END, HERE)

    assert previous is not None and previous.same_location
    assert previous.driving is not None and previous.driving.shortfall_minutes == 0
    assert previous.walking is not None and previous.walking.shortfall_minutes == 0


def test_unknown_coordinates_make_both_legs_unknown_not_zero() -> None:
    before = visit("b", NOON - timedelta(minutes=70), 60, location=NOWHERE)

    previous, _ = derive_neighbours([before], NOON, SLOT_END, HERE)

    assert previous is not None
    for leg in (previous.walking, previous.driving):
        assert leg is not None
        assert leg.travel_minutes is None and leg.shortfall_minutes is None


def test_travel_warning_names_the_gap_the_drive_and_the_adjacent_booking() -> None:
    before = visit(
        "b", NOON - timedelta(minutes=70), 60, location=FOUR_KM_NORTH, business="Cutters"
    )

    warning = travel_warning(_check([before], derive_neighbours([before], NOON, SLOT_END, HERE)))

    assert warning == ("Heads up: ten minutes after Cutters, about eleven minutes away.")


def test_travel_warning_for_a_booking_after_the_slot_says_it_starts_after_this() -> None:
    after = visit("a", NOON + timedelta(minutes=50), 60, location=FOUR_KM_NORTH, business="Cutters")

    warning = travel_warning(_check([after], derive_neighbours([after], NOON, SLOT_END, HERE)))

    assert warning == ("Heads up: five minutes before Cutters, about eleven minutes away.")


def test_the_check_note_says_when_the_earlier_booking_ends() -> None:
    """Golden CL-06 (round 4): the agent said "your dental ends at 2:45" from a note that held no
    time. The check's note says the end time; the readback's sentence stays short."""
    before = visit(
        "b", NOON - timedelta(minutes=70), 60, location=FOUR_KM_NORTH, business="Cutters"
    )
    check = _check([before], derive_neighbours([before], NOON, SLOT_END, HERE))
    ends = (NOON - timedelta(minutes=10)).astimezone(ZoneInfo(check.slot.timezone))
    clock = f"{ends.hour % 12 or 12}:{ends.minute:02d} {'am' if ends.hour < 12 else 'pm'}"

    assert schedule_note(check) == (
        f"Heads up: Cutters ends at {clock}, about eleven minutes away; ten minutes to get there."
    )


def test_the_check_note_says_when_the_later_booking_starts() -> None:
    after = visit("a", NOON + timedelta(minutes=50), 60, location=FOUR_KM_NORTH, business="Cutters")
    check = _check([after], derive_neighbours([after], NOON, SLOT_END, HERE))
    starts = (NOON + timedelta(minutes=50)).astimezone(ZoneInfo(check.slot.timezone))
    clock = f"{starts.hour % 12 or 12}:{starts.minute:02d} {'am' if starts.hour < 12 else 'pm'}"

    assert schedule_note(check) == (
        f"Heads up: Cutters starts at {clock}, about eleven minutes away; five minutes to get "
        "there."
    )


def _shortfall_after(gap: int, drive: int, *, service: str, business: str) -> ScheduleCheck:
    """A check whose next booking is ``gap`` minutes after the slot with a ``drive`` minute drive,
    shaped as Go reports it (the figures come from the backend, not this module's estimate)."""
    later = visit(
        "appt_next",
        SLOT_END + timedelta(minutes=gap),
        30,
        service=service,
        business=business,
        location=FOUR_KM_NORTH,
    )
    neighbour = ScheduleNeighbour(
        appointment_id="appt_next",
        gap_minutes=gap,
        same_location=False,
        driving=TravelEstimate(travel_minutes=drive, shortfall_minutes=drive + 15 - gap),
    )
    return _check([later], (None, neighbour))


def test_travel_warning_speaks_an_hour_plus_gap_and_drive_in_words() -> None:
    warning = travel_warning(
        _shortfall_after(75, 100, service="Colour and Cut", business="Hue Studio")
    )

    assert warning == (
        "Heads up: an hour and a quarter before Hue Studio, about an hour and forty minutes away."
    )


def test_travel_warning_never_mentions_an_implausible_drive() -> None:
    """The 2026-10-09 call: a Brisbane booking with the caller's London one 510 minutes later, and
    Go's city estimate put the drive at 42969 minutes. The caller heard both numbers raw."""
    warning = travel_warning(
        _shortfall_after(
            510,
            42969,
            service="PT Session 30 min",
            business="Kinetic Personal Training Soho",
        )
    )

    assert warning is None


def test_travel_warning_quotes_a_drive_up_to_the_cap_and_says_nothing_past_it() -> None:
    at_cap = travel_warning(_shortfall_after(10, 120, service="Trim", business="Cutters"))
    past_cap = travel_warning(_shortfall_after(10, 121, service="Trim", business="Cutters"))

    assert at_cap is not None and at_cap.endswith("about two hours away.")
    assert past_cap is None


def test_an_implausible_drive_on_one_side_never_hides_a_plausible_one_on_the_other() -> None:
    # The earlier booking's shortfall is the larger (905 against 25), but its drive is not real.
    earlier = visit("appt_prev", NOON - timedelta(minutes=70), 60, location=FOUR_KM_NORTH)
    later = visit("appt_next", SLOT_END, 30, service="Trim", business="Cutters")
    previous = ScheduleNeighbour(
        appointment_id="appt_prev",
        gap_minutes=10,
        same_location=False,
        driving=TravelEstimate(travel_minutes=900, shortfall_minutes=905),
    )
    following = ScheduleNeighbour(
        appointment_id="appt_next",
        gap_minutes=10,
        same_location=False,
        driving=TravelEstimate(travel_minutes=20, shortfall_minutes=25),
    )

    warning = travel_warning(_check([earlier, later], (previous, following)))

    assert warning == ("Heads up: ten minutes before Cutters, about twenty minutes away.")


def test_a_booking_with_no_gap_is_right_before_or_after_this() -> None:
    warning = travel_warning(_shortfall_after(0, 20, service="Trim", business="Cutters"))

    assert warning == ("Heads up: right before Cutters, about twenty minutes away.")


@pytest.mark.parametrize(
    ("minutes", "spoken"),
    [
        (1, "one minute"),
        (40, "forty minutes"),
        (60, "an hour"),
        (62, "about an hour"),
        (90, "an hour and a half"),
        (105, "an hour and three quarters"),
        (130, "two hours and ten minutes"),
        (150, "two and a half hours"),
        (180, "about three hours"),
        (510, "about eight and a half hours"),
        (1440, "more than a day"),
    ],
)
def test_durations_are_spoken_as_a_person_says_them(minutes: int, spoken: str) -> None:
    assert _spoken_duration(minutes) == spoken


def test_tc039_travel_warning_is_silent_when_travel_is_unknown_or_fits() -> None:
    unknown = visit("u", NOON - timedelta(minutes=50), 30, location=NOWHERE)
    fits = visit("f", NOON - timedelta(hours=3), 60, location=FOUR_KM_NORTH)
    for day in ([unknown], [fits]):
        assert travel_warning(_check(day, derive_neighbours(day, NOON, SLOT_END, HERE))) is None


# --- The stub answers the schedule check in the backend's shape (FR-050) -----------------------


def seed(
    backend: StubBackend,
    ref: str,
    start: datetime,
    *,
    location_id: str = "loc_bne_valley",
    business_id: str = "biz_salon_1",
    appointment_id: str | None = None,
    minutes: int = 45,
) -> None:
    backend._committed[f"seed:{ref}"] = Booking(
        booking_ref=ref,
        appointment_id=appointment_id,
        business_id=business_id,
        business_name=backend._business_name(business_id),
        location_id=location_id,
        timezone="Australia/Brisbane",
        service="Men's Haircut",
        staff_name="Marcus",
        start_at=start,
        end_at=start + timedelta(minutes=minutes),
        status=BookingStatus.CONFIRMED,
    )


async def test_tc050_the_stub_check_carries_travel_between_venues_four_km_apart() -> None:
    backend = StubBackend(now=NOW)
    # Booked at the Valley venue, finishing 10 minutes before a slot at the West End venue.
    seed(backend, "SQ_8001", NOON - timedelta(minutes=55), appointment_id="appt_a")

    check = await backend.check_schedule(
        USER, business_id="biz_salon_2", location_id=None, service="Men's Haircut", start_at=NOON
    )

    assert check.slot.location is not None and check.slot.location.id == "loc_bne_westend"
    assert check.travel_margin_minutes == 15
    assert [v.id for v in check.day] == ["appt_a"]
    assert check.day[0].services[0].name == "Men's Haircut"
    assert check.day[0].location.latitude is not None
    previous = check.previous
    assert previous is not None and previous.appointment_id == "appt_a"
    assert (previous.gap_minutes, previous.same_location) == (10, False)
    assert previous.walking is not None and previous.driving is not None
    assert previous.walking.travel_minutes == 63
    assert previous.driving.travel_minutes == 11
    assert previous.driving.shortfall_minutes == 16
    assert check.next is None


async def test_the_stub_check_flags_an_overlap_and_an_overlap_is_never_a_neighbour() -> None:
    backend = StubBackend(now=NOW)
    seed(backend, "SQ_8001", NOON - timedelta(minutes=15), appointment_id="appt_a")

    check = await backend.check_schedule(
        USER,
        business_id="biz_salon_1",
        location_id="loc_bne_valley",
        service="Men's Haircut",
        start_at=NOON,
    )

    assert check.overlaps == ["appt_a"]
    assert check.previous is None and check.next is None


async def test_tc035_the_booking_being_moved_is_not_a_clash_with_itself() -> None:
    backend = StubBackend(now=NOW)
    seed(backend, "SQ_8001", NOON, appointment_id="appt_a")
    moved = NOON + timedelta(minutes=15)

    hold = await capabilities.hold_reschedule_booking(USER, backend, "SQ_8001", moved)

    assert hold.booking_ref == "SQ_8001"
    # Positive controls: without the exclusion the booking clashes with its own slot, on the
    # backend's overlaps and through the create path.
    args = {
        "business_id": "biz_salon_1",
        "location_id": "loc_bne_valley",
        "service": "Men's Haircut",
    }
    unexcluded = await backend.check_schedule(USER, start_at=moved, **args)  # type: ignore[arg-type]
    assert unexcluded.overlaps == ["appt_a"]
    excluded = await backend.check_schedule(
        USER,
        start_at=moved,
        exclude_appointment_id="appt_a",
        **args,  # type: ignore[arg-type]
    )
    assert excluded.overlaps == []
    with pytest.raises(ScheduleConflict):
        await capabilities.hold_create_booking(
            USER, backend, "biz_salon_1", "Men's Haircut", "Marcus", moved, "loc_bne_valley"
        )


async def test_tc035_a_reschedule_still_clashes_with_a_different_booking() -> None:
    backend = StubBackend(now=NOW)
    seed(backend, "SQ_8001", NOON, appointment_id="appt_a")
    seed(backend, "SQ_8002", NOON + timedelta(hours=3), appointment_id="appt_b")

    with pytest.raises(ScheduleConflict):
        await capabilities.hold_reschedule_booking(
            USER, backend, "SQ_8001", NOON + timedelta(hours=3, minutes=10)
        )


async def test_a_reschedule_of_a_booking_with_no_appointment_id_is_still_excluded() -> None:
    backend = StubBackend(now=NOW)
    seed(backend, "SQ_8001", NOON)  # the stub's visit id falls back to the booking ref

    hold = await capabilities.hold_reschedule_booking(
        USER, backend, "SQ_8001", NOON + timedelta(minutes=15)
    )

    assert hold.booking_ref == "SQ_8001"


async def test_tc038_a_shortfall_proposes_anyway_and_the_readback_opens_with_it() -> None:
    backend = StubBackend(now=NOW)
    seed(backend, "SQ_8001", NOON - timedelta(minutes=55), appointment_id="appt_a")

    hold = await capabilities.hold_create_booking(
        USER, backend, "biz_salon_2", "Men's Haircut", "Marcus", NOON, "loc_bne_westend"
    )

    assert hold.summary.startswith(
        "Heads up: ten minutes after Sharp and Co. Barbers, about eleven minutes away."
    )
    # The proposal itself is intact behind the warning, and is held.
    assert "QuickClips Express" in hold.summary
    assert hold.hold_id in backend._holds
    for identifier in ("appt_a", "SQ_8001", "biz_salon", "loc_bne"):
        assert identifier not in hold.summary


async def test_tc038_no_shortfall_leaves_the_readback_untouched() -> None:
    backend = StubBackend(now=NOW)
    seed(backend, "SQ_8001", NOON - timedelta(hours=4), appointment_id="appt_a")

    hold = await capabilities.hold_create_booking(
        USER, backend, "biz_salon_2", "Men's Haircut", "Marcus", NOON, "loc_bne_westend"
    )

    assert "Heads up" not in hold.summary


async def test_tc039_unknown_travel_says_nothing_about_travel() -> None:
    backend = StubBackend(now=NOW)
    # The Newstead venue has no coordinates in the stub: 10 minutes before the slot, travel unknown.
    seed(
        backend,
        "SQ_8001",
        NOON - timedelta(minutes=55),
        location_id="loc_bne_newstead",
        business_id="biz_salon_3",
        appointment_id="appt_a",
    )

    check = await backend.check_schedule(
        USER, business_id="biz_salon_2", location_id=None, service="Men's Haircut", start_at=NOON
    )
    assert check.previous is not None and check.previous.driving is not None
    assert check.previous.driving.travel_minutes is None
    assert check.previous.driving.shortfall_minutes is None

    hold = await capabilities.hold_create_booking(
        USER, backend, "biz_salon_2", "Men's Haircut", "Marcus", NOON, "loc_bne_westend"
    )
    lowered = hold.summary.lower()
    assert "heads up" not in lowered and "drive" not in lowered and "travel" not in lowered


async def test_the_stub_hold_ends_at_the_catalogued_duration() -> None:
    backend = StubBackend(now=NOW)

    hold = await capabilities.hold_create_booking(
        USER, backend, "biz_salon_2", "Men's Haircut", "Marcus", NOON, "loc_bne_westend"
    )

    assert hold.end_at == NOON + timedelta(minutes=30)  # biz_salon_2 catalogues 30 minutes


# --- The standalone read tool: check_schedule_conflicts (#146; FR-040..042, INV-003, EC-007) ----

import json  # noqa: E402
import re  # noqa: E402
from typing import Any  # noqa: E402

from concierge import tools as tools_module  # noqa: E402
from concierge.tools import TOOL_SCOPES, build_tools  # noqa: E402
from concierge.tools.handles import InMemoryHandleStore  # noqa: E402
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY  # noqa: E402
from tests.unit.vendor_boundary_detector import (  # noqa: E402
    assert_no_identifier_reached_the_vendor,
)

APPT_CLASH = "7c9e6679-7425-40de-944b-e07fc1f90ae7"
APPT_NEAR = "0b9a2c1e-31d4-4f6a-9a55-5d7f3d1c8e42"
APPT_P = "5f2b8a47-9d3e-4c10-8b6f-1e2a3c4d5e6f"
APPT_Q = "a1b2c3d4-e5f6-4a7b-8c9d-0e1f2a3b4c5d"
TOOL = "check_schedule_conflicts"


def _tool_harness(
    backend: StubBackend, principal: Principal = USER
) -> tuple[Any, dict[str, Any], InMemoryHandleStore]:
    store = InMemoryHandleStore()
    catalog = {t.name: t for t in build_tools(backend, handle_store=store)}
    config = {"configurable": {PRINCIPAL_CONFIG_KEY: principal, "thread_id": "u1:s"}}
    return catalog, config, store


async def _call(catalog: dict[str, Any], config: dict[str, Any], **args: Any) -> Any:
    message = await catalog[TOOL].ainvoke(
        {"name": TOOL, "args": args, "id": "c1", "type": "tool_call"}, config
    )
    return message.content


def _seed_clash_and_shortfall(backend: StubBackend) -> list[Booking]:
    # Overlaps a 12:00 slot at the Valley venue, and a West End visit ends 10 minutes before it
    # (11 minutes' drive + 15 margin - 10 gap = a 16 minute shortfall).
    seed(backend, "SQ_8001", NOON - timedelta(minutes=15), appointment_id=APPT_CLASH)
    seed(
        backend,
        "SQ_8002",
        NOON - timedelta(minutes=55),
        business_id="biz_salon_2",
        location_id="loc_bne_westend",
        appointment_id=APPT_NEAR,
    )
    return [backend._committed["seed:SQ_8001"], backend._committed["seed:SQ_8002"]]  # type: ignore[list-item]


AT_NOON_IN_THE_VALLEY = {
    "start_at": NOON.isoformat(),
    "business_id": "biz_salon_1",
    "service": "Men's Haircut",
    "location_id": "loc_bne_valley",
}
CLASH_NEXT_STEP = "Tell the caller; offer another time, moving that booking, or cancelling it."
PAIR_NEXT_STEP = "Tell the caller which bookings overlap; offer moving or cancelling one of them."


async def _invoke(catalog: dict[str, Any], config: dict[str, Any], name: str, **args: Any) -> Any:
    return await catalog[name].ainvoke(
        {"name": name, "args": args, "id": "c0", "type": "tool_call"}, config
    )


async def _listed_handles(catalog: dict[str, Any], config: dict[str, Any]) -> list[str]:
    """The ``booking_ref`` handles a ``my_bookings`` result gives the caller's bookings."""
    message = await _invoke(catalog, config, "my_bookings")
    return [row["booking_ref"] for row in json.loads(message.content)]


async def test_tc040_the_timed_check_reports_the_clash_and_the_travel_shortfall(
    pin_capability_clock: Callable[[datetime], None],
) -> None:
    pin_capability_clock(NOW)
    backend = StubBackend(now=NOW)
    seeded = _seed_clash_and_shortfall(backend)
    catalog, config, store = _tool_harness(backend)

    result = await _call(catalog, config, **AT_NOON_IN_THE_VALLEY)
    data = json.loads(result)

    ref = data["with"][0]["ref"]
    assert data == {
        "clash": True,
        "with": [
            {
                "service": "Men's Haircut",
                "business": "Sharp and Co. Barbers",
                "when": (
                    "Monday the twentieth of July, from quarter to twelve in the morning until "
                    "half past twelve in the afternoon, Brisbane time"
                ),
                "ref": ref,
            }
        ],
        "next_step": CLASH_NEXT_STEP,
    }
    # The ref is the clashing booking's own handle: the one `my_bookings` gives it, which the
    # cancel tool takes as its `booking_ref` (FR-017/019, INV-003).
    assert await store.resolve("u1:s", ref) == "SQ_8001"
    assert ref in await _listed_handles(catalog, config)
    cancel = await _invoke(catalog, config, "hold_cancel_booking", booking_ref=ref)
    assert cancel.artifact is not None and cancel.artifact["booking_ref"] == "SQ_8001"
    # Positive control for the absence below: the seeded bookings really carry these identifiers.
    assert {b.appointment_id for b in seeded} == {APPT_CLASH, APPT_NEAR}
    assert_no_identifier_reached_the_vendor(result, *seeded)

    # The same day with the clash gone: the shortfall to the West End booking is the one note.
    backend._committed["seed:SQ_8001"].status = BookingStatus.CANCELLED  # type: ignore[union-attr]
    assert json.loads(await _call(catalog, config, **AT_NOON_IN_THE_VALLEY)) == {
        "clash": False,
        "note": (
            "Heads up: QuickClips Express ends at 11:50 am, about eleven minutes away; ten "
            "minutes to get there."
        ),
    }


async def test_tc040_a_free_time_is_clear() -> None:
    backend = StubBackend(now=NOW)
    _seed_clash_and_shortfall(backend)
    catalog, config, _ = _tool_harness(backend)

    result = await _call(
        catalog,
        config,
        start_at=(NOON + timedelta(hours=5)).isoformat(),
        business_id="biz_salon_1",
        service="Men's Haircut",
        location_id="loc_bne_valley",
    )

    assert json.loads(result) == {"clash": False}


async def test_tc040_unknown_travel_says_nothing() -> None:
    backend = StubBackend(now=NOW)
    seed(
        backend,
        "SQ_8003",
        NOON - timedelta(minutes=55),
        business_id="biz_salon_2",
        location_id="loc_bne_westend",
        appointment_id=APPT_NEAR,
    )
    real = backend.check_schedule
    strip = True

    async def without_coordinates(*args: Any, **kwargs: Any) -> ScheduleCheck:
        check = await real(*args, **kwargs)
        if not strip:
            return check
        nowhere = ScheduleLocation(id="loc_x", name="X", timezone="Australia/Brisbane")
        day = [v.model_copy(update={"location": nowhere}) for v in check.day]
        slot_here = check.slot.model_copy(update={"location": HERE})
        previous = derive_neighbours(day, check.slot.start_at, check.slot.end_at, HERE)[0]
        return check.model_copy(update={"day": day, "slot": slot_here, "previous": previous})

    backend.check_schedule = without_coordinates  # type: ignore[method-assign]
    catalog, config, _ = _tool_harness(backend)

    assert json.loads(await _call(catalog, config, **AT_NOON_IN_THE_VALLEY)) == {"clash": False}
    # Positive control: with its coordinates the same neighbour is a shortfall, and is noted.
    strip = False
    assert "note" in json.loads(await _call(catalog, config, **AT_NOON_IN_THE_VALLEY))


async def test_tc040_a_time_without_a_business_and_service_asks_for_them() -> None:
    backend = StubBackend(now=NOW)
    catalog, config, _ = _tool_harness(backend)
    calls: list[Any] = []
    real = backend.check_schedule

    async def spy(*args: Any, **kwargs: Any) -> ScheduleCheck:
        calls.append(kwargs)
        return await real(*args, **kwargs)

    backend.check_schedule = spy  # type: ignore[method-assign]

    text = await _call(catalog, config, start_at=NOON.isoformat())

    assert "business and a service" in text
    assert calls == []
    # Positive control: with both given the same call does reach the backend, exactly once.
    await _call(
        catalog, config, start_at=NOON.isoformat(), business_id="biz_salon_1", service="Cut"
    )
    assert len(calls) == 1


def _seed_overlapping_pair(backend: StubBackend) -> list[Booking]:
    day = NOON + timedelta(days=3)
    seed(backend, "SQ_9001", day, appointment_id=APPT_P, minutes=60)
    seed(backend, "SQ_9002", day + timedelta(minutes=30), appointment_id=APPT_Q, minutes=60)
    seed(backend, "SQ_9003", day + timedelta(hours=4), minutes=60)
    return [backend._committed[f"seed:SQ_900{i}"] for i in (1, 2, 3)]  # type: ignore[misc]


async def test_tc041_the_scan_reports_each_overlapping_pair_with_handles(
    pin_capability_clock: Callable[[datetime], None],
) -> None:
    pin_capability_clock(NOW)
    backend = StubBackend(now=NOW)
    seeded = _seed_overlapping_pair(backend)
    # A cancelled booking sitting on the same hour is not an active clash (EC-003).
    seed(backend, "SQ_9004", NOON + timedelta(days=3, minutes=15), minutes=60)
    backend._committed["seed:SQ_9004"].status = BookingStatus.CANCELLED  # type: ignore[union-attr]
    catalog, config, store = _tool_harness(backend)

    data = json.loads(await _call(catalog, config))

    first_ref, second_ref = (booking["ref"] for booking in data["pairs"][0])
    assert data == {
        "clash": True,
        "pairs": [
            [
                {
                    "service": "Men's Haircut",
                    "business": "Sharp and Co. Barbers",
                    "when": "Thursday the twenty-third of July, from midday until one in the "
                    "afternoon, Brisbane time",
                    "ref": first_ref,
                },
                {
                    "service": "Men's Haircut",
                    "business": "Sharp and Co. Barbers",
                    "when": "Thursday the twenty-third of July, from half past twelve in the "
                    "afternoon until half past one in the afternoon, Brisbane time",
                    "ref": second_ref,
                },
            ]
        ],
        "next_step": PAIR_NEXT_STEP,
    }
    # The model can act on either booking: each ref is the handle `my_bookings` gives it, and
    # resolves back to the real reference (FR-017/021).
    listed = await _listed_handles(catalog, config)
    for ref, real_ref in ((first_ref, "SQ_9001"), (second_ref, "SQ_9002")):
        assert ref.startswith("h_") and ref in listed
        assert await store.resolve("u1:s", ref) == real_ref
    assert_no_identifier_reached_the_vendor(json.dumps(data), *seeded)


async def test_tc040_a_clash_in_another_year_names_the_year(
    pin_capability_clock: Callable[[datetime], None],
) -> None:
    # The same July bookings as above, asked about a year earlier: the year is no longer implied.
    last_year = NOW.replace(year=NOW.year - 1)
    backend = StubBackend(now=NOW)
    _seed_clash_and_shortfall(backend)
    catalog, config, _ = _tool_harness(backend)

    pin_capability_clock(last_year)
    timed = json.loads(await _call(catalog, config, **AT_NOON_IN_THE_VALLEY))

    assert timed["with"][0]["when"].startswith(
        "Monday the twentieth of July twenty twenty-six, from quarter to twelve"
    )
    # The capability takes the same clock as an argument, and the scan speaks it the same way.
    scanned = StubBackend(now=NOW)
    _seed_overlapping_pair(scanned)
    report = await capabilities.check_schedule_conflicts(USER, scanned, now=last_year)
    assert [entry["when"].split(",")[0] for entry in report.pairs[0]] == [
        "Thursday the twenty-third of July twenty twenty-six"
    ] * 2


async def test_tc041_no_overlap_is_clear_and_the_scan_ignores_past_bookings() -> None:
    backend = StubBackend(now=NOW)
    seed(backend, "SQ_9101", NOON + timedelta(days=3), minutes=60)
    seed(backend, "SQ_9102", NOON + timedelta(days=3, hours=2), minutes=60)
    # An overlapping pair that is already completed is history, not upcoming.
    seed(backend, "SQ_9103", NOON + timedelta(days=5), minutes=60)
    seed(backend, "SQ_9104", NOON + timedelta(days=5, minutes=10), minutes=60)
    for ref in ("SQ_9103", "SQ_9104"):
        backend._committed[f"seed:{ref}"].status = BookingStatus.COMPLETED  # type: ignore[union-attr]
    catalog, config, _ = _tool_harness(backend)

    data = json.loads(await _call(catalog, config))

    assert data == {"clash": False}
    # Positive control: the same scan does find the pair once they are active upcoming bookings.
    for ref in ("SQ_9103", "SQ_9104"):
        backend._committed[f"seed:{ref}"].status = BookingStatus.CONFIRMED  # type: ignore[union-attr]
    found = json.loads(await _call(catalog, config))
    assert found["clash"] is True and len(found["pairs"]) == 1


async def test_tc042_the_tool_requires_the_bookings_read_scope() -> None:
    assert TOOL_SCOPES[TOOL] == "bookings:read"
    backend = StubBackend(now=NOW)
    _seed_overlapping_pair(backend)
    calls: list[str] = []
    real = backend.my_bookings

    async def spy(*args: Any, **kwargs: Any) -> list[Booking]:
        calls.append("my_bookings")
        return await real(*args, **kwargs)

    backend.my_bookings = spy  # type: ignore[method-assign]

    denied_catalog, config, _ = _tool_harness(
        backend, Principal(user_id="u1", scopes=frozenset({"availability:read"}))
    )
    refusal = await _call(denied_catalog, config)
    assert "bookings:read" in refusal and "refusing to act" in refusal
    assert calls == []

    # Positive control: a token that carries the scope reaches the backend and gets an answer.
    granted_catalog, config, _ = _tool_harness(
        backend, Principal(user_id="u1", scopes=frozenset({"bookings:read"}))
    )
    assert json.loads(await _call(granted_catalog, config))["pairs"]
    assert calls


async def test_tc082_the_tool_is_a_read_and_the_conflict_check_never_writes() -> None:
    from concierge.tools import SIDE_EFFECTING_TOOLS

    assert TOOL not in SIDE_EFFECTING_TOOLS
    backend = StubBackend(now=NOW)
    _seed_clash_and_shortfall(backend)
    before = dict(backend._committed)
    holds_before = dict(backend._holds)
    catalog, config, _ = _tool_harness(backend)

    await _call(catalog, config)
    await _call(
        catalog, config, start_at=NOON.isoformat(), business_id="biz_salon_1", service="Cut"
    )

    assert backend._committed == before and backend._holds == holds_before


async def test_tc066_neither_mode_reaches_the_model_with_an_identifier() -> None:
    backend = StubBackend(now=NOW)
    seeded = _seed_clash_and_shortfall(backend) + _seed_overlapping_pair(backend)
    catalog, config, _ = _tool_harness(backend)

    timed = await _call(
        catalog,
        config,
        start_at=NOON.isoformat(),
        business_id="biz_salon_1",
        service="Men's Haircut",
        location_id="loc_bne_valley",
    )
    scan = await _call(catalog, config)

    assert json.loads(timed)["with"] and json.loads(scan)["pairs"]
    for payload in (timed, scan):
        assert_no_identifier_reached_the_vendor(payload, *seeded)
        for appointment_id in (APPT_CLASH, APPT_NEAR, APPT_P, APPT_Q):
            assert appointment_id not in payload
        assert "appointment_id" not in payload
        # No ISO time, zone id or figure either: the only digits are inside the opaque refs.
        spoken = re.sub(r'"h_[0-9a-f]+"', '""', payload)
        assert not re.search(r"\d", spoken), spoken
        assert "Australia/" not in spoken


async def test_tc067_positive_control_unsubstituted_nested_bookings_are_detected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = StubBackend(now=NOW)
    seeded = _seed_overlapping_pair(backend)
    catalog, config, _ = _tool_harness(backend)

    async def identity(store: Any, cfg: Any, records: list[dict]) -> list:
        return records

    monkeypatch.setattr(tools_module, "_substitute_all", identity)
    leaky = await _call(catalog, config)

    with pytest.raises(AssertionError, match="SQ_9001"):
        assert_no_identifier_reached_the_vendor(leaky, *seeded)
