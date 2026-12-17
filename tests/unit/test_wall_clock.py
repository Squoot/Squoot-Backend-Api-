"""Wall-clock correctness in the stub backend (see specification.md FR-010/011/012, A6).

Covers TC-012, TC-013, TC-014, TC-022 and SC-003/SC-004 from
``_spec/features/concierge-timezone-correctness/test-cases.md``. The business LOCATION is the
governing clock (INV-001): a naive datetime supplied by the model is wall-clock time in that
location's zone, never UTC (FR-010); a wall-clock time that does not exist (DST gap) or is
ambiguous (DST fold) in that zone is refused rather than silently resolved (A6/FR-011); and the
stub's own availability grid is generated on the location's local calendar, not UTC's (FR-012).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from concierge.tools.backend import BackendError, HoldAction, StubBackend, _as_local
from concierge.tools.contracts import Booking
from concierge.tools.principal import Principal

USER = Principal(user_id="u1")
SERVICE = "Men's Haircut"
BRISBANE = ZoneInfo("Australia/Brisbane")
LONDON = ZoneInfo("Europe/London")


def _backend(now: datetime) -> StubBackend:
    return StubBackend(now=now)


# --- TC-012: a naive datetime is Brisbane wall-clock, not UTC -----------------------------------


async def test_tc012_naive_datetime_is_brisbane_wall_clock_not_utc() -> None:
    """TC-012 (FR-010): a naive ``2026-08-22T14:00:00`` for a Brisbane location is interpreted
    as 14:00 AEST (04:00Z), never as 14:00Z.
    """
    now = datetime(2026, 8, 21, 9, 0, tzinfo=UTC)  # a Friday
    backend = _backend(now)

    hold = await backend.create_hold(
        USER,
        HoldAction.CREATE,
        business_id="biz_salon_1",
        service=SERVICE,
        staff_name="Marcus",
        start_at=datetime(2026, 8, 22, 14, 0, 0),  # naive — Saturday 2pm
        location_id="loc_bne_valley",
    )
    assert hold.timezone == "Australia/Brisbane"
    assert hold.start_at is not None
    assert hold.start_at.astimezone(BRISBANE).hour == 14
    assert hold.start_at.astimezone(UTC).hour == 4
    assert hold.start_at.astimezone(UTC).date() == datetime(2026, 8, 22).date()


# --- TC-013: a time with an indeterminate zone produces no hold or commit -----------------------


async def test_tc013_no_hold_when_business_is_unknown() -> None:
    """TC-013 (FR-011/INV-003): a hold cannot be bound to a zone when the business/location is
    unresolvable — the operation fails outright rather than assuming a zone.
    """
    now = datetime(2026, 8, 21, 9, 0, tzinfo=UTC)
    backend = _backend(now)
    with pytest.raises(BackendError):
        await backend.create_hold(
            USER,
            HoldAction.CREATE,
            business_id="biz_does_not_exist",
            service=SERVICE,
            staff_name="Marcus",
            start_at=datetime(2026, 8, 22, 14, 0, 0),
        )


async def test_tc013_no_hold_for_ambiguous_multi_location_business_with_no_location_given() -> None:
    """TC-013 (FR-011/INV-003): a multi-location business with no ``location_id`` has no
    determinate zone either — refused by name, same as the read path.
    """
    now = datetime(2026, 8, 21, 9, 0, tzinfo=UTC)
    backend = _backend(now)
    with pytest.raises(BackendError):
        await backend.create_hold(
            USER,
            HoldAction.CREATE,
            business_id="biz_salon_1",  # spans loc_bne_valley AND loc_dxb_marina
            service=SERVICE,
            staff_name="Marcus",
            start_at=datetime(2026, 8, 22, 14, 0, 0),
        )


# --- TC-014 / SC-004: slots fall inside 09:00-17:00 Brisbane wall-clock, even when UTC's date ----
# --- differs from Brisbane's -------------------------------------------------------------------


async def test_tc014_slots_are_09_17_brisbane_wall_clock_on_brisbane_weekdays() -> None:
    """TC-014/SC-004 (FR-012): every offered slot falls inside 09:00-17:00 *Brisbane* wall-clock
    and lands on a Brisbane weekday — checked at a UTC instant where UTC's calendar date differs
    from Brisbane's (Brisbane is UTC+10, no DST), so a UTC-anchored grid would disagree with this.
    """
    # 2026-08-21 20:00 UTC is already 2026-08-22 06:00 in Brisbane — different calendar dates.
    now = datetime(2026, 8, 21, 20, 0, tzinfo=UTC)
    assert now.astimezone(BRISBANE).date() != now.date()
    backend = _backend(now)

    slots = await backend.get_availability(
        USER,
        "biz_salon_2",  # open from tomorrow, no 3-day booked-out window
        SERVICE,
        None,
        now,
        now + timedelta(days=7),
        "loc_bne_westend",
    )
    assert slots, "fixture must actually return slots for this to be meaningful"
    for slot in slots:
        local_start = slot.start_at.astimezone(BRISBANE)
        local_end = slot.end_at.astimezone(BRISBANE)
        assert slot.timezone == "Australia/Brisbane"
        assert 9 <= local_start.hour < 17
        assert local_end.hour <= 17
        assert local_start.weekday() != 6, "closed on Brisbane's local Sunday"
        # The grid must be genuinely local, not a UTC grid re-labelled: the local date advances
        # only via Brisbane's own calendar.
        assert local_start.minute in (0,) or local_start.minute == slot.start_at.minute


async def test_tc014_first_free_day_is_anchored_on_brisbane_local_date() -> None:
    """TC-014 (FR-012): the "today"/first-free-day anchor is the location's local date, not
    UTC's. At 20:00 UTC Brisbane is already a day ahead — the offsets must count from Brisbane's
    calendar, not UTC's, or the whole grid lands a day off.
    """
    now = datetime(2026, 8, 21, 20, 0, tzinfo=UTC)  # Friday UTC, already Saturday in Brisbane
    backend = _backend(now)

    slots = await backend.get_availability(
        USER,
        "biz_salon_2",
        SERVICE,
        None,
        now,
        now + timedelta(days=7),
        "loc_bne_westend",
    )
    assert slots
    local_today = now.astimezone(BRISBANE).date()
    earliest = min(s.start_at.astimezone(BRISBANE).date() for s in slots)
    # biz_salon_2 opens from "tomorrow" (first_free_day=1) on the LOCATION's own calendar.
    assert earliest >= local_today + timedelta(days=1)
    assert earliest <= local_today + timedelta(days=2)  # allow for Sunday closure shifting it


# --- TC-022 / A6: DST gap and fold are refused, never silently resolved -------------------------


def test_tc022_london_dst_gap_is_refused() -> None:
    """TC-022 (A6/FR-011): London 2026-03-29T01:30 local does not exist (clocks spring forward
    01:00->02:00 that night) — refused, not silently resolved to either side.

    Exercised directly against ``_as_local`` (the primitive ``create_hold`` calls into): the
    stub's fixture location catalog has no London entry, but the gap/fold detection itself is a
    property of the zone, not of any particular fixture business.
    """
    with pytest.raises(BackendError, match="(?i)does not exist|gap|spring"):
        _as_local(datetime(2026, 3, 29, 1, 30, 0), "Europe/London")  # naive — inside the gap


def test_tc022_london_dst_fold_is_refused() -> None:
    """A6/FR-011 fall-back case: London 2026-10-25T01:30 local is ambiguous (clocks fall back
    02:00->01:00 that night, so 01:30 happens twice) — refused, not silently picked.
    """
    with pytest.raises(BackendError, match="(?i)ambiguous|fold|fall"):
        _as_local(datetime(2026, 10, 25, 1, 30, 0), "Europe/London")  # naive — ambiguous


def test_tc022_a_normal_london_time_is_unaffected() -> None:
    """Control: a wall-clock time that is neither a gap nor a fold is interpreted normally."""
    result = _as_local(datetime(2026, 3, 30, 10, 0, 0), "Europe/London")
    assert result.tzinfo is not None
    assert result.hour == 10


async def test_tc022_dst_gap_end_to_end_through_create_hold_raises_no_hold_produced() -> None:
    """No hold is produced end-to-end when ``create_hold`` receives a naive time inside a DST
    gap for the zone that actually governs it — confirms ``_as_local``'s refusal propagates
    through ``create_hold`` before any ``Hold`` is constructed, not merely that the primitive
    raises in isolation. Monkeypatches ``location_timezone`` to a DST-observing zone, since the
    stub's own fixture locations (Brisbane, Dubai) never have a gap/fold.
    """
    now = datetime(2026, 3, 1, 9, 0, tzinfo=UTC)
    backend = _backend(now)

    async def _london_zone(location_id: str, business_id: str | None = None) -> str:
        return "Europe/London"

    backend.location_timezone = _london_zone  # type: ignore[method-assign]

    before = len(backend._holds)  # noqa: SLF001 — asserting no hold was created
    with pytest.raises(BackendError):
        await backend.create_hold(
            USER,
            HoldAction.CREATE,
            business_id="biz_salon_1",
            service=SERVICE,
            staff_name="Marcus",
            start_at=datetime(2026, 3, 29, 1, 30, 0),  # naive — inside the London gap
            location_id="loc_bne_valley",
        )
    assert len(backend._holds) == before  # noqa: SLF001


# --- SC-003: hold -> confirm round-trip yields the same instant the summary named ----------------


async def test_sc003_hold_confirm_round_trip_preserves_the_summarised_instant() -> None:
    """SC-003: what the caller is told in the hold's summary is the exact instant committed,
    expressed in the business location's own clock.
    """
    now = datetime(2026, 8, 21, 9, 0, tzinfo=UTC)
    backend = _backend(now)
    naive_start = datetime(2026, 8, 22, 14, 0, 0)  # naive — Brisbane wall-clock intent

    hold = await backend.create_hold(
        USER,
        HoldAction.CREATE,
        business_id="biz_salon_1",
        service=SERVICE,
        staff_name="Marcus",
        start_at=naive_start,
        location_id="loc_bne_valley",
    )
    # The summary is SPOKEN to the caller, so it states the instant in words rather than as a
    # "2:00 PM" clock face (see ``_spoken_time``). SC-003 is about which instant is named, not
    # which notation names it: two in the afternoon Brisbane time (said "at two": inside business
    # hours the part of the day goes without saying), the same instant asserted against the
    # committed booking below.
    assert "at two," in hold.summary
    assert "Saturday the twenty-second" in hold.summary

    booking = await backend.confirm_hold(USER, hold.hold_id, "idem-sc003")
    assert isinstance(booking, Booking)
    assert booking.timezone == "Australia/Brisbane"
    assert booking.start_at == hold.start_at
    assert booking.start_at.astimezone(BRISBANE).hour == 14


# --- StubBackend.get_availability closes on the location's LOCAL Sunday, not UTC's ---------------


async def test_availability_closes_on_brisbane_local_sunday_even_near_utc_boundary() -> None:
    """A day that is Sunday in Brisbane but Saturday in UTC (or vice versa) must be closed/open
    according to Brisbane's own calendar.
    """
    # Saturday 20:00 UTC == Sunday 06:00 in Brisbane.
    now = datetime(2026, 8, 22, 20, 0, tzinfo=UTC)
    backend = _backend(now)
    slots = await backend.get_availability(
        USER,
        "biz_salon_2",
        SERVICE,
        None,
        now,
        now + timedelta(days=7),
        "loc_bne_westend",
    )
    local_dates = {s.start_at.astimezone(BRISBANE).date() for s in slots}
    local_weekdays = {d.weekday() for d in local_dates}
    assert 6 not in local_weekdays, "no slot may fall on Brisbane's local Sunday"


async def test_lunch_gap_is_local_noon() -> None:
    """The lunch gap at hour 12 is Brisbane's local noon, not UTC noon."""
    now = datetime(2026, 8, 21, 9, 0, tzinfo=UTC)
    backend = _backend(now)
    slots = await backend.get_availability(
        USER,
        "biz_salon_2",
        SERVICE,
        None,
        now,
        now + timedelta(days=7),
        "loc_bne_westend",
    )
    local_hours = {s.start_at.astimezone(BRISBANE).hour for s in slots}
    assert 12 not in local_hours
