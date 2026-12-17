"""A booking still being paid for no longer stops every new booking on that day.

Go added ``AppointmentStatusPaymentPending`` (9) for a booking whose client is still paying its
prepayment (service-prepayment FR-024): "it holds its slot until payment_expires_at". The schedule
check's ``day`` carries the caller's bookings with their status, and ``ScheduleCheck`` validated
that status against an enum that stopped at 8. One payment-pending booking on the checked day made
the whole check unreadable, so every proposal for that day was refused as "could not be checked"
(dev, 2026-11-27 10:18Z: ``schedule-check -> 200`` on Go, ``verdict=unchecked`` here, twice).

Now 9 is known and active (it holds its slot, so it clashes), and any status newer still is kept
as ``unknown`` (active, fail safe) rather than failing the check: the same rule ``my_bookings``
already follows.
"""

from __future__ import annotations

import pytest

from concierge.tools import capabilities
from concierge.tools.backend_http import HOLDS_PATH, PREPAYMENT_QUOTE_PATH, SCHEDULE_CHECK_PATH
from concierge.tools.conflicts import ACTIVE_STATUSES, ScheduleConflict
from concierge.tools.contracts import BookingStatus
from tests.unit.test_backend_http_writes import (
    ALICE,
    APPT_PREV,
    BIZ,
    LOC,
    START,
    Server,
    _check,
    _visit,
    make_backend,
)


def test_payment_pending_is_go_status_nine_and_holds_its_slot() -> None:
    assert BookingStatus(9) is BookingStatus.PAYMENT_PENDING
    assert BookingStatus.PAYMENT_PENDING in ACTIVE_STATUSES


def _day_with(status: int, *, overlapping: bool) -> Server:
    # The slot is 02:00-02:30Z. Earlier visit 01:00-01:50Z; an overlapping one 02:10-02:40Z.
    start, end = (
        ("2026-07-17T02:10:00Z", "2026-07-17T02:40:00Z")
        if overlapping
        else ("2026-07-17T01:00:00Z", "2026-07-17T01:50:00Z")
    )
    return Server(_check(day=[_visit(APPT_PREV, start, end, status=status)], previous=None))


@pytest.mark.parametrize("status", [9, 42])
async def test_a_day_holding_a_newer_status_still_proposes(status: int) -> None:
    server = _day_with(status, overlapping=False)

    hold = await capabilities.hold_create_booking(
        ALICE, make_backend(server), BIZ, "Men's Haircut", "Marcus", START, LOC
    )

    assert [r.url.path for r in server.writes] == [
        SCHEDULE_CHECK_PATH,
        HOLDS_PATH,
        PREPAYMENT_QUOTE_PATH,
    ]
    assert "QuickClips Express" in hold.summary


@pytest.mark.parametrize("status", [9, 42])
async def test_a_newer_status_over_the_slot_is_a_clash_not_unchecked(status: int) -> None:
    server = _day_with(status, overlapping=True)

    with pytest.raises(ScheduleConflict):
        await capabilities.hold_create_booking(
            ALICE, make_backend(server), BIZ, "Men's Haircut", "Marcus", START, LOC
        )
    # Nothing proposed: the check ran, the proposal never did.
    assert [r.url.path for r in server.writes] == [SCHEDULE_CHECK_PATH]
