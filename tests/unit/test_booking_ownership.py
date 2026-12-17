"""Ownership scoping in ``StubBackend`` (#58) — makes FR-010's real refusal path reachable.

Before #58 the stub could not express "a booking that exists but is not yours": ``my_bookings``
returned every committed booking to every principal, and no foreign-owned booking existed at all,
so the ownership-refusal golden scenario could only ever exercise not-found. The stub now seeds
one booking (``SQ_0999``) owned by a different user and scopes ``my_bookings`` to the caller —
bookings with no recorded owner stay visible (backward-compatible for tests seeding
``_committed`` directly); only a ref explicitly owned by someone else is hidden.
"""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest

from concierge.tools import capabilities
from concierge.tools.backend import BackendError, StubBackend
from concierge.tools.contracts import Booking
from concierge.tools.principal import Principal

NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
USER = Principal(user_id="u1")
OTHER = Principal(user_id="u2")
MARCUS_SLOT = datetime(2026, 7, 20, 15, 0, tzinfo=ZoneInfo("Australia/Brisbane"))


async def test_seeded_foreign_booking_never_appears_in_my_bookings() -> None:
    backend = StubBackend(now=NOW)
    assert await backend.my_bookings(USER) == []


async def test_acting_on_the_foreign_owned_ref_is_refused_as_not_yours() -> None:
    backend = StubBackend(now=NOW)
    with pytest.raises(BackendError, match="not one of this user's bookings"):
        await capabilities._owned_booking(USER, backend, "SQ_0999")


async def test_own_committed_booking_is_visible_and_the_foreign_one_stays_hidden() -> None:
    backend = StubBackend(now=NOW)
    hold = await capabilities.hold_create_booking(
        USER,
        backend,
        business_id="biz_salon_1",
        service="Men's Haircut",
        staff_name="Marcus",
        start_at=MARCUS_SLOT,
        location_id="loc_bne_valley",
    )
    booked = await backend.confirm_hold(USER, hold.hold_id, "idem-own-1")
    assert isinstance(booked, Booking)
    mine = await backend.my_bookings(USER)
    assert [b.booking_ref for b in mine] == [booked.booking_ref]


async def test_another_user_does_not_see_a_booking_committed_by_the_caller() -> None:
    backend = StubBackend(now=NOW)
    hold = await capabilities.hold_create_booking(
        USER,
        backend,
        business_id="biz_salon_1",
        service="Men's Haircut",
        staff_name="Marcus",
        start_at=MARCUS_SLOT,
        location_id="loc_bne_valley",
    )
    await backend.confirm_hold(USER, hold.hold_id, "idem-own-2")
    assert await backend.my_bookings(OTHER) == []
