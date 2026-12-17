"""Timezone correctness at the tool contract boundary (INV-001/002/003; see specification.md).

Covers TC-001, TC-002, TC-003, TC-019, TC-023, TC-024 from
``_spec/features/concierge-timezone-correctness/test-cases.md``. The governing clock for any
slot, booking, hold or waitlist entry is the timezone of the business LOCATION it concerns — never
the caller, never UTC by default — and a time value with no determinate zone must be rejected at
the boundary rather than silently defaulted (INV-003).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from concierge.tools.backend import StubBackend
from concierge.tools.contracts import Booking, BookingStatus, Hold, HoldAction, Slot, WaitlistEntry
from concierge.tools.principal import Principal

USER = Principal(user_id="u1")
NOW = datetime(2026, 8, 21, 9, 0, tzinfo=UTC)  # a Friday
SERVICE = "Men's Haircut"


def _backend() -> StubBackend:
    return StubBackend(now=NOW)


# --- TC-001: every slot carries its location's IANA zone ----------------------------------------


async def test_tc001_every_slot_carries_its_location_zone() -> None:
    """TC-001 (FR-001): a Brisbane location's slots each carry Australia/Brisbane."""
    backend = _backend()
    slots = await backend.get_availability(
        USER, "biz_salon_2", SERVICE, None, NOW, NOW + timedelta(days=7)
    )
    assert slots, "fixture must actually return slots for this to be a meaningful assertion"
    for slot in slots:
        assert slot.timezone == "Australia/Brisbane"
        assert slot.location_id == "loc_bne_westend"
        assert slot.start_at.tzinfo is not None
        assert slot.end_at.tzinfo is not None


# --- TC-002: booking, hold and waitlist entry at a Dubai location ------------------------------


async def test_tc002_booking_hold_and_waitlist_entry_resolve_to_dubai() -> None:
    """TC-002 (FR-002): a confirmed booking, a pending hold and a waitlist entry at a Dubai
    location each carry, or resolve to, Asia/Dubai.
    """
    backend = _backend()

    hold = await backend.create_hold(
        USER,
        HoldAction.CREATE,
        business_id="biz_salon_1",
        service=SERVICE,
        staff_name="Marcus",
        start_at=NOW + timedelta(days=4),
        location_id="loc_dxb_marina",
    )
    assert hold.timezone == "Asia/Dubai"

    booking = await backend.confirm_hold(USER, hold.hold_id, "idem-tc002-booking")
    assert isinstance(booking, Booking)
    assert booking.timezone == "Asia/Dubai"
    assert booking.location_id == "loc_dxb_marina"

    waitlist_hold = await backend.create_hold(
        USER,
        HoldAction.JOIN_WAITLIST,
        business_id="biz_salon_1",
        service=SERVICE,
        preferred_from=NOW + timedelta(days=1),
        preferred_until=NOW + timedelta(days=2),
        location_id="loc_dxb_marina",
    )
    assert waitlist_hold.timezone == "Asia/Dubai"

    entry = await backend.confirm_hold(USER, waitlist_hold.hold_id, "idem-tc002-waitlist")
    assert isinstance(entry, WaitlistEntry)
    assert entry.timezone == "Asia/Dubai"


# --- TC-003: a provider's machine-readable zone is distinct from its human-readable area --------


async def test_tc003_provider_has_a_machine_readable_zone_distinct_from_area() -> None:
    """TC-003 (FR-003): the provider record has a machine-readable IANA zone that is a
    separate field from the human-readable area text.
    """
    backend = _backend()
    providers = await backend.search_providers(USER, "", None)
    assert providers
    for provider in providers:
        assert provider.timezone == "Australia/Brisbane"
        assert provider.area is not None
        # The two fields must actually be different in form — a zone is not prose.
        assert provider.timezone != provider.area
        assert provider.location_id


# --- TC-019: a naive or indeterminate time is rejected at the boundary --------------------------


def test_tc019_naive_datetime_is_rejected_on_slot() -> None:
    """TC-019 (INV-003): a time value with no determinate timezone is rejected as an error;
    no default zone is silently applied.
    """
    with pytest.raises(ValidationError):
        Slot(
            start_at=datetime(2026, 8, 22, 10, 0),  # naive
            end_at=datetime(2026, 8, 22, 10, 45),  # naive
            location_id="loc_bne_valley",
            timezone="Australia/Brisbane",
            staff_id="staff_1",
            staff_name="Marcus",
        )


def test_tc019_naive_datetime_is_rejected_on_booking() -> None:
    """TC-019 (INV-003): same guarantee on a committed booking."""
    with pytest.raises(ValidationError):
        Booking(
            booking_ref="SQ_0001",
            business_id="biz_salon_1",
            location_id="loc_bne_valley",
            timezone="Australia/Brisbane",
            service=SERVICE,
            staff_name="Marcus",
            start_at=datetime(2026, 8, 22, 10, 0),  # naive
            end_at=datetime(2026, 8, 22, 10, 45),  # naive
            status=BookingStatus.CONFIRMED,
        )


def test_tc019_naive_datetime_is_rejected_on_hold() -> None:
    """TC-019 (INV-003): a hold's start_at must also be tz-aware when present."""
    with pytest.raises(ValidationError):
        Hold(
            hold_id="hold_0001",
            action=HoldAction.CREATE,
            summary="Book a haircut",
            expires_at=NOW + timedelta(minutes=5),
            timezone="Australia/Brisbane",
            start_at=datetime(2026, 8, 22, 10, 0),  # naive
        )


def test_tc019_naive_datetime_is_rejected_on_waitlist_entry() -> None:
    """TC-019 (INV-003): a waitlist entry's preferred window must be tz-aware."""
    with pytest.raises(ValidationError):
        WaitlistEntry(
            waitlist_entry_id="wl_0001",
            business_id="biz_salon_1",
            timezone="Australia/Brisbane",
            service=SERVICE,
            preferred_from=datetime(2026, 8, 22, 10, 0),  # naive
            preferred_until=datetime(2026, 8, 23, 10, 0),  # naive
            status="waiting",
        )


@pytest.mark.parametrize("junk_zone", ["UTC+10", "", "not a zone", "Brisbane"])
def test_tc019_non_iana_timezone_is_rejected(junk_zone: str) -> None:
    """TC-019 (INV-003): a non-IANA zone string is rejected the same way a naive time is —
    "UTC+10", "" and arbitrary junk are all not ``zoneinfo`` keys.
    """
    with pytest.raises(ValidationError):
        Slot(
            start_at=NOW,
            end_at=NOW + timedelta(minutes=45),
            location_id="loc_bne_valley",
            timezone=junk_zone,
            staff_id="staff_1",
            staff_name="Marcus",
        )


async def test_tc019_backend_refuses_an_unknown_location() -> None:
    """TC-019 / INV-003 at the backend seam: ``location_timezone`` raises for an unknown location
    rather than resolving to any default.
    """
    from concierge.tools.backend import BackendError

    backend = _backend()
    with pytest.raises(BackendError):
        await backend.location_timezone("loc_does_not_exist")


# --- TC-023: the default stub fixture is a non-UTC zone (regression guard, SC-007) --------------


async def test_tc023_default_stub_location_is_non_utc_brisbane() -> None:
    """TC-023 (SC-007): the default stub fixture's location is Australia/Brisbane, a non-UTC
    zone, so a regression to UTC-only behaviour fails this test rather than passing silently.
    """
    backend = _backend()
    zone = await backend.location_timezone("loc_bne_valley")
    assert zone == "Australia/Brisbane"
    assert zone != "UTC"

    providers = await backend.search_providers(USER, "", None)
    zones = {p.timezone for p in providers}
    assert zones == {"Australia/Brisbane"}
    assert "UTC" not in zones


# --- TC-024: one business, two locations, two different zones -----------------------------------


async def test_tc024_one_business_returns_slots_in_two_different_zones() -> None:
    """TC-024 (FR-001 / multi-location): ``biz_salon_1`` has a Brisbane location and a Dubai
    location; slots requested for each carry that location's own zone, and the two differ within
    a single business.
    """
    backend = _backend()

    brisbane_slots = await backend.get_availability(
        USER,
        "biz_salon_1",
        SERVICE,
        None,
        NOW,
        NOW + timedelta(days=7),
        location_id="loc_bne_valley",
    )
    dubai_slots = await backend.get_availability(
        USER,
        "biz_salon_1",
        SERVICE,
        None,
        NOW,
        NOW + timedelta(days=7),
        location_id="loc_dxb_marina",
    )

    assert brisbane_slots and dubai_slots
    assert {s.timezone for s in brisbane_slots} == {"Australia/Brisbane"}
    assert {s.timezone for s in dubai_slots} == {"Asia/Dubai"}
    assert {s.location_id for s in brisbane_slots} == {"loc_bne_valley"}
    assert {s.location_id for s in dubai_slots} == {"loc_dxb_marina"}


async def test_tc024_ambiguous_multi_location_business_is_refused_without_defaulting() -> None:
    """A multi-location business with no ``location_id`` given refuses with a recovery instruction
    (ADR-0008 style), rather than silently defaulting to one of them.

    This used to assert the refusal named ``loc_bne_valley`` and ``loc_dxb_marina`` outright. That
    was the stub's "minimum viable" implementation, never the requirement: TC-024's stated expected
    result is that each slot carries its own location's zone, and this feature's scope explicitly
    excludes "multi-location disambiguation UX ... it does not change how one is chosen". What the
    requirement needs is that the call refuses instead of guessing a branch, which is asserted
    below.

    Naming the ids is now also forbidden. `concierge-real-backend-access` returns this text
    verbatim to the model (`tools/__init__.py`'s `return str(exc)`), which is a vendor-bound path
    that no substitution covers — so a raw id here was a reproduced INV-003 leak, and a useless one,
    since the model holds only handles and cannot act on a raw id anyway.
    """
    from concierge.tools.backend import BackendError

    backend = _backend()
    with pytest.raises(BackendError) as refusal:
        await backend.get_availability(
            USER, "biz_salon_1", SERVICE, None, NOW, NOW + timedelta(days=7)
        )
    message = str(refusal.value)
    # Refused, and specific enough for the model to recover rather than defaulting to a branch.
    assert "2 locations" in message
    assert "ask" in message
    # ...but naming no identifier (INV-003).
    assert "loc_bne_valley" not in message
    assert "loc_dxb_marina" not in message
