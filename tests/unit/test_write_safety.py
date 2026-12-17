"""The write-safety kit: two-phase holds, idempotency, ownership, kill switches (ADR-0008)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from concierge.config import get_settings
from concierge.tools import capabilities
from concierge.tools.backend import BackendError, StubBackend
from concierge.tools.contracts import Booking, BookingStatus, HoldAction, WaitlistEntry
from concierge.tools.principal import Principal

USER = Principal(user_id="u1")
OTHER = Principal(user_id="u2")
NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
SLOT = datetime(2026, 7, 17, 15, 0, tzinfo=UTC)
# A service `biz_salon_1` genuinely sells. The stub refuses one a business does not offer (see
# StubBackend._resolve_service), which is deliberate — but it is not what this file tests, so the
# name is pinned to a real catalog entry rather than a placeholder.
SERVICE = "Men's Haircut"
# biz_salon_1 spans two locations (Brisbane + Dubai); this file is not about location
# disambiguation, so every call pins the one this suite has always implicitly meant.
LOCATION = "loc_bne_valley"


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    """Settings are an lru_cache singleton; drop it so per-test env changes are seen."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


async def test_hold_does_not_commit() -> None:
    """Phase one reserves only — nothing is bookable until confirm (INV-005)."""
    backend = StubBackend(now=NOW)
    hold = await capabilities.hold_create_booking(
        USER, backend, "biz_salon_1", SERVICE, "Geoffrey", SLOT, LOCATION
    )
    assert hold.hold_id
    assert hold.action is HoldAction.CREATE
    assert await backend.my_bookings(USER) == [], "a hold must not create a booking"


async def test_confirm_commits_once_and_is_idempotent() -> None:
    """A replayed confirm returns the first result rather than double-booking (INV-006)."""
    backend = StubBackend(now=NOW)
    hold = await capabilities.hold_create_booking(
        USER, backend, "biz_salon_1", SERVICE, "Geoffrey", SLOT, LOCATION
    )

    first = await capabilities.confirm_hold(USER, backend, hold.hold_id, "u1:sess-1")
    assert isinstance(first, Booking)
    assert first.status is BookingStatus.CONFIRMED

    # Same thread + same hold => same derived key => the cached result, not a second booking.
    replay = await capabilities.confirm_hold(USER, backend, hold.hold_id, "u1:sess-1")
    assert replay == first
    assert len(await backend.my_bookings(USER)) == 1


async def test_idempotency_key_is_derived_not_random() -> None:
    """The key must be stable across replays of the same turn, and differ across threads."""
    a = capabilities.idempotency_key("u1:sess-1", "hold_1")
    assert a == capabilities.idempotency_key("u1:sess-1", "hold_1")
    assert a != capabilities.idempotency_key("u1:sess-2", "hold_1")
    assert a != capabilities.idempotency_key("u1:sess-1", "hold_2")


async def test_expired_hold_refuses_with_recovery_instruction() -> None:
    """An expired hold is refused, and the error tells the model what to do (ADR-0008 style)."""
    backend = StubBackend(now=NOW)
    hold = await capabilities.hold_create_booking(
        USER, backend, "biz_salon_1", SERVICE, "Geoffrey", SLOT, LOCATION
    )

    backend._fixed_now = hold.expires_at + timedelta(seconds=1)
    with pytest.raises(BackendError, match="lapsed"):
        await capabilities.confirm_hold(USER, backend, hold.hold_id, "u1:sess-1")
    assert await backend.my_bookings(USER) == []


async def test_another_users_hold_is_not_confirmable() -> None:
    """Holds are principal-scoped — a guessed hold_id is not a capability (FR-014, INV-008)."""
    backend = StubBackend(now=NOW)
    hold = await capabilities.hold_create_booking(
        USER, backend, "biz_salon_1", SERVICE, "Geoffrey", SLOT, LOCATION
    )
    with pytest.raises(BackendError, match="does not belong"):
        await capabilities.confirm_hold(OTHER, backend, hold.hold_id, "u2:sess-9")


async def test_released_hold_cannot_be_confirmed() -> None:
    """Declining frees the slot; the hold is gone, not merely ignored."""
    backend = StubBackend(now=NOW)
    hold = await capabilities.hold_create_booking(
        USER, backend, "biz_salon_1", SERVICE, "Geoffrey", SLOT, LOCATION
    )
    await capabilities.release_hold(USER, backend, hold.hold_id)
    with pytest.raises(BackendError, match="lapsed"):
        await capabilities.confirm_hold(USER, backend, hold.hold_id, "u1:sess-1")


async def test_reschedule_and_cancel_require_an_owned_booking() -> None:
    """A booking_ref the model produced is untrusted input (FR-014)."""
    backend = StubBackend(now=NOW)
    with pytest.raises(BackendError, match="not one of this user's bookings"):
        await capabilities.hold_reschedule_booking(USER, backend, "SQ-SOMEONE-ELSE", SLOT)
    with pytest.raises(BackendError, match="not one of this user's bookings"):
        await capabilities.hold_cancel_booking(USER, backend, "SQ-SOMEONE-ELSE")


async def test_cancel_of_own_booking_is_allowed() -> None:
    """The ownership check permits the user's own booking through the same path."""
    backend = StubBackend(now=NOW)
    # Days away: a booking inside the 24-hour cancellation window cannot be cancelled online.
    hold = await capabilities.hold_create_booking(
        USER, backend, "biz_salon_1", SERVICE, "Geoffrey", SLOT + timedelta(days=3), LOCATION
    )
    booking = await capabilities.confirm_hold(USER, backend, hold.hold_id, "u1:sess-1")
    assert isinstance(booking, Booking)

    cancel_hold = await capabilities.hold_cancel_booking(USER, backend, booking.booking_ref)
    assert cancel_hold.action is HoldAction.CANCEL
    cancelled = await capabilities.confirm_hold(USER, backend, cancel_hold.hold_id, "u1:sess-2")
    assert isinstance(cancelled, Booking)
    assert cancelled.status is BookingStatus.CANCELLED


async def test_committed_bookings_stay_scoped_to_their_owner() -> None:
    """A commit must not lose the user it belongs to (INV-008).

    Ownership was enforced on the *hold* but dropped at commit time, so every committed booking in
    the process was visible to — and cancellable by — every other user. ``_owned_booking`` is built
    on ``my_bookings``, so an unscoped read here silently disables the reschedule/cancel ownership
    check rather than failing loudly.
    """
    backend = StubBackend(now=NOW)
    hold = await capabilities.hold_create_booking(
        USER, backend, "biz_salon_1", "Men's Haircut", "Geoffrey", SLOT, "loc_bne_valley"
    )
    booking = await capabilities.confirm_hold(USER, backend, hold.hold_id, "u1:sess-1")
    assert isinstance(booking, Booking)

    assert await capabilities.my_bookings(USER, backend) == [booking]
    assert await capabilities.my_bookings(OTHER, backend) == [], (
        "another user's booking must not appear in this user's list"
    )

    # And the ownership check that reads it must refuse the same reference.
    with pytest.raises(BackendError, match="not one of this user's bookings"):
        await capabilities.hold_cancel_booking(OTHER, backend, booking.booking_ref)
    with pytest.raises(BackendError, match="not one of this user's bookings"):
        await capabilities.hold_reschedule_booking(OTHER, backend, booking.booking_ref, SLOT)


async def test_read_only_mode_blocks_writes_but_not_reads(monkeypatch) -> None:
    """The global kill switch is read at call time — no redeploy (FR-074)."""
    monkeypatch.setenv("CONCIERGE_READ_ONLY_MODE", "true")
    get_settings.cache_clear()
    backend = StubBackend(now=NOW)

    assert await capabilities.search_providers(USER, backend, "", None)

    with pytest.raises(capabilities.ToolDisabledError, match="read-only"):
        await capabilities.hold_create_booking(
            USER, backend, "biz_salon_1", SERVICE, "Geoffrey", SLOT, LOCATION
        )


async def test_per_tool_kill_switch(monkeypatch) -> None:
    """An individual tool can be disabled without touching the others (FR-074)."""
    monkeypatch.setenv("CONCIERGE_DISABLED_TOOLS", "hold_join_waitlist")
    get_settings.cache_clear()
    backend = StubBackend(now=NOW)

    with pytest.raises(capabilities.ToolDisabledError):
        await capabilities.hold_join_waitlist(
            USER, backend, "biz_salon_1", SERVICE, SLOT, SLOT + timedelta(days=1), LOCATION
        )

    # Unrelated writes still work.
    assert await capabilities.hold_create_booking(
        USER, backend, "biz_salon_1", SERVICE, "Geoffrey", SLOT, LOCATION
    )


async def test_waitlist_commit_uses_the_confirmed_window() -> None:
    """What the user confirmed in the hold summary must be exactly what gets committed (ADR-0008).

    Regression: ``_commit`` used to reconstruct ``preferred_until`` as ``start_at + 1 day`` instead
    of the window the user actually confirmed, silently changing the commitment after the fact.
    """
    backend = StubBackend(now=NOW)
    preferred_until = SLOT + timedelta(hours=3)  # deliberately NOT start_at + 1 day

    hold = await capabilities.hold_join_waitlist(
        USER, backend, "biz_salon_1", SERVICE, SLOT, preferred_until, LOCATION
    )
    entry = await capabilities.confirm_hold(USER, backend, hold.hold_id, "u1:sess-wl")

    assert isinstance(entry, WaitlistEntry)
    assert entry.preferred_from == SLOT
    assert entry.preferred_until == preferred_until
