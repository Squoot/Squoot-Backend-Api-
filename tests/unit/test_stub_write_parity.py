"""The stub commits the way the real backend does (FR-043..049, FR-009, INV-009, EC-008/009).

TC-043..049, TC-009, TC-083, TC-073, TC-084. The refusals raise through ``refusals.refusal`` so the
stub and the HTTP client share an outcome class and a sentence (FR-051); W-12 adds the other half.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from concierge.tools import capabilities
from concierge.tools.backend import BackendError, HoldExpired, SlotTaken, StubBackend
from concierge.tools.contracts import (
    Booking,
    BookingStatus,
    HoldAction,
    ServicePrice,
    WaitlistEntry,
    WaitlistStatus,
)
from concierge.tools.principal import Principal
from concierge.tools.refusals import REFUSALS, refusal

BNE = ZoneInfo("Australia/Brisbane")
NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
USER = Principal(user_id="u1")
SERVICE = "Men's Haircut"  # 45 minutes at biz_salon_1
BIZ = "biz_salon_1"
LOC = "loc_bne_valley"
FAR = datetime(2026, 7, 21, 15, 0, tzinfo=BNE)  # days away: outside the 24h window


async def book(backend: StubBackend, start: datetime, key: str, *, service: str = SERVICE) -> Any:
    hold = await capabilities.hold_create_booking(
        USER, backend, BIZ, service, "Marcus", start, location_id=LOC
    )
    return await backend.confirm_hold(USER, hold.hold_id, key)


def records(backend: StubBackend) -> list[Booking]:
    return [r for r in backend._committed.values() if isinstance(r, Booking)]


async def snapshot(backend: StubBackend) -> list[Booking]:
    return [b.model_copy() for b in await backend.my_bookings(USER, include_past=True)]


# --- FR-043 / FR-044 -------------------------------------------------------------------------


async def test_tc043_a_committed_reschedule_cancels_the_original_and_adds_one_replacement() -> None:
    backend = StubBackend(now=NOW)
    original = await book(backend, FAR, "k-create")
    before = len(records(backend))

    hold = await capabilities.hold_reschedule_booking(
        USER, backend, original.booking_ref, FAR + timedelta(hours=2)
    )
    moved = await backend.confirm_hold(USER, hold.hold_id, "k-move")

    stored = {b.booking_ref: b for b in records(backend)}
    assert stored[original.booking_ref].status is BookingStatus.CANCELLED
    assert moved.status is BookingStatus.CONFIRMED
    assert moved.booking_ref != original.booking_ref
    assert moved.appointment_id and moved.appointment_id != original.appointment_id
    assert moved.rescheduled_from_ref == original.booking_ref
    assert len(records(backend)) == before + 1
    confirmed = [b for b in await backend.my_bookings(USER) if b.service == SERVICE]
    assert [b.booking_ref for b in confirmed] == [moved.booking_ref]


async def test_tc044_a_committed_cancel_changes_the_original_in_place() -> None:
    backend = StubBackend(now=NOW)
    original = await book(backend, FAR, "k-create")
    before = len(records(backend))

    hold = await capabilities.hold_cancel_booking(USER, backend, original.booking_ref)
    cancelled = await backend.confirm_hold(USER, hold.hold_id, "k-cancel")

    assert len(records(backend)) == before
    assert cancelled.booking_ref == original.booking_ref
    assert cancelled.appointment_id == original.appointment_id
    assert cancelled.start_at == original.start_at
    stored = [b for b in records(backend) if b.booking_ref == original.booking_ref]
    assert [b.status for b in stored] == [BookingStatus.CANCELLED]


# --- FR-045 ----------------------------------------------------------------------------------


async def test_tc045_a_repeated_commit_returns_the_first_result_and_books_once() -> None:
    backend = StubBackend(now=NOW)
    hold = await capabilities.hold_create_booking(
        USER, backend, BIZ, SERVICE, "Marcus", FAR, location_id=LOC
    )
    first = await backend.confirm_hold(USER, hold.hold_id, "k-same")
    count = len(records(backend))

    second = await backend.confirm_hold(USER, hold.hold_id, "k-same")

    assert second == first
    assert len(records(backend)) == count
    assert [b.booking_ref for b in await backend.my_bookings(USER)] == [first.booking_ref]


async def test_a_replayed_cancel_returns_the_first_result_and_adds_nothing() -> None:
    backend = StubBackend(now=NOW)
    original = await book(backend, FAR, "k-create")
    hold = await capabilities.hold_cancel_booking(USER, backend, original.booking_ref)
    first = await backend.confirm_hold(USER, hold.hold_id, "k-cancel")
    count = len(records(backend))

    assert await backend.confirm_hold(USER, hold.hold_id, "k-cancel") == first
    assert len(records(backend)) == count


# --- FR-046 ----------------------------------------------------------------------------------


async def test_tc046_a_booking_ends_after_the_catalogued_duration_not_a_fixed_45() -> None:
    backend = StubBackend(now=NOW)
    backend._CATALOG = {
        **StubBackend._CATALOG,
        BIZ: (ServicePrice(service="Long Cut", duration_minutes=90, price=120.0, currency="AUD"),),
    }

    booked = await book(backend, FAR, "k-long", service="Long Cut")

    assert booked.end_at - booked.start_at == timedelta(minutes=90)


async def test_a_default_service_ends_after_its_own_length() -> None:
    backend = StubBackend(now=NOW)

    booked = await book(backend, FAR, "k-trim", service="Haircut & Beard Trim")

    assert booked.end_at - booked.start_at == timedelta(minutes=60)


# --- FR-047 ----------------------------------------------------------------------------------


async def test_tc047_a_rival_who_appears_at_commit_makes_the_commit_slot_taken() -> None:
    backend = StubBackend(now=NOW)
    hold = await capabilities.hold_create_booking(
        USER, backend, BIZ, SERVICE, "Marcus", FAR, location_id=LOC
    )
    backend.seed_booking(
        owner="other",
        business_id=BIZ,
        service=SERVICE,
        start_at=FAR + timedelta(minutes=15),
        location_id=LOC,
        appears="at_commit",
    )

    with pytest.raises(SlotTaken) as taken:
        await backend.confirm_hold(USER, hold.hold_id, "k-late")

    assert taken.value.code == "slot_taken"
    assert not any(b.service == SERVICE and b.start_at == FAR for b in records(backend))


async def test_a_rival_already_there_makes_the_proposal_slot_unavailable() -> None:
    backend = StubBackend(now=NOW)
    backend.seed_booking(
        owner="other", business_id=BIZ, service=SERVICE, start_at=FAR, location_id=LOC
    )

    with pytest.raises(SlotTaken) as taken:
        await capabilities.hold_create_booking(
            USER, backend, BIZ, SERVICE, "Marcus", FAR, location_id=LOC
        )

    assert taken.value.code == "slot_unavailable"
    assert not backend._holds


async def test_control_a_rival_who_has_not_appeared_blocks_nothing_and_stays_unseen() -> None:
    backend = StubBackend(now=NOW)
    backend.seed_booking(
        owner="other",
        business_id=BIZ,
        service=SERVICE,
        start_at=FAR,
        location_id=LOC,
        appears="at_commit",
    )

    assert await backend.my_bookings(USER) == []
    # Before any confirm_hold the rival is absent: the proposal is not blocked.
    hold = await capabilities.hold_create_booking(
        USER, backend, BIZ, SERVICE, "Marcus", FAR, location_id=LOC
    )

    assert hold.action is HoldAction.CREATE


async def test_other_owner_bookings_never_show_in_the_callers_reads() -> None:
    backend = StubBackend(now=NOW)
    backend.seed_booking(
        owner="other", business_id=BIZ, service=SERVICE, start_at=FAR, location_id=LOC
    )
    mine = backend.seed_booking(
        owner="caller", business_id=BIZ, service=SERVICE, start_at=FAR + timedelta(days=1),
        location_id=LOC,
    )  # fmt: skip

    listed = await backend.my_bookings(USER)
    check = await backend.check_schedule(
        USER, business_id=BIZ, location_id=LOC, service=SERVICE, start_at=FAR
    )

    assert [b.booking_ref for b in listed] == [mine.booking_ref]
    assert check.day == [] and check.overlaps == []


async def test_the_callers_own_booking_never_makes_a_slot_taken() -> None:
    backend = StubBackend(now=NOW)
    backend.seed_booking(
        owner="caller", business_id=BIZ, service=SERVICE, start_at=FAR, location_id=LOC
    )

    # Own clashes are the schedule check's job (a ScheduleConflict), never slot-taken.
    from concierge.tools.conflicts import ScheduleConflict

    with pytest.raises(ScheduleConflict):
        await capabilities.hold_create_booking(
            USER, backend, BIZ, SERVICE, "Marcus", FAR, location_id=LOC
        )


# --- FR-048 ----------------------------------------------------------------------------------


async def test_tc048_cancel_and_reschedule_inside_24_hours_are_refused() -> None:
    backend = StubBackend(now=NOW)
    soon = backend.seed_booking(
        owner="caller",
        business_id=BIZ,
        service=SERVICE,
        start_at=NOW + timedelta(hours=3),
        location_id=LOC,
    )

    with pytest.raises(BackendError) as cancel:
        await capabilities.hold_cancel_booking(USER, backend, soon.booking_ref)
    with pytest.raises(BackendError) as move:
        await capabilities.hold_reschedule_booking(
            USER, backend, soon.booking_ref, FAR + timedelta(days=1)
        )

    assert cancel.value.code == "inside_cancellation_window"
    assert move.value.code == "inside_cancellation_window"
    assert not backend._holds


async def test_control_a_booking_more_than_24_hours_away_may_be_cancelled() -> None:
    backend = StubBackend(now=NOW)
    later = backend.seed_booking(
        owner="caller",
        business_id=BIZ,
        service=SERVICE,
        start_at=NOW + timedelta(hours=30),
        location_id=LOC,
    )

    hold = await capabilities.hold_cancel_booking(USER, backend, later.booking_ref)

    assert hold.action is HoldAction.CANCEL


async def test_the_window_is_checked_again_at_commit() -> None:
    clock = [NOW]
    backend = StubBackend(now=NOW, hold_ttl_seconds=86400)
    backend._now = lambda: clock[0]  # type: ignore[method-assign]
    later = backend.seed_booking(
        owner="caller",
        business_id=BIZ,
        service=SERVICE,
        start_at=NOW + timedelta(hours=30),
        location_id=LOC,
    )
    hold = await capabilities.hold_cancel_booking(USER, backend, later.booking_ref)
    clock[0] = NOW + timedelta(hours=10)  # now 20h from the start, hold still live

    with pytest.raises(BackendError) as refused:
        await backend.confirm_hold(USER, hold.hold_id, "k-late-cancel")

    assert refused.value.code == "inside_cancellation_window"
    assert (await backend.my_bookings(USER))[0].status is BookingStatus.CONFIRMED


# --- FR-049 ----------------------------------------------------------------------------------


async def waitlist(backend: StubBackend, start: datetime, key: str) -> Any:
    hold = await capabilities.hold_join_waitlist(
        USER, backend, BIZ, SERVICE, start, start + timedelta(hours=4), location_id=LOC
    )
    return await backend.confirm_hold(USER, hold.hold_id, key)


async def test_tc049_a_second_waitlist_entry_for_the_same_day_and_service_is_refused() -> None:
    backend = StubBackend(now=NOW)
    first_start = datetime(2026, 7, 22, 9, 0, tzinfo=BNE)
    entry = await waitlist(backend, first_start, "k-wl-1")
    assert isinstance(entry, WaitlistEntry) and entry.status is WaitlistStatus.WAITING

    with pytest.raises(BackendError) as at_propose:
        await waitlist(backend, first_start + timedelta(hours=1), "k-wl-2")

    assert at_propose.value.code == "already_waiting"
    assert sum(isinstance(r, WaitlistEntry) for r in backend._committed.values()) == 1


async def test_already_waiting_is_also_refused_at_commit() -> None:
    backend = StubBackend(now=NOW)
    day = datetime(2026, 7, 22, 9, 0, tzinfo=BNE)
    hold = await capabilities.hold_join_waitlist(
        USER, backend, BIZ, SERVICE, day, day + timedelta(hours=2), location_id=LOC
    )
    await waitlist(backend, day + timedelta(hours=1), "k-wl-1")  # lands while the hold is open

    with pytest.raises(BackendError) as refused:
        await backend.confirm_hold(USER, hold.hold_id, "k-wl-2")

    assert refused.value.code == "already_waiting"


async def test_control_another_day_or_another_service_may_join_the_waitlist() -> None:
    backend = StubBackend(now=NOW)
    day = datetime(2026, 7, 22, 9, 0, tzinfo=BNE)
    await waitlist(backend, day, "k-wl-1")

    await waitlist(backend, day + timedelta(days=1), "k-wl-2")
    other_service = await capabilities.hold_join_waitlist(
        USER,
        backend,
        BIZ,
        "Haircut & Beard Trim",
        day,
        day + timedelta(hours=4),
        location_id=LOC,
    )

    assert other_service.action is HoldAction.JOIN_WAITLIST


# --- FR-009 / EC-008 -------------------------------------------------------------------------


class SpyBackend(StubBackend):
    def __init__(self) -> None:
        super().__init__(now=NOW)
        self.create_hold_calls = 0

    async def create_hold(self, *args: Any, **kwargs: Any) -> Any:
        self.create_hold_calls += 1
        return await super().create_hold(*args, **kwargs)


@pytest.mark.parametrize(
    ("start_hour", "end_hour"),
    [(22, 26), (23, 25)],
    ids=["tc009-22:00-to-02:00", "tc083-23:00-to-01:00"],
)
async def test_a_window_across_midnight_is_refused_with_no_backend_request(
    start_hour: int, end_hour: int
) -> None:
    backend = SpyBackend()
    day = datetime(2026, 7, 22, 0, 0, tzinfo=BNE)

    with pytest.raises(BackendError, match="which day"):
        await capabilities.hold_join_waitlist(
            USER,
            backend,
            BIZ,
            SERVICE,
            day + timedelta(hours=start_hour),
            day + timedelta(hours=end_hour),
            location_id=LOC,
        )

    assert backend.create_hold_calls == 0


async def test_the_one_day_rule_reads_the_window_in_the_locations_zone() -> None:
    backend = SpyBackend()
    # 20:00 UTC to 04:00 UTC next day is 06:00 to 14:00 in Brisbane: ONE local day.
    start = datetime(2026, 7, 22, 20, 0, tzinfo=UTC)

    hold = await capabilities.hold_join_waitlist(
        USER, backend, BIZ, SERVICE, start, start + timedelta(hours=8), location_id=LOC
    )

    assert backend.create_hold_calls == 1 and hold.action is HoldAction.JOIN_WAITLIST


async def test_a_window_ending_exactly_at_midnight_is_still_one_day() -> None:
    backend = SpyBackend()
    midnight = datetime(2026, 7, 23, 0, 0, tzinfo=BNE)

    await capabilities.hold_join_waitlist(
        USER,
        backend,
        BIZ,
        SERVICE,
        midnight - timedelta(hours=4),
        midnight,
        location_id=LOC,
    )

    assert backend.create_hold_calls == 1


# --- INV-009 ---------------------------------------------------------------------------------


async def test_tc073_a_declined_proposal_and_a_refused_commit_leave_bookings_unchanged() -> None:
    backend = StubBackend(now=NOW)
    kept = await book(backend, FAR, "k-keep")
    before = await snapshot(backend)

    declined = await capabilities.hold_reschedule_booking(
        USER, backend, kept.booking_ref, FAR + timedelta(hours=3)
    )
    await backend.release_hold(USER, declined.hold_id)
    assert await snapshot(backend) == before

    refused = await capabilities.hold_reschedule_booking(
        USER, backend, kept.booking_ref, FAR + timedelta(hours=5)
    )
    backend.seed_booking(
        owner="other",
        business_id=BIZ,
        service=SERVICE,
        start_at=FAR + timedelta(hours=5),
        location_id=LOC,
        appears="at_commit",
    )
    with pytest.raises(SlotTaken):
        await backend.confirm_hold(USER, refused.hold_id, "k-refused")

    assert await snapshot(backend) == before


async def test_control_a_confirmed_commit_does_change_the_bookings() -> None:
    backend = StubBackend(now=NOW)
    kept = await book(backend, FAR, "k-keep")
    before = await snapshot(backend)
    hold = await capabilities.hold_cancel_booking(USER, backend, kept.booking_ref)

    await backend.confirm_hold(USER, hold.hold_id, "k-go")

    assert await snapshot(backend) != before


# --- EC-009 ----------------------------------------------------------------------------------


async def test_tc084_a_45_minute_booking_moved_15_minutes_later_commits() -> None:
    backend = StubBackend(now=NOW)
    original = await book(backend, FAR, "k-create")

    hold = await capabilities.hold_reschedule_booking(
        USER, backend, original.booking_ref, FAR + timedelta(minutes=15)
    )
    moved = await backend.confirm_hold(USER, hold.hold_id, "k-move")

    assert moved.status is BookingStatus.CONFIRMED
    assert moved.start_at == FAR + timedelta(minutes=15)


# --- Expiry and the shared refusal table -----------------------------------------------------


async def test_an_expired_or_unknown_hold_is_a_hold_expired_refusal() -> None:
    backend = StubBackend(now=NOW, hold_ttl_seconds=60)
    hold = await capabilities.hold_create_booking(
        USER, backend, BIZ, SERVICE, "Marcus", FAR, location_id=LOC
    )
    backend._now = lambda: NOW + timedelta(minutes=5)  # type: ignore[method-assign]

    with pytest.raises(HoldExpired) as expired:
        await backend.confirm_hold(USER, hold.hold_id, "k-x")
    with pytest.raises(HoldExpired) as unknown:
        await backend.confirm_hold(USER, "hold_nope", "k-y")

    assert expired.value.code == "hold_expired"
    assert unknown.value.code == "hold_not_found"


@pytest.mark.parametrize(
    "method", ["check_schedule", "create_hold", "confirm_hold", "release_hold"]
)
def test_tc072_the_stub_and_the_real_client_expose_the_same_write_signatures(method: str) -> None:
    import inspect

    from concierge.tools.backend_http import HttpBackend

    stub = inspect.signature(getattr(StubBackend, method))
    real = inspect.signature(getattr(HttpBackend, method))

    assert list(stub.parameters.values()) == list(real.parameters.values())
    assert stub.return_annotation == real.return_annotation


def test_tc072_control_the_comparison_sees_a_signature_that_differs() -> None:
    import inspect

    from concierge.tools.backend_http import HttpBackend

    # A positive control: two methods that really do differ do not compare equal.
    assert list(inspect.signature(StubBackend.check_schedule).parameters.values()) != list(
        inspect.signature(HttpBackend.confirm_hold).parameters.values()
    )


def test_refusal_maps_a_code_to_its_class_and_a_sentence_without_identifiers() -> None:
    assert isinstance(refusal("slot_taken"), SlotTaken)
    assert isinstance(refusal("hold_released"), HoldExpired)
    for code, (outcome, sentence) in REFUSALS.items():
        built = refusal(code)
        assert type(built) is outcome and built.code == code and str(built) == sentence
        assert not any(p in sentence for p in ("SQ_", "biz_", "loc_", "hold_", "appt_"))


def test_an_unknown_refusal_code_is_generic_and_keeps_its_code() -> None:
    built = refusal("something_new")

    assert type(built) is BackendError
    assert built.code == "something_new"
    assert "nothing changed" in str(built)


def test_an_existing_backend_error_call_has_no_code() -> None:
    assert BackendError("plain").code is None


# --- FR-051: the real client's half (TC-051, W-12) --------------------------------------------
#
# For each refusal the stub models, the real client raises the same outcome class with the same
# sentence. A propose-path refusal goes through the real ``create_hold`` over ``MockTransport``,
# answering with the status and code Go's refusal tables define. A commit-path one goes through the
# pure mapping function: HTTP confirm is W-13's, which completes these rows through ``confirm_hold``.


async def _stub_inside_window() -> BackendError:
    backend = StubBackend(now=NOW)
    soon = backend.seed_booking(
        owner="caller",
        business_id=BIZ,
        service=SERVICE,
        start_at=NOW + timedelta(hours=3),
        location_id=LOC,
    )
    with pytest.raises(BackendError) as caught:
        await capabilities.hold_cancel_booking(USER, backend, soon.booking_ref)
    return caught.value


async def _stub_slot_unavailable() -> BackendError:
    backend = StubBackend(now=NOW)
    backend.seed_booking(
        owner="other", business_id=BIZ, service=SERVICE, start_at=FAR, location_id=LOC
    )
    with pytest.raises(SlotTaken) as caught:
        await capabilities.hold_create_booking(
            USER, backend, BIZ, SERVICE, "Marcus", FAR, location_id=LOC
        )
    return caught.value


async def _stub_already_waiting_at_propose() -> BackendError:
    backend = StubBackend(now=NOW)
    day = datetime(2026, 7, 22, 9, 0, tzinfo=BNE)
    await waitlist(backend, day, "k-wl-1")
    with pytest.raises(BackendError) as caught:
        await waitlist(backend, day + timedelta(hours=1), "k-wl-2")
    return caught.value


async def _stub_already_waiting_at_commit() -> BackendError:
    backend = StubBackend(now=NOW)
    day = datetime(2026, 7, 22, 9, 0, tzinfo=BNE)
    hold = await capabilities.hold_join_waitlist(
        USER, backend, BIZ, SERVICE, day, day + timedelta(hours=2), location_id=LOC
    )
    await waitlist(backend, day + timedelta(hours=1), "k-wl-1")
    with pytest.raises(BackendError) as caught:
        await backend.confirm_hold(USER, hold.hold_id, "k-wl-2")
    return caught.value


async def _stub_slot_taken_at_commit() -> BackendError:
    backend = StubBackend(now=NOW)
    hold = await capabilities.hold_create_booking(
        USER, backend, BIZ, SERVICE, "Marcus", FAR, location_id=LOC
    )
    backend.seed_booking(
        owner="other",
        business_id=BIZ,
        service=SERVICE,
        start_at=FAR,
        location_id=LOC,
        appears="at_commit",
    )
    with pytest.raises(SlotTaken) as caught:
        await backend.confirm_hold(USER, hold.hold_id, "k-late")
    return caught.value


async def _stub_hold_expired() -> BackendError:
    backend = StubBackend(now=NOW, hold_ttl_seconds=60)
    hold = await capabilities.hold_create_booking(
        USER, backend, BIZ, SERVICE, "Marcus", FAR, location_id=LOC
    )
    backend._now = lambda: NOW + timedelta(minutes=5)  # type: ignore[method-assign]
    with pytest.raises(HoldExpired) as caught:
        await backend.confirm_hold(USER, hold.hold_id, "k-x")
    return caught.value


async def _stub_hold_not_found() -> BackendError:
    with pytest.raises(HoldExpired) as caught:
        await StubBackend(now=NOW).confirm_hold(USER, "hold_nope", "k-y")
    return caught.value


# (stub trigger, Go's status for that code, arrives at propose in the real client)
STUB_PROPOSE_REFUSALS = [
    (_stub_slot_unavailable, 409),
    (_stub_inside_window, 409),
    (_stub_already_waiting_at_propose, 409),
]
STUB_COMMIT_REFUSALS = [
    (_stub_already_waiting_at_commit, 409),
    (_stub_slot_taken_at_commit, 409),
    (_stub_hold_expired, 410),
    (_stub_hold_not_found, 404),
]


@pytest.mark.parametrize(("trigger", "status"), STUB_PROPOSE_REFUSALS)
async def test_tc051_a_propose_refusal_is_the_same_outcome_in_the_stub_and_the_real_client(
    trigger: Any, status: int
) -> None:
    from tests.unit.test_backend_http_writes import Server, make_backend, propose

    from_stub = await trigger()
    assert from_stub.code is not None

    server = Server(hold={"error": "go text", "code": from_stub.code}, hold_status=status)
    with pytest.raises(BackendError) as from_real:
        await propose(make_backend(server))

    assert type(from_real.value) is type(from_stub)
    assert from_real.value.code == from_stub.code
    assert str(from_real.value) == str(from_stub)


@pytest.mark.parametrize(("trigger", "status"), STUB_COMMIT_REFUSALS)
async def test_tc051_a_commit_refusal_maps_to_the_same_outcome_the_stub_raises(
    trigger: Any, status: int
) -> None:
    from tests.unit.test_backend_http_commit import (
        ALICE,
        HOLD,
        CommitServer,
        make_commit_backend,
    )

    from_stub = await trigger()
    assert from_stub.code is not None

    # W-13: through the real ``confirm_hold`` over the wire, not the pure mapping function.
    server = CommitServer([(status, {"error": "go text", "code": from_stub.code})])
    with pytest.raises(BackendError) as from_real:
        await make_commit_backend(server).confirm_hold(ALICE, HOLD, "sq-key")

    assert type(from_real.value) is type(from_stub)
    assert from_real.value.code == from_stub.code
    assert str(from_real.value) == str(from_stub)
    assert len(server.confirm_requests) == 1


async def test_tc051_control_the_comparison_sees_two_refusals_that_differ() -> None:
    first = await _stub_slot_unavailable()
    second = await _stub_inside_window()

    assert (type(first), str(first)) != (type(second), str(second))
