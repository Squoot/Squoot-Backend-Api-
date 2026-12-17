"""The readback names who the booking is with (golden run 2026-12-11, judge check B01).

The model passes ``staff="a stylist"`` (the stand-in every unselected slot carries, FR-021d) for
a slot that has one real person. The stub read that as "no preference", so the readback named no
one, and its commit then booked Marcus: the caller said yes to a sentence that left out who.
The real backend never had the gap (Go returns the line's staff, which ``_parse_hold`` reads),
so only the stub's hold changes: the slot's own staff member (by the slot's ``staff_id``, else
the only person free at that time) rides on the hold, its readback and its commit. A cancel and
a reschedule name the booking's staff member too, in both backends' shared ``_summarize``.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from concierge.tools.backend import StubBackend
from concierge.tools.backend_http import _parse_hold
from concierge.tools.contracts import Booking, HoldAction, Slot
from concierge.tools.principal import Principal

from .test_agent_ui_cards import NOW
from .test_backend_http_writes import _go_cancel_hold, _go_reschedule_hold

CALLER = Principal(user_id="u1")
MENS = "Men's Haircut"
VALLEY = "loc_bne_valley"


async def _first_slot(backend: StubBackend) -> Slot:
    slots = await backend.get_availability(
        CALLER, "biz_salon_1", MENS, None, NOW, NOW + timedelta(days=7), VALLEY
    )
    return slots[0]


async def test_a_hold_for_the_stand_in_names_the_slots_one_staff_member() -> None:
    backend = StubBackend(now=NOW)
    slot = await _first_slot(backend)
    hold = await backend.create_hold(
        CALLER,
        HoldAction.CREATE,
        business_id="biz_salon_1",
        location_id=VALLEY,
        service=MENS,
        staff_name="a stylist",
        start_at=slot.start_at,
    )
    assert hold.staff_name == slot.staff_name
    assert f"{MENS} with {slot.staff_name} at" in hold.summary

    booking = await backend.confirm_hold(CALLER, hold.hold_id, idempotency_key="k1")
    assert isinstance(booking, Booking)
    assert booking.staff_name == slot.staff_name, "the readback names who the commit books"


async def test_the_slots_staff_id_picks_the_person() -> None:
    backend = StubBackend(now=NOW)
    slot = await _first_slot(backend)
    hold = await backend.create_hold(
        CALLER,
        HoldAction.CREATE,
        business_id="biz_salon_1",
        location_id=VALLEY,
        service=MENS,
        staff_name="a stylist",
        staff_id=slot.staff_id,
        start_at=slot.start_at,
    )
    assert hold.staff_name == slot.staff_name


class _TwoAtOnce(StubBackend):
    """Two people free at the same time: who it is with is the venue's to assign."""

    async def get_availability(self, *args: object, **kwargs: object) -> list[Slot]:  # type: ignore[override]
        slots = await super().get_availability(*args, **kwargs)  # type: ignore[arg-type]
        first = slots[0]
        return [first, first.model_copy(update={"staff_id": "staff_1_9", "staff_name": "Jade"})]


async def test_two_people_free_at_that_time_and_no_staff_id_names_no_one() -> None:
    backend = _TwoAtOnce(now=NOW)
    slot = await _first_slot(backend)
    hold = await backend.create_hold(
        CALLER,
        HoldAction.CREATE,
        business_id="biz_salon_1",
        location_id=VALLEY,
        service=MENS,
        staff_name="a stylist",
        start_at=slot.start_at,
    )
    assert " with " not in hold.summary
    picked = await backend.create_hold(
        CALLER,
        HoldAction.CREATE,
        business_id="biz_salon_1",
        location_id=VALLEY,
        service=MENS,
        staff_name="a stylist",
        staff_id="staff_1_9",
        start_at=slot.start_at,
    )
    assert picked.staff_name == "Jade" and f"{MENS} with Jade at" in picked.summary


async def _booked(backend: StubBackend) -> Booking:
    slot = await _first_slot(backend)
    hold = await backend.create_hold(
        CALLER,
        HoldAction.CREATE,
        business_id="biz_salon_1",
        location_id=VALLEY,
        service=MENS,
        staff_name="Marcus" if slot.staff_name == "Marcus" else slot.staff_name,
        start_at=slot.start_at,
    )
    booking = await backend.confirm_hold(CALLER, hold.hold_id, idempotency_key="seed-k")
    assert isinstance(booking, Booking)
    return booking


async def test_a_reschedule_and_a_cancel_readback_name_the_bookings_staff_member() -> None:
    backend = StubBackend(now=NOW)
    booking = await _booked(backend)
    moved = await backend.create_hold(
        CALLER,
        HoldAction.RESCHEDULE,
        business_id="biz_salon_1",
        location_id=VALLEY,
        service=MENS,
        booking_ref=booking.booking_ref,
        start_at=booking.start_at + timedelta(days=1),
    )
    assert moved.summary.startswith(f"Shall I move your {MENS} with {booking.staff_name} at ")
    # As ``capabilities.hold_cancel_booking`` proposes it: the booking's own fields.
    cancel = await backend.create_hold(
        CALLER,
        HoldAction.CANCEL,
        business_id="biz_salon_1",
        service=MENS,
        staff_name=booking.staff_name,
        booking_ref=booking.booking_ref,
        location_id=VALLEY,
    )
    assert cancel.summary.startswith(f"Shall I cancel your {MENS} with {booking.staff_name} ")


def test_the_http_reschedule_and_cancel_readbacks_name_the_lines_staff_member() -> None:
    assert " with Marcus at QuickClips Express " in _parse_hold(_go_reschedule_hold()).summary
    assert " with Marcus at QuickClips Express " in _parse_hold(_go_cancel_hold()).summary


def test_a_masked_staff_member_is_never_read_back() -> None:
    from concierge.tools.backend import _summarize

    for action in (HoldAction.RESCHEDULE, HoldAction.CANCEL):
        said = _summarize(
            action,
            zone="Australia/Brisbane",
            service=MENS,
            staff_name="a stylist",
            start_at=datetime(2026, 7, 21, 5, 0, tzinfo=NOW.tzinfo),
            booking_ref=None,
            preferred_from=None,
            preferred_until=None,
            previous_start_at=datetime(2026, 7, 20, 5, 0, tzinfo=NOW.tzinfo),
        )
        assert " with " not in said
