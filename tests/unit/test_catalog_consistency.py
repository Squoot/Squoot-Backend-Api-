"""The stub's service catalog is the single source of truth for pricing AND availability.

Built 2026-08-21, from a live call in which the concierge said, in one breath, that QuickClips
Express could do "a haircut today at 3 for 25 Australian dollars". Every one of those facts came
from a real tool result, and the combination was fiction:

- QuickClips sells no service called "Haircut" (it sells "Men's Haircut" and "Buzz Cut")
- it had NOTHING available that day
- 25 dollars is its Buzz Cut price, fetched for a different service entirely

The cause was not the model. ``get_availability`` accepted any service string and generated slots
for it, while ``get_service_pricing`` returned a fixed menu, and nothing connected the two. Handed
evidence for appointments that cannot exist, a model will report them — no prompt rule survives a
backend that answers questions it should refuse.

These tests pin the invariant that closes it: **a service that is not in a business's catalog does
not exist, for any purpose** — reads and writes alike.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from concierge.tools.backend import BackendError, HoldAction, StubBackend
from concierge.tools.principal import Principal

USER = Principal(user_id="u1")
NOW = datetime(2026, 8, 21, 9, 0, tzinfo=UTC)  # a Friday


def _backend() -> StubBackend:
    return StubBackend(now=NOW)


# --- reads --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("business_id", "location_id"),
    [("biz_salon_1", "loc_bne_valley"), ("biz_salon_2", None)],
)
async def test_availability_is_offered_only_for_services_the_business_sells(
    business_id: str, location_id: str | None
) -> None:
    """The core invariant, checked against each business's own real menu."""
    backend = _backend()
    for priced in await backend.get_service_pricing(USER, business_id):
        slots = await backend.get_availability(
            USER, business_id, priced.service, None, NOW, NOW + timedelta(days=7), location_id
        )
        assert slots, f"{business_id} sells {priced.service!r} but offers no slots for it"


@pytest.mark.parametrize("business_id", ["biz_salon_1", "biz_salon_2"])
async def test_an_unsold_service_is_refused_rather_than_invented(business_id: str) -> None:
    """ "Haircut" is the exact string the caller's words produced, and the exact string that broke
    it: both businesses sell something *called* a haircut, neither sells one by that name.
    """
    with pytest.raises(BackendError) as refusal:
        await _backend().get_availability(
            USER, business_id, "Haircut", None, NOW, NOW + timedelta(days=7)
        )
    assert "does not offer" in str(refusal.value)
    # Golden BK-15 (round 5, FX-20): offer to find a place that does it, not only this menu.
    assert "or a place that does Haircut" in str(refusal.value)


def test_find_openings_names_a_real_category_as_its_example() -> None:
    """Golden BK-16 (round 5, FX-20): the docstring's "Haircuts" is not a category, and the first
    search was refused for it."""
    from concierge.tools import build_tools
    from concierge.tools.backend import StubBackend

    (tool,) = [t for t in build_tools(StubBackend()) if t.name == "find_openings"]
    assert '"Haircut"' in tool.description and '"Haircuts"' not in tool.description


async def test_the_refusal_names_what_is_actually_available() -> None:
    """A bare "no" would dead-end the call; the model must be able to offer the real choice.

    This is ADR-0008's recovery-instruction style: the tool result tells the model what to do
    next, so a refusal costs one clarifying question rather than the booking.
    """
    with pytest.raises(BackendError) as refusal:
        await _backend().get_availability(
            USER, "biz_salon_2", "Haircut", None, NOW, NOW + timedelta(days=7)
        )
    message = str(refusal.value)
    assert "Men's Haircut" in message and "Buzz Cut" in message
    # And it must not invite the model to pick one itself — that is how "25 dollars" happened.
    assert "do not substitute" in message.casefold()


async def test_service_matching_ignores_case_and_padding_but_is_not_fuzzy() -> None:
    """Forgiving about formatting, strict about identity.

    Case/whitespace differences are transcription noise. A NEAR-miss is not: silently resolving
    "haircut" to "Men's Haircut" would restore the exact bug this file exists to prevent, because
    the model would then quote a price it fetched for a different row.
    """
    backend = _backend()
    assert await backend.get_availability(
        USER,
        "biz_salon_1",
        "  men's haircut  ",
        None,
        NOW,
        NOW + timedelta(days=7),
        "loc_bne_valley",
    )
    with pytest.raises(BackendError):
        await backend.get_availability(
            USER,
            "biz_salon_1",
            "mens haircut",
            None,
            NOW,
            NOW + timedelta(days=7),
            "loc_bne_valley",
        )


async def test_an_unknown_business_sells_nothing() -> None:
    with pytest.raises(BackendError, match="unknown business"):
        await _backend().get_availability(
            USER, "biz_nope", "Men's Haircut", None, NOW, NOW + timedelta(days=7)
        )


async def test_a_slot_lasts_as_long_as_the_service_it_is_for() -> None:
    """A quoted duration must match the slot actually offered.

    Previously the slot length was hard-coded per BUSINESS, so a 15-minute Buzz Cut and a
    30-minute Men's Haircut produced identically-sized slots and "it takes 45 minutes" could be
    said about either.
    """
    backend = _backend()
    for priced in await backend.get_service_pricing(USER, "biz_salon_2"):
        slots = await backend.get_availability(
            USER, "biz_salon_2", priced.service, None, NOW, NOW + timedelta(days=7)
        )
        actual = (slots[0].end_at - slots[0].start_at).total_seconds() / 60
        assert actual == priced.duration_minutes, (
            f"{priced.service}: priced at {priced.duration_minutes}m but slot is {actual}m"
        )


# --- writes -------------------------------------------------------------------------------------


async def test_a_hold_for_an_unsold_service_is_refused() -> None:
    """The write path honours the same catalog as the reads.

    Otherwise `get_availability` refuses "Haircut" while `hold_create_booking` reserves it — and
    the caller is read back a confirmation for something the shop does not sell, which is worse
    than the original bug because it survives into a booking.
    """
    with pytest.raises(BackendError, match="does not offer"):
        await _backend().create_hold(
            USER,
            HoldAction.CREATE,
            business_id="biz_salon_1",
            service="Haircut",
            staff_name="Marcus",
            start_at=NOW + timedelta(days=4),
        )


async def test_a_hold_for_a_real_service_still_works() -> None:
    """The control: the guard refuses the wrong thing, not everything."""
    hold = await _backend().create_hold(
        USER,
        HoldAction.CREATE,
        business_id="biz_salon_1",
        service="Men's Haircut",
        staff_name="Marcus",
        start_at=NOW + timedelta(days=4),
        location_id="loc_bne_valley",
    )
    assert hold.hold_id


async def test_cancelling_a_booking_needs_no_service_to_validate() -> None:
    """A reschedule/cancel names an existing booking by reference, not a service.

    Without this the guard would refuse every cancellation for lack of a service argument — a
    validation rule that breaks unrelated flows is not a fix.

    ``business_id`` is supplied here (mirroring how ``hold_cancel_booking`` always calls this with
    the owned booking's own business) so the hold has a zone to resolve. #45 (FR-011/INV-003)
    tightened ``create_hold`` to refuse a CANCEL that names neither a real committed booking nor a
    business/location — see ``test_wall_clock.py``'s TC-013 for that refusal itself.
    """
    hold = await _backend().create_hold(
        USER,
        HoldAction.CANCEL,
        business_id="biz_salon_1",
        booking_ref="SQ_0001",
        location_id="loc_bne_valley",
    )
    assert hold.hold_id


async def test_cancelling_an_unknown_booking_with_no_business_is_refused() -> None:
    """TC-013 (FR-011/INV-003): a cancel hold that names neither a real committed booking nor a
    business/location has no determinate zone to resolve — refused, not defaulted (#45 removed the
    Brisbane fallback #43 left here).
    """
    with pytest.raises(BackendError):
        await _backend().create_hold(USER, HoldAction.CANCEL, booking_ref="SQ_unknown")


# --- the property that made the bug possible ----------------------------------------------------


@pytest.mark.parametrize(
    ("business_id", "location_id"),
    [("biz_salon_1", "loc_bne_valley"), ("biz_salon_2", None)],
)
async def test_every_priced_service_is_bookable_and_every_bookable_service_is_priced(
    business_id: str, location_id: str | None
) -> None:
    """Both directions, so the two tools can never again describe different worlds.

    A price with no availability lets the model quote a service that can never be booked; an
    availability with no price lets it book one it cannot quote. Both were reachable before.
    """
    backend = _backend()
    priced = {p.service for p in await backend.get_service_pricing(USER, business_id)}
    assert priced, f"{business_id} sells nothing at all"

    for service in priced:
        assert await backend.get_availability(
            USER, business_id, service, None, NOW, NOW + timedelta(days=7), location_id
        ), f"{service} is priced but never bookable"

    # And the reverse: anything NOT priced must be refused, not silently served.
    with pytest.raises(BackendError):
        await backend.get_availability(
            USER, business_id, "Something Nobody Sells", None, NOW, NOW + timedelta(days=7)
        )
