""" "My yoga", "my gym", "my golf" are calendar items, not bookings (golden run 2026-12-11).

CA-03 ("Delete my gym session"), CA-04 ("Cancel my yoga") and CA-09 ("Move my golf to Sunday")
each went to ``my_bookings`` first, found nothing, and told the caller they had no such booking.
``my_bookings`` lists appointments booked through Squoot only; a class, a gym session, a round of
golf or a reminder lives in the caller's own calendar (``find_calendar_items``, ``my_calendar``).
The tool texts, flag on and flag off, now say so.

CA-03 rep0 also asked ``find_calendar_items`` for "gym session" and found nothing, though three
"Gym" items were there: "session" is how a caller says it, not a word of the title.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from concierge.tools import build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.compact_schemas import COMPACT_DESCRIPTIONS
from concierge.tools.contracts import DataConsentKind

from .test_calendar_write_match import _find


def _soon(days: int) -> datetime:
    today = datetime.now(UTC).replace(hour=8, minute=0, second=0, microsecond=0)
    return today + timedelta(days=days)


def _texts() -> dict[str, str]:
    return {t.name: t.description for t in build_tools(StubBackend())}


@pytest.mark.parametrize("texts", [_texts(), COMPACT_DESCRIPTIONS], ids=["off", "compact"])
def test_my_bookings_says_it_holds_squoot_appointments_only(texts: dict[str, str]) -> None:
    text = texts["my_bookings"]
    assert "booked through Squoot" in text
    assert "find_calendar_items" in text
    for example in ("yoga", "gym", "golf"):
        assert example in text


@pytest.mark.parametrize("texts", [_texts(), COMPACT_DESCRIPTIONS], ids=["off", "compact"])
def test_find_calendar_items_says_classes_and_sessions_are_its_own(texts: dict[str, str]) -> None:
    text = texts["find_calendar_items"]
    for example in ("yoga", "gym", "golf"):
        assert example in text
    assert "before my_bookings" in text or "not my_bookings" in text


async def test_ca03_gym_session_finds_the_gym_items() -> None:
    """CA-03's fixture: Gym on Tuesday, Wednesday and Friday at 18:00, separate items."""
    backend = StubBackend()
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    for days in (4, 5, 7):  # the window is read from the real clock
        start = _soon(days)
        backend.seed_calendar_item(
            title="Gym", start_at=start, end_at=start + timedelta(hours=1), calendar="Personal"
        )

    found = await _find(backend, title="gym session")

    assert found.get("outcome") == "several"
    assert len(found["matches"]) == 3


async def test_a_word_of_the_title_the_caller_did_not_say_still_matches_nothing() -> None:
    backend = StubBackend()
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    start = _soon(4)
    backend.seed_calendar_item(title="Gym", start_at=start, end_at=start + timedelta(hours=1))

    found = await _find(backend, title="golf session")

    assert found.get("outcome") == "none"
