"""Times are said back on the caller's own clock, and on the event's when that reads differently.

The reported bug (2026-11-16): a caller in Brisbane said "book a boxing session today 6 to 7 pm"
and it was saved 18:00-19:00 London, because the profile's stale London zone outranked the phone's.
The device's zone now comes first (``test_brain_knows_the_callers_clock``); these pin the other half
of docs/timezone-system-proposal.md rule 6: a booking or item set on another clock is said "4 am
your time, which is 6 pm London time", while a booking is still MADE in its venue's zone.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime, timedelta
from datetime import time as wall_time
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from concierge.config import TIMEZONE_CONFIG_KEY
from concierge.tools import build_tools, capabilities
from concierge.tools.backend import BackendError, StubBackend
from concierge.tools.conflicts import spoken_span
from concierge.tools.contracts import Booking, BookingStatus, DataConsentKind
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

LONDON = ZoneInfo("Europe/London")
NOW = datetime(2026, 11, 16, 0, 0, tzinfo=UTC)
# Monday 16 Nov 2026, 18:00-19:00 in London (UTC+0) is 04:00-05:00 on Tuesday in Brisbane (UTC+10).
SIX_PM_LONDON = datetime(2026, 11, 16, 18, 0, tzinfo=LONDON)


def _principal() -> Principal:
    return Principal(user_id="u1", businesses=(), access_token="t")


# --- spoken_span: a booking --------------------------------------------------------------------


def test_a_booking_on_another_clock_is_said_on_the_callers_then_its_own() -> None:
    spoken = spoken_span(
        SIX_PM_LONDON,
        SIX_PM_LONDON + timedelta(hours=1),
        "Europe/London",
        now=NOW,
        caller_zone="Australia/Brisbane",
    )

    assert spoken == (
        "Tuesday the seventeenth of November, from four in the morning until five in the morning "
        "your time, which is Monday the sixteenth of November, from six in the evening until "
        "seven in the evening London time"
    )


def test_the_venue_date_is_not_repeated_when_it_is_the_same_day() -> None:
    # Sydney is on daylight time in November (UTC+11), Brisbane never is (UTC+10).
    start = datetime(2026, 11, 16, 14, 0, tzinfo=ZoneInfo("Australia/Brisbane"))

    spoken = spoken_span(
        start,
        start + timedelta(hours=1),
        "Australia/Brisbane",
        now=NOW,
        caller_zone="Australia/Sydney",
    )

    assert spoken == (
        "Monday the sixteenth of November, from three in the afternoon until four in the "
        "afternoon your time, which is from two in the afternoon until three in the afternoon "
        "Brisbane time"
    )


@pytest.mark.parametrize("caller_zone", [None, "Europe/London", "Not/AZone"])
def test_a_booking_on_the_callers_clock_or_with_no_caller_clock_is_said_as_before(
    caller_zone: str | None,
) -> None:
    spoken = spoken_span(
        SIX_PM_LONDON,
        SIX_PM_LONDON + timedelta(hours=1),
        "Europe/London",
        now=NOW,
        caller_zone=caller_zone,
    )

    assert spoken == (
        "Monday the sixteenth of November, from six in the evening until seven in the evening, "
        "London time"
    )


# --- my_bookings, through the real tool --------------------------------------------------------


def _london_booking() -> Booking:
    return Booking(
        booking_ref="SQ_LDN1",
        business_id="biz_ldn",
        business_name="Soho Boxing",
        location_id="loc_ldn",
        timezone="Europe/London",
        service="Boxing",
        staff_name="Ali",
        start_at=SIX_PM_LONDON + timedelta(days=400),
        end_at=SIX_PM_LONDON + timedelta(days=400, hours=1),
        status=BookingStatus.CONFIRMED,
    )


def _my_bookings(backend: Any, configurable: dict[str, Any]) -> Any:
    tool = next(t for t in build_tools(backend) if t.name == "my_bookings")
    return asyncio.run(
        tool.ainvoke({}, config={"configurable": {"thread_id": "t1", **configurable}})
    )


def test_my_bookings_says_each_time_on_the_device_clock_and_the_venues() -> None:
    backend = StubBackend()
    backend._committed.clear()
    backend._committed["seed:SQ_LDN1"] = _london_booking()

    rows = _my_bookings(
        backend, {PRINCIPAL_CONFIG_KEY: _principal(), TIMEZONE_CONFIG_KEY: "Australia/Brisbane"}
    )

    (row,) = rows
    assert "from four in the morning until five in the morning your time" in row["when"]
    assert row["when"].endswith("from six in the evening until seven in the evening London time")
    # The booking itself is untouched: still the venue's zone and instants.
    assert row["timezone"] == "Europe/London"


def test_my_bookings_with_no_caller_clock_says_the_venue_time() -> None:
    backend = StubBackend()
    backend._committed.clear()
    backend._committed["seed:SQ_LDN1"] = _london_booking()

    (row,) = _my_bookings(backend, {PRINCIPAL_CONFIG_KEY: _principal()})

    assert row["when"].endswith("from six in the evening until seven in the evening, London time")
    assert "your time" not in row["when"]


# --- calendar items ------------------------------------------------------------------------------


def _calendar_backend() -> StubBackend:
    backend = StubBackend()
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    return backend


def _add(backend: StubBackend, **kwargs: Any) -> dict[str, Any]:
    return asyncio.run(
        capabilities.add_calendar_item(
            _principal(),
            backend,
            kind="event",
            title="Boxing",
            day=date(2026, 11, 16),
            start=wall_time(18),
            end=wall_time(19),
            now=NOW,
            **kwargs,
        )
    )


def test_the_device_clock_places_a_spoken_time() -> None:
    """The bug itself, at the write: "today 6 to 7 pm" from a phone in Brisbane is Brisbane 6 pm."""
    backend = _calendar_backend()

    report = _add(backend, caller_timezone="Australia/Brisbane")

    (saved,) = backend._calendar_entries
    assert saved.time_zone == "Australia/Brisbane"
    assert saved.start_at == datetime(2026, 11, 16, 8, 0, tzinfo=UTC)
    assert report["when"] == (
        "Monday the sixteenth of November, from six in the evening until seven in the evening"
    )


def test_a_zone_the_caller_names_still_wins_and_is_said_beside_their_own() -> None:
    backend = _calendar_backend()

    report = _add(backend, caller_timezone="Australia/Brisbane", stated_timezone="Europe/London")

    (saved,) = backend._calendar_entries
    assert saved.time_zone == "Europe/London"
    assert saved.start_at == datetime(2026, 11, 16, 18, 0, tzinfo=UTC)
    assert report["when"] == (
        "Tuesday the seventeenth of November, from four in the morning until five in the morning "
        "your time, which is Monday the sixteenth of November, from six in the evening until "
        "seven in the evening London time"
    )


def test_a_timed_item_with_no_known_zone_is_still_refused() -> None:
    backend = _calendar_backend()

    with pytest.raises(BackendError, match="time zone is not known"):
        _add(backend)

    assert backend._calendar_entries == []


def test_my_calendar_says_an_item_set_elsewhere_on_both_clocks() -> None:
    backend = _calendar_backend()
    _add(backend, caller_timezone="Australia/Brisbane", stated_timezone="Europe/London")
    _add(backend, caller_timezone="Australia/Brisbane")

    answer = asyncio.run(
        capabilities.my_calendar(
            _principal(),
            backend,
            date(2026, 11, 16),
            date(2026, 11, 17),
            caller_timezone="Australia/Brisbane",
            now=NOW,
        )
    )

    whens = [item["when"] for item in answer["items"]]
    assert answer["timezone"] == "Australia/Brisbane"
    assert whens == [
        "Monday the sixteenth of November, from six in the evening until seven in the evening",
        "Tuesday the seventeenth of November, from four in the morning until five in the morning "
        "your time, which is Monday the sixteenth of November, from six in the evening until "
        "seven in the evening London time",
    ]
