"""Audit: the upcoming-bookings window is the caller's own day, wherever the caller is.

Go reads ``GET /v1/me/appointments?from=YYYY-MM-DD`` with ``time.Parse("2006-01-02", ...)``, which
is MIDNIGHT UTC on that date, and keeps ``start_at >= from``
(``squoot_be/internal/booking/handler.go`` ``parseOptionalDate``). The client sent the caller's
LOCAL date, so:

- east of UTC (Brisbane, +10), local midnight is ten hours BEFORE that UTC midnight, and a booking
  this morning before 10:00 was filtered out by Go and never heard of;
- west of UTC (Los Angeles, -7), UTC midnight is seven hours before local midnight, and yesterday
  evening's booking came back as "upcoming".

The fix asks Go for a day more than any zone needs (UTC's date minus one) and trims, here, what
ended before the caller's own midnight.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import httpx

from concierge.tools import capabilities
from concierge.tools.backend_http import MY_APPOINTMENTS_PATH, HttpBackend, HttpxTransport
from concierge.tools.principal import Principal

CALLER = Principal(user_id="u1", access_token="t")
# Friday 2026-10-02 22:30 UTC: Saturday 08:30 in Brisbane, Friday 15:30 in Los Angeles.
NOW = datetime(2026, 10, 2, 22, 30, tzinfo=UTC)
BRISBANE = "Australia/Brisbane"
LOS_ANGELES = "America/Los_Angeles"


def _row(ref: str, start: str, end: str, zone: str, **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": f"appt-{ref}",
        "booking_ref": ref,
        "status": 2,
        "start_at": start,
        "end_at": end,
        "business": {"id": "biz_a", "name": "Sharp and Co. Barbers"},
        "services": [
            {"service_id": "s1", "name": "Men's Haircut", "staff": {"id": "st1", "name": "Marcus"}}
        ],
        "location_id": "loc_a",
        "timezone": zone,
    }
    row.update(overrides)
    return row


class GoAppointments:
    """``GET /v1/me/appointments`` as Go answers it: ``from`` is midnight UTC on that date."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.sent_from: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path != MY_APPOINTMENTS_PATH:
            return httpx.Response(404, json={"error": "not found"})
        raw = request.url.params.get("from", "")
        self.sent_from.append(raw)
        since = datetime.strptime(raw, "%Y-%m-%d").replace(tzinfo=UTC)
        kept = [r for r in self.rows if datetime.fromisoformat(r["start_at"]) >= since]
        return httpx.Response(200, json=kept)

    def backend(self) -> HttpBackend:
        transport = HttpxTransport(
            session_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(self))
        )
        return HttpBackend(base_url="http://be.test", transport=transport, now=lambda: NOW)


async def _refs(go: GoAppointments, zone: str | None) -> list[str]:
    return [b.booking_ref for b in await go.backend().my_bookings(CALLER, caller_timezone=zone)]


# --- east of UTC: this morning's booking was hidden by Go -------------------------------------

# Saturday 09:00-09:45 in Brisbane: 23:00 UTC on the Friday, before Go's Saturday midnight UTC.
BNE_THIS_MORNING = _row("SQ_BNE_AM", "2026-10-02T23:00:00Z", "2026-10-02T23:45:00Z", BRISBANE)
BNE_NEXT_WEEK = _row("SQ_BNE_WK", "2026-10-10T02:00:00Z", "2026-10-10T02:45:00Z", BRISBANE)
# Friday 17:00 in Brisbane: yesterday there.
BNE_YESTERDAY = _row("SQ_BNE_FRI", "2026-10-02T07:00:00Z", "2026-10-02T07:45:00Z", BRISBANE)


async def test_east_of_utc_a_booking_this_morning_is_listed() -> None:
    go = GoAppointments([BNE_YESTERDAY, BNE_THIS_MORNING, BNE_NEXT_WEEK])

    assert await _refs(go, BRISBANE) == ["SQ_BNE_AM", "SQ_BNE_WK"]


async def test_east_of_utc_the_window_asks_from_utc_yesterday() -> None:
    go = GoAppointments([])

    await _refs(go, BRISBANE)

    assert go.sent_from == ["2026-10-01"]


async def test_east_of_utc_the_scan_sees_two_clashing_bookings_this_morning() -> None:
    twin = _row("SQ_BNE_AM2", "2026-10-02T23:15:00Z", "2026-10-03T00:00:00Z", BRISBANE)
    go = GoAppointments([BNE_THIS_MORNING, twin])

    report = await capabilities.check_schedule_conflicts(
        CALLER, go.backend(), caller_timezone=BRISBANE, now=NOW
    )

    assert len(report.pairs) == 1


# --- west of UTC: yesterday evening came back as upcoming -------------------------------------

# Thursday 19:00-19:45 in Los Angeles: 02:00 UTC on the Friday, after Go's Friday midnight UTC.
LAX_YESTERDAY_EVENING = _row(
    "SQ_LAX_THU", "2026-10-02T02:00:00Z", "2026-10-02T02:45:00Z", LOS_ANGELES
)
# Thursday 23:00 to Friday 00:00 local: it ends exactly at the caller's midnight, so it was
# yesterday's (an end equal to a start is not an overlap, TC-076).
LAX_UNTIL_MIDNIGHT = _row("SQ_LAX_MID", "2026-10-02T06:00:00Z", "2026-10-02T07:00:00Z", LOS_ANGELES)
# Friday 09:00 local: already over at 15:30, but it is today's.
LAX_THIS_MORNING = _row("SQ_LAX_AM", "2026-10-02T16:00:00Z", "2026-10-02T16:45:00Z", LOS_ANGELES)
# Thursday 23:30 to Friday 00:30 local: runs past midnight, so it is still today's.
LAX_ACROSS_MIDNIGHT = _row(
    "SQ_LAX_LATE", "2026-10-02T06:30:00Z", "2026-10-02T07:30:00Z", LOS_ANGELES
)
LAX_TOMORROW = _row("SQ_LAX_SAT", "2026-10-03T17:00:00Z", "2026-10-03T17:45:00Z", LOS_ANGELES)
LAX_ROWS = [
    LAX_YESTERDAY_EVENING,
    LAX_UNTIL_MIDNIGHT,
    LAX_ACROSS_MIDNIGHT,
    LAX_THIS_MORNING,
    LAX_TOMORROW,
]


async def test_west_of_utc_yesterday_evening_is_not_upcoming() -> None:
    go = GoAppointments(LAX_ROWS)

    assert await _refs(go, LOS_ANGELES) == ["SQ_LAX_LATE", "SQ_LAX_AM", "SQ_LAX_SAT"]


async def test_west_of_utc_the_window_asks_from_utc_yesterday() -> None:
    go = GoAppointments([])

    await _refs(go, LOS_ANGELES)

    assert go.sent_from == ["2026-10-01"]


async def test_west_of_utc_the_scan_never_reports_yesterdays_clash() -> None:
    twin = _row("SQ_LAX_THU2", "2026-10-02T02:15:00Z", "2026-10-02T03:00:00Z", LOS_ANGELES)
    go = GoAppointments([LAX_YESTERDAY_EVENING, twin, LAX_TOMORROW])

    report = await capabilities.check_schedule_conflicts(
        CALLER, go.backend(), caller_timezone=LOS_ANGELES, now=NOW
    )

    assert report.pairs == []


# --- no zone, history, and the raw read ------------------------------------------------------


async def test_with_no_zone_nothing_go_returned_is_dropped() -> None:
    """With no zone there is no "caller's midnight" to trim at: a day early, never a row lost.
    The live tier also counts on this, comparing the parsed list with the raw rows."""
    go = GoAppointments(LAX_ROWS)

    assert len(await _refs(go, None)) == len(LAX_ROWS)
    assert go.sent_from == ["2026-10-01"]


async def test_history_reaches_back_365_days_before_the_upcoming_window() -> None:
    go = GoAppointments([LAX_YESTERDAY_EVENING])

    history = await go.backend().my_bookings(CALLER, include_past=True, caller_timezone=LOS_ANGELES)

    assert go.sent_from == ["2025-10-01"]
    assert [b.booking_ref for b in history] == ["SQ_LAX_THU"]  # history is never trimmed


async def test_the_raw_read_asks_for_the_same_window() -> None:
    go = GoAppointments([])

    await go.backend().raw_my_bookings(CALLER, caller_timezone=BRISBANE)

    assert go.sent_from == ["2026-10-01"]
