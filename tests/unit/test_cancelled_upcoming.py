"""A booking the business cancelled still shows in the caller's upcoming list, as cancelled
(golden CR-08, judged record ``99dbd1af0f55``).

"I got a message my haircut was cancelled?": ``my_bookings()`` (upcoming) answered ``[]``, so the
concierge said "I don't see any bookings on your account right now, so there's no cancellation I
can see." Only ``include_past`` showed it. Go's ``GET /v1/me/appointments`` filters by ``from``
(and ``status`` only when asked): its upcoming window returns cancelled rows too
(``squoot_be/internal/booking/repository.go::myAppointmentFilter``), and the HTTP client keeps
them. The stub now agrees: a cancelled booking whose time is still ahead is upcoming, with its
status; one in the past is history.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

from concierge.tools import build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.contracts import BookingStatus
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from .test_backend_http_tracer import (
    CALLER,
    PINNED_APPOINTMENTS_BODY,
    FakeBackendTransport,
    _http_backend,
)

USER = Principal(user_id="u1")
NOW = datetime(2026, 7, 17, 0, 0, tzinfo=UTC)
MONDAY_3PM = datetime.fromisoformat("2026-07-20T15:00:00+10:00")


def _cr08() -> StubBackend:
    backend = StubBackend(now=NOW)
    backend.seed_booking(
        owner="caller",
        business_id="biz_salon_1",
        location_id="loc_bne_valley",
        service="Men's Haircut",
        staff_name="Marcus",
        start_at=MONDAY_3PM,
        status=BookingStatus.CANCELLED,
    )
    return backend


async def test_cr08_the_stub_lists_a_cancelled_booking_still_ahead_as_upcoming() -> None:
    (booking,) = await _cr08().my_bookings(USER)
    assert booking.status is BookingStatus.CANCELLED
    assert booking.start_at == MONDAY_3PM


async def test_a_cancelled_booking_in_the_past_is_history_only() -> None:
    backend = StubBackend(now=NOW)
    backend.seed_booking(
        owner="caller",
        business_id="biz_salon_1",
        location_id="loc_bne_valley",
        service="Men's Haircut",
        start_at=MONDAY_3PM - timedelta(days=14),
        status=BookingStatus.CANCELLED,
    )
    upcoming = await backend.my_bookings(USER)
    assert all(b.status is not BookingStatus.CANCELLED for b in upcoming)
    assert any(b.status is BookingStatus.CANCELLED for b in await backend.my_bookings(USER, True))


async def test_cr08_the_tool_answers_the_caller_with_the_cancelled_booking() -> None:
    tools = {t.name: t for t in build_tools(_cr08(), handle_store=InMemoryHandleStore())}
    config: Any = {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": "u1:cr08"}}
    call = {"name": "my_bookings", "args": {}, "id": "c1", "type": "tool_call"}
    message = await tools["my_bookings"].ainvoke(call, config)
    rows = json.loads(str(message.content))
    assert [row["status"] for row in rows] == ["cancelled"]
    assert "cancel" in tools["my_bookings"].description.casefold()


async def test_the_http_client_keeps_go_s_cancelled_rows_in_the_upcoming_window() -> None:
    row = {
        **PINNED_APPOINTMENTS_BODY[0],
        "status": int(BookingStatus.CANCELLED),
        "start_at": "2027-09-20T02:00:00Z",
        "end_at": "2027-09-20T02:30:00Z",
    }
    transport = FakeBackendTransport(body=[row])
    backend = _http_backend(transport)

    (booking,) = await backend.my_bookings(CALLER)

    assert booking.status is BookingStatus.CANCELLED
    (request,) = transport.requests
    assert "status" not in request["url"], "no status filter: Go returns every status"


async def test_the_original_a_reschedule_replaced_is_not_listed_as_cancelled() -> None:
    """A move cancels the original and books a replacement: the original is the move, not a
    cancellation the caller needs told about. Left out of upcoming by both backends."""
    original = {
        **PINNED_APPOINTMENTS_BODY[0],
        "id": "appt-orig",
        "booking_ref": "SQ_7001",
        "status": int(BookingStatus.CANCELLED),
        "start_at": "2027-09-20T02:00:00Z",
        "end_at": "2027-09-20T02:30:00Z",
    }
    moved = {
        **original,
        "id": "appt-new",
        "booking_ref": "SQ_7002",
        "status": int(BookingStatus.CONFIRMED),
        "start_at": "2027-09-21T02:00:00Z",
        "end_at": "2027-09-21T02:30:00Z",
        "rescheduled_from_id": "appt-orig",
    }
    backend = _http_backend(FakeBackendTransport(body=[original, moved]))
    assert [b.booking_ref for b in await backend.my_bookings(CALLER)] == ["SQ_7002"]
    history = await backend.my_bookings(CALLER, include_past=True)
    assert [b.booking_ref for b in history] == ["SQ_7001", "SQ_7002"]
