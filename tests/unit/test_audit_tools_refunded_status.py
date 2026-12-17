"""Audit: one refunded booking no longer hides every booking the caller has.

Go's ``AppointmentStatus`` (``squoot_be/internal/booking/domain.go``) has eight values: after
NoShow (6) come Refunded (7) and PartiallyRefunded (8), "a completed booking whose money went back
... both are terminal ... the visit still counts as delivered". ``BookingStatus`` stopped at 6, and
``_parse_booking_row`` raised on any status it did not know, so ONE refunded row in the window made
``my_bookings`` (and so "book again", the reschedule and cancel ownership check, and the conflict
scan) fail outright.

Now 7 and 8 are known and never active. A status even newer than those (or none at all) is kept
as ``unknown``, with a log line that names no identifier (INV-003): fail safe, it still counts in
the clash scan and as the caller's own booking, and the model hears "unknown", never a guess.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from concierge.tools import build_tools, capabilities
from concierge.tools.backend import StubBackend
from concierge.tools.backend_http import MY_APPOINTMENTS_PATH, HttpBackend, HttpxTransport
from concierge.tools.conflicts import ACTIVE_STATUSES, overlapping_pairs
from concierge.tools.contracts import BookingStatus
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

CALLER = Principal(user_id="u1", access_token="t")
CALL = {"configurable": {PRINCIPAL_CONFIG_KEY: CALLER, "thread_id": "u1:refunded"}}


def _row(ref: str, status: Any, start: str = "2026-10-10T02:00:00Z") -> dict[str, Any]:
    return {
        "id": f"appt-{ref}",
        "booking_ref": ref,
        "status": status,
        "start_at": start,
        "end_at": start.replace(":00:00Z", ":45:00Z"),
        "business": {"id": "biz_a", "name": "Sharp and Co. Barbers"},
        "services": [
            {"service_id": "s1", "name": "Men's Haircut", "staff": {"id": "st1", "name": "Marcus"}}
        ],
        "location_id": "loc_a",
        "timezone": "Australia/Brisbane",
    }


def _backend(rows: list[dict[str, Any]]) -> HttpBackend:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == MY_APPOINTMENTS_PATH:
            return httpx.Response(200, json=rows)
        if request.url.path == "/v1/auth/me":
            return httpx.Response(200, json={"timezone": "Australia/Brisbane"})
        if request.url.path == "/v1/me/data-consents":
            # The history these tests read is the caller's to share (ME-02: none without it).
            return httpx.Response(200, json=[{"kind": "bookings", "granted": True}])
        return httpx.Response(404, json={"error": "not found"})

    transport = HttpxTransport(
        session_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    return HttpBackend(base_url="http://be.test", transport=transport)


def test_go_refunded_and_partially_refunded_are_known_statuses() -> None:
    assert BookingStatus(7) is BookingStatus.REFUNDED
    assert BookingStatus(8) is BookingStatus.PARTIALLY_REFUNDED


@pytest.mark.parametrize("status", [7, 8])
def test_a_refunded_booking_never_clashes(status: int) -> None:
    assert BookingStatus(status) not in ACTIVE_STATUSES


@pytest.mark.parametrize("status", [7, 8])
async def test_one_refunded_row_no_longer_fails_the_whole_read(status: int) -> None:
    backend = _backend([_row("SQ_1", 2), _row("SQ_REFUND", status), _row("SQ_3", 1)])

    bookings = await backend.my_bookings(CALLER, include_past=True)

    assert [b.booking_ref for b in bookings] == ["SQ_1", "SQ_REFUND", "SQ_3"]
    assert bookings[1].status is BookingStatus(status)


async def test_the_model_reads_refunded_by_name() -> None:
    backend = _backend([_row("SQ_REFUND", 7), _row("SQ_PART", 8)])
    tools = {t.name: t for t in build_tools(backend, handle_store=InMemoryHandleStore())}

    message = await tools["my_bookings"].ainvoke(
        {"name": "my_bookings", "args": {"include_past": True}, "id": "c1", "type": "tool_call"},
        CALL,
    )

    statuses = [entry["status"] for entry in json.loads(str(message.content))]
    assert statuses == ["refunded", "partially_refunded"]


async def test_a_refunded_booking_at_the_same_time_is_not_a_clash_in_the_scan() -> None:
    backend = _backend([_row("SQ_1", 2), _row("SQ_REFUND", 7)])

    bookings = await backend.my_bookings(CALLER, include_past=True)

    assert overlapping_pairs(bookings) == []


async def test_a_status_newer_than_ours_is_kept_as_unknown_and_logs_no_identifier(
    caplog: pytest.LogCaptureFixture,
) -> None:
    backend = _backend([_row("SQ_1", 2), _row("SQ_FUTURE", 42), _row("SQ_JUNK", "x")])

    with caplog.at_level(logging.WARNING):
        bookings = await backend.my_bookings(CALLER, include_past=True)

    assert [(b.booking_ref, b.status) for b in bookings] == [
        ("SQ_1", BookingStatus.CONFIRMED),
        ("SQ_FUTURE", BookingStatus.UNKNOWN),
        ("SQ_JUNK", BookingStatus.UNKNOWN),
    ]
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "status" in logged
    for identifier in ("SQ_FUTURE", "SQ_JUNK", "appt-SQ_FUTURE", "biz_a", "loc_a"):
        assert identifier not in logged  # INV-003


async def test_a_row_with_no_status_at_all_is_kept_as_unknown_too() -> None:
    no_status = _row("SQ_NONE", 2)
    del no_status["status"]
    backend = _backend([no_status, _row("SQ_1", 2)])

    bookings = await backend.my_bookings(CALLER, include_past=True)

    assert [(b.booking_ref, b.status) for b in bookings] == [
        ("SQ_NONE", BookingStatus.UNKNOWN),
        ("SQ_1", BookingStatus.CONFIRMED),
    ]


async def test_an_unknown_status_still_clashes_in_the_scan() -> None:
    """Fail safe: a booking we cannot read the state of may well be live, so it is never the
    reason a double booking goes unmentioned."""
    backend = _backend([_row("SQ_1", 2), _row("SQ_FUTURE", 42)])

    bookings = await backend.my_bookings(CALLER, include_past=True)

    assert len(overlapping_pairs(bookings)) == 1


async def test_an_unknown_status_booking_is_still_the_callers_own() -> None:
    """A reschedule or cancel of it is the backend's to judge, never refused here as "not one of
    their bookings"."""
    backend = _backend([_row("SQ_FUTURE", 42)])

    owned = await capabilities._owned_booking(CALLER, backend, "SQ_FUTURE")

    assert owned.booking_ref == "SQ_FUTURE"


async def test_the_model_hears_an_unknown_status_as_unknown() -> None:
    backend = _backend([_row("SQ_FUTURE", 42)])
    tools = {t.name: t for t in build_tools(backend, handle_store=InMemoryHandleStore())}

    message = await tools["my_bookings"].ainvoke(
        {"name": "my_bookings", "args": {"include_past": True}, "id": "c1", "type": "tool_call"},
        CALL,
    )

    assert [entry["status"] for entry in json.loads(str(message.content))] == ["unknown"]


@pytest.mark.parametrize("status", [7, 8])
async def test_the_stub_keeps_a_refunded_booking_in_history_not_upcoming(status: int) -> None:
    stub = StubBackend()
    seeded = stub.seed_booking(
        owner="caller",
        business_id="biz_salon_1",
        location_id="loc_bne_valley",
        service="Men's Haircut",
        start_at=datetime(2026, 9, 1, 10, 0, tzinfo=UTC),
        status=BookingStatus(status),
    )

    upcoming = await stub.my_bookings(CALLER)
    history = await stub.my_bookings(CALLER, include_past=True)

    assert seeded.booking_ref not in {b.booking_ref for b in upcoming}
    assert seeded.booking_ref in {b.booking_ref for b in history}
