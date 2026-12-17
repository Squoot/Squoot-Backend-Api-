"""#151 (W-8): the appointment's own identity is captured on a booking, never shown to the model.

- **FR-004** (read half) — the service can address a reschedule/cancel by the identity of the one
  appointment the caller owns; this proves it is captured off ``GET /v1/me/appointments`` ``id``.
- **TC-066 / TC-067** (INV-003) — what the model receives carries no appointment id, and the
  detector that says so can fail (positive control).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from concierge.tools import build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.backend_http import HttpBackend
from concierge.tools.contracts import Booking, HoldAction
from concierge.tools.handles import IDENTIFIER_FIELDS, InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal
from tests.unit.vendor_boundary_detector import assert_no_identifier_reached_the_vendor

APPT_ID = "7c9e6679-7425-40de-944b-e07fc1f90ae7"
USER = Principal(user_id="u1", access_token="tok")
NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)


def _row(**extra: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "booking_ref": "SQ_1",
        "status": 2,
        "business": {"id": "biz_1", "name": "Sharp"},
        "services": [{"name": "Cut", "staff": {"name": "Marcus"}}],
        "start_at": "2026-07-20T01:00:00Z",
        "end_at": "2026-07-20T01:45:00Z",
        "location_id": "loc_1",
        "timezone": "Australia/Brisbane",
    }
    row.update(extra)
    return row


class _Transport:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    async def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,  # noqa: ASYNC109
    ) -> tuple[int, bytes]:
        return 200, json.dumps(self.rows).encode()


def _http(rows: list[dict[str, Any]]) -> HttpBackend:
    return HttpBackend(base_url="http://squoot-be.squoot.local:8080", transport=_Transport(rows))


async def test_a_row_id_becomes_the_bookings_appointment_id() -> None:
    bookings = await _http([_row(id=APPT_ID)]).my_bookings(USER)
    assert [b.appointment_id for b in bookings] == [APPT_ID]


async def test_a_row_without_an_id_still_parses() -> None:
    for extra in ({}, {"id": ""}, {"id": 7}, {"id": None}):
        bookings = await _http([_row(**extra)]).my_bookings(USER)
        assert len(bookings) == 1
        assert bookings[0].appointment_id is None


def test_appointment_id_is_an_enumerated_identifier_field() -> None:
    assert "appointment_id" in IDENTIFIER_FIELDS


def _booking(**extra: Any) -> Booking:
    return Booking(
        booking_ref="SQ_1",
        business_id="biz_1",
        location_id="loc_1",
        timezone="Australia/Brisbane",
        service="Cut",
        staff_name="Marcus",
        start_at=NOW,
        end_at=NOW,
        status=2,  # type: ignore[arg-type]
        **extra,
    )


def test_tc066_the_appointment_id_is_in_no_serialization_or_repr() -> None:
    booking = _booking(appointment_id=APPT_ID)
    assert booking.appointment_id == APPT_ID
    assert APPT_ID not in booking.model_dump_json()
    assert APPT_ID not in json.dumps(booking.model_dump(mode="json"))
    assert APPT_ID not in repr(booking)
    assert APPT_ID not in str(booking)


async def test_tc066_the_my_bookings_tool_result_carries_no_appointment_id() -> None:
    backend = StubBackend(now=NOW)
    tools = {t.name: t for t in build_tools(backend, handle_store=InMemoryHandleStore())}
    config = {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": "u1:s"}}
    result = await tools["my_bookings"].ainvoke(
        {
            "name": "my_bookings",
            "args": {"include_past": True},
            "id": "c1",
            "type": "tool_call",
        },
        config,
    )
    stored = await backend.my_bookings(USER, include_past=True)
    assert stored and all(b.appointment_id for b in stored)
    payload = str(result.content)
    assert "appointment_id" not in payload
    for booking in stored:
        assert booking.appointment_id not in payload
        assert_no_identifier_reached_the_vendor(payload, booking)


def test_tc067_positive_control_the_detector_finds_the_id_when_it_is_included() -> None:
    booking = _booking(appointment_id=APPT_ID)
    leaky = {**booking.model_dump(mode="json"), "appointment_id": APPT_ID}
    try:
        assert_no_identifier_reached_the_vendor(json.dumps(leaky), leaky)
    except AssertionError as exc:
        assert APPT_ID in str(exc)
    else:  # pragma: no cover
        raise AssertionError("the detector did not find a deliberately included appointment id")


async def test_stub_bookings_carry_an_appointment_id_and_the_schedule_check_uses_it() -> None:
    stub = StubBackend(now=NOW)
    seeded = await stub.my_bookings(USER, include_past=True)
    assert seeded and all(b.appointment_id for b in seeded)

    hold = await stub.create_hold(
        USER,
        HoldAction.CREATE,
        business_id="biz_salon_1",
        location_id="loc_bne_valley",
        service="Men's Haircut",
        staff_name="Marcus",
        start_at=datetime(2026, 7, 20, 3, 0, tzinfo=UTC),
    )
    committed = await stub.confirm_hold(USER, hold.hold_id, "key-1")
    assert isinstance(committed, Booking)
    assert committed.appointment_id

    mine = {b.booking_ref: b for b in await stub.my_bookings(USER, include_past=True)}
    booking = mine[committed.booking_ref]
    check = await stub.check_schedule(
        USER,
        business_id="biz_salon_1",
        location_id="loc_bne_valley",
        service="Men's Haircut",
        start_at=booking.start_at,
    )
    assert [v.id for v in check.day if v.id == booking.appointment_id] == [booking.appointment_id]
    assert booking.booking_ref not in [v.id for v in check.day]
