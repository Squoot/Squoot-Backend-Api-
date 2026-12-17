"""`my_bookings` reads the shape the backend really sends, and never invents a time zone.

``GET /v1/me/appointments`` answers NESTED rows — ``business: {id, name}`` and ``services[]`` lines
that carry their staff. The parser read FLAT keys (``business_id``, ``service``, ``staff_name``,
``location_id``, ``timezone``) the route never sent, so every real booking parsed with blank fields
and a hardcoded ``Australia/Brisbane``. A booking in the wrong zone is the wrong time: the zone now
comes from the row (once the backend sends it) or from the business's own profile, and a booking
whose zone cannot be established is left out rather than given a guess.

Driven through a genuine ``httpx.AsyncClient`` over ``httpx.MockTransport``.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from concierge.tools import build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.backend_http import HttpBackend, HttpxTransport
from concierge.tools.contracts import DataConsentKind
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

CALLER = Principal(user_id="u1", access_token="t")
NOW = datetime(2026, 10, 2, 22, 30, tzinfo=UTC)  # already Oct 3 in Brisbane (UTC+10)


def _row(ref: str = "SQ_1", **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": f"appt-{ref}",
        "booking_ref": ref,
        "status": 2,
        "start_at": "2026-10-10T02:00:00Z",
        "end_at": "2026-10-10T02:45:00Z",
        "business": {"id": "biz_a", "name": "Sharp and Co. Barbers"},
        "services": [
            {"service_id": "s1", "name": "Men's Haircut", "staff": {"id": "st1", "name": "Marcus"}}
        ],
    }
    row.update(overrides)
    return row


class FakeSquoot:
    def __init__(self, rows: list[dict[str, Any]], *, profile_zone: str | None = "Asia/Dubai"):
        self.rows = rows
        self.profile_zone = profile_zone
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == "/v1/me/appointments":
            return httpx.Response(200, json=self.rows)
        match = re.fullmatch(r"/v1/marketplace/businesses/([^/]+)/profile", request.url.path)
        if match:
            if self.profile_zone is None:
                return httpx.Response(404, json={"error": "not found"})
            return httpx.Response(
                200,
                json={
                    "business": {"id": match.group(1), "currency": "AED"},
                    "location": {"id": "loc_profile", "timezone": self.profile_zone},
                    "services": [],
                },
            )
        return httpx.Response(404, json={"error": "not found"})

    def backend(self) -> HttpBackend:
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
        return HttpBackend(
            base_url="http://be.test",
            transport=HttpxTransport(session_factory=lambda: client),
            now=lambda: NOW,
        )

    @property
    def appointments_params(self) -> dict[str, str]:
        sent = [r for r in self.requests if r.url.path == "/v1/me/appointments"]
        assert len(sent) == 1
        return dict(sent[0].url.params)

    def profile_calls(self) -> int:
        return len([r for r in self.requests if r.url.path.endswith("/profile")])


class TestTheNestedShapeIsRead:
    async def test_business_service_and_staff_come_off_the_nested_objects(self) -> None:
        fake = FakeSquoot([_row(location_id="loc_x", timezone="Australia/Brisbane")])
        (booking,) = await fake.backend().my_bookings(CALLER)

        assert booking.business_id == "biz_a"
        assert booking.business_name == "Sharp and Co. Barbers"
        assert booking.service == "Men's Haircut"
        assert booking.staff_name == "Marcus"
        assert booking.booking_ref == "SQ_1"

    async def test_several_service_lines_are_joined_and_the_first_staff_member_wins(self) -> None:
        lines = [
            {"service_id": "s1", "name": "Haircut", "staff": {"id": "a", "name": "Marcus"}},
            {"service_id": "s2", "name": "Beard trim", "staff": {"id": "b", "name": "Devon"}},
        ]
        fake = FakeSquoot([_row(services=lines, location_id="l", timezone="Asia/Dubai")])
        (booking,) = await fake.backend().my_bookings(CALLER)
        assert booking.service == "Haircut + Beard trim"
        assert booking.staff_name == "Marcus"

    async def test_a_line_with_no_staff_gives_an_empty_staff_name(self) -> None:
        lines = [{"service_id": "s1", "name": "Haircut"}]
        fake = FakeSquoot([_row(services=lines, location_id="l", timezone="Asia/Dubai")])
        (booking,) = await fake.backend().my_bookings(CALLER)
        assert booking.staff_name == ""

    async def test_the_status_int_maps_to_the_enum(self) -> None:
        fake = FakeSquoot([_row(status=4, location_id="l", timezone="Asia/Dubai")])
        (booking,) = await fake.backend().my_bookings(CALLER)
        assert booking.status.name == "COMPLETED"


class TestTheZoneIsNeverInvented:
    async def test_a_zone_on_the_row_is_used_and_costs_no_profile_read(self) -> None:
        fake = FakeSquoot([_row(location_id="loc_x", timezone="Australia/Sydney")])
        (booking,) = await fake.backend().my_bookings(CALLER)

        assert (booking.location_id, booking.timezone) == ("loc_x", "Australia/Sydney")
        assert fake.profile_calls() == 0

    async def test_without_one_the_zone_is_read_off_the_businesss_profile_once(self) -> None:
        fake = FakeSquoot([_row("SQ_1"), _row("SQ_2")], profile_zone="Asia/Dubai")
        bookings = await fake.backend().my_bookings(CALLER)

        assert {b.timezone for b in bookings} == {"Asia/Dubai"}
        assert {b.location_id for b in bookings} == {"loc_profile"}
        assert fake.profile_calls() == 1, "one read per business, not per booking"

    async def test_an_unreadable_profile_drops_the_booking_rather_than_guessing_brisbane(
        self,
    ) -> None:
        fake = FakeSquoot([_row()], profile_zone=None)
        assert await fake.backend().my_bookings(CALLER) == []

    async def test_a_profile_naming_another_location_is_no_evidence_of_this_ones_zone(
        self,
    ) -> None:
        fake = FakeSquoot([_row(location_id="loc_other")], profile_zone="Asia/Dubai")
        assert await fake.backend().my_bookings(CALLER) == []

    async def test_a_junk_zone_on_the_row_reads_as_absent(self) -> None:
        fake = FakeSquoot([_row(location_id="loc_profile", timezone="UTC+10")])
        (booking,) = await fake.backend().my_bookings(CALLER)
        assert booking.timezone == "Asia/Dubai", "a malformed zone must fall back to the profile"

    def test_the_client_no_longer_accepts_a_default_zone_at_all(self) -> None:
        with pytest.raises(TypeError):
            HttpBackend(base_url="http://be.test", default_timezone="Australia/Brisbane")  # type: ignore[call-arg]


class TestTheWindow:
    async def test_upcoming_asks_from_utc_yesterday_whatever_the_callers_zone(self) -> None:
        # Go reads `from` as midnight UTC: Brisbane's own date (Oct 3) would hide this morning
        # there. The caller's zone trims the answer instead (test_audit_tools_bookings_window).
        fake = FakeSquoot([])
        await fake.backend().my_bookings(CALLER, caller_timezone="Australia/Brisbane")
        assert fake.appointments_params == {"from": "2026-10-01"}

    async def test_upcoming_with_no_zone_starts_a_day_early_never_late(self) -> None:
        fake = FakeSquoot([])
        await fake.backend().my_bookings(CALLER)
        assert fake.appointments_params == {"from": "2026-10-01"}

    async def test_a_junk_zone_is_treated_as_none(self) -> None:
        fake = FakeSquoot([])
        await fake.backend().my_bookings(CALLER, caller_timezone="Not/AZone")
        assert fake.appointments_params == {"from": "2026-10-01"}

    async def test_history_reaches_back_365_days(self) -> None:
        fake = FakeSquoot([])
        await fake.backend().my_bookings(
            CALLER, include_past=True, caller_timezone="Australia/Brisbane"
        )
        assert fake.appointments_params == {"from": "2025-10-01"}

    async def test_the_raw_read_asks_for_the_same_window(self) -> None:
        fake = FakeSquoot([_row()])
        await fake.backend().raw_my_bookings(CALLER, caller_timezone="Australia/Brisbane")
        assert fake.appointments_params == {"from": "2026-10-01"}


class _SpyBackend(StubBackend):
    def __init__(self) -> None:
        super().__init__()
        self.seen: list[tuple[bool, str | None]] = []

    async def my_bookings(  # type: ignore[override]
        self,
        principal: Principal,
        include_past: bool = False,
        *,
        caller_timezone: str | None = None,
    ) -> Any:
        self.seen.append((include_past, caller_timezone))
        return []

    async def caller_timezone(self, principal: Principal) -> str | None:
        return "Australia/Brisbane"


class TestTheTool:
    def _tool(self, backend: Any) -> Any:
        tools = {t.name: t for t in build_tools(backend, handle_store=InMemoryHandleStore())}
        return tools["my_bookings"]

    def _config(self) -> dict[str, Any]:
        return {"configurable": {PRINCIPAL_CONFIG_KEY: CALLER, "thread_id": "t"}}

    async def test_it_defaults_to_upcoming_and_passes_the_callers_zone(self) -> None:
        backend = _SpyBackend()
        await self._tool(backend).ainvoke({}, config=self._config())
        assert backend.seen == [(False, "Australia/Brisbane")]

    async def test_include_past_widens_the_window(self) -> None:
        backend = _SpyBackend()
        backend.set_data_consent(DataConsentKind.PREVIOUS_BOOKINGS, True)
        await self._tool(backend).ainvoke({"include_past": True}, config=self._config())
        assert backend.seen == [(True, "Australia/Brisbane")]

    async def test_include_past_without_history_consent_reads_upcoming_only(self) -> None:
        """ME-02: the window widens only with the caller's previous-bookings consent."""
        backend = _SpyBackend()
        await self._tool(backend).ainvoke({"include_past": True}, config=self._config())
        assert backend.seen == [(False, "Australia/Brisbane")]

    async def test_the_stub_keeps_history_out_of_the_default_listing(self) -> None:
        backend = StubBackend()
        upcoming = await backend.my_bookings(CALLER)
        history = await backend.my_bookings(CALLER, include_past=True)

        assert "SQ_0400" not in {b.booking_ref for b in upcoming}
        past = {b.booking_ref: b for b in history}["SQ_0400"]
        assert past.status.name == "COMPLETED"
        assert past.business_id == "biz_salon_1"

    async def test_history_never_includes_another_callers_booking(self) -> None:
        history = await StubBackend().my_bookings(CALLER, include_past=True)
        assert "SQ_0999" not in {b.booking_ref for b in history}


@pytest.mark.parametrize("bad", [None, "x", 5, {"not": "a row list"}])
async def test_a_body_that_is_not_a_list_is_unreadable(bad: Any) -> None:
    from concierge.tools.backend import BackendError

    fake = FakeSquoot([])
    fake.rows = bad  # type: ignore[assignment]
    with pytest.raises(BackendError):
        await fake.backend().my_bookings(CALLER)
