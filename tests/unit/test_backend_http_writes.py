"""W-9: the HTTP write transport, and the schedule check over the route Go shipped (#152).

Criteria proved here, by id: FR-002 (TC-002), FR-003 (TC-003), FR-032/FR-038/FR-039 (TC-038,
TC-039, TC-094), FR-040 (TC-040), INV-005 (TC-069), INV-010 (TC-074, TC-075), NFR-001 (TC-092),
NFR-003 (TC-094), NFR-004. TC-072 (signature parity) is in ``test_stub_write_parity.py``.

Every request goes through the real ``HttpxTransport`` into ``httpx.MockTransport``, so URL
building, headers, the JSON body, the timeout and the recording all run for real. The response
shapes below are copied from Go's shipped ``openapi.yaml`` (``POST /me/appointments/schedule-check``:
``ScheduleCheckRequest``, ``ScheduleCheck``), not from this service's own contract classes.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest

from concierge.config import Settings
from concierge.tools import _hold_content, build_tools, capabilities
from concierge.tools.backend import (
    BackendError,
    SlotTaken,
    _readback_datetime,
    _readback_time,
    _spoken_day,
    _spoken_price,
)
from concierge.tools.backend_http import (
    DATA_CONSENTS_PATH,
    HOLDS_PATH,
    MY_APPOINTMENTS_PATH,
    PREPAYMENT_QUOTE_PATH,
    SCHEDULE_CHECK_PATH,
    BackendCallRecord,
    BackendStatusError,
    HttpBackend,
    HttpxTransport,
    _parse_hold,
)
from concierge.tools.conflicts import ScheduleCheckFailed
from concierge.tools.contracts import HoldAction
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

BASE = "http://be.test"
BIZ = "11111111-1111-4111-8111-111111111111"
LOC = "22222222-2222-4222-8222-222222222222"
SVC = "33333333-3333-4333-8333-333333333333"
APPT_PREV = "44444444-4444-4444-8444-444444444444"
APPT_MOVED = "55555555-5555-4555-8555-555555555555"
APPT_EARLY = "66666666-6666-4666-8666-666666666666"
HOLD = "88888888-8888-4888-8888-888888888888"
STAFF_MARCUS = "99999999-9999-4999-8999-999999999991"
STAFF_PRIYA = "99999999-9999-4999-8999-999999999992"
ALICE = Principal(user_id="usr_alice", access_token="tok-alice")
BOB = Principal(user_id="usr_bob", access_token="tok-bob")
NO_CREDENTIAL = Principal(user_id="usr_anon")

# 12:00 on a Friday in Brisbane (UTC+10, no DST).
START = datetime(2026, 7, 17, 12, 0, tzinfo=UTC) - timedelta(hours=10)
LOCAL_START_TEXT = "2026-07-17T12:00:00+10:00"
PROFILE_PATH = f"/v1/marketplace/businesses/{BIZ}/profile"

PROFILE: dict[str, Any] = {
    "business": {"id": BIZ, "name": "QuickClips Express", "currency": "AUD"},
    "location": {"id": LOC, "timezone": "Australia/Brisbane"},
    "services": [{"id": SVC, "name": "Men's Haircut", "price_type": "fixed"}],
}


STAFF_PATH = f"/v1/marketplace/businesses/{BIZ}/services/{SVC}/staff"
ROSTER: list[dict[str, Any]] = [
    {"id": STAFF_MARCUS, "display_name": "Marcus"},
    {"id": STAFF_PRIYA, "display_name": "Priya"},
]


def _line(price: float, price_type: int, *, name: str = "Men's Haircut") -> dict[str, Any]:
    """Go's ``HoldLine`` (``price_type`` is an INTEGER: 1 fixed, 2 from, 3 free)."""
    return {
        "service_id": SVC,
        "service_name": name,
        "staff": {"id": STAFF_MARCUS, "name": "Marcus"},
        "start_at": "2026-07-17T02:00:00Z",
        "end_at": "2026-07-17T02:30:00Z",
        "price": price,
        "price_type": price_type,
        "currency": "AUD",
    }


def _go_hold(**overrides: Any) -> dict[str, Any]:
    """Go's ``Hold`` as a create returns it (201), copied from ``openapi.yaml``."""
    body: dict[str, Any] = {
        "hold_id": HOLD,
        "action": "create",
        "status": "active",
        "expires_at": "2030-01-01T00:00:00Z",
        "ttl_seconds": 300,
        "business": {"id": BIZ, "name": "QuickClips Express"},
        "location": {"id": LOC, "timezone": "Australia/Brisbane"},
        "start_at": "2026-07-17T02:00:00Z",
        "end_at": "2026-07-17T02:30:00Z",
        "lines": [_line(65.0, 1)],
        "a_field_go_may_add_later": True,
    }
    body.update(overrides)
    return body


GO_HOLD = _go_hold()
CREATE_BODY = {
    "action": "create",
    "business_id": BIZ,
    "location_id": LOC,
    "service_id": SVC,
    "start_at": LOCAL_START_TEXT,
    "staff_id": STAFF_MARCUS,
}


def _place(
    name: str,
    *,
    lat: float | None = -27.4570,
    lon: float | None = 153.0350,
    place_id: str = LOC,
) -> dict[str, Any]:
    """Go's ``SchedulePlace``."""
    return {
        "id": place_id,
        "name": name,
        "address": "1 Brunswick St",
        "timezone": "Australia/Brisbane",
        "latitude": lat,
        "longitude": lon,
    }


def _visit(
    visit_id: str,
    start: str,
    end: str,
    *,
    overlaps: bool = False,
    place: dict[str, Any] | None = None,
    status: int = 2,
) -> dict[str, Any]:
    """Go's ``ScheduledVisit``."""
    return {
        "id": visit_id,
        "status": status,
        "business": {"id": "77777777-7777-4777-8777-777777777777", "name": "Sharp and Co. Barbers"},
        "location": place or _place("West End", lat=-27.4800, lon=153.0000, place_id="loc-west"),
        "start_at": start,
        "end_at": end,
        "duration_minutes": 50,
        "overlaps": overlaps,
        "services": [{"service_id": SVC, "name": "Men's Haircut", "duration_minutes": 50}],
    }


def _leg(travel: int | None, shortfall: int | None) -> dict[str, Any]:
    return {"travel_minutes": travel, "shortfall_minutes": shortfall}


def _neighbour(visit_id: str, gap: int, driving: dict[str, Any]) -> dict[str, Any]:
    """Go's ``ScheduleNeighbour``."""
    return {
        "appointment_id": visit_id,
        "gap_minutes": gap,
        "same_location": False,
        "walking": _leg(63, 68) if driving["travel_minutes"] is not None else _leg(None, None),
        "driving": driving,
    }


def _check(**overrides: Any) -> dict[str, Any]:
    """Go's ``ScheduleCheck``: a visit ending 10 minutes before the slot, a drive of 11 minutes."""
    body: dict[str, Any] = {
        "slot": {
            "start_at": "2026-07-17T02:00:00Z",
            "end_at": "2026-07-17T02:30:00Z",
            "timezone": "Australia/Brisbane",
            "location": _place("Valley"),
        },
        "travel_margin_minutes": 15,
        "day": [
            _visit(APPT_PREV, "2026-07-17T01:00:00Z", "2026-07-17T01:50:00Z"),
        ],
        "overlaps": [],
        "previous": _neighbour(APPT_PREV, 10, _leg(11, 16)),
        "next": None,
        "a_field_go_may_add_later": {"x": 1},
    }
    body.update(overrides)
    return body


SHORTFALL_SENTENCE = "Heads up: ten minutes after Sharp and Co. Barbers, about eleven minutes away."
SHORTFALL_NOTE = (
    "Heads up: Sharp and Co. Barbers ends at 11:50 am, about eleven minutes away; ten minutes to "
    "get there."
)


class Recorder:
    def __init__(self) -> None:
        self.records: list[BackendCallRecord] = []

    def record(self, entry: BackendCallRecord) -> None:
        self.records.append(entry)


class Server:
    """The backend: answers the profile read, the service's staff list, the schedule check and the
    proposal route, and remembers every request."""

    def __init__(
        self,
        check: Any = None,
        *,
        check_status: int = 200,
        check_raw: bytes | None = None,
        raises: Exception | None = None,
        profile: Any = None,
        hold: Any = None,
        hold_status: int = 201,
        release_status: int = 204,
        roster: Any = None,
        appointments: Any = None,
        consents: Any = None,
    ) -> None:
        self.appointments = [] if appointments is None else appointments
        # The caller's data consents (`GET /v1/me/data-consents`); none given answers 404.
        self.consents = consents
        self.roster = ROSTER if roster is None else roster
        self.check = _check() if check is None else check
        self.check_status = check_status
        self.check_raw = check_raw
        self.raises = raises
        self.profile = PROFILE if profile is None else profile
        self.hold = GO_HOLD if hold is None else hold
        self.hold_status = hold_status
        self.release_status = release_status
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == PROFILE_PATH:
            return httpx.Response(200, json=self.profile)
        if path == STAFF_PATH:
            return httpx.Response(200, json=self.roster)
        if path == MY_APPOINTMENTS_PATH:
            return httpx.Response(200, json=self.appointments)
        if path == DATA_CONSENTS_PATH:
            if self.consents is None:
                return httpx.Response(404, json={"error": "not found"})
            return httpx.Response(200, json=self.consents)
        if self.raises is not None:
            raise self.raises
        if path == PREPAYMENT_QUOTE_PATH:
            # A create is quoted before it is read back (#264). This venue asks for nothing in
            # advance, so every create readback below reads as it did before the quote existed.
            return httpx.Response(200, json={"prepayment_due": 0, "in_effect": False, "lines": []})
        if path == HOLDS_PATH:
            return httpx.Response(self.hold_status, json=self.hold)
        if request.method == "DELETE" and path.startswith(HOLDS_PATH + "/"):
            return httpx.Response(self.release_status)
        if self.check_raw is not None:
            return httpx.Response(self.check_status, content=self.check_raw)
        return httpx.Response(self.check_status, json=self.check)

    @property
    def writes(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.method != "GET"]

    @property
    def proposals(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path == HOLDS_PATH]

    @property
    def releases(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.method == "DELETE"]


def make_backend(server: Server, recorder: Recorder | None = None, **kwargs: Any) -> HttpBackend:
    transport = HttpxTransport(
        session_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(server))
    )
    return HttpBackend(base_url=BASE, transport=transport, recorder=recorder, **kwargs)


async def check(backend: HttpBackend, principal: Principal = ALICE, **kwargs: Any) -> Any:
    return await backend.check_schedule(
        principal,
        business_id=BIZ,
        location_id=None,
        service="Men's Haircut",
        start_at=START,
        **kwargs,
    )


# --- FR-002: no credential, no request --------------------------------------------------------


async def test_tc002_a_write_with_no_credential_is_refused_and_the_backend_sees_nothing() -> None:
    server = Server()
    recorder = Recorder()
    backend = make_backend(server, recorder)

    with pytest.raises(BackendError):
        await check(backend, NO_CREDENTIAL)
    with pytest.raises(BackendError):
        await backend._post("t", "/v1/x", NO_CREDENTIAL, {"a": 1})
    with pytest.raises(BackendError):
        await backend._delete("t", "/v1/x", NO_CREDENTIAL)

    assert server.requests == []
    assert recorder.records == []


async def test_tc002_control_the_same_calls_with_a_credential_do_reach_the_backend() -> None:
    server = Server()
    backend = make_backend(server)

    await check(backend, ALICE)

    # The profile read and then the schedule check: the absence above is real, not a dead path.
    assert [r.method for r in server.requests] == ["GET", "POST"]


# --- FR-003 / INV-005: the caller's own bearer on every write request ---------------------------


async def test_tc003_the_schedule_check_carries_the_callers_bearer_and_a_json_body() -> None:
    server = Server()
    backend = make_backend(server)

    await check(backend, ALICE)

    (post,) = server.writes
    assert post.url.path == SCHEDULE_CHECK_PATH
    assert post.headers["Authorization"] == "Bearer tok-alice"
    assert post.headers["Content-Type"] == "application/json"
    assert json.loads(post.content) == {
        "location_id": LOC,
        "start_at": LOCAL_START_TEXT,
        "service_ids": [SVC],
    }


async def test_tc003_post_and_delete_carry_the_bearer_and_extra_headers() -> None:
    server = Server()
    backend = make_backend(server)

    await backend._post("t", "/v1/x", ALICE, {"a": 1}, extra_headers={"Idempotency-Key": "k1"})
    await backend._delete("t", "/v1/x", ALICE)

    post, delete = server.requests
    assert (post.method, delete.method) == ("POST", "DELETE")
    assert post.headers["Authorization"] == delete.headers["Authorization"] == "Bearer tok-alice"
    assert post.headers["Idempotency-Key"] == "k1"
    assert delete.content == b""


async def test_tc069_each_request_carries_its_own_callers_credential_and_no_other() -> None:
    server = Server()
    backend = make_backend(server)

    await check(backend, ALICE)
    await check(backend, BOB)
    await check(backend, ALICE)

    bearers = [r.headers["Authorization"] for r in server.requests]
    # Two requests per check (profile read, then the check), in turn order, never a neighbour's.
    assert bearers == ["Bearer tok-alice"] * 2 + ["Bearer tok-bob"] * 2 + ["Bearer tok-alice"] * 2
    for request in server.requests:
        assert "usr_alice" not in str(request.url) and "usr_bob" not in str(request.url)
        assert b"usr_" not in request.content


# --- NFR-001: the write timeout --------------------------------------------------------------


def test_tc092_the_write_timeout_defaults_to_five_seconds_apart_from_the_read_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CONCIERGE_BACKEND_WRITE_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("CONCIERGE_BACKEND_TIMEOUT_SECONDS", raising=False)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.backend_write_timeout_seconds == 5.0
    assert settings.backend_timeout_seconds == 2.5

    monkeypatch.setenv("CONCIERGE_BACKEND_WRITE_TIMEOUT_SECONDS", "8")
    assert Settings(_env_file=None).backend_write_timeout_seconds == 8.0  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        monkeypatch.setenv("CONCIERGE_BACKEND_WRITE_TIMEOUT_SECONDS", "0")
        Settings(_env_file=None)  # type: ignore[call-arg]


async def test_tc092_a_write_uses_the_write_bound_and_a_read_keeps_the_read_bound() -> None:
    server = Server()
    backend = make_backend(server, timeout=1.25, write_timeout=7.5)

    await check(backend)

    profile, post = server.requests
    assert profile.extensions["timeout"]["read"] == 1.25
    assert post.extensions["timeout"]["read"] == 7.5


async def test_tc092_the_default_construction_is_five_seconds_for_writes() -> None:
    server = Server()
    backend = make_backend(server)

    await check(backend)

    assert server.writes[0].extensions["timeout"]["read"] == 5.0


def test_the_api_builds_the_real_client_with_the_configured_write_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concierge import api
    from concierge.config import get_settings

    monkeypatch.setenv("CONCIERGE_USE_STUB_TOOLS", "false")
    monkeypatch.setenv("CONCIERGE_BACKEND_BASE_URL", BASE)
    monkeypatch.setenv("CONCIERGE_BACKEND_WRITE_TIMEOUT_SECONDS", "6.5")
    get_settings.cache_clear()
    try:
        built = api._build_backend()
    finally:
        get_settings.cache_clear()

    assert isinstance(built, HttpBackend)
    assert built._write_timeout == 6.5


# --- The write outcome taxonomy, one record per request (NFR-004) -----------------------------


async def test_a_write_timeout_is_recorded_once_as_a_timeout_and_said_as_one() -> None:
    server = Server(raises=httpx.ReadTimeout("slow"))
    recorder = Recorder()
    backend = make_backend(server, recorder)

    with pytest.raises(BackendError, match="did not answer in time"):
        await backend._post("w", SCHEDULE_CHECK_PATH, ALICE, {"a": 1})

    assert [(r.tool, r.outcome) for r in recorder.records] == [("w", "timeout")]


async def test_an_unreachable_backend_is_recorded_once_as_unreachable() -> None:
    server = Server(raises=httpx.ConnectError("down"))
    recorder = Recorder()
    backend = make_backend(server, recorder)

    with pytest.raises(BackendError, match="could not be reached"):
        await backend._post("w", SCHEDULE_CHECK_PATH, ALICE, {"a": 1})

    assert [(r.tool, r.outcome) for r in recorder.records] == [("w", "unreachable")]


async def test_a_refusal_with_a_code_reaches_the_caller_with_that_code() -> None:
    body = {
        "error": "complete your profile first, Alice at 1 Brunswick St",
        "code": "profile_incomplete",
    }
    server = Server(check=body, check_status=403)
    recorder = Recorder()
    backend = make_backend(server, recorder)

    with pytest.raises(BackendStatusError) as raised:
        await backend._post("w", SCHEDULE_CHECK_PATH, ALICE, {"a": 1})

    assert raised.value.code == "profile_incomplete"
    assert raised.value.status == 403
    # The backend's own words never become the model-facing message (INV-007).
    assert "Alice" not in str(raised.value) and "Brunswick" not in str(raised.value)
    assert [(r.tool, r.outcome) for r in recorder.records] == [("w", "refused")]


async def test_a_refusal_without_a_code_is_the_generic_refusal_with_no_code() -> None:
    server = Server(check_raw=b"nope", check_status=401)
    recorder = Recorder()
    backend = make_backend(server, recorder)

    with pytest.raises(BackendError, match="refused that request") as raised:
        await backend._post("w", SCHEDULE_CHECK_PATH, ALICE, {"a": 1})

    assert not isinstance(raised.value, BackendStatusError)
    assert raised.value.code is None
    assert [(r.tool, r.outcome) for r in recorder.records] == [("w", "refused")]


async def test_an_error_status_carries_the_status_and_code_with_a_generic_message() -> None:
    server = Server(check={"error": "that slot is gone", "code": "slot_taken"}, check_status=409)
    recorder = Recorder()
    backend = make_backend(server, recorder)

    with pytest.raises(BackendStatusError) as raised:
        await backend._post("w", SCHEDULE_CHECK_PATH, ALICE, {"a": 1})

    assert (raised.value.status, raised.value.code) == (409, "slot_taken")
    assert raised.value.detail == "that slot is gone"
    assert "gone" not in str(raised.value)
    assert [(r.outcome, r.reason) for r in recorder.records] == [("error", "backend returned 409")]


async def test_an_error_status_with_no_code_has_none() -> None:
    server = Server(check_raw=b"<html>", check_status=500)
    backend = make_backend(server)

    with pytest.raises(BackendStatusError) as raised:
        await backend._post("w", SCHEDULE_CHECK_PATH, ALICE, {"a": 1})

    assert raised.value.code is None and raised.value.detail == ""


async def test_an_unparseable_success_is_recorded_once_and_refused() -> None:
    server = Server(check_raw=b"not json")
    recorder = Recorder()
    backend = make_backend(server, recorder)

    with pytest.raises(BackendError, match="unreadable"):
        await backend._post("w", SCHEDULE_CHECK_PATH, ALICE, {"a": 1})

    assert [r.outcome for r in recorder.records] == ["unparseable"]


async def test_an_empty_success_body_is_none_and_recorded_once() -> None:
    server = Server(check_raw=b"", check_status=204)
    recorder = Recorder()
    backend = make_backend(server, recorder)

    assert await backend._delete("w", "/v1/x", ALICE) is None
    assert [r.outcome for r in recorder.records] == ["ok"]


async def test_nfr004_every_request_a_check_makes_produces_exactly_one_record() -> None:
    server = Server()
    recorder = Recorder()
    backend = make_backend(server, recorder)

    await check(backend)

    assert len(recorder.records) == len(server.requests) == 2
    assert [r.tool for r in recorder.records] == ["check_schedule", "check_schedule"]


# --- check_schedule over the shipped route --------------------------------------------------


async def test_the_check_is_parsed_into_the_contract_and_unknown_fields_are_tolerated() -> None:
    backend = make_backend(Server())

    result = await check(backend)

    assert result.slot.start_at == START
    assert result.slot.timezone == "Australia/Brisbane"
    assert result.travel_margin_minutes == 15
    assert [v.id for v in result.day] == [APPT_PREV]
    assert result.previous is not None and result.previous.driving is not None
    assert (result.previous.gap_minutes, result.previous.driving.shortfall_minutes) == (10, 16)
    assert result.next is None


async def test_a_naive_start_is_the_locations_wall_clock_and_goes_out_in_its_offset() -> None:
    server = Server()
    backend = make_backend(server)

    await backend.check_schedule(
        ALICE,
        business_id=BIZ,
        location_id=LOC,
        service="  men's HAIRCUT ",
        start_at=datetime(2026, 7, 17, 12, 0),
    )

    assert json.loads(server.writes[0].content)["start_at"] == LOCAL_START_TEXT


async def test_null_day_and_overlaps_are_an_empty_day_not_a_malformed_answer() -> None:
    server = Server(_check(day=None, overlaps=None, previous=None))
    backend = make_backend(server)

    result = await check(backend)

    assert result.day == [] and result.overlaps == []


@pytest.mark.parametrize(
    "answer",
    [
        [],
        {"slot": {"start_at": "not a time"}},
        _check(slot=None),
        _check(day=[{"id": APPT_PREV}]),
    ],
)
async def test_a_malformed_check_raises_rather_than_reading_as_clear(answer: Any) -> None:
    backend = make_backend(Server(answer))

    with pytest.raises(BackendError):
        await check(backend)


async def test_an_unknown_service_is_refused_before_the_check_is_requested() -> None:
    server = Server()
    backend = make_backend(server)

    with pytest.raises(BackendError, match="does not offer"):
        await backend.check_schedule(
            ALICE, business_id=BIZ, location_id=None, service="Massage", start_at=START
        )

    assert server.writes == []


async def test_another_location_than_the_one_the_business_takes_bookings_at_is_refused() -> None:
    server = Server()
    backend = make_backend(server)

    with pytest.raises(BackendError, match="not the one"):
        await backend.check_schedule(
            ALICE,
            business_id=BIZ,
            location_id="99999999-9999-4999-8999-999999999999",
            service="Men's Haircut",
            start_at=START,
        )

    assert server.writes == []


async def test_a_check_the_backend_refuses_raises_and_a_failed_read_is_never_clear() -> None:
    backend = make_backend(Server({"error": "x", "code": "validation"}, check_status=422))

    with pytest.raises(ScheduleCheckFailed) as raised:
        await check(backend)

    # The backend's own answer is kept as the cause; the capability says only "could not be checked".
    assert isinstance(raised.value.__cause__, BackendStatusError)
    assert raised.value.__cause__.code == "validation"


def _moved_booking_check() -> dict[str, Any]:
    """The moved booking overlaps its own new slot; an earlier visit is the true neighbour."""
    return _check(
        day=[
            _visit(
                APPT_EARLY, "2026-07-16T23:00:00Z", "2026-07-16T23:45:00Z", place=_place("Valley")
            ),
            _visit(APPT_MOVED, "2026-07-17T01:45:00Z", "2026-07-17T02:15:00Z", overlaps=True),
        ],
        overlaps=[APPT_MOVED],
        previous=None,
        next=None,
    )


async def test_without_an_exclude_the_backends_own_answer_stands() -> None:
    backend = make_backend(Server(_moved_booking_check()))

    result = await check(backend)

    assert result.overlaps == [APPT_MOVED]
    assert [v.overlaps for v in result.day] == [False, True]
    assert result.previous is None


async def test_the_moved_booking_stays_in_day_but_is_never_an_overlap_or_a_neighbour() -> None:
    backend = make_backend(Server(_moved_booking_check()))

    result = await check(backend, exclude_appointment_id=APPT_MOVED)

    assert result.overlaps == []
    assert [(v.id, v.overlaps) for v in result.day] == [(APPT_EARLY, False), (APPT_MOVED, False)]
    # Neighbours are derived again without it: the earlier visit is now the previous one.
    assert result.previous is not None and result.previous.appointment_id == APPT_EARLY
    assert result.previous.same_location is True
    assert result.next is None


async def test_a_reschedule_check_over_the_real_client_does_not_clash_with_the_moved_booking() -> (
    None
):
    from concierge.tools.capabilities import _check_slot
    from concierge.tools.conflicts import ScheduleConflict

    args: dict[str, Any] = {
        "business_id": BIZ,
        "location_id": None,
        "service": "Men's Haircut",
        "start_at": START,
    }
    backend = make_backend(Server(_moved_booking_check()))

    result = await _check_slot(ALICE, backend, exclude_appointment_id=APPT_MOVED, **args)
    assert result.overlaps == []

    # Control: the same day, the same booking, not excluded, IS a clash.
    with pytest.raises(ScheduleConflict):
        await _check_slot(ALICE, backend, **args)


# --- TC-038 / TC-039 / TC-094: the capability over the real client ------------------------------


PLAIN_SUMMARY = _parse_hold(GO_HOLD).summary


async def test_tc038_and_tc094_one_check_precedes_the_proposal_and_its_shortfall_leads_the_readback() -> (
    None
):
    server = Server()
    backend = make_backend(server)

    hold = await capabilities.hold_create_booking(
        ALICE, backend, BIZ, "Men's Haircut", "Marcus", START, LOC
    )

    # The REAL proposal now: exactly one schedule check, then exactly one proposal, in that order,
    # then the one prepayment quote the readback is composed after (#264).
    assert [r.url.path for r in server.writes] == [
        SCHEDULE_CHECK_PATH,
        HOLDS_PATH,
        PREPAYMENT_QUOTE_PATH,
    ]
    assert hold.summary.startswith(SHORTFALL_SENTENCE)
    assert "QuickClips Express" in hold.summary  # the proposal itself is intact behind it
    for identifier in (APPT_PREV, BIZ, LOC, SVC, HOLD, STAFF_MARCUS):
        assert identifier not in hold.summary


async def test_tc038_control_no_shortfall_leaves_the_readback_untouched() -> None:
    server = Server(_check(previous=_neighbour(APPT_PREV, 120, _leg(11, 0))))
    backend = make_backend(server)

    hold = await capabilities.hold_create_booking(
        ALICE, backend, BIZ, "Men's Haircut", "Marcus", START, LOC
    )

    assert hold.summary == PLAIN_SUMMARY


async def test_tc039_unknown_travel_says_nothing_about_travel() -> None:
    server = Server(_check(previous=_neighbour(APPT_PREV, 10, _leg(None, None))))
    backend = make_backend(server)

    hold = await capabilities.hold_create_booking(
        ALICE, backend, BIZ, "Men's Haircut", "Marcus", START, LOC
    )

    lowered = hold.summary.lower()
    assert "heads up" not in lowered and "drive" not in lowered and "travel" not in lowered
    assert hold.summary == PLAIN_SUMMARY


def _go_neighbour(visit_id: str, code: str, message: str) -> dict[str, Any]:
    """Go's ``neighbourResponse`` since #1531 (2026-10-19): a code and a sentence, no minutes."""
    return {
        "appointment_id": visit_id,
        "same_location": False,
        "distance_km": 9.2,
        "code": code,
        "message": message,
    }


GO_TIGHT = (
    "It's tight here after Men's Haircut at Sharp and Co. Barbers, which ends at 11:50 (9.2 km "
    "away): the trip takes about 11 min by car, and you have 10 min, less than that plus the "
    "5 min to run late and 10 min to arrive early."
)


async def test_a_go_neighbour_with_no_gap_minutes_is_read_not_refused_as_unchecked() -> None:
    """2026-11-27 dev calls: every check with a neighbour said "couldn't check your schedule"."""
    server = Server(_check(previous=_go_neighbour(APPT_PREV, "ok", "You have time to get here.")))
    backend = make_backend(server)

    hold = await capabilities.hold_create_booking(
        ALICE, backend, BIZ, "Men's Haircut", "Marcus", START, LOC
    )

    assert hold.summary == PLAIN_SUMMARY


async def test_a_go_tight_neighbour_opens_the_readback_with_gos_sentence() -> None:
    server = Server(_check(previous=_go_neighbour(APPT_PREV, "tight", GO_TIGHT)))
    backend = make_backend(server)

    hold = await capabilities.hold_create_booking(
        ALICE, backend, BIZ, "Men's Haircut", "Marcus", START, LOC
    )

    assert hold.summary.startswith("Heads up: it's tight here after Men's Haircut")
    assert "QuickClips Express" in hold.summary
    assert APPT_PREV not in hold.summary


@pytest.mark.parametrize("code", ["ok", "car_only", "travel_unknown"])
async def test_a_go_neighbour_that_fits_or_is_unknown_says_nothing(code: str) -> None:
    server = Server(
        _check(previous=None, next=_go_neighbour(APPT_PREV, code, "Some sentence from Go."))
    )
    backend = make_backend(server)

    hold = await capabilities.hold_create_booking(
        ALICE, backend, BIZ, "Men's Haircut", "Marcus", START, LOC
    )

    assert "heads up" not in hold.summary.lower()


# --- The model's view through the real tools: the verdict and the readback ---------------------

TOOL = "check_schedule_conflicts"
CALL = {"configurable": {PRINCIPAL_CONFIG_KEY: ALICE, "thread_id": "alice:call"}}
TIMED = {
    "start_at": LOCAL_START_TEXT,
    "business_id": BIZ,
    "service": "Men's Haircut",
    "location_id": LOC,
}
PROPOSE = {**TIMED, "staff_name": "Marcus"}
CLASH_NEXT_STEP = "Tell the caller; offer another time, moving that booking, or cancelling it."
APPT_LONDON = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
REF_MOVED = "SQ-7K2M9"


def _catalog(server: Server) -> tuple[dict[str, Any], InMemoryHandleStore]:
    store = InMemoryHandleStore()
    return {t.name: t for t in build_tools(make_backend(server), handle_store=store)}, store


async def _invoke(catalog: dict[str, Any], name: str, **args: Any) -> Any:
    return await catalog[name].ainvoke(
        {"name": name, "args": args, "id": "c1", "type": "tool_call"}, CALL
    )


async def _verdict(server: Server) -> Any:
    content = (await _invoke(_catalog(server)[0], TOOL, **TIMED)).content
    return json.loads(content)


def _appointment(appointment_id: str, ref: str, start: str, end: str) -> dict[str, Any]:
    """One row of Go's ``GET /v1/me/appointments``: nested business and service lines."""
    return {
        "id": appointment_id,
        "booking_ref": ref,
        "status": 2,
        "start_at": start,
        "end_at": end,
        "business": {"id": "77777777-7777-4777-8777-777777777777", "name": "Sharp and Co. Barbers"},
        "services": [
            {"service_id": SVC, "name": "Men's Haircut", "staff": {"id": STAFF_MARCUS}},
        ],
        "location_id": "loc-west",
        "timezone": "Australia/Brisbane",
    }


def _london_check() -> dict[str, Any]:
    """The 2026-10-09 call in Go's own shape: the caller's London booking starts 510 minutes after
    this Brisbane slot ends, and Go's city estimate calls that a 42969 minute drive."""
    soho = {
        **_place("Soho", lat=51.5136, lon=-0.1365, place_id="loc-soho"),
        "timezone": "Europe/London",
    }
    return _check(
        day=[_visit(APPT_LONDON, "2026-07-17T11:00:00Z", "2026-07-17T11:30:00Z", place=soho)],
        previous=None,
        next=_neighbour(APPT_LONDON, 510, _leg(42969, 42474)),
    )


async def test_tc038_an_implausible_drive_gives_the_readback_no_heads_up() -> None:
    catalog, _ = _catalog(Server(_london_check()))

    message = await _invoke(catalog, "hold_create_booking", **PROPOSE)

    assert message.content == _hold_content(_parse_hold(GO_HOLD))
    assert "Heads up" not in message.content and "drive" not in message.content
    # Positive control: the same tool over Go's plausible 11 minute drive does open with it.
    control = await _invoke(_catalog(Server())[0], "hold_create_booking", **PROPOSE)
    assert control.content.startswith(f"Proposed, not yet booked: {SHORTFALL_SENTENCE}")


async def test_a_clash_proposes_nothing_and_a_failed_check_proposes_nothing() -> None:
    clashing = _check(
        day=[_visit(APPT_MOVED, "2026-07-17T01:45:00Z", "2026-07-17T02:15:00Z", overlaps=True)],
        overlaps=[APPT_MOVED],
        previous=None,
    )
    for server in (Server(clashing), Server(check_raw=b"{", check_status=500)):
        backend = make_backend(server)

        with pytest.raises(BackendError):
            await capabilities.hold_create_booking(
                ALICE, backend, BIZ, "Men's Haircut", "Marcus", START, LOC
            )

        assert server.proposals == []
        assert len(server.writes) == 1  # the check was asked; nothing after it
    # Positive control: the same wiring does propose when the day is clear.
    clear = Server(_check(day=[], previous=None))
    backend = make_backend(clear)
    await capabilities.hold_create_booking(
        ALICE, backend, BIZ, "Men's Haircut", "Marcus", START, LOC
    )
    assert len(clear.proposals) == 1


async def test_fr006_an_unknown_service_is_named_to_the_model_and_nothing_is_requested() -> None:
    """The check runs before the proposal, so a refusal about the REQUEST (a service the business
    does not offer) must reach the model by name, not be replaced by "could not be checked"."""
    server = Server()
    backend = make_backend(server)

    with pytest.raises(BackendError) as raised:
        await capabilities.hold_create_booking(ALICE, backend, BIZ, "Massage", "Marcus", START, LOC)

    assert not isinstance(raised.value, ScheduleCheckFailed)
    assert "Massage" in str(raised.value)
    assert "could not be checked" not in str(raised.value)
    assert server.writes == []  # no schedule check, no proposal
    # Positive control: a service on the menu does reach the schedule check and the proposal.
    ok = Server()
    await capabilities.hold_create_booking(
        ALICE, make_backend(ok), BIZ, "Men's Haircut", "Marcus", START, LOC
    )
    assert [r.url.path for r in ok.writes] == [
        SCHEDULE_CHECK_PATH,
        HOLDS_PATH,
        PREPAYMENT_QUOTE_PATH,
    ]


async def test_fr006_a_location_the_business_does_not_take_is_refused_by_name_not_as_unchecked() -> (
    None
):
    server = Server()
    backend = make_backend(server)

    with pytest.raises(BackendError, match="not the one") as raised:
        await capabilities.hold_create_booking(
            ALICE,
            backend,
            BIZ,
            "Men's Haircut",
            "Marcus",
            START,
            "99999999-9999-4999-8999-999999999999",
        )

    assert not isinstance(raised.value, ScheduleCheckFailed)
    assert server.writes == []


@pytest.mark.parametrize(
    "failure",
    [
        {"check_raw": b"{", "check_status": 500},
        {"check_status": 500, "check": {"error": "boom"}},
        {"raises": httpx.ReadTimeout("slow")},
        {"raises": httpx.ConnectError("down")},
        {"check": {"slot": None}},
    ],
)
async def test_fr037_a_schedule_read_that_fails_says_unchecked_and_requests_no_proposal(
    failure: dict[str, Any],
) -> None:
    server = Server(**failure)
    backend = make_backend(server)

    with pytest.raises(BackendError) as raised:
        await capabilities.hold_create_booking(
            ALICE, backend, BIZ, "Men's Haircut", "Marcus", START, LOC
        )

    assert "could not be checked" in str(raised.value)
    assert "nothing was proposed" in str(raised.value)
    assert server.proposals == []
    assert len(server.writes) == 1  # the check was asked (positive control: it was reached)


async def test_an_unreadable_schedule_check_logs_the_failing_field_and_no_value(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """2026-11-27: five refusals said "could not be checked" and the log said nothing of why."""
    secret_name = "Sharp and Co. Barbers"
    broken = _check()
    broken["previous"] = {"appointment_id": APPT_PREV, "same_location": "not-a-bool"}
    server = Server(broken)
    backend = make_backend(server)

    with caplog.at_level(logging.WARNING), pytest.raises(BackendError):
        await capabilities.hold_create_booking(
            ALICE, backend, BIZ, "Men's Haircut", "Marcus", START, LOC
        )

    lines = [r.getMessage() for r in caplog.records if "schedule check unreadable" in r.message]
    assert lines, "the failure was never logged"
    assert "previous.same_location:bool_parsing" in lines[0]
    for value in (APPT_PREV, secret_name, "not-a-bool"):
        assert value not in lines[0]


async def test_tc040_the_conflict_tool_reports_clashes_and_shortfalls_over_the_real_client(
    pin_capability_clock: Callable[[datetime], None],
) -> None:
    pin_capability_clock(START)
    server = Server(
        _check(
            day=[
                _visit(APPT_PREV, "2026-07-17T01:00:00Z", "2026-07-17T01:50:00Z"),
                _visit(APPT_MOVED, "2026-07-17T01:45:00Z", "2026-07-17T02:15:00Z", overlaps=True),
            ],
            overlaps=[APPT_MOVED],
        ),
        appointments=[
            _appointment(APPT_PREV, "SQ-3H8P1", "2026-07-17T01:00:00Z", "2026-07-17T01:50:00Z"),
            _appointment(APPT_MOVED, REF_MOVED, "2026-07-17T01:45:00Z", "2026-07-17T02:15:00Z"),
        ],
    )
    catalog, store = _catalog(server)

    content = (await _invoke(catalog, TOOL, **TIMED)).content
    verdict = json.loads(content)

    ref = verdict["with"][0]["ref"]
    assert verdict == {
        "clash": True,
        "with": [
            {
                "service": "Men's Haircut",
                "business": "Sharp and Co. Barbers",
                "when": (
                    "Friday the seventeenth of July, from quarter to twelve in the morning until "
                    "quarter past twelve in the afternoon, Brisbane time"
                ),
                "ref": ref,
            }
        ],
        "next_step": CLASH_NEXT_STEP,
    }
    # The ref is the clashing booking's handle, the very one `my_bookings` gives it (INV-003).
    assert await store.resolve("alice:call", ref) == REF_MOVED
    listed = json.loads((await _invoke(catalog, "my_bookings")).content)
    assert ref in [row["booking_ref"] for row in listed]
    for identifier in (APPT_PREV, APPT_MOVED, BIZ, LOC, SVC, REF_MOVED, "Australia/"):
        assert identifier not in content
    assert len(server.writes) == 1  # the one schedule check; naming the booking is a read

    # Go's plain day, no clash: the shortfall to the earlier booking is the one note.
    # The check's note says when the other booking ends (golden CL-06); the readback's does not.
    assert await _verdict(Server()) == {"clash": False, "note": SHORTFALL_NOTE}


async def test_tc040_a_clash_whose_booking_cannot_be_listed_has_no_ref_rather_than_a_guess() -> (
    None
):
    clashing = _check(
        day=[_visit(APPT_MOVED, "2026-07-17T01:45:00Z", "2026-07-17T02:15:00Z", overlaps=True)],
        overlaps=[APPT_MOVED],
        previous=None,
    )

    unreadable = await _verdict(Server(clashing, appointments={"error": "boom"}))
    unlisted = await _verdict(Server(clashing, appointments=[]))

    for verdict in (unreadable, unlisted):
        assert verdict["clash"] is True
        assert [sorted(entry) for entry in verdict["with"]] == [["business", "service", "when"]]


async def test_tc040_the_drive_to_london_is_never_mentioned() -> None:
    assert await _verdict(Server(_london_check())) == {"clash": False}


async def test_tc040_a_free_time_is_clear_and_an_unreadable_schedule_is_not() -> None:
    assert await _verdict(Server(_check(day=[], previous=None))) == {"clash": False}

    broken = Server(check_raw=b"{", check_status=500)
    text = (await _invoke(_catalog(broken)[0], TOOL, **TIMED)).content
    assert "could not be checked" in text and "clash" not in text.lower()


# --- W-10: propose a create over HTTP, the readback built from the backend's proposal -----------


async def propose(
    backend: HttpBackend,
    *,
    service: str = "Men's Haircut",
    staff_name: str | None = "Marcus",
    start_at: datetime = START,
    **kwargs: Any,
) -> Any:
    return await backend.create_hold(
        ALICE,
        HoldAction.CREATE,
        business_id=BIZ,
        service=service,
        staff_name=staff_name,
        start_at=start_at,
        **kwargs,
    )


async def test_tc001_a_create_reaches_the_proposal_route_and_a_proposal_comes_back() -> None:
    server = Server()
    backend = make_backend(server)

    hold = await propose(backend, location_id=LOC)

    (post,) = server.proposals
    assert post.method == "POST"
    assert post.headers["Authorization"] == "Bearer tok-alice"
    assert json.loads(post.content) == CREATE_BODY
    assert hold.action is HoldAction.CREATE
    assert hold.hold_id == HOLD  # the gate commits by it; the summary never says it
    assert hold.timezone == "Australia/Brisbane"
    assert (hold.business_id, hold.business_name) == (BIZ, "QuickClips Express")
    assert (hold.service, hold.staff_name) == ("Men's Haircut", "Marcus")
    assert hold.start_at == START and hold.end_at == START + timedelta(minutes=30)
    assert hold.expires_at == datetime(2030, 1, 1, tzinfo=UTC)


async def test_tc001_the_primary_location_is_used_when_none_is_named() -> None:
    server = Server()
    backend = make_backend(server)

    await propose(backend)

    assert json.loads(server.proposals[0].content)["location_id"] == LOC


async def test_tc001_the_other_actions_refuse_an_incomplete_proposal_and_ask_nothing() -> None:
    server = Server()
    backend = make_backend(server)

    for action in (HoldAction.CANCEL, HoldAction.RESCHEDULE, HoldAction.JOIN_WAITLIST):
        with pytest.raises(BackendError):
            await backend.create_hold(ALICE, action, business_id=BIZ)

    assert server.requests == []


async def test_a_proposal_with_no_credential_makes_no_request_at_all() -> None:
    server = Server()
    backend = make_backend(server)

    with pytest.raises(BackendError):
        await backend.create_hold(
            NO_CREDENTIAL,
            HoldAction.CREATE,
            business_id=BIZ,
            service="Men's Haircut",
            start_at=START,
        )

    assert server.requests == []


async def test_tc005_names_become_the_backends_identities_in_the_body() -> None:
    server = Server()
    backend = make_backend(server)

    await propose(backend, service="  men's HAIRCUT ", staff_name="marcus")

    body = json.loads(server.proposals[0].content)
    assert body == CREATE_BODY
    assert (body["business_id"], body["location_id"], body["service_id"]) == (BIZ, LOC, SVC)
    assert body["staff_id"] == STAFF_MARCUS
    # The roster was asked for the SERVICE named, before the proposal.
    assert [r.url.path for r in server.requests][-2:] == [STAFF_PATH, HOLDS_PATH]


async def test_tc005_a_staff_id_the_caller_chose_is_used_as_given_with_no_roster_read() -> None:
    server = Server()
    backend = make_backend(server)

    await propose(backend, staff_name="Marcus", staff_id=STAFF_PRIYA)

    assert json.loads(server.proposals[0].content)["staff_id"] == STAFF_PRIYA
    assert STAFF_PATH not in [r.url.path for r in server.requests]


async def test_tc006_a_service_matching_nothing_is_refused_by_name_and_proposes_nothing() -> None:
    server = Server()
    backend = make_backend(server)

    with pytest.raises(BackendError, match="Massage") as raised:
        await propose(backend, service="Massage")

    assert "Men's Haircut" in str(raised.value)  # what IS offered, so a genuine choice follows
    assert server.proposals == []
    # Positive control: the same call with a real service does reach the route.
    await propose(backend)
    assert len(server.proposals) == 1


async def test_tc006_a_staff_member_matching_nothing_is_refused_by_name_and_proposes_nothing() -> (
    None
):
    server = Server()
    backend = make_backend(server)

    with pytest.raises(BackendError, match="Dmitri") as raised:
        await propose(backend, staff_name="Dmitri")

    assert "Marcus" in str(raised.value)  # who CAN do it
    assert STAFF_MARCUS not in str(raised.value)
    assert server.proposals == []
    await propose(backend, staff_name="Priya")
    assert len(server.proposals) == 1


async def test_tc006_two_people_with_one_name_is_a_question_not_a_guess() -> None:
    server = Server(
        roster=[
            {"id": STAFF_MARCUS, "display_name": "Sam"},
            {"id": STAFF_PRIYA, "display_name": "sam"},
        ]
    )
    backend = make_backend(server)

    with pytest.raises(BackendError, match="more than one"):
        await propose(backend, staff_name="Sam")

    assert server.proposals == []
    # Positive control: one Sam is not ambiguous.
    one = Server(roster=[{"id": STAFF_MARCUS, "display_name": "Sam"}])
    await propose(make_backend(one), staff_name="Sam")
    assert len(one.proposals) == 1


async def test_a_location_other_than_the_one_taking_online_bookings_is_refused() -> None:
    server = Server()
    backend = make_backend(server)

    with pytest.raises(BackendError, match="not the one"):
        await propose(backend, location_id="99999999-9999-4999-8999-999999999999")

    assert server.proposals == []


@pytest.mark.parametrize(
    "staff_name", [None, "", "  ", "any", "Anyone", "ANYBODY", "No Preference"]
)
async def test_tc007_no_staff_named_means_no_staff_key_in_the_body(staff_name: str | None) -> None:
    server = Server()
    backend = make_backend(server)

    await propose(backend, staff_name=staff_name)

    body = json.loads(server.proposals[0].content)
    assert "staff_id" not in body
    assert set(body) == {"action", "business_id", "location_id", "service_id", "start_at"}
    assert STAFF_PATH not in [r.url.path for r in server.requests]  # nobody was looked up
    # Positive control: naming someone does put the key there.
    named = Server()
    await propose(make_backend(named), staff_name="Marcus")
    assert "staff_id" in json.loads(named.proposals[0].content)


DUBAI_PROFILE: dict[str, Any] = {
    **PROFILE,
    "location": {"id": LOC, "timezone": "Asia/Dubai"},
}


async def test_tc008_an_instant_in_utc_goes_out_in_the_locations_own_offset() -> None:
    server = Server(
        profile=DUBAI_PROFILE, hold=_go_hold(location={"id": LOC, "timezone": "Asia/Dubai"})
    )
    backend = make_backend(server)
    instant = datetime(2026, 7, 17, 8, 0, tzinfo=UTC)

    await propose(backend, start_at=instant)

    sent = datetime.fromisoformat(json.loads(server.proposals[0].content)["start_at"])
    assert json.loads(server.proposals[0].content)["start_at"] == "2026-07-17T12:00:00+04:00"
    assert sent == instant  # the same instant, only written in the location's zone


async def test_tc008_a_naive_time_is_the_locations_wall_clock() -> None:
    server = Server(
        profile=DUBAI_PROFILE, hold=_go_hold(location={"id": LOC, "timezone": "Asia/Dubai"})
    )
    backend = make_backend(server)

    await propose(backend, start_at=datetime(2026, 7, 17, 12, 0))

    assert json.loads(server.proposals[0].content)["start_at"] == "2026-07-17T12:00:00+04:00"


async def test_tc011_the_readback_names_the_action_service_business_and_local_time() -> None:
    backend = make_backend(Server())

    hold = await propose(backend)

    local = START.astimezone(ZoneInfo("Australia/Brisbane"))
    assert hold.summary.startswith("Shall I book a Men's Haircut")
    assert "with Marcus" in hold.summary
    assert "at QuickClips Express" in hold.summary
    assert _readback_datetime(local) in hold.summary  # twelve in Brisbane, not two in UTC
    assert _readback_datetime(START) not in hold.summary
    assert _spoken_price(65.0, "AUD") in hold.summary
    for identifier in (HOLD, BIZ, LOC, SVC, STAFF_MARCUS):
        assert identifier not in hold.summary


async def test_tc011_the_readback_is_the_backends_proposal_not_what_was_asked_for() -> None:
    """The backend may assign a different person, and may price differently: the caller hears that."""
    other = _go_hold(
        lines=[
            {**_line(80.0, 1), "staff": {"id": STAFF_PRIYA, "name": "Priya"}},
        ],
        business={"id": BIZ, "name": "QuickClips Central"},
    )
    backend = make_backend(Server(hold=other))

    hold = await propose(backend, staff_name="Marcus")

    assert "with Priya" in hold.summary and "Marcus" not in hold.summary
    assert "QuickClips Central" in hold.summary
    assert _spoken_price(80.0, "AUD") in hold.summary


async def test_tc011_a_hold_with_no_times_is_still_a_hold() -> None:
    """A waitlist hold carries no start or end; reading one must not fail on that (W-11)."""
    body = _go_hold(
        action="join_waitlist",
        waitlist={"date": "2026-07-17", "timeslots": [{"from": "09:00", "to": "12:00"}]},
    )
    del body["start_at"], body["end_at"]

    hold = _parse_hold(body)

    assert hold.end_at is None  # no slot of its own; the window is carried as start/preferred_until
    assert hold.action is HoldAction.JOIN_WAITLIST


@pytest.mark.parametrize(
    ("lines", "expect"),
    [
        ([_line(65.0, 1)], "exact"),
        ([_line(65.0, 2)], "from"),
        ([_line(0.0, 3)], "free"),
        ([_line(0.0, 3), _line(40.0, 2, name="Beard Trim")], "from"),
        ([_line(0.0, 3), _line(40.0, 1, name="Beard Trim")], "exact"),
    ],
    ids=["fixed", "from", "free", "free-plus-from", "free-plus-fixed"],
)
def test_tc014_the_price_is_said_as_the_backend_marks_it(
    lines: list[dict[str, Any]], expect: str
) -> None:
    summary = _parse_hold(_go_hold(lines=lines)).summary

    total = sum(line["price"] for line in lines)
    spoken = _spoken_price(total, "AUD")
    if expect == "exact":
        assert f", {spoken}?" in summary and "from " + spoken not in summary
    elif expect == "from":
        assert f", from {spoken}?" in summary
    else:
        assert "dollars" not in summary and "from" not in summary
        assert summary.endswith("at no charge?")


def test_tc014_several_lines_are_one_service_phrase_and_one_total() -> None:
    hold = _parse_hold(_go_hold(lines=[_line(65.0, 1), _line(40.0, 1, name="Beard Trim")]))

    assert hold.service == "Men's Haircut + Beard Trim"
    assert _spoken_price(105.0, "AUD") in hold.summary


@pytest.mark.parametrize(
    "location",
    [None, {}, {"id": LOC}, {"id": LOC, "timezone": ""}, {"id": LOC, "timezone": "Not/AZone"}],
    ids=["no-location", "empty", "no-zone", "blank-zone", "invalid-zone"],
)
async def test_tc015_a_proposal_with_no_valid_zone_is_refused_and_quietly_released(
    location: Any,
) -> None:
    body = _go_hold()
    if location is None:
        del body["location"]
    else:
        body["location"] = location
    server = Server(hold=body)
    backend = make_backend(server)

    with pytest.raises(BackendError) as raised:
        await propose(backend)

    assert len(server.proposals) == 1
    (release,) = server.releases
    assert release.url.path == f"{HOLDS_PATH}/{HOLD}"
    assert release.headers["Authorization"] == "Bearer tok-alice"
    # Not shown to the caller: no id, no zone talk, nothing to repeat.
    assert HOLD not in str(raised.value) and "zone" not in str(raised.value).lower()


async def test_tc015_control_a_valid_zone_is_never_released() -> None:
    server = Server()
    backend = make_backend(server)

    await propose(backend)

    assert server.releases == []


async def test_tc015_a_release_that_fails_changes_nothing_the_proposal_is_still_refused() -> None:
    body = _go_hold(location={"id": LOC})
    server = Server(hold=body, release_status=500)
    backend = make_backend(server)

    with pytest.raises(BackendError, match="cannot be read back"):
        await propose(backend)

    assert len(server.releases) == 1


async def test_a_backend_refusal_of_the_proposal_reaches_the_caller_as_a_coded_error() -> None:
    server = Server(
        hold={"error": "that start is not free", "code": "slot_unavailable"}, hold_status=409
    )
    backend = make_backend(server)

    with pytest.raises(SlotTaken) as raised:
        await propose(backend)

    # W-12: the refusal is the mapped outcome, and the backend's own text is not in it.
    assert raised.value.code == "slot_unavailable"
    assert "that start is not free" not in str(raised.value)
    assert server.releases == []


async def test_nfr004_a_proposal_leaves_one_record_per_request_and_no_body_field() -> None:
    server = Server()
    recorder = Recorder()
    backend = make_backend(server, recorder)

    await propose(backend)

    assert len(recorder.records) == len(server.requests) == 3  # profile, roster, proposal
    haystack = [f for r in recorder.records for f in (r.tool, r.outcome, r.reason)]
    for needle in (HOLD, BIZ, SVC, STAFF_MARCUS, "QuickClips Express", "Marcus"):
        assert not any(needle in field for field in haystack)


# --- INV-010: a write's call record holds no field of its request or response body ----------


def _strings(value: Any) -> list[str]:
    """Every string anywhere in a JSON value, keys excluded."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def body_values_found_in(records: list[BackendCallRecord], server: Server, sent: Any) -> list[str]:
    """Every request- or response-body string (4+ chars) that appears in any field of any record."""
    bodies = (
        _strings(sent)
        + _strings(server.check)
        + _strings(
            json.loads(server.check_raw)
            if server.check_raw and server.check_raw[:1] == b"{"
            else None
        )
    )
    needles = {s for s in bodies if len(s) >= 4}
    haystack = [field for r in records for field in (r.tool, r.outcome, r.reason)]
    return sorted(n for n in needles if any(n in field for field in haystack))


SENT = {"location_id": LOC, "start_at": LOCAL_START_TEXT, "service_ids": [SVC]}


async def _drive_successes_and_failures(backend: HttpBackend, recorder: Recorder) -> None:
    await check(backend)  # a success
    for server_error in (
        httpx.ReadTimeout("slow"),
        httpx.ConnectError("down"),
    ):
        backend._transport = HttpxTransport(
            session_factory=lambda e=server_error: httpx.AsyncClient(
                transport=httpx.MockTransport(Server(raises=e))
            )
        )
        with pytest.raises(BackendError):
            await backend._post("check_schedule", SCHEDULE_CHECK_PATH, ALICE, SENT)


async def test_tc074_a_success_and_each_failure_leave_no_body_field_in_the_records() -> None:
    answer = {"error": "Alice's profile is incomplete", "code": "profile_incomplete"}
    for status in (200, 403, 409, 422, 500):
        server = Server(check=answer if status != 200 else None, check_status=status)
        recorder = Recorder()
        backend = make_backend(server, recorder)
        try:
            await backend._post("check_schedule", SCHEDULE_CHECK_PATH, ALICE, SENT)
        except BackendError:
            pass

        assert recorder.records, status  # a record exists for the thing being scanned
        assert body_values_found_in(recorder.records, server, SENT) == [], status

    recorder = Recorder()
    await _drive_successes_and_failures(make_backend(Server(), recorder), recorder)
    assert len(recorder.records) == 4  # profile + check + timeout + unreachable
    assert body_values_found_in(recorder.records, Server(), SENT) == []


async def test_tc075_the_detector_catches_a_leak_through_the_enabled_body_recording() -> None:
    server = Server()
    recorder = Recorder()
    backend = make_backend(server, recorder, record_response_body=True)

    await backend._post("check_schedule", SCHEDULE_CHECK_PATH, ALICE, SENT)

    found = body_values_found_in(recorder.records, server, SENT)
    assert "Sharp and Co. Barbers" in found and APPT_PREV in found


async def test_tc075_the_detector_catches_a_request_field_leaked_into_a_reason() -> None:
    server = Server()
    recorder = Recorder()
    backend = make_backend(server, recorder)
    real_emit = backend._emit

    def leaky(record: BackendCallRecord) -> None:
        real_emit(BackendCallRecord(record.tool, record.outcome, f"sent {SENT['start_at']}"))

    backend._emit = leaky  # type: ignore[method-assign]

    await backend._post("check_schedule", SCHEDULE_CHECK_PATH, ALICE, SENT)

    assert body_values_found_in(recorder.records, server, SENT) == [LOCAL_START_TEXT]


# --- W-11: propose a cancel, a reschedule and a waitlist join over HTTP ---------------------------
#
# The Go bodies below are pinned from the Go spec (booking-hold-commit FR-012..FR-018) and our
# references.md "Pinned backend contract", NOT from this service's own classes: Go has not built
# these three actions yet, so the spec is the contract and a divergence is Go's to settle.

BOOKING_REF = "SQ-7K2M"
OLD_START_UTC = "2026-07-17T02:00:00Z"  # 12:00 on the Friday in Brisbane
NEW_START_UTC = "2026-07-24T02:00:00Z"  # 12:00 the Friday after
NEW_START = datetime(2026, 7, 24, 12, 0, tzinfo=ZoneInfo("Australia/Brisbane"))
OLD_START = datetime(2026, 7, 17, 12, 0, tzinfo=ZoneInfo("Australia/Brisbane"))
PREVIOUS = {"start_at": OLD_START_UTC, "end_at": "2026-07-17T02:30:00Z"}


def _go_cancel_hold(**overrides: Any) -> dict[str, Any]:
    """Go's Hold for ``cancel``: the booking's reference and its CURRENT time as ``previous``."""
    body = _go_hold(action="cancel", booking_ref=BOOKING_REF, previous=PREVIOUS)
    body.pop("start_at")
    body.pop("end_at")
    body.update(overrides)
    return body


def _go_reschedule_hold(**overrides: Any) -> dict[str, Any]:
    """Go's Hold for ``reschedule``: ``start_at``/``end_at`` are the NEW slot, ``previous`` the old."""
    body = _go_hold(
        action="reschedule",
        booking_ref=BOOKING_REF,
        previous=PREVIOUS,
        start_at=NEW_START_UTC,
        end_at="2026-07-24T02:30:00Z",
    )
    body.update(overrides)
    return body


def _go_waitlist_hold(**overrides: Any) -> dict[str, Any]:
    """Go's Hold for ``join_waitlist``: NO start/end at top level, none per line (TC-105)."""
    line = _line(65.0, 1)
    line.pop("start_at")
    line.pop("end_at")
    body = _go_hold(
        action="join_waitlist",
        lines=[line],
        waitlist={"date": "2026-07-17", "timeslots": [{"from": "09:00", "to": "12:00"}]},
    )
    body.pop("start_at")
    body.pop("end_at")
    body.update(overrides)
    return body


BNE = ZoneInfo("Australia/Brisbane")
WINDOW_FROM = datetime(2026, 7, 17, 9, 0, tzinfo=BNE)
WINDOW_UNTIL = datetime(2026, 7, 17, 12, 0, tzinfo=BNE)


async def cancel_hold(backend: HttpBackend, **kwargs: Any) -> Any:
    kwargs.setdefault("appointment_id", APPT_MOVED)
    kwargs.setdefault("location_id", LOC)
    return await backend.create_hold(
        ALICE,
        HoldAction.CANCEL,
        business_id=BIZ,
        service="Men's Haircut",
        staff_name="Marcus",
        booking_ref=BOOKING_REF,
        **kwargs,
    )


async def reschedule_hold(backend: HttpBackend, **kwargs: Any) -> Any:
    kwargs.setdefault("appointment_id", APPT_MOVED)
    kwargs.setdefault("location_id", LOC)
    kwargs.setdefault("start_at", NEW_START)
    return await backend.create_hold(
        ALICE,
        HoldAction.RESCHEDULE,
        business_id=BIZ,
        service="Men's Haircut",
        staff_name="Marcus",
        booking_ref=BOOKING_REF,
        **kwargs,
    )


async def waitlist_hold(backend: HttpBackend, **kwargs: Any) -> Any:
    kwargs.setdefault("preferred_from", WINDOW_FROM)
    kwargs.setdefault("preferred_until", WINDOW_UNTIL)
    return await backend.create_hold(
        ALICE,
        HoldAction.JOIN_WAITLIST,
        business_id=BIZ,
        service="Men's Haircut",
        start_at=kwargs["preferred_from"],
        **kwargs,
    )


async def test_tc001_a_cancel_reaches_the_proposal_route_addressed_by_appointment_identity() -> (
    None
):
    server = Server(hold=_go_cancel_hold())
    backend = make_backend(server)

    hold = await cancel_hold(backend)

    (post,) = server.requests  # no profile read: a cancel has no time to localise
    assert post.url.path == HOLDS_PATH and post.method == "POST"
    assert post.headers["Authorization"] == "Bearer tok-alice"
    assert json.loads(post.content) == {"action": "cancel", "appointment_id": APPT_MOVED}
    assert hold.action is HoldAction.CANCEL
    assert hold.hold_id == HOLD
    assert hold.booking_ref == BOOKING_REF
    assert hold.previous_start_at == OLD_START
    assert hold.start_at is None
    assert hold.timezone == "Australia/Brisbane"


async def test_tc001_a_reschedule_reaches_the_proposal_route_with_the_new_start_in_local_time() -> (
    None
):
    server = Server(hold=_go_reschedule_hold())
    backend = make_backend(server)

    hold = await reschedule_hold(backend, location_id=None)

    assert [r.method for r in server.requests] == ["GET", "POST"]  # profile (zone), then proposal
    assert json.loads(server.proposals[0].content) == {
        "action": "reschedule",
        "appointment_id": APPT_MOVED,
        "start_at": "2026-07-24T12:00:00+10:00",
    }
    assert hold.action is HoldAction.RESCHEDULE
    assert hold.start_at == NEW_START and hold.previous_start_at == OLD_START
    assert hold.booking_ref == BOOKING_REF


async def test_tc001_a_reschedule_sends_the_start_in_the_locations_offset_not_the_callers() -> None:
    server = Server(hold=_go_reschedule_hold())
    backend = make_backend(server)

    await reschedule_hold(backend, start_at=NEW_START.astimezone(UTC))

    assert json.loads(server.proposals[0].content)["start_at"] == "2026-07-24T12:00:00+10:00"


async def test_tc001_a_waitlist_join_reaches_the_proposal_route_with_the_date_and_one_timeslot() -> (
    None
):
    server = Server(hold=_go_waitlist_hold())
    backend = make_backend(server)

    hold = await waitlist_hold(backend)

    assert json.loads(server.proposals[0].content) == {
        "action": "join_waitlist",
        "business_id": BIZ,
        "location_id": LOC,
        "services": [{"service_id": SVC}],
        "date": "2026-07-17",
        "timeslots": [{"from": "09:00", "to": "12:00"}],
    }
    assert hold.action is HoldAction.JOIN_WAITLIST
    assert hold.hold_id == HOLD
    assert (hold.start_at, hold.preferred_until) == (WINDOW_FROM, WINDOW_UNTIL)
    assert hold.end_at is None


async def test_tc001_a_chosen_staff_member_rides_on_the_waitlist_service_and_none_omits_it() -> (
    None
):
    server = Server(hold=_go_waitlist_hold())
    backend = make_backend(server)

    await waitlist_hold(backend, staff_name="Marcus")
    await waitlist_hold(backend)

    named, anyone = (json.loads(r.content) for r in server.proposals)
    assert named["services"] == [{"service_id": SVC, "staff_id": STAFF_MARCUS}]
    assert anyone["services"] == [{"service_id": SVC}]
    assert "staff_id" not in anyone["services"][0]


async def test_tc001_a_waitlist_window_is_clipped_to_the_one_local_date() -> None:
    server = Server(hold=_go_waitlist_hold())
    backend = make_backend(server)

    # A whole day: 00:00 to the next midnight is 00:00-23:59 (A-6).
    await waitlist_hold(
        backend,
        preferred_from=datetime(2026, 7, 17, 0, 0, tzinfo=BNE),
        preferred_until=datetime(2026, 7, 18, 0, 0, tzinfo=BNE),
    )
    # A whole day said in UTC is still judged on the LOCATION's date.
    await waitlist_hold(
        backend,
        preferred_from=datetime(2026, 7, 16, 14, 0, tzinfo=UTC),
        preferred_until=datetime(2026, 7, 17, 13, 59, tzinfo=UTC),
    )
    # A naive window is the location's wall-clock.
    await waitlist_hold(
        backend,
        preferred_from=datetime(2026, 7, 17, 13, 30),
        preferred_until=datetime(2026, 7, 17, 23, 59),
    )

    bodies = [json.loads(r.content) for r in server.proposals]
    assert [(b["date"], b["timeslots"]) for b in bodies] == [
        ("2026-07-17", [{"from": "00:00", "to": "23:59"}]),
        ("2026-07-17", [{"from": "00:00", "to": "23:59"}]),
        ("2026-07-17", [{"from": "13:30", "to": "23:59"}]),
    ]


async def test_tc001_a_waitlist_window_across_midnight_is_refused_and_asks_nothing() -> None:
    server = Server(hold=_go_waitlist_hold())
    backend = make_backend(server)

    with pytest.raises(BackendError, match="one day"):
        await waitlist_hold(
            backend,
            preferred_from=datetime(2026, 7, 17, 20, 0, tzinfo=BNE),
            preferred_until=datetime(2026, 7, 18, 2, 0, tzinfo=BNE),
        )

    assert server.proposals == []
    await waitlist_hold(backend)  # positive control: a one-day window does reach the route
    assert len(server.proposals) == 1


async def test_tc001_a_waitlist_service_matching_nothing_is_refused_and_asks_nothing() -> None:
    server = Server(hold=_go_waitlist_hold())
    backend = make_backend(server)

    with pytest.raises(BackendError, match="Massage"):
        await backend.create_hold(
            ALICE,
            HoldAction.JOIN_WAITLIST,
            business_id=BIZ,
            service="Massage",
            preferred_from=WINDOW_FROM,
            preferred_until=WINDOW_UNTIL,
        )

    assert server.proposals == []


async def test_tc004_a_cancel_and_a_reschedule_are_addressed_by_the_owned_appointment_not_the_ref() -> (
    None
):
    """The same ``booking_ref`` also exists at another business: only the appointment id is safe."""
    ours = _booking(APPT_MOVED, BIZ)
    server = Server(hold=_go_cancel_hold())
    backend = make_backend(server)

    async def listing(principal: Principal, **kwargs: Any) -> list[Any]:
        return [ours]  # the other business's booking is not this caller's, so it is not listed

    backend.my_bookings = listing  # type: ignore[method-assign]

    await capabilities.hold_cancel_booking(ALICE, backend, BOOKING_REF)
    server.hold = _go_reschedule_hold()
    await capabilities.hold_reschedule_booking(ALICE, backend, BOOKING_REF, NEW_START)

    cancel, reschedule = (json.loads(r.content) for r in server.proposals)
    assert cancel == {"action": "cancel", "appointment_id": ours.appointment_id}
    assert reschedule["appointment_id"] == ours.appointment_id
    assert reschedule["action"] == "reschedule"
    for body in (cancel, reschedule):
        assert "booking_ref" not in body
        assert BOOKING_REF not in json.dumps(body)


def _booking(appointment_id: str | None, business_id: str) -> Any:
    from concierge.tools.contracts import Booking, BookingStatus

    return Booking(
        booking_ref=BOOKING_REF,
        business_id=business_id,
        business_name="QuickClips Express",
        location_id=LOC,
        timezone="Australia/Brisbane",
        service="Men's Haircut",
        staff_name="Marcus",
        start_at=OLD_START,
        end_at=OLD_START + timedelta(minutes=30),
        status=BookingStatus.CONFIRMED,
        appointment_id=appointment_id,
    )


async def test_tc004_an_owned_booking_with_no_appointment_identity_cannot_be_addressed() -> None:
    server = Server(hold=_go_cancel_hold())
    backend = make_backend(server)

    async def listing(principal: Principal, **kwargs: Any) -> list[Any]:
        return [_booking(None, BIZ)]

    backend.my_bookings = listing  # type: ignore[method-assign]

    with pytest.raises(BackendError, match="list their bookings"):
        await capabilities.hold_cancel_booking(ALICE, backend, BOOKING_REF)
    with pytest.raises(BackendError, match="list their bookings"):
        await capabilities.hold_reschedule_booking(ALICE, backend, BOOKING_REF, NEW_START)
    assert server.proposals == []

    # Positive control: the same direct call WITH an identity does reach the route.
    await cancel_hold(backend)
    assert len(server.proposals) == 1


async def test_tc004_without_an_appointment_identity_nothing_is_asked_of_the_backend() -> None:
    server = Server()
    backend = make_backend(server)

    for call in (
        cancel_hold(backend, appointment_id=None),
        reschedule_hold(backend, appointment_id=None),
    ):
        with pytest.raises(BackendError, match="list their bookings"):
            await call

    assert server.requests == []


async def test_tc010_a_cancel_reason_the_caller_gave_is_in_the_body_and_none_means_no_key() -> None:
    server = Server(hold=_go_cancel_hold(reason="moving interstate"))
    backend = make_backend(server)

    hold = await cancel_hold(backend, reason="moving interstate")
    await cancel_hold(backend)
    await cancel_hold(backend, reason=None)

    with_reason, without, none = (json.loads(r.content) for r in server.proposals)
    assert with_reason == {
        "action": "cancel",
        "appointment_id": APPT_MOVED,
        "reason": "moving interstate",
    }
    assert "reason" not in without and "reason" not in none
    assert hold.reason == "moving interstate"


async def test_tc010_the_capability_passes_a_stated_reason_and_drops_a_blank_one() -> None:
    server = Server(hold=_go_cancel_hold())
    backend = make_backend(server)

    async def listing(principal: Principal, **kwargs: Any) -> list[Any]:
        return [_booking(APPT_MOVED, BIZ)]

    backend.my_bookings = listing  # type: ignore[method-assign]

    await capabilities.hold_cancel_booking(ALICE, backend, BOOKING_REF, reason="  too far  ")
    await capabilities.hold_cancel_booking(ALICE, backend, BOOKING_REF, reason="   ")
    await capabilities.hold_cancel_booking(ALICE, backend, BOOKING_REF)

    stated, blank, absent = (json.loads(r.content) for r in server.proposals)
    assert stated["reason"] == "too far"
    assert "reason" not in blank and "reason" not in absent


async def test_tc010_the_cancel_tool_takes_an_optional_reason_and_passes_it_to_the_backend() -> (
    None
):
    from concierge.tools import build_tools
    from concierge.tools.principal import PRINCIPAL_CONFIG_KEY

    server = Server(hold=_go_cancel_hold())
    backend = make_backend(server)

    async def listing(principal: Principal, **kwargs: Any) -> list[Any]:
        return [_booking(APPT_MOVED, BIZ)]

    backend.my_bookings = listing  # type: ignore[method-assign]
    tool = next(t for t in build_tools(backend) if t.name == "hold_cancel_booking")
    assert "reason" in tool.args
    config = {"configurable": {PRINCIPAL_CONFIG_KEY: ALICE, "thread_id": "t1"}}

    await tool.ainvoke({"booking_ref": BOOKING_REF, "reason": "ill"}, config=config)

    assert json.loads(server.proposals[0].content)["reason"] == "ill"


def test_tc012_a_reschedule_readback_names_both_the_current_and_the_new_time() -> None:
    hold = _parse_hold(_go_reschedule_hold())

    assert hold.summary == (
        "Shall I move your Men's Haircut with Marcus at QuickClips Express "
        f"from {_readback_datetime(OLD_START)} to {_readback_datetime(NEW_START)}, no fee?"
    )
    # Positive control for the absence below: both times differ, so each is a distinct clause.
    assert _readback_datetime(OLD_START) != _readback_datetime(NEW_START)
    assert HOLD not in hold.summary and APPT_MOVED not in hold.summary
    assert BOOKING_REF not in hold.summary


def test_tc013_a_cancel_readback_names_the_time_of_the_booking_being_cancelled() -> None:
    hold = _parse_hold(_go_cancel_hold())

    assert hold.summary == (
        "Shall I cancel your Men's Haircut with Marcus at QuickClips Express on "
        f"{_readback_datetime(OLD_START)}?"
    )
    assert HOLD not in hold.summary and BOOKING_REF not in hold.summary


@pytest.mark.parametrize("action_body", [_go_cancel_hold, _go_reschedule_hold])
def test_a_cancel_or_reschedule_proposal_with_no_previous_time_cannot_be_read_back(
    action_body: Any,
) -> None:
    from concierge.tools.backend_http import _UnusableHold

    body = action_body()
    assert _parse_hold(body).summary  # positive control
    body.pop("previous")

    with pytest.raises(_UnusableHold) as raised:
        _parse_hold(body)
    assert raised.value.hold_id == HOLD


def test_tc105_a_waitlist_proposal_with_no_start_or_end_parses_and_reads_back_the_window() -> None:
    body = _go_waitlist_hold()
    assert "start_at" not in body and "end_at" not in body
    assert all("start_at" not in line and "end_at" not in line for line in body["lines"])

    hold = _parse_hold(body)

    assert hold.action is HoldAction.JOIN_WAITLIST
    assert (hold.start_at, hold.preferred_until) == (WINDOW_FROM, WINDOW_UNTIL)
    assert hold.end_at is None
    assert hold.summary == (
        "Shall I put you on the waitlist for a Men's Haircut at QuickClips Express "
        f"on {_spoken_day(WINDOW_FROM)} between {_readback_time(WINDOW_FROM)} "
        f"and {_readback_time(WINDOW_UNTIL)}?"
    )
    assert HOLD not in hold.summary


def test_tc105_a_waitlist_proposal_with_no_window_block_cannot_be_read_back() -> None:
    from concierge.tools.backend_http import _UnusableHold

    for broken in (
        None,
        {"date": "2026-07-17", "timeslots": []},
        {"date": "not-a-date", "timeslots": [{"from": "09:00", "to": "12:00"}]},
        {"date": "2026-07-17", "timeslots": [{"from": "9am", "to": "12:00"}]},
    ):
        body = _go_waitlist_hold()
        body["waitlist"] = broken
        with pytest.raises(_UnusableHold):
            _parse_hold(body)
    assert _parse_hold(_go_waitlist_hold()).summary  # positive control


def test_tc012_the_readback_helper_names_both_times_only_when_it_is_told_the_previous_one() -> None:
    from concierge.tools.backend import _summarize

    common: dict[str, Any] = {
        "zone": "Australia/Brisbane",
        "service": "Men's Haircut",
        "staff_name": None,
        "start_at": NEW_START,
        "booking_ref": None,
        "preferred_from": None,
        "preferred_until": None,
        "business_name": "QuickClips Express",
    }
    told = _summarize(HoldAction.RESCHEDULE, previous_start_at=OLD_START, **common)
    untold = _summarize(HoldAction.RESCHEDULE, **common)

    assert _readback_datetime(OLD_START) in told and _readback_datetime(NEW_START) in told
    assert _readback_datetime(OLD_START) not in untold
    assert _readback_datetime(NEW_START) in untold


async def test_tc012_the_stub_reads_a_reschedule_and_a_cancel_back_with_the_same_template() -> None:
    from concierge.tools.backend import StubBackend

    stub = StubBackend(now=datetime(2026, 7, 10, 12, 0, tzinfo=UTC))
    stub_user = Principal(user_id="u1")
    first = await capabilities.hold_create_booking(
        stub_user,
        stub,
        "biz_salon_1",
        "Men's Haircut",
        "Marcus",
        datetime(2026, 7, 21, 15, 0, tzinfo=BNE),
        location_id="loc_bne_valley",
    )
    booking = await stub.confirm_hold(stub_user, first.hold_id, "k1")
    old = booking.start_at
    new = datetime(2026, 7, 22, 15, 0, tzinfo=BNE)

    moved = await capabilities.hold_reschedule_booking(stub_user, stub, booking.booking_ref, new)
    cancelled = await capabilities.hold_cancel_booking(
        stub_user, stub, booking.booking_ref, reason="ill"
    )

    assert _readback_datetime(old.astimezone(BNE)) in moved.summary
    assert _readback_datetime(new) in moved.summary
    assert moved.previous_start_at == old
    assert _readback_datetime(old.astimezone(BNE)) in cancelled.summary
    assert cancelled.reason == "ill"
    assert booking.booking_ref not in moved.summary + cancelled.summary
