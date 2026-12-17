"""``GET /v1/voice/context`` answers well inside the gateway's 2 s (``brain-voice-warm-path``
FR-013-FR-016, FR-025, INV-005, EC-006-EC-011; TC-015-TC-018, TC-026, TC-031, TC-036, TC-037).

Through the real endpoint (``create_app(backend=...)``, its real auth dependency), over an
in-process ASGI client. The backend is a timed double where a test needs reads that take a set
time or never finish, and the real ``HttpBackend`` over a loopback squoot_be where what is pinned
is the answer for the same backend data.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

import concierge.api as api
from concierge.api import create_app
from concierge.tools.backend import BackendError, CallerProfile, StubBackend
from concierge.tools.backend_http import HttpBackend
from concierge.tools.contracts import Booking, BookingStatus
from concierge.tools.principal import Principal

from ._fake_http import FakeHttpServer
from ._warm_path import CONNECTIONS_LOGGER, jwt, lines, reset_model_state

API_LOGGER = "concierge.api"
SLOT = datetime(2026, 7, 17, 15, 0, tzinfo=UTC)
NEVER = 3600.0


@pytest.fixture(autouse=True)
def _fresh(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    caplog.set_level(logging.INFO)
    reset_model_state()
    yield
    reset_model_state()


@pytest.fixture
def short_bound(monkeypatch: pytest.MonkeyPatch) -> float:
    monkeypatch.setattr(api, "VOICE_CONTEXT_BOUND_SECONDS", 0.3)
    return 0.3


def _booking(ref: str = "SQ_OWN1") -> Booking:
    return Booking(
        booking_ref=ref,
        business_id="biz_salon_1",
        business_name="Sharp and Co. Barbers",
        location_id="loc_bne_valley",
        timezone="Australia/Brisbane",
        service="Men's Haircut",
        staff_name="Devon",
        start_at=SLOT,
        end_at=SLOT,
        status=BookingStatus.CONFIRMED,
    )


class TimedBackend:
    """Bookings and profile reads that take a set time, fail, or never finish, and say when they
    ran. The profile answers per caller, so a mix-up between two callers shows."""

    def __init__(
        self,
        *,
        bookings_seconds: float = 0.0,
        profile_seconds: float = 0.0,
        bookings_fail: bool = False,
        profile_fail: bool = False,
    ) -> None:
        self.bookings_seconds = bookings_seconds
        self.profile_seconds = profile_seconds
        self.bookings_fail = bookings_fail
        self.profile_fail = profile_fail
        self.spans: dict[str, list[tuple[float, float | None]]] = {"bookings": [], "profile": []}
        self.cancelled: list[str] = []

    async def _run(self, read: str, seconds: float, fail: bool) -> None:
        span = [time.monotonic(), None]
        self.spans[read].append(span)  # type: ignore[arg-type]
        try:
            await asyncio.sleep(seconds)
        except asyncio.CancelledError:
            self.cancelled.append(read)
            raise
        finally:
            span[1] = time.monotonic()
        if fail:
            raise BackendError("the booking system could not be reached; try again in a moment")

    async def my_bookings(self, principal: Principal, *_a: Any, **_k: Any) -> list[Booking]:
        await self._run("bookings", self.bookings_seconds, self.bookings_fail)
        return [_booking()]

    async def caller_profile(self, principal: Principal) -> CallerProfile:
        await self._run("profile", self.profile_seconds, self.profile_fail)
        return CallerProfile(
            given_name=f"Profile-{principal.user_id}", timezone="Australia/Brisbane"
        )

    def running(self) -> list[str]:
        return [read for read, spans in self.spans.items() if any(e is None for _, e in spans)]


async def _get(
    app: Any, bearer: str | None = None, *, timezone: str | None = None
) -> httpx.Response:
    headers = {} if bearer is None else {"Authorization": f"Bearer {bearer}"}
    if timezone is not None:
        headers["X-Timezone"] = timezone
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://brain.test"
    ) as client:
        return await client.get("/v1/voice/context", headers=headers)


def _context_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [line for line in lines(caplog, API_LOGGER) if line.startswith("voice context duration")]


# --- TC-015 ---------------------------------------------------------------------------------------


async def test_bookings_and_profile_are_read_at_the_same_time() -> None:
    """FR-013: two reads of 400 ms each answer in well under 800 ms, each starting before the
    other finishes."""
    backend = TimedBackend(bookings_seconds=0.4, profile_seconds=0.4)
    started = time.monotonic()

    response = await _get(create_app(backend=backend), jwt("u1"))

    took = time.monotonic() - started
    assert response.status_code == 200
    assert took < 0.7, took
    [(b_start, b_end)] = backend.spans["bookings"]
    [(p_start, p_end)] = backend.spans["profile"]
    assert b_end is not None and p_end is not None
    assert b_start < p_end and p_start < b_end


# --- TC-016 ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(("claims", "name"), [({}, "Ann"), ({"given_name": "Claire"}, "Claire")])
async def test_the_profile_is_read_once_for_name_and_timezone(
    claims: dict[str, str], name: str
) -> None:
    """FR-014, EC-007: one ``GET /v1/auth/me`` per request, serving both the name and the zone,
    whether or not the token carries a name. A name claim still wins over the profile's."""
    with FakeHttpServer(json_routes={"/v1/me/appointments": []}) as squoot_be:
        app = create_app(backend=HttpBackend(base_url=squoot_be.url))

        response = await _get(app, jwt("u1", **claims))

        profile_reads = [r for r in squoot_be.requests if r.path.startswith("/v1/auth/me")]
    assert response.status_code == 200
    assert len(profile_reads) == 1
    body = response.json()
    assert body["display_name"] == name
    assert (body["timezone"], body["timezone_source"]) == ("Australia/Brisbane", "profile")


# --- TC-017 ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("slow", "expected"),
    [
        (
            "profile",
            {"display_name": None, "bookings": 1, "zone": ("Europe/London", "caller_device")},
        ),
        (
            "bookings",
            {
                "display_name": "Profile-u1",
                "bookings": 0,
                # The device sent a zone, so it wins over the profile's (device first).
                "zone": ("Europe/London", "caller_device"),
            },
        ),
        ("both", {"display_name": None, "bookings": 0, "zone": ("Europe/London", "caller_device")}),
    ],
)
async def test_a_read_still_running_at_the_bound_degrades_and_never_errors(
    short_bound: float, slow: str, expected: dict[str, Any]
) -> None:
    """FR-015, EC-008-EC-010: a read that never finishes is answered as unavailable at the bound,
    degraded exactly as a failed read is: no bookings, the claim's name or none, the device's zone
    or UTC with its source labelled. Never an error."""
    backend = TimedBackend(
        bookings_seconds=NEVER if slow in ("bookings", "both") else 0,
        profile_seconds=NEVER if slow in ("profile", "both") else 0,
    )
    started = time.monotonic()

    response = await _get(create_app(backend=backend), jwt("u1"), timezone="Europe/London")

    took = time.monotonic() - started
    assert response.status_code == 200
    assert short_bound <= took < short_bound + 0.5, took
    body = response.json()
    assert body["display_name"] == expected["display_name"]
    assert len(body["bookings"]) == expected["bookings"]
    assert (body["timezone"], body["timezone_source"]) == expected["zone"]
    assert backend.running() == [], "no read outlives the response"


async def test_both_reads_slow_and_no_device_zone_answers_utc_labelled(short_bound: float) -> None:
    """EC-010 with nothing to fall back on: UTC, labelled as such, and a name from the claim."""
    backend = TimedBackend(bookings_seconds=NEVER, profile_seconds=NEVER)

    response = await _get(create_app(backend=backend), jwt("u1", given_name="Claire"))

    body = response.json()
    assert (body["display_name"], body["bookings"]) == ("Claire", [])
    assert (body["timezone"], body["timezone_source"]) == ("UTC", "utc")


def test_the_context_bound_is_one_and_a_half_seconds() -> None:
    """A6: 1.5 s from arrival, leaving the gateway 500 ms of its 2 s."""
    assert api.VOICE_CONTEXT_BOUND_SECONDS == 1.5


# --- TC-018 ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("claims", "profile", "device", "expected"),
    [
        # The claim's name wins; the device's zone wins over the profile's — the device is
        # where the caller is now and the zone the app renders their calendar in.
        (
            {"given_name": "Claire"},
            {"first_name": "Ann", "timezone": "Asia/Dubai"},
            "Europe/London",
            ("Claire", "Europe/London", "caller_device"),
        ),
        # No device zone: the profile's fills in.
        (
            {"given_name": "Claire"},
            {"first_name": "Ann", "timezone": "Asia/Dubai"},
            None,
            ("Claire", "Asia/Dubai", "profile"),
        ),
        # The reported bug: a stale London profile, a phone in Brisbane. Brisbane's today.
        (
            {},
            {"first_name": "Ann", "timezone": "Europe/London"},
            "Australia/Brisbane",
            ("Ann", "Australia/Brisbane", "caller_device"),
        ),
        # A device zone that is not one falls back to the profile's.
        (
            {},
            {"first_name": "Ann", "timezone": "Europe/London"},
            "Mars/Olympus",
            ("Ann", "Europe/London", "profile"),
        ),
        # No claim and no device zone: the profile's first name (first word only) and zone.
        (
            {},
            {"first_name": "Ann Marie", "timezone": "Asia/Dubai"},
            None,
            ("Ann", "Asia/Dubai", "profile"),
        ),
        # No first name: the display name.
        (
            {},
            {"display_name": "Bea Smith"},
            "Europe/London",
            ("Bea", "Europe/London", "caller_device"),
        ),
        # A profile zone that is not one is dropped; so is a device zone that is not one.
        ({}, {"timezone": "Australia/Brisbayne"}, "Mars/Olympus", (None, "UTC", "utc")),
        # Nothing at all.
        ({}, {}, None, (None, "UTC", "utc")),
    ],
)
async def test_name_and_timezone_precedence(
    claims: dict[str, str],
    profile: dict[str, str],
    device: str | None,
    expected: tuple[str | None, str, str],
) -> None:
    """FR-016: claim, then profile, for the name; device, then profile, then UTC (labelled) for the
    zone (docs/timezone-system-proposal.md rule 5: the device is where the caller is now). Through
    the real client and the real parse of the profile row."""
    with FakeHttpServer(profile=profile, json_routes={"/v1/me/appointments": []}) as squoot_be:
        app = create_app(backend=HttpBackend(base_url=squoot_be.url))
        response = await _get(app, jwt("u1", **claims), timezone=device)

    body = response.json()
    assert (body["display_name"], body["timezone"], body["timezone_source"]) == expected
    assert body["bookings"] == []


async def test_the_booking_fields_and_handles_are_unchanged() -> None:
    """FR-016, FR-021c: each booking carries the same fields, with its reference as a handle, in
    the order the backend gave them."""
    backend = StubBackend()
    first, second = _booking("SQ_OWN1"), _booking("SQ_OWN2")
    backend._committed["seed:SQ_OWN1"] = first
    backend._committed["seed:SQ_OWN2"] = second

    body = (await _get(create_app(backend=backend), jwt("u1"))).json()

    assert [set(b) for b in body["bookings"]] == [
        {"booking_ref", "business_name", "service", "start_at", "status"}
    ] * 2
    refs = [b["booking_ref"] for b in body["bookings"]]
    assert all(ref.startswith("h_") for ref in refs) and len(set(refs)) == 2
    assert body["bookings"][0]["status"] == "confirmed"


# --- TC-026 ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("backend", "outcomes"),
    [
        (lambda: TimedBackend(), "bookings=answered profile=answered"),
        (lambda: TimedBackend(bookings_fail=True), "bookings=failed profile=answered"),
        (lambda: TimedBackend(profile_fail=True), "bookings=answered profile=failed"),
        (lambda: TimedBackend(bookings_seconds=NEVER), "bookings=timed_out profile=answered"),
        (lambda: TimedBackend(profile_seconds=NEVER), "bookings=answered profile=timed_out"),
    ],
)
async def test_the_context_logs_its_duration_and_each_reads_outcome(
    short_bound: float, caplog: pytest.LogCaptureFixture, backend: Any, outcomes: str
) -> None:
    """FR-025: one line per request, its duration and how each read ended."""
    response = await _get(create_app(backend=backend()), jwt("u1"))

    assert response.status_code == 200
    [line] = _context_lines(caplog)
    duration, rest = line.removeprefix("voice context duration_ms=").split(" ", 1)
    assert int(duration) >= 0
    assert rest == outcomes


# --- TC-031 ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("bearer", [None, "not-a-jwt"])
async def test_without_a_verified_caller_there_is_no_context_and_no_read(
    bearer: str | None,
) -> None:
    """INV-005: no bearer, or one that fails verification, is a 401 before any backend read."""
    backend = TimedBackend()

    response = await _get(create_app(backend=backend), bearer)

    assert response.status_code == 401
    assert backend.spans == {"bookings": [], "profile": []}


async def test_concurrent_callers_each_get_only_their_own_profile() -> None:
    """INV-005: two callers' contexts read at the same time, each answered with their own profile:
    nothing read for one is served to the other."""
    app = create_app(backend=TimedBackend(bookings_seconds=0.1, profile_seconds=0.2))

    a, b = await asyncio.gather(_get(app, jwt("caller-a")), _get(app, jwt("caller-b")))

    assert a.json()["display_name"] == "Profile-caller-a"
    assert b.json()["display_name"] == "Profile-caller-b"


# --- TC-036 ---------------------------------------------------------------------------------------


async def test_stub_tools_open_no_backend_connection(caplog: pytest.LogCaptureFixture) -> None:
    """EC-006: with stub tools the context is the stub's, as before, and no connection to
    squoot_be is opened or recorded."""
    response = await _get(create_app(), jwt("u1"))

    assert response.status_code == 200
    body = response.json()
    assert body["bookings"] == [] and body["timezone_source"] == "utc"
    assert not [x for x in lines(caplog, CONNECTIONS_LOGGER) if "squoot_be" in x]


# --- TC-037 ---------------------------------------------------------------------------------------


async def test_a_disconnected_context_request_leaves_no_read_running(
    short_bound: float, caplog: pytest.LogCaptureFixture
) -> None:
    """EC-011: the gateway gives up while both reads are in flight. Nothing keeps reading after it,
    and nothing is logged as an error for it."""
    backend = TimedBackend(bookings_seconds=NEVER, profile_seconds=NEVER)
    request = asyncio.ensure_future(_get(create_app(backend=backend), jwt("u1")))
    while len(backend.running()) < 2:  # noqa: ASYNC110 - polling a plain list, no event exists
        await asyncio.sleep(0.005)

    request.cancel()  # the caller hangs up
    await asyncio.sleep(short_bound + 0.1)

    assert request.cancelled()
    assert backend.running() == []
    assert sorted(backend.cancelled) == ["bookings", "profile"]
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
