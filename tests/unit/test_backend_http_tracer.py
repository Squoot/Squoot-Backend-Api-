"""T-1 tracer: the real HTTP backend client, proven end-to-end on the ``my_bookings`` read.

Contract tier. Every test here drives a **fake HTTP transport pinned to a response shape captured
from the running backend** (``GET /v1/me/appointments``, probed 2026-09-14 — see
``_spec/features/concierge-real-backend-access/references.md`` § "Verified against the running
stack"). Nothing here reaches the network; the live counterparts are in
``tests/integration/test_backend_http_live.py``.

Criteria proved here, verbatim by id:

- **FR-001** — answer a caller's own-bookings request with data obtained from the backend when
  stub mode is disabled (TC-001)
- **FR-010** — refuse to start when stub mode is disabled and no backend location is configured
  (TC-016)
- **FR-016** — reuse one backend client across requests rather than building one per call (TC-022)
- **FR-022** — record the tool name and outcome of every backend request (TC-036)
- **FR-023** — record the reason a backend request failed (TC-037)
- **FR-023a** — do not record a field of a successful backend response body (TC-038), with its
  positive control (TC-039)
- **FR-025** — reach the backend over private networking in a deployed environment (TC-041)

Assembly discipline (``CONVENTIONS.md`` § Testing conventions): TC-001, TC-016 and TC-022 go through
``concierge.api.create_app`` / ``_build_backend`` — the function that actually chooses the backend
— rather than constructing ``HttpBackend`` in isolation, because five transport modules once
shipped fully unit-tested and never wired up.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pytest

from concierge.tools.backend import BackendError
from concierge.tools.principal import Principal

CALLER = Principal(user_id="usr_tracer_1", access_token="inbound-token-caller-1")


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> Any:
    """``get_settings`` is ``lru_cache``d per process, so any test here that changes the backend
    configuration must clear it on both sides or it leaks into the rest of the suite."""
    from concierge.config import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _set_env(monkeypatch: pytest.MonkeyPatch, **env: str) -> None:
    """Apply a backend configuration and force ``get_settings`` to re-read it."""
    from concierge.config import get_settings

    for name, value in env.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()


# --- The pinned response shape ---------------------------------------------------------------
# The shape the backend's GET /v1/me/appointments really answers (squoot_be
# internal/booking/handler.go::appointmentResponse): NESTED `business` and `services[]`, with the
# service lines carrying their staff. The top-level `location_id` / `timezone` are the two fields
# the backend change in flight adds; this row is the shape once it has landed. (The first version
# of this fixture was a FLAT row the route never sent, which is why every real booking parsed with
# blank fields while these tests stayed green.) A real-shape drift must break these tests.
PINNED_APPOINTMENTS_BODY: list[dict[str, Any]] = [
    {
        "id": "appt-uuid-7001",
        "booking_ref": "SQ_7001",
        "status": 2,
        "start_at": "2026-09-20T02:00:00Z",
        "end_at": "2026-09-20T02:30:00Z",
        "business": {"id": "biz_tester_salon", "name": "Tester Salon"},
        "services": [
            {
                "service_id": "svc-1",
                "name": "Men's Haircut",
                "staff": {"id": "staff-1", "name": "Geoffrey"},
            }
        ],
        "location_id": "loc_tester_1",
        "timezone": "Australia/Sydney",
    }
]


class FakeBackendTransport:
    """The fake the contract tier runs against: an injectable stand-in for the HTTP transport.

    It is deliberately NOT a stand-in for ``HttpBackend`` itself — the client under test is the
    real one, so its URL building, response parsing and recording all execute. Only the socket is
    replaced. ``requests`` is the capture every assertion below reads.
    """

    def __init__(
        self,
        *,
        status_code: int = 200,
        body: Any = None,
        raises: Exception | None = None,
    ) -> None:
        self.status_code = status_code
        self.body = PINNED_APPOINTMENTS_BODY if body is None else body
        self.raises = raises
        self.requests: list[dict[str, Any]] = []

    async def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        # ASYNC109 reads this as a cancellation deadline. It is not - it is the
        # bound the client PASSES DOWN, captured so FR-013's later task can assert it. Nothing
        # here sleeps or awaits on it.
        timeout: float | None = None,  # noqa: ASYNC109
    ) -> tuple[int, bytes]:
        self.requests.append(
            {
                "method": method,
                "url": url,
                "headers": dict(headers or {}),
                "params": dict(params or {}),
                "timeout": timeout,
            }
        )
        if self.raises is not None:
            raise self.raises
        return self.status_code, json.dumps(self.body).encode()


class RecordingSink:
    """Collects what the client records, so FR-022/023/023a are asserted on real records."""

    def __init__(self) -> None:
        self.records: list[Any] = []

    def record(self, entry: Any) -> None:
        self.records.append(entry)


def _http_backend(transport: Any, recorder: Any = None, **kwargs: Any) -> Any:
    """Build the REAL client under test. Imported lazily so a missing module fails the test
    body with a clear message rather than aborting collection of the whole file."""
    from concierge.tools.backend_http import HttpBackend

    return HttpBackend(
        base_url="http://squoot-be.squoot.local:8080",
        transport=transport,
        recorder=recorder,
        **kwargs,
    )


# =============================================================================================
# TC-001 / FR-001 — own-bookings answered from the backend when stub mode is disabled
# =============================================================================================


async def test_tc001_my_bookings_returns_backend_records_and_invents_none() -> None:
    """TC-001 (FR-001): given stub mode disabled and a backend returning a known booking set,
    when the caller asks for their bookings, then the answer contains the backend's records and
    none invented."""
    transport = FakeBackendTransport()
    backend = _http_backend(transport)

    bookings = await backend.my_bookings(CALLER)

    assert [b.booking_ref for b in bookings] == ["SQ_7001"], (
        "the answer must be the backend's own records"
    )
    only = bookings[0]
    assert only.business_id == "biz_tester_salon"
    assert only.service == "Men's Haircut"
    assert only.staff_name == "Geoffrey"
    assert only.start_at == datetime(2026, 9, 20, 2, 0, tzinfo=UTC)
    # Nothing invented: exactly as many records out as the backend returned.
    assert len(bookings) == len(PINNED_APPOINTMENTS_BODY)
    # And it actually asked the backend rather than answering from memory.
    assert len(transport.requests) == 1
    assert transport.requests[0]["method"] == "GET"
    assert transport.requests[0]["url"].endswith("/v1/me/appointments")


async def test_tc001_empty_backend_collection_is_an_empty_answer_not_an_invention() -> None:
    """TC-001 (FR-001): the probed backend returns ``[]`` for a fresh caller — that must read
    back as no bookings, not as a stub's fixtures."""
    transport = FakeBackendTransport(body=[])
    backend = _http_backend(transport)

    assert await backend.my_bookings(CALLER) == []


async def test_tc001_unstubbed_app_answers_own_bookings_from_the_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TC-001 (FR-001) through the REAL assembly: with stub mode disabled and a backend location
    configured, the application's chosen backend is the HTTP client, and the caller's bookings
    come off it."""
    from concierge.api import _build_backend
    from concierge.tools.backend import StubBackend
    from concierge.tools.backend_http import HttpBackend

    _set_env(
        monkeypatch,
        CONCIERGE_USE_STUB_TOOLS="false",
        CONCIERGE_BACKEND_BASE_URL="http://squoot-be.squoot.local:8080",
    )
    backend = _build_backend()
    assert isinstance(backend, HttpBackend), (
        "_build_backend must return the real client when stub mode is disabled"
    )
    assert not isinstance(backend, StubBackend)


# =============================================================================================
# TC-016 / FR-010 — refuse to start with stub mode disabled and no backend location (guard)
# =============================================================================================


def test_tc016_startup_fails_naming_the_missing_backend_location(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TC-016 (FR-010): given stub mode disabled and no backend location configured, when the
    service starts, then startup fails naming the missing setting.

    Regression guard — ``config/__init__.py:745-748`` already refuses. This pins that the refusal
    survives the real client existing, i.e. that ``_build_backend`` does not quietly construct an
    ``HttpBackend`` with an empty base URL once it has one to construct."""
    from concierge.api import _build_backend

    _set_env(monkeypatch, CONCIERGE_USE_STUB_TOOLS="false", CONCIERGE_BACKEND_BASE_URL="")
    with pytest.raises(Exception) as excinfo:
        _build_backend()
    assert "CONCIERGE_BACKEND_BASE_URL" in str(excinfo.value), (
        "the failure must name the missing setting"
    )


def test_tc016_the_refusal_survives_the_real_client_existing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TC-016 (FR-010): the same refusal, asserted where the real client could defeat it.

    ``Settings``' own validator (``config/__init__.py:745-748``) already refuses an unstubbed
    production configuration with no backend location, and that is a shipped regression guard, not
    this task's work. What is NOT yet true is that ``_build_backend`` refuses when a real
    ``HttpBackend`` is available to construct: today it raises "no real backend exists yet"
    regardless of configuration, so the moment the client lands, the configuration check becomes the
    only thing standing between an empty base URL and a client built over it. This pins that
    ``_build_backend`` still refuses, and still names the setting, once it CAN succeed."""
    from concierge.api import _build_backend
    from concierge.tools.backend_http import HttpBackend

    # Precondition: with a location configured, this same call succeeds - so the refusal below is
    # attributable to the missing location and not to unstubbing being unsupported outright.
    _set_env(
        monkeypatch,
        CONCIERGE_USE_STUB_TOOLS="false",
        CONCIERGE_BACKEND_BASE_URL="http://squoot-be.squoot.local:8080",
    )
    assert isinstance(_build_backend(), HttpBackend)

    _set_env(monkeypatch, CONCIERGE_USE_STUB_TOOLS="false", CONCIERGE_BACKEND_BASE_URL="")
    with pytest.raises(Exception) as excinfo:
        _build_backend()
    assert "CONCIERGE_BACKEND_BASE_URL" in str(excinfo.value)


# =============================================================================================
# TC-022 / FR-016 — one backend client, reused
# =============================================================================================


async def test_tc022_several_tool_calls_share_one_backend_client_instance() -> None:
    """TC-022 (FR-016): given the assembled application, when several tool calls run, then all
    share one backend client instance — rather than one client built per call."""
    from concierge.api import create_app

    transport = FakeBackendTransport()
    client = _http_backend(transport)
    app = create_app(backend=client)

    seen: list[int] = []
    for _ in range(3):
        backend = app.state.backend
        seen.append(id(backend))
        await backend.my_bookings(CALLER)

    assert len(set(seen)) == 1, "every call must see the same client object"
    assert seen[0] == id(client)
    # Three requests, one client: reuse is about the client, not about suppressing requests.
    assert len(transport.requests) == 3


async def test_tc022_the_client_opens_one_underlying_session_not_one_per_request() -> None:
    """TC-022 (FR-016): reuse must be real, not nominal — the client builds its underlying
    HTTP session once, not per call."""
    from concierge.tools.backend_http import HttpBackend

    built: list[object] = []

    def session_factory() -> object:
        session = object()
        built.append(session)
        return session

    backend = HttpBackend(
        base_url="http://squoot-be.squoot.local:8080",
        transport=FakeBackendTransport(),
        session_factory=session_factory,
    )
    for _ in range(3):
        await backend.my_bookings(CALLER)

    assert len(built) <= 1, "the session must not be rebuilt per request"


# =============================================================================================
# TC-036 / FR-022 — every backend request recorded with tool name and outcome
# =============================================================================================


async def test_tc036_every_backend_request_is_recorded_with_tool_name_and_outcome() -> None:
    """TC-036 (FR-022): given a sequence of backend requests, when they complete, then each is
    recorded with its tool name and outcome."""
    sink = RecordingSink()
    backend = _http_backend(FakeBackendTransport(), recorder=sink)

    await backend.my_bookings(CALLER)
    await backend.my_bookings(CALLER)

    assert len(sink.records) == 2, "one record per backend request, not per session"
    for entry in sink.records:
        assert entry.tool == "my_bookings"
        assert entry.outcome == "ok"


async def test_tc036_a_failed_request_is_recorded_with_a_failure_outcome() -> None:
    """TC-036 (FR-022): the outcome is recorded for a failure too, and is distinguishable from
    the success outcome."""
    sink = RecordingSink()
    backend = _http_backend(
        FakeBackendTransport(status_code=401, body={"error": "unauthorized"}), recorder=sink
    )

    with pytest.raises(BackendError):
        await backend.my_bookings(CALLER)

    assert len(sink.records) == 1
    assert sink.records[0].tool == "my_bookings"
    assert sink.records[0].outcome != "ok"


# =============================================================================================
# TC-037 / FR-023 — the reason a backend request failed is recorded
# =============================================================================================


async def test_tc037_a_failed_request_record_carries_the_failure_reason() -> None:
    """TC-037 (FR-023): given a backend request that failed, when its record is read, then the
    failure reason is present."""
    sink = RecordingSink()
    backend = _http_backend(
        FakeBackendTransport(status_code=503, body={"error": "upstream down"}), recorder=sink
    )

    with pytest.raises(BackendError):
        await backend.my_bookings(CALLER)

    entry = sink.records[0]
    assert entry.reason, "a failed record must state why"
    assert "503" in str(entry.reason)


async def test_tc037_an_unreachable_backend_records_its_reason_too() -> None:
    """TC-037 (FR-023): a transport-level failure is a reason like any other — the record must
    not be silently absent when there was no HTTP status at all."""
    sink = RecordingSink()
    backend = _http_backend(
        FakeBackendTransport(raises=ConnectionError("connection refused")), recorder=sink
    )

    with pytest.raises(BackendError):
        await backend.my_bookings(CALLER)

    assert len(sink.records) == 1
    assert sink.records[0].reason, "an unreachable backend must still record a reason"


async def test_tc037_a_successful_request_records_no_failure_reason() -> None:
    """TC-037 (FR-023): the reason field is what distinguishes a failure — a success must not
    carry one, or 'reason present' stops meaning 'it failed'."""
    sink = RecordingSink()
    backend = _http_backend(FakeBackendTransport(), recorder=sink)

    await backend.my_bookings(CALLER)

    assert not sink.records[0].reason


# =============================================================================================
# TC-038 / FR-023a — no field of a successful response body is recorded
#   ... with TC-039, its positive control
# =============================================================================================

# The values a leak would show up as. Every one is a field of PINNED_APPOINTMENTS_BODY.
_BODY_FIELD_VALUES = (
    "SQ_7001",
    "biz_tester_salon",
    "Tester Salon",
    "loc_tester_1",
    "Geoffrey",
    "Men's Haircut",
    "2026-09-20T02:00:00Z",
)


def _rendered(records: list[Any]) -> str:
    """Everything a record could expose, flattened — the surface an absence assertion must scan."""
    parts: list[str] = []
    for entry in records:
        parts.append(repr(entry))
        parts.append(str(entry))
        fields = getattr(entry, "__dict__", None)
        if fields:
            parts.append(json.dumps(fields, default=str))
    return "\n".join(parts)


async def test_tc038_a_successful_response_body_field_is_not_recorded() -> None:
    """TC-038 (FR-023a): given a successful backend response containing caller data, when its
    record is read, then no field of the response body appears."""
    sink = RecordingSink()
    backend = _http_backend(FakeBackendTransport(), recorder=sink)

    bookings = await backend.my_bookings(CALLER)
    assert bookings, "the read must have succeeded, or this asserts absence over nothing"

    blob = _rendered(sink.records)
    leaked = [value for value in _BODY_FIELD_VALUES if value in blob]
    assert leaked == [], f"response body fields reached the record: {leaked}"


async def test_tc039_positive_control_body_recording_enabled_does_expose_fields() -> None:
    """TC-039 (FR-023a, positive control): given body recording deliberately enabled, when the
    same read runs, then response fields ARE detected — proving TC-038 can fail.

    Without this, TC-038 is green whenever the recorder is never reached at all, which is
    indistinguishable from green when it works."""
    sink = RecordingSink()
    backend = _http_backend(FakeBackendTransport(), recorder=sink, record_response_body=True)

    await backend.my_bookings(CALLER)

    blob = _rendered(sink.records)
    detected = [value for value in _BODY_FIELD_VALUES if value in blob]
    assert detected, (
        "the detector found nothing even with body recording ON — TC-038's absence "
        "assertion cannot fail, so it proves nothing"
    )


# =============================================================================================
# TC-041 / FR-025 — the deployed backend location is private-network (guard)
# =============================================================================================

DEPLOYED_BACKEND_BASE_URL = "http://squoot-be.squoot.local:8080"
"""The Cloud Map service-discovery name ``svc_agents`` reaches the backend by.

``squoot_IaC/envs/dev/main.tf:521-537`` places the task in ``private_subnet_ids`` on a Cloud Map
namespace with no ALB target group, so the destination resolves inside the VPC and is not
publicly routable. FR-025 is a regression guard: this pins that the configured location stays
that shape rather than drifting to a public hostname."""


def test_tc041_the_deployed_backend_location_is_a_private_destination() -> None:
    """TC-041 (FR-025): given the deployed configuration, when the backend location is read,
    then it resolves to a private-network destination and carries no public scheme."""
    from concierge.tools.backend_http import is_private_backend_destination

    assert is_private_backend_destination(DEPLOYED_BACKEND_BASE_URL) is True


@pytest.mark.parametrize(
    "url",
    [
        "https://api.squoot.com",
        "https://squoot-be.example.net/v1",
        "http://203.0.113.10:8080",
    ],
)
def test_tc041_a_public_destination_is_rejected(url: str) -> None:
    """TC-041 (FR-025), the positive control for the guard above: a public destination must be
    detected as such, or the assertion is vacuously true for every URL."""
    from concierge.tools.backend_http import is_private_backend_destination

    assert is_private_backend_destination(url) is False


def test_tc041_configured_backend_location_is_private_when_unstubbed() -> None:
    """TC-041 (FR-025) through configuration: an unstubbed deployment's own configured backend
    location must satisfy the same predicate the guard above defines."""
    from concierge.config import Settings
    from concierge.tools.backend_http import is_private_backend_destination

    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        env="production",
        use_stub_tools=False,
        backend_base_url=DEPLOYED_BACKEND_BASE_URL,
        bedrock_model_fast="m-fast",
        bedrock_model_deep="m-deep",
        redis_url="redis://redis:6379",
    )
    assert is_private_backend_destination(settings.backend_base_url) is True
