"""The real backend client: ``HttpBackend``, behind the existing ``BookingBackend`` protocol.

This is the seam ``tools/backend.py`` always described and never had anything on the other side
of. ``StubBackend`` answers from memory; this asks ``squoot_be`` and returns what it says.

**What is wired here, and what deliberately is not.** Every Tier-0 read is real: ``my_bookings``
(the nested appointment rows, with an upcoming window and a 365-day history window),
``get_service_pricing`` (the marketplace profile, carrying each service's ``price_type``),
``search_providers`` (by category or treatment id, a named place resolved through suggest, or the
caller's position, each row enriched with its location and zone), ``list_categories`` (the preset
taxonomy, cached), ``list_areas`` (the countries and cities with venues, cached) and
``get_availability`` (profile → service-staff → staff availability — the
routes were there all along; what was missing was seed data, see
:data:`MARKETPLACE_SERVICE_STAFF_PATH`).

**Writes are the backend's own two-phase hold/commit** (Go: booking-hold-commit). The write
transport (``_post``/``_delete``) carries the caller's own bearer, a separate write timeout enforced
around every attempt, and one call record per request. On it ride the schedule check
(``check_schedule``), the proposals (``create_hold``: the backend's own hold, its readback composed
from that hold), the commit and the release:

* ``confirm_hold`` is ``POST /v1/me/booking-holds/{id}/confirm`` with an ``Idempotency-Key`` header
  and no body. An attempt that gets no answer (timeout, unreachable) or a 5xx is tried once more with
  the SAME key; a second such failure, an unreadable success, or a 409 ``hold_already_committed``
  is :class:`~concierge.tools.backend.CommitOutcomeUnknown` — the write may have happened, so
  nothing is claimed either way. Any other 4xx is a refusal, mapped to its fixed sentence and never
  retried. The key is derived by the capability layer and never reaches the model (INV-004).
* ``release_hold`` is ``DELETE /v1/me/booking-holds/{id}``. A hold that is already gone, lapsed or
  committed is a release that succeeded (FR-027).

The confirmation guarantee stays structural (ADR-0008): the model's catalog has no tool that
commits; the commit runs only inside the graph's ``confirm`` step after an explicit yes.

**The response shape is the backend's, not ours.** ``GET /v1/me/appointments`` returns a bare array
of NESTED rows (``internal/booking/handler.go::appointmentResponse``), oldest first::

    {"id", "booking_ref", "status": <int>, "start_at", "end_at",
     "business": {"id", "name"},
     "services": [{"service_id", "name", "staff": {"id", "name"}?}]}

plus, once the backend change that adds them lands, a top-level ``location_id`` and ``timezone``
(the location's IANA zone). Until then the zone is resolved off the business's own profile — never
defaulted: a booking read in the wrong zone is the wrong time. See :func:`_parse_booking_row` and
:meth:`HttpBackend.my_bookings`.

**Observability is a record, not a log of the body** (FR-022/FR-023/FR-023a). Every request
produces exactly one :class:`BackendCallRecord` naming the tool and the outcome, and — on failure
only — the reason. A successful response body is never recorded: it is caller data, and the
trace collector is a destination it reaches only under the masking an earlier feature
established.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal, Protocol, overload
from urllib.parse import quote, urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import ValidationError

from concierge.config import DEFAULT_SEARCH_RADIUS_KM, MAX_SEARCH_RADIUS_KM
from concierge.tools.backend import (
    BackendError,
    CalendarChangeRefused,
    CalendarItemStale,
    CalendarUnavailable,
    CalendarWriteOutcomeUnknown,
    CallerProfile,
    PlaceAmbiguous,
    PlaceNotRecognized,
    PreferenceLimitReached,
    PreferenceRefused,
    _as_local,
    _summarize,
    country_needs_a_city_refusal,
    fold_place_name,
    resolve_coverage_country,
    resolve_taxonomy_name,
    stated_radius_km,
    uncovered_country_refusal,
    unknown_category_refusal,
)
from concierge.tools.contracts import (
    UNSELECTED_STAFF_NAME,
    Booking,
    BookingStatus,
    CalendarEntry,
    CalendarItemChange,
    CalendarItemDraft,
    CalendarItemRead,
    CalendarItemSaved,
    CalendarList,
    CalendarWindow,
    CallerPlace,
    CategoryEntry,
    CoverageCity,
    CoverageCountry,
    DataConsentKind,
    Hold,
    HoldAction,
    HolidayClosure,
    LearnedPreference,
    OpeningHours,
    OpeningHoursStatus,
    OpeningInterval,
    PreferenceKind,
    Prepayment,
    PrepaymentStatus,
    PriceType,
    Provider,
    QuoteBasis,
    ScheduleCheck,
    SearchResults,
    SearchWindow,
    ServicePrice,
    Slot,
    Taxonomy,
    TreatmentEntry,
    WaitlistEntry,
    WaitlistStatus,
    Weekday,
    is_no_staff_preference,
)
from concierge.tools.principal import Principal
from concierge.tools.refusals import (
    BUG_CLASS_CODES,
    REFUSALS,
    commit_outcome_unknown,
    refusal,
    route_not_available,
    staff_name_miss,
)

logger = logging.getLogger(__name__)

# The own-bookings read. The one endpoint T-1 proves end to end.
MY_APPOINTMENTS_PATH = "/v1/me/appointments"

# The caller's calendar (squoot-calendar FR-039/FR-040, Orkateq/squoot#1704), each on the caller's
# own bearer. The data consents are Go's (`auth/handler.go`, client-app-account FR-032) — every
# kind by name, "read before each use, so a withdrawal holds at once" (openapi `listDataConsents`).
# The window read (`listCalendarWindow`: `CalendarOccurrence` and `CalendarBookingItem` rows in the
# house envelope) and the calendar list (`CalendarList`) are Go's openapi.yaml as of #1691.
DATA_CONSENTS_PATH = "/v1/me/data-consents"
CALENDAR_ITEMS_PATH = "/v1/me/calendar-items"
CALENDARS_PATH = "/v1/me/calendars"

# The caller's stated preferences (concierge-agent-parity Phase 1b, D14): Go's
# `client_concierge_preferences` on the caller's own bearer (`companions/contracts.md` § 9). Not
# live until Go ships them (plan T5.12).
CONCIERGE_PREFERENCES_PATH = "/v1/me/concierge/preferences"

# T-3b: the public search route (squoot_be/internal/search/handler.go:146-156, per issue #116's
# probe). Returns `id`, `business_id`, `name`, `category_id`, `average_rating`, `review_count`,
# `from_price`, `logo`, `distance_km` — no `location_id`, no `timezone`. `Provider` requires both
# (contracts.py:75-90) and `IanaTimezone` rejects a guess (contracts.py:23-37), so each row is
# enriched off `MARKETPLACE_PROFILE_PATH` below rather than built from this response alone.
# The caller's own profile. Read for ONE field — the given name the concierge greets them by.
#
# The delegation token carries no name claim (`sub`, `uid`, `roles`, `sid` and timestamps, and
# nothing else), so `api/auth.py::_display_name` finds nothing in it and the agent opens every
# call not knowing who it is speaking to. The name is not a claim to add: it is profile data that
# changes without the token changing, and an identifier-free greeting is exactly the sort of
# speakable value the vendor boundary is designed to let through.
CALLER_PROFILE_PATH = "/v1/auth/me"

SEARCH_BUSINESSES_PATH = "/v1/search/businesses"

# The preset taxonomy a search is narrowed by (squoot_be: `GET /v1/categories` and
# `GET /v1/treatment-types`, both behind the caller's bearer). The same rows for every caller.
# Place lookup for a NAMED area: a leading-edge prefix match (>= 2 chars), public. The search route's
# `place=<text>` resolves to the most populous match worldwide; `place_id` from here, scoped by the
# caller's country, does not.
SUGGEST_PATH = "/v1/search/suggest"
CATEGORIES_PATH = "/v1/categories"
TREATMENT_TYPES_PATH = "/v1/treatment-types"

# Where Squoot has bookable venues (squoot_be, public): with no parameters the covered countries,
# with `country=<ISO code>` that country's cities. The backend decides what is covered; this side
# keeps no country list of its own. Its field names are read in exactly two places,
# `_parse_coverage_countries` and `_parse_coverage_cities`, so a contract tweak is a one-line change.
COVERAGE_PATH = "/v1/search/coverage"
COVERAGE_COUNTRY_PARAM = "country"
# The bound on a BACKGROUND coverage read (`HttpBackend.warm_coverage`). Longer than a caller's read
# because nobody waits on it: on 2026-10-08 a cold `/v1/search/coverage` overran the 2.5s caller
# bound in the middle of a voice turn, and a read that takes 4s in the background is still a warm
# cache for the next caller. The route is public, so these reads carry no caller and no token.
COVERAGE_WARM_TIMEOUT_SECONDS = 10.0
_COVERAGE_WARMER = Principal(user_id="coverage-warm-up")

# Every search asks for the route's largest page. "Everything within 5 km" means everything: the
# route's default page of 20 would silently cap a busy area, and the model would read the first
# page as the whole answer. Only `_SEARCH_ENRICH_LIMIT` rows are ever enriched and listed, but the
# TOTAL the envelope's `cnt` reports is always said back, so the caller hears how many there are.
SEARCH_PAGE_SIZE = 100

# The one 422 body search treats as an answer rather than an error: a `place` term the backend's
# resolver does not know (verified on the wire: `{"error":"place not recognized"}`). Every other
# 4xx keeps the generic taxonomy.
_PLACE_NOT_RECOGNIZED = "place not recognized"

# The two 422 bodies a schedule check treats as an answer: Go's `CheckSchedule` refuses a service
# id its catalog no longer has, or one no longer active at that location, with no code, only these
# words (`squoot_be/internal/booking/schedulecheck.go`). Every other 422 is a check that failed.
_SERVICE_GONE = ("unknown service_id", "service is not offered")

# T-3a: the marketplace profile route, registered public with OptionalAuthenticate
# (squoot_be/internal/business/handler.go:206, per issue #115). Carries business/location/services
# together, which is what makes per-service pricing satisfiable from one call. Deliberately NOT
# `/v1/businesses/{id}/services`: that route's 403 is a by-design authorization refusal of the
# staff catalog behind business-membership middleware (cmd/server/handlers.go:219-222), not a
# missing client route — it will refuse a client token forever.
MARKETPLACE_PROFILE_PATH = "/v1/marketplace/businesses/{business_id}/profile"

# The client-facing booking funnel's last two reads, both registered public with
# OptionalAuthenticate beside the profile route above (squoot_be/internal/business/handler.go:219,
# :231) and both gated on the SAME derived menu the profile's `services` list comes from — so a
# service absent from that menu 404s here exactly as it is absent there.
#
# These were reported as missing (Orkateq/squoot#1132) after `get_availability` had nothing to
# call. They were never missing. What was missing was one row per (staff, service) in squoot_be's
# seed: the menu is DERIVED from staff_services ⋈ staff_locations ⋈ prices
# (internal/business/locationservices.go::availableServicesAt), that table shipped empty, and so
# every business published with an empty service menu and refused every question asked about it.
# See scripts/seed-publishable-businesses.sql. Verified end to end against a running backend once
# the rows existed: real slots, in the location's own zone, at the service's own duration.
MARKETPLACE_SERVICE_STAFF_PATH = (
    "/v1/marketplace/businesses/{business_id}/services/{service_id}/staff"
)
MARKETPLACE_STAFF_AVAILABILITY_PATH = (
    "/v1/marketplace/businesses/{business_id}/staff/{staff_id}/availability"
)

# RFC 1918 / IPv6 ULA space only (FR-025). NOT `ipaddress.ip_address(...).is_private`: the
# stdlib sets that flag for every IANA-reserved block, which also catches the public
# documentation/example ranges (TEST-NET-1/2/3 — RFC 5737 — and IPv6 documentation space,
# RFC 3849) that must read as public here.
_PRIVATE_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("fc00::/7"),
)

# FR-013: at most half the voice turn budget. `voice_preload.py:76` uses 5.0s as the budget a
# turn may spend before the caller hears nothing, so half of it is the ceiling here.
DEFAULT_TIMEOUT_SECONDS = 2.5

# NFR-001: every write request (the schedule check, and later the proposal, commit and release) has
# its own bound, separate from the read one. A write does real work on the backend, so it is given
# longer than a read; it is still inside the voice turn budget the reads are measured against.
DEFAULT_WRITE_TIMEOUT_SECONDS = 5.0

# brain-voice-warm-path FR-002: how long an idle connection to the backend is kept for the next
# request (``Settings.outbound_keepalive_seconds``, 60-120 s). httpx's own default is 5 s, which
# meant a fresh connection for nearly every voice turn's reads.
DEFAULT_KEEPALIVE_SECONDS = 90.0

# Activity log (Orkateq/squoot#1995): every request this client makes is the concierge acting for
# the caller, and says so. The backend records an action that carries exactly this value as
# "Squoot …" instead of "You …". It is display-only: it never changes what a request may do or
# whose data it touches, so reads carry it too and it is set on the one shared header builder,
# not per call site where a new write could forget it.
ACTOR_HEADER = "X-Squoot-Actor"
ACTOR_HEADER_VALUE = "concierge"


def _caller_headers(principal: Principal, extra: dict[str, str] | None = None) -> dict[str, str]:
    """The headers every request made on the caller's behalf carries.

    The caller's token (FR-003; T-8 replaces it with an exchanged outbound token, until the front
    door can mint one the inbound token is what exists) and the concierge actor. ``extra`` comes
    first so neither can be overridden by a call site.
    """
    headers = {"Accept": "application/json", **(extra or {}), ACTOR_HEADER: ACTOR_HEADER_VALUE}
    if principal.access_token:
        headers["Authorization"] = f"Bearer {principal.access_token}"
    return headers


# The caller's own day around a proposed slot (Go: `POST /me/appointments/schedule-check`, the
# shipped route behind client-schedule-check #1294). Read-only on the backend; it is a POST only
# because it takes a body.
SCHEDULE_CHECK_PATH = "/v1/me/appointments/schedule-check"
PREPAYMENT_QUOTE_PATH = "/v1/me/appointments/prepayment-quote"

# The proposal route (Go: booking-hold-commit). A create is proposed here; the hold it returns is
# the backend's own account of what the caller would be approving, and the readback is built from it.
HOLDS_PATH = "/v1/me/booking-holds"
HOLD_PATH = "/v1/me/booking-holds/{hold_id}"
HOLD_CONFIRM_PATH = "/v1/me/booking-holds/{hold_id}/confirm"

# The caller's own waitlist: GET lists the entries still waiting, DELETE {id} removes one (204).
MY_WAITLIST_PATH = "/v1/me/waitlist"

# T-3b's fan-out bound (issue #116, decision recorded on the issue too). Provider search needs a
# second call per row to get a real IANA zone (no guessing — INV-003), and an unbounded N+1 does
# not fit the voice turn budget: even run CONCURRENTLY, one slow/timing-out profile call among many
# still costs up to DEFAULT_TIMEOUT_SECONDS (2.5s) of the 5.0s turn (voice_preload.py:76), and a
# caller only ever hears a handful of options read aloud anyway. So both axes are bounded rather
# than either alone: at most this many rows are enriched at all (bounding worst-case call COUNT),
# and those are fired concurrently with asyncio.gather — the same idiom brain/graph.py already
# uses for independent reads in one batch — so added latency is one round trip, not N sequential
# ones (bounding worst-case call TIME). 5 was chosen as "as many results as a concierge would
# actually read out before asking the caller to narrow down", not a capacity limit.
_SEARCH_ENRICH_LIMIT = 5
# How many rows may be TRIED to find `_SEARCH_ENRICH_LIMIT` that enrich. A row whose profile 404s
# (unlisted or incomplete) is skipped and the walk goes on down the list, but never past this, so
# a marketplace of broken listings cannot turn one search into dozens of requests.
_SEARCH_ENRICH_ATTEMPTS = 10
# How many days of a range search ("next week") are asked at once. The route takes one day, so a
# week is seven searches: concurrent so the caller waits about two round trips rather than seven,
# a few at a time so one turn is never a burst of seven requests against the search route.
_RANGE_SEARCH_CONCURRENCY = 4


# What a profile 404 means to the caller: the business exists but cannot be booked online at the
# moment (unlisted, or its listing is incomplete). Not an outage, so not "try again".
_NOT_BOOKABLE_ONLINE = (
    "this business isn't taking online bookings right now, so its prices and times can't be "
    "shown. Tell the caller, and offer another business instead of trying this one again."
)


class BackendStatusError(BackendError):
    """A non-authorization ``>= 400`` answer, carrying the status and the body's ``error`` text.

    Its message is the same generic sentence every caller has always seen, so nothing that catches
    :class:`BackendError` changes. The extra attributes exist for the one caller that must tell a
    specific refusal apart — search, whose ``place not recognized`` 422 is an answer about the
    caller's words, not an outage. ``detail`` is the backend's own short error string, or empty.
    """

    def __init__(self, status: int, detail: str, *, code: str = "") -> None:
        # ``code`` is the backend's machine-readable refusal code (a write's ``{"error","code"}``
        # body). It rides on ``BackendError.code`` for the layer that maps codes to sentences; the
        # message stays generic, never the backend's own ``error`` text (INV-007).
        super().__init__(
            "the booking system reported an error; try again in a moment", code=code or None
        )
        self.status = status
        self.detail = detail


class _NoAnswer(BackendError):
    """A request that got no answer at all (timed out, or the backend was unreachable).

    The one failure a commit retries without learning anything about what happened to it.
    """


class _Unreadable(BackendError):
    """A 2xx answer whose body could not be read: the backend acted, we cannot say how."""


def _write_refusal(
    exc: BackendStatusError, *, route: Literal["propose", "commit", "release"]
) -> BackendError:
    """The model-facing exception for a hold route's refusal (FR-028..031, FR-051).

    One entry point for every hold route. A code the contract defines maps to its class and fixed
    sentence; a 404 with no code means the route is not served at all (FR-030); anything else is
    the generic sentence, with the code kept. The backend's own ``error`` text is never read into
    the result (INV-007). Our own bad requests are logged at error, without that text.
    """
    code = exc.code or ""
    if code in BUG_CLASS_CODES:
        logger.error(
            "backend refused our %s request as malformed: status=%s code=%s",
            route,
            exc.status,
            code,
        )
    if code:
        built = refusal(code)
    elif exc.status == 404:
        built = route_not_available()
    else:
        built = refusal("")
    return built


def _error_detail(body: bytes) -> str:
    """The backend's ``{"error": "..."}`` text, or ``""`` when the body carries none.

    Never raises: an error body that is not JSON is still an error, just an unexplained one.
    """
    try:
        parsed = json.loads(body)
    except (ValueError, TypeError):
        return ""
    if isinstance(parsed, dict) and isinstance(parsed.get("error"), str):
        return str(parsed["error"])
    return ""


def _error_code(body: bytes) -> str:
    """The backend's ``{"code": "..."}`` refusal code, or ``""`` when the body carries none."""
    try:
        parsed = json.loads(body)
    except (ValueError, TypeError):
        return ""
    if isinstance(parsed, dict) and isinstance(parsed.get("code"), str):
        return str(parsed["code"])
    return ""


@dataclass(frozen=True)
class BackendCallRecord:
    """What one backend request is recorded as (FR-022, FR-023, FR-023a).

    ``reason`` is populated for a failure and left empty for a success — that asymmetry is what
    makes "a reason is present" mean "it failed", so a success must never carry one.

    No field of a successful response body appears here, by construction: nothing but the tool
    name, the outcome and (on failure) the reason is ever put on this record.
    """

    tool: str
    outcome: str
    reason: str = ""


class Recorder(Protocol):
    """Where call records go. Injected so the suite can read them back."""

    def record(self, entry: BackendCallRecord) -> None: ...


class Transport(Protocol):
    """The socket, isolated behind one method so the client itself is testable without one.

    Deliberately narrow: the client's URL building, response parsing and recording all run
    against the real code path, and only the network call is substitutable.
    """

    async def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,  # noqa: ASYNC109
        json: Any = None,
    ) -> tuple[int, bytes]: ...


class HttpxTransport:
    """The default transport, over one long-lived ``httpx.AsyncClient`` (FR-016).

    The session is built once, on first use, and reused for every subsequent request — a client
    per call would defeat connection reuse and is the thing FR-016 exists to forbid.

    Its pool keeps an idle connection for ``keepalive_seconds`` rather than httpx's 5 s, and each
    connection it opens is one log line naming ``squoot_be`` (brain-voice-warm-path FR-002,
    FR-022). The session carries no caller header of its own: each request brings its caller's
    credential (INV-002). A connection the backend closed while idle is replaced by the pool, not
    surfaced as a failed read (FR-003).
    """

    def __init__(
        self, session_factory: Any = None, *, keepalive_seconds: float = DEFAULT_KEEPALIVE_SECONDS
    ) -> None:
        self._session_factory = session_factory
        self._keepalive_seconds = keepalive_seconds
        self._session: Any = None

    def _ensure_session(self) -> Any:
        if self._session is None:
            if self._session_factory is not None:
                self._session = self._session_factory()
            else:
                from concierge.observability.connections import async_client

                self._session = async_client("squoot_be", self._keepalive_seconds)
        return self._session

    async def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,  # noqa: ASYNC109
        json: Any = None,
    ) -> tuple[int, bytes]:
        session = self._ensure_session()
        # Forwarded only when there is a body, so a GET is exactly the request it always was.
        extra: dict[str, Any] = {} if json is None else {"json": json}
        response = await session.request(
            method, url, headers=headers, params=params, timeout=timeout, **extra
        )
        return response.status_code, response.content

    async def request_with_headers(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,  # noqa: ASYNC109
        json: Any = None,
    ) -> tuple[int, bytes, dict[str, str]]:
        """:meth:`request`, with the answer's headers: a calendar item's version is its ``ETag``
        (concierge-calendar-write FR-046). Header names are lower-cased."""
        session = self._ensure_session()
        extra: dict[str, Any] = {} if json is None else {"json": json}
        response = await session.request(
            method, url, headers=headers, params=params, timeout=timeout, **extra
        )
        answered = {str(k).lower(): str(v) for k, v in response.headers.items()}
        return response.status_code, response.content, answered


def is_private_backend_destination(base_url: str) -> bool:
    """Whether ``base_url`` names a private-network destination (FR-025).

    A regression guard, not a runtime send-guard: the deployed service reaches the backend over
    Cloud Map service discovery inside the VPC (``squoot_IaC/envs/dev/main.tf:521-537`` places the
    task in ``private_subnet_ids`` with no ALB target group), and this pins that the configured
    location keeps that shape rather than drifting to a public hostname.

    Private means one of: a ``.local``/``.internal`` service-discovery name, ``localhost``, or a
    literal address in a private or loopback range. Everything else — every public DNS name, every
    routable literal — is not.
    """
    if not base_url:
        return False
    host = urlsplit(base_url).hostname
    if not host:
        return False
    host = host.rstrip(".").lower()

    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        return (
            any(address in network for network in _PRIVATE_NETWORKS)
            or address.is_loopback
            or address.is_link_local
        )

    if host == "localhost" or host.endswith(".localhost"):
        return True
    # Service-discovery namespaces: the deployed destination is a Cloud Map name, which resolves
    # only inside the VPC. A public zone never ends in one of these.
    return host.endswith((".local", ".internal"))


def _unwrap_list_envelope(parsed: Any) -> Any:
    """Unwrap the backend's list envelope, leaving every other shape alone.

    Every list route on the Go backend answers with a shared envelope rather than a bare array
    (``internal/platform/httpx/response.go``'s ``ListResponse``, its SPEC.md §4.5)::

        {"items": [...], "pgs": 0, "cnt": 0}

    The four read paths in this client were written against a bare array — a shape taken from
    research rather than from the running backend, and recorded as unverified at the time. Against
    the real service every one of them failed its ``isinstance(rows, list)`` check and refused the
    call as "unreadable", so no read worked at all. Found by pointing this client at a locally
    running backend; no test caught it, because every fixture was authored in the assumed shape.

    Unwrapping here rather than at the four call sites keeps the envelope one fact in one place,
    and means a route that legitimately returns a bare array (or an object that is the answer
    itself, like a profile) is untouched: only a dict carrying an ``items`` key is unwrapped.
    """
    if isinstance(parsed, dict) and "items" in parsed:
        items = parsed["items"]
        # A null `items` is an empty page, not a missing answer — Go marshals a nil slice as null.
        return [] if items is None else items
    return parsed


def _parse_datetime(value: Any, field: str) -> datetime:
    """An aware instant off the wire, or a parse failure (FR-014).

    The backend emits RFC 3339 with a ``Z`` suffix, which ``fromisoformat`` accepts from 3.11.
    A naive value would be a contract violation, not something to guess a zone for, so it is
    pinned to UTC only because the backend documents every instant as UTC.
    """
    if not isinstance(value, str):
        raise BackendError(f"backend response field {field!r} is not a timestamp")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise BackendError(f"backend response field {field!r} is not a timestamp") from exc
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


@dataclass(frozen=True)
class _BookingRow:
    """One appointment row as the backend sends it, before its zone is settled.

    ``location_id`` and ``timezone`` are ``None`` when the backend did not send them (it will, once
    its change that adds them lands) — :meth:`HttpBackend.my_bookings` then resolves them off the
    business's profile rather than guessing.
    """

    booking_ref: str
    business_id: str
    business_name: str | None
    service: str
    staff_name: str
    start_at: datetime
    end_at: datetime
    status: BookingStatus
    location_id: str | None
    timezone: str | None
    appointment_id: str | None = None
    service_ids: tuple[str, ...] = ()
    location_name: str | None = None


def _preference_row(row: Any) -> LearnedPreference | None:
    """One preference off the wire, or ``None`` for a row that cannot be read whole (an unknown
    kind included: a kind this build does not know is never shown, never guessed at)."""
    if not isinstance(row, dict):
        return None
    pref_id, value = row.get("id"), row.get("value")
    kind = PreferenceKind.parse(row.get("kind"))
    if not isinstance(pref_id, str) or not pref_id or kind is None:
        return None
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        stated_at = _parse_datetime(row.get("stated_at"), "stated_at")
    except BackendError:
        return None
    session = row.get("source_session")
    return LearnedPreference(
        id=pref_id,
        kind=kind,
        value=value.strip(),
        stated_at=stated_at,
        source_session=session if isinstance(session, str) and session else None,
    )


def _rfc3339(moment: datetime) -> str:
    """An instant as RFC 3339 in UTC with a ``Z`` (a ``+`` offset is one more thing to escape)."""
    return moment.astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _wire_instant(value: Any) -> datetime | None:
    """An instant off the wire, or ``None`` when absent or unreadable (never a guess)."""
    try:
        return _parse_datetime(value, "instant")
    except BackendError:
        return None


def _wire_date(value: Any) -> date | None:
    """A calendar date (``YYYY-MM-DD``, or the date part of a local date-time), or ``None``."""
    if not isinstance(value, str) or len(value) < 10:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def _wire_local(value: Any, zone: str | None) -> datetime | None:
    """A local date-time read in its item's own named zone, as UTC; ``None`` without both."""
    if zone is None or not isinstance(value, str):
        return None
    try:
        local = datetime.fromisoformat(value)
    except ValueError:
        return None
    if local.tzinfo is None:
        local = local.replace(tzinfo=ZoneInfo(zone))
    return local.astimezone(UTC)


def _parse_calendar_entry(row: Any) -> CalendarEntry | None:
    """One row of ``GET /me/calendar-items`` (spec § Contract behaviour), or ``None`` when it
    carries no title or no time to place it by — such a row is left out, never the whole read's
    failure. Unknown fields are ignored; nothing that identifies the item is kept.

    A timed row is placed by its ``start_at``/``end_at`` instants, else by its local ``start``/
    ``end`` (a task's or reminder's ``due``) in its own ``time_zone``. An all-day row is a date,
    not an instant (AC-020.3): its ``start``/``end`` dates, the end exclusive.
    """
    if not isinstance(row, dict):
        return None
    title = row.get("title")
    if not isinstance(title, str) or not title.strip():
        return None
    kind = row.get("kind")
    if not isinstance(kind, str) or not kind.strip():
        is_booking = bool(row.get("appointment_id")) or str(row.get("item_id", "")).startswith(
            "booking:"
        )
        kind = "booking" if is_booking else "event"
    zone = _valid_zone(row.get("time_zone"))
    all_day = row.get("all_day") is True
    start_at = _wire_instant(row.get("start_at"))
    end_at = _wire_instant(row.get("end_at"))
    start_date = end_date = None
    if all_day:
        start_date = _wire_date(row.get("start")) or _wire_date(row.get("due"))
        end_date = _wire_date(row.get("end"))
    else:
        start_at = start_at or _wire_local(row.get("start") or row.get("due"), zone)
        end_at = end_at or _wire_local(row.get("end"), zone)
    if start_at is None and start_date is None:
        return None
    status = row.get("status")
    location = row.get("location")
    place = location.get("name") if isinstance(location, dict) else None
    calendar_id = row.get("calendar_id")
    # The ids a later write acts on; a booking item's carry its appointment and are never kept.
    item_id = row.get("item_id") or row.get("id")
    recurrence_id = row.get("recurrence_id")
    is_item = kind.strip() != "booking"
    return CalendarEntry(
        kind=kind.strip(),
        title=title.strip(),
        calendar_id=calendar_id if isinstance(calendar_id, str) else None,
        start_at=start_at,
        end_at=end_at,
        all_day=all_day,
        start_date=start_date,
        end_date=end_date,
        status=status.strip() if isinstance(status, str) and status.strip() else "confirmed",
        completed=row.get("progress") == "completed",
        location_name=place.strip() if isinstance(place, str) and place.strip() else None,
        item_id=item_id if is_item and isinstance(item_id, str) and item_id else None,
        recurrence_id=(
            recurrence_id if is_item and isinstance(recurrence_id, str) and recurrence_id else None
        ),
        time_zone=None if all_day else zone,
    )


def _parse_calendar_names(rows: Any) -> dict[str, str]:
    """The caller's calendars' names by id, off ``GET /me/calendars`` (its rows, unwrapped)."""
    if not isinstance(rows, list):
        return {}
    return {
        row["id"]: row["name"].strip()
        for row in rows
        if isinstance(row, dict)
        and isinstance(row.get("id"), str)
        and isinstance(row.get("name"), str)
        and row["name"].strip()
    }


def _parse_calendar_list(body: Any) -> CalendarList:
    """``GET /me/calendars`` whole (the envelope keeps ``default_calendar_id``): the caller's
    calendars' names, the read-only ones and the default. A body with no rows raises."""
    rows = body.get("items") if isinstance(body, dict) else body
    if not isinstance(rows, list):
        raise BackendError("the booking system returned an unreadable answer")
    read_only = frozenset(
        row["id"]
        for row in rows
        if isinstance(row, dict) and isinstance(row.get("id"), str) and row.get("read_only") is True
    )
    default = body.get("default_calendar_id") if isinstance(body, dict) else None
    return CalendarList(
        names=_parse_calendar_names(rows),
        default_id=default if isinstance(default, str) and default else None,
        read_only=read_only,
    )


def _local_wire(value: datetime | date) -> str:
    """A local wall time as Go's item body takes it beside ``time_zone``: ``YYYY-MM-DDTHH:MM:SS``,
    or ``YYYY-MM-DD`` for an all-day date (``items.go`` ``localDateTimeLayout``/``localDateLayout``)."""
    if isinstance(value, datetime):
        return value.replace(tzinfo=None, microsecond=0).isoformat()
    return value.isoformat()


def _alert_offset(minutes_before: int) -> dict[str, str]:
    """One alert, ``minutes_before`` the item's time, as Go's ``AlertInput``: an ISO 8601 duration
    from the start or due time, negative before it (``-PT30M``; at the time itself ``PT0S``)."""
    if minutes_before == 0:
        return {"offset": "PT0S"}
    sign = "-" if minutes_before > 0 else ""
    return {"offset": f"{sign}PT{abs(minutes_before)}M"}


def _calendar_item_body(item: CalendarItemDraft) -> dict[str, Any]:
    """Go's create ``ItemBody`` for ``item``: only the fields the draft states, so an unstated one
    is the backend's to fill, never a value made up here (FR-009)."""
    body: dict[str, Any] = {"kind": item.kind, "title": item.title}
    if item.uid is not None:
        body["uid"] = item.uid
    if item.all_day:
        body["all_day"] = True
    for name, value in (("start", item.start), ("end", item.end), ("due", item.due)):
        if value is not None:
            body[name] = _local_wire(value)
    # Only a timed item carries a zone: Go refuses one on an all-day item or an undated task
    # ("an all-day item has no time_zone", items.go buildTimes).
    if any(isinstance(v, datetime) for v in (item.start, item.end, item.due)):
        body["time_zone"] = item.time_zone
    if item.notes is not None:
        body["description"] = item.notes
    if item.location is not None:
        body["location"] = {"name": item.location}
    if item.alerts is not None:
        body["alerts"] = [_alert_offset(m) for m in item.alerts]
    if item.repeat is not None:
        body["recurrence_rule"] = item.repeat
    return body


def _calendar_change_body(change: CalendarItemChange) -> dict[str, Any]:
    """Go's patch ``ItemBody`` for ``change``: only the keys it sets (FR-011), in Go's own names —
    the notes are ``description``, the place ``{"name": ...}``, the repeat rule
    ``recurrence_rule`` (``items.go`` ``ItemBody``; unknown keys are refused there)."""
    body: dict[str, Any] = {}
    if change.title is not None:
        body["title"] = change.title
    if change.notes is not None:
        body["description"] = change.notes
    if change.location is not None:
        body["location"] = {"name": change.location}
    if change.alerts is not None:
        body["alerts"] = [_alert_offset(m) for m in change.alerts]
    if change.priority is not None:
        body["priority"] = change.priority
    if change.calendar_id is not None:
        body["calendar_id"] = change.calendar_id
    if change.all_day is not None:
        body["all_day"] = change.all_day
    for name, value in (("start", change.start), ("end", change.end), ("due", change.due)):
        if value is not None:
            body[name] = _local_wire(value)
    if change.time_zone is not None:
        body["time_zone"] = change.time_zone
    if change.repeat is not None:
        body["recurrence_rule"] = change.repeat
    if change.progress is not None:
        body["progress"] = change.progress
    return body


def _wire_wall(value: Any, all_day: bool) -> datetime | date | None:
    """A local wall time off an item body (naive), or a date for an all-day item; else ``None``."""
    if not isinstance(value, str) or not value.strip():
        return None
    if all_day:
        return _wire_date(value)
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    return parsed.replace(tzinfo=None) if parsed.tzinfo is None else None


def _parse_calendar_item_read(body: Any, etag: str | None) -> CalendarItemRead:
    """One item (``CalendarItem``) or one occurrence (a window row) as Go answered it, with the
    version its ``ETag`` header named — else the body's own ``etag``, else its bare ``version``
    quoted as Go's ``etagOf`` quotes it. A body with no kind or title cannot be changed safely and
    is unreadable."""
    if not isinstance(body, dict):
        raise CalendarChangeRefused("unreadable")
    kind, title = body.get("kind"), body.get("title")
    if not isinstance(kind, str) or not kind.strip() or not isinstance(title, str):
        raise CalendarChangeRefused("unreadable")
    zone = _valid_zone(body.get("time_zone"))
    all_day = body.get("all_day") is True
    start = _wire_wall(body.get("start"), all_day)
    end = _wire_wall(body.get("end"), all_day)
    due = _wire_wall(body.get("due"), all_day)
    if not all_day and zone is not None:
        # A window row may carry only instants: read them on the item's own clock.
        tz = ZoneInfo(zone)
        first = _wire_instant(body.get("start_at"))
        last = _wire_instant(body.get("end_at"))
        if kind.strip() == "event":
            if start is None and first is not None:
                start = first.astimezone(tz).replace(tzinfo=None)
            if end is None and last is not None:
                end = last.astimezone(tz).replace(tzinfo=None)
        elif due is None and first is not None:
            due = first.astimezone(tz).replace(tzinfo=None)
    body_etag = body.get("etag")
    if not (isinstance(body_etag, str) and body_etag):
        # A window row carries the series' ``version`` bare; Go's ETag is that number quoted.
        version = body.get("version")
        if isinstance(version, int) and not isinstance(version, bool):
            body_etag = f'"{version}"'
    rule = body.get("recurrence_rule") or body.get("rrule")
    occurrence = body.get("recurrence_id")
    location = body.get("location")
    place = location.get("name") if isinstance(location, dict) else None
    calendar_id = body.get("calendar_id")
    return CalendarItemRead(
        kind=kind.strip(),
        title=title.strip(),
        etag=etag or (body_etag if isinstance(body_etag, str) and body_etag else None),
        calendar_id=calendar_id if isinstance(calendar_id, str) and calendar_id else None,
        all_day=all_day,
        start=start,
        end=end,
        due=due,
        time_zone=zone,
        # A series has a rule; a window row of one of its occurrences names that occurrence.
        repeats=(isinstance(rule, str) and bool(rule.strip()))
        or (isinstance(occurrence, str) and bool(occurrence.strip())),
        location=place.strip() if isinstance(place, str) and place.strip() else None,
    )


def _calendar_change_refusal(status: int, body: bytes) -> BackendError:
    """The refusal a change (or the read before it) got, as its fixed reason (FR-033).

    Go answers ``{"error": <message>, "code": <code>}``; the backend's words are only matched
    here, never passed on. ``412`` is a stale version (FR-031). Go's 422 messages name an
    occurrence that was deleted, a field one occurrence cannot change ("… cannot be changed for
    one occurrence; change the series", ``overrides.go``) or a bad time; its 409/403 codes a
    read-only calendar; a 404 carrying an item or calendar code is the item gone, and a 404 with
    neither, or a 503, is a backend that serves no calendar (INV-011).
    """
    if status == 412:
        return CalendarItemStale()
    words: list[str] = []
    try:
        parsed = json.loads(body)
    except (ValueError, TypeError):
        parsed = None
    if isinstance(parsed, dict):
        words = [
            str(parsed[k]) for k in ("error", "code", "message") if isinstance(parsed.get(k), str)
        ]
    said = " ".join(words).lower()
    if "series_only" in said or "cannot be changed for one occurrence" in said:
        return CalendarChangeRefused("series_only")
    if (
        "occurrence_not_found" in said
        or "occurrence was deleted" in said
        or "is not an occurrence" in said
    ):
        return CalendarChangeRefused("occurrence_gone")
    if "read_only" in said or "read-only" in said or "cannot be changed here" in said:
        return CalendarChangeRefused("read_only")
    if status == 503 or "disabled" in said:
        return CalendarChangeRefused("calendar_off")
    if status == 404:
        if "item" in said or "calendar_not_found" in said:
            return CalendarChangeRefused("item_gone")
        return CalendarChangeRefused("calendar_off")
    if status == 422 and (
        "invalid_time" in said or re.search(r"\b(times?|start|end|due|dates?)\b", said)
    ):
        return CalendarChangeRefused("invalid_time")
    return CalendarChangeRefused("refused")


def _valid_zone(value: Any) -> str | None:
    """A well-formed IANA zone off the wire, or ``None``: a bad one reads as absent, not a crash."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        ZoneInfo(value.strip())
    except (ZoneInfoNotFoundError, ValueError):
        return None
    return value.strip()


def _parse_booking_row(row: Any) -> _BookingRow:
    """One appointment row from the backend (the NESTED shape in the module docstring).

    Unrecognised fields are ignored (FR-015): only the keys named here are read, so a backend that
    grows a field does not break this client. A row that is not an object, or whose required
    fields are missing or of the wrong type, is a parse failure (FR-014) rather than a partially
    populated record.

    ``service`` is every service line's name joined with " + " (a booking can hold several),
    ``service_ids`` every line's own ``service_id`` (what a reschedule's schedule check sends), and
    ``staff_name`` the FIRST line's staff member, or empty when none is assigned. This used to read
    flat ``business_id``/``service``/``staff_name`` keys the route never sent, so every real
    booking parsed with blank fields.
    """
    if not isinstance(row, dict):
        raise BackendError("backend returned an appointment that is not an object")

    booking_ref = row.get("booking_ref")
    if not isinstance(booking_ref, str) or not booking_ref:
        raise BackendError("backend returned an appointment with no booking reference")

    raw_status = row.get("status")
    try:
        status = BookingStatus(int(raw_status))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        # Newer than this client, or no status at all: kept, never the reason a row goes missing.
        status = BookingStatus.UNKNOWN

    business = row.get("business")
    business = business if isinstance(business, dict) else {}
    lines = [line for line in (row.get("services") or []) if isinstance(line, dict)]
    names = [
        str(line["name"]) for line in lines if isinstance(line.get("name"), str) and line["name"]
    ]
    service_ids = tuple(
        line["service_id"]
        for line in lines
        if isinstance(line.get("service_id"), str) and line["service_id"]
    )
    staff = lines[0].get("staff") if lines else None
    staff_name = staff.get("name") if isinstance(staff, dict) else None

    location_id = row.get("location_id")
    appointment_id = row.get("id")
    venue = row.get("location")
    return _BookingRow(
        booking_ref=booking_ref,
        business_id=str(business.get("id") or ""),
        business_name=_speakable(business.get("name")),
        service=" + ".join(names),
        staff_name=staff_name if isinstance(staff_name, str) else "",
        start_at=_parse_datetime(row.get("start_at"), "start_at"),
        end_at=_parse_datetime(row.get("end_at"), "end_at"),
        status=status,
        location_id=location_id if isinstance(location_id, str) and location_id else None,
        timezone=_valid_zone(row.get("timezone")),
        appointment_id=appointment_id
        if isinstance(appointment_id, str) and appointment_id
        else None,
        service_ids=service_ids,
        location_name=_speakable(venue.get("name")) if isinstance(venue, dict) else None,
    )


def _parse_taxonomy(categories: Any, treatments: Any) -> Taxonomy:
    """The category and treatment-type lists off their two routes, as one :class:`Taxonomy`.

    Rows with no id or no name are skipped rather than failing the whole read — a half-readable
    taxonomy is still a usable vocabulary, and one malformed row must not take category search
    down. A body that is not a list at all is unreadable and raises. A category's parent is
    resolved to its NAME here, since the model is only ever shown names.
    """
    if not isinstance(categories, list) or not isinstance(treatments, list):
        raise BackendError("the booking system returned an unreadable answer")

    names_by_id = {
        row["id"]: row["name"]
        for row in categories
        if isinstance(row, dict)
        and isinstance(row.get("id"), str)
        and isinstance(row.get("name"), str)
    }
    parsed_categories = [
        CategoryEntry(
            id=row["id"],
            name=row["name"].strip(),
            parent_name=names_by_id.get(row.get("parent_id")),
        )
        for row in categories
        if isinstance(row, dict)
        and isinstance(row.get("id"), str)
        and isinstance(row.get("name"), str)
        and row["name"].strip()
    ]
    parsed_treatments = [
        TreatmentEntry(id=row["id"], name=row["name"].strip())
        for row in treatments
        if isinstance(row, dict)
        and isinstance(row.get("id"), str)
        and isinstance(row.get("name"), str)
        and row["name"].strip()
    ]
    return Taxonomy(categories=parsed_categories, treatments=parsed_treatments)


def _venue_count(value: Any) -> int | None:
    """A coverage row's ``venue_count``: a non-negative integer, or ``None`` when it is not one."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _parse_coverage_countries(body: Any) -> list[CoverageCountry]:
    """The covered countries off ``COVERAGE_PATH`` with no parameters::

        {"items": [{"country_code": "GB", "name": "United Kingdom", "venue_count": 12}, ...]}

    Defensive in the way :func:`_parse_taxonomy` is: a row with no two-letter code, no name or no
    count is skipped rather than failing the read, because one bad row must not take every foreign
    search down. A body that is not a list at all is unreadable and raises.
    """
    if not isinstance(body, list):
        raise BackendError("the booking system returned an unreadable answer")
    countries: list[CoverageCountry] = []
    for row in body:
        if not isinstance(row, dict):
            continue
        code, name = _speakable(row.get("country_code")), _speakable(row.get("name"))
        count = _venue_count(row.get("venue_count"))
        if code is None or len(code) != 2 or not code.isalpha() or name is None or count is None:
            continue
        countries.append(CoverageCountry(code=code.upper(), name=name, venue_count=count))
    return countries


def _parse_coverage_cities(body: Any) -> list[CoverageCity]:
    """One country's covered cities off ``COVERAGE_PATH?country=<code>``::

        {"items": [{"place_id": "geonames:2643743", "name": "London",
                    "admin1_name": "England", "venue_count": 12}, ...]}

    Skips a malformed row like :func:`_parse_coverage_countries`. ``admin1_name`` is optional (a
    city-state has none). The ``place_id`` is kept — it is what a search is sent to — but only in
    this process: nothing that reaches the model carries it.
    """
    if not isinstance(body, list):
        raise BackendError("the booking system returned an unreadable answer")
    cities: list[CoverageCity] = []
    for row in body:
        if not isinstance(row, dict):
            continue
        place_id, name = _speakable(row.get("place_id")), _speakable(row.get("name"))
        count = _venue_count(row.get("venue_count"))
        if place_id is None or name is None or count is None:
            continue
        cities.append(
            CoverageCity(
                place_id=place_id,
                name=name,
                region=_speakable(row.get("admin1_name")),
                venue_count=count,
            )
        )
    return cities


def _price_type(value: Any) -> PriceType:
    """The backend's ``price_type`` (``fixed`` | ``from`` | ``free``), as the model must say it.

    Absent reads as ``fixed`` (a row from before the field existed). A value this client does not
    know reads as ``from`` — the SAFE wrong answer: "from $40" under-promises where "$40" would
    commit the caller to a figure the backend never said was exact.
    """
    if value is None:
        return "fixed"
    if isinstance(value, str) and value.strip().casefold() in ("fixed", "from", "free"):
        return value.strip().casefold()  # type: ignore[return-value]
    return "from"


def _parse_service_price(row: Any, *, currency: str) -> ServicePrice:
    """One ``bookableServiceResponse`` entry from the marketplace profile route, as a
    :class:`ServicePrice` (T-3a, FR-001).

    ``currency`` is not on the row itself — the per-service payload
    (``marketplaceprofile.go:240-248``) carries only ``name``, ``price`` and
    ``duration_minutes`` — so it is threaded in from ``business.currency``
    (``publish.go:451-457``) once per call, per the issue's account of the response shape.

    A row that is not an object, or whose required fields are missing or of the wrong type, is a
    parse failure (FR-014), matching ``_parse_booking``'s discipline above.
    """
    if not isinstance(row, dict):
        raise BackendError("backend returned a service that is not an object")

    name = row.get("name")
    if not isinstance(name, str) or not name:
        raise BackendError("backend returned a service with no name")

    price = row.get("price")
    if not isinstance(price, (int, float)) or isinstance(price, bool):
        raise BackendError("backend returned a service with no price")

    duration = row.get("duration_minutes")
    if not isinstance(duration, int) or isinstance(duration, bool):
        raise BackendError("backend returned a service with no duration")

    return ServicePrice(
        service=name,
        duration_minutes=duration,
        price=float(price),
        currency=currency,
        price_type=_price_type(row.get("price_type")),
    )


def _parse_profile_location(payload: Any) -> tuple[str, str]:
    """The ``(location_id, timezone)`` pair off a marketplace profile response (T-3b, FR-001).

    Shares the route with :func:`_parse_service_price` (``MARKETPLACE_PROFILE_PATH``) but reads
    ``location`` instead of ``services``/``business``. A missing or non-``zoneinfo`` timezone is a
    parse failure, never a default: INV-003 forbids guessing the zone that governs a business
    location's clock, and ``Provider.timezone`` (``IanaTimezone``) would reject a guess anyway.
    """
    if not isinstance(payload, dict):
        raise BackendError("the booking system returned an unreadable answer")

    location = payload.get("location")
    if not isinstance(location, dict):
        raise BackendError("backend returned a business profile with no location")

    location_id = location.get("id")
    if not isinstance(location_id, str) or not location_id:
        raise BackendError("backend returned a location with no id")

    timezone = location.get("timezone")
    if not isinstance(timezone, str) or not timezone:
        raise BackendError("backend returned a location with no timezone")

    return location_id, timezone


def _parse_opening_interval(row: Any) -> OpeningInterval:
    """One ``hoursIntervalResponse`` entry off the marketplace profile route.

    Any malformed row fails the whole hours read rather than being dropped: silently dropping a
    row would turn an open day into a closed day.
    """
    if not isinstance(row, dict):
        raise BackendError("the booking system returned unreadable opening hours")
    raw_weekday = row.get("weekday")
    if isinstance(raw_weekday, bool) or not isinstance(raw_weekday, int):
        raise BackendError("the booking system returned unreadable opening hours")
    opens_at = row.get("opens_at")
    closes_at = row.get("closes_at")
    if not isinstance(opens_at, str) or not isinstance(closes_at, str):
        raise BackendError("the booking system returned unreadable opening hours")
    try:
        weekday = Weekday(raw_weekday)
        return OpeningInterval(weekday=weekday, opens_at=opens_at, closes_at=closes_at)
    except (ValueError, ValidationError) as exc:
        raise BackendError("the booking system returned unreadable opening hours") from exc


def _parse_holiday_closure(row: Any) -> HolidayClosure:
    """One ``holidayClosureResponse`` entry off the marketplace profile route."""
    if not isinstance(row, dict):
        raise BackendError("the booking system returned unreadable holiday closures")
    raw_date = row.get("closure_date")
    if not isinstance(raw_date, str) or len(raw_date) != 10:
        raise BackendError("the booking system returned unreadable holiday closures")
    try:
        closure_date = date.fromisoformat(raw_date)
    except ValueError as exc:
        raise BackendError("the booking system returned unreadable holiday closures") from exc
    raw_reason = row.get("reason")
    if raw_reason is not None and not isinstance(raw_reason, str):
        raise BackendError("the booking system returned unreadable holiday closures")
    reason = raw_reason.strip() if isinstance(raw_reason, str) else None
    raw_recurs = row.get("recurs_annually", False)
    if not isinstance(raw_recurs, bool):
        raise BackendError("the booking system returned unreadable holiday closures")
    return HolidayClosure(
        closure_date=closure_date,
        reason=reason or None,
        recurs_annually=raw_recurs,
    )


def _parse_opening_hours(
    payload: Any,
    *,
    business_id: str,
    location_id: str | None = None,
) -> OpeningHours:
    """Parse ``hours``, ``holiday_closures`` and ``location`` off ``marketplaceProfileResponse``.

    - Non-primary ``location_id`` returns :attr:`OpeningHoursStatus.UNAVAILABLE` (Go gap H1:
      ``GetMarketplaceProfile`` currently reads primary-workspace hours only).
    - Missing ``hours`` key returns :attr:`OpeningHoursStatus.UNAVAILABLE` (never guesses).
    - Empty ``hours`` list returns :attr:`OpeningHoursStatus.NOT_LISTED` (Go EC-001: unknown,
      never closed).
    - Any malformed row raises :class:`BackendError` (a dropped row would falsely close a day).
    """
    resolved_location_id, timezone = _parse_profile_location(payload)
    if location_id is not None and location_id != resolved_location_id:
        return OpeningHours(
            business_id=business_id,
            location_id=location_id,
            timezone=None,
            status=OpeningHoursStatus.UNAVAILABLE,
            unavailable_reason=(
                "Opening hours are only available for this business's primary location right now."
            ),
        )

    if "hours" not in payload:
        try:
            return OpeningHours(
                business_id=business_id,
                location_id=resolved_location_id,
                timezone=timezone,
                status=OpeningHoursStatus.UNAVAILABLE,
                unavailable_reason="The booking system did not include opening hours for this venue.",
            )
        except ValidationError as exc:
            raise BackendError("the booking system returned unreadable opening hours") from exc

    raw_hours = payload.get("hours")
    if raw_hours is None:
        raw_hours = []
    elif not isinstance(raw_hours, list):
        raise BackendError("the booking system returned unreadable opening hours")

    raw_closures = payload.get("holiday_closures")
    if raw_closures is None:
        raw_closures = []
    elif not isinstance(raw_closures, list):
        raise BackendError("the booking system returned unreadable holiday closures")

    intervals = sorted(
        (_parse_opening_interval(row) for row in raw_hours),
        key=lambda iv: (iv.weekday, iv.opens_at),
    )
    closures = sorted(
        (_parse_holiday_closure(row) for row in raw_closures),
        key=lambda c: (c.closure_date, c.reason or ""),
    )
    status = OpeningHoursStatus.KNOWN if intervals else OpeningHoursStatus.NOT_LISTED
    try:
        return OpeningHours(
            business_id=business_id,
            location_id=resolved_location_id,
            timezone=timezone,
            status=status,
            intervals=intervals,
            closures=closures,
        )
    except ValidationError as exc:
        raise BackendError("the booking system returned unreadable opening hours") from exc


_CLASH_FIELDS = frozenset(
    {"code", "message", "appointment_id", "calendar_item_id", "recurrence_id"}
)


def _visit_status(row: dict[str, Any]) -> BookingStatus:
    """A day visit's status, or UNKNOWN for one newer than this client (or missing).

    The same rule as ``my_bookings``: one booking whose status this client cannot name never makes
    the caller's whole day unreadable. UNKNOWN is active, so it still counts as a clash.
    """
    raw = row.get("status")
    try:
        return BookingStatus(int(raw))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return BookingStatus.UNKNOWN


def _schedule_failure_cause(exc: BaseException) -> str:
    """Why a schedule check could not be read, with no value from the answer (INV-003).

    The class, an HTTP status and code, and for an answer that did not fit the contract the
    failing fields' paths and pydantic error types: ``previous.gap_minutes:missing``. Until
    2026-11-27 nothing was logged, and a Go field rename refused every booking near another one
    for five weeks with no trace of why.
    """
    parts = [type(exc).__name__]
    if isinstance(exc, BackendStatusError):
        parts.append(f"status={exc.status}")
        if exc.code:
            parts.append(f"code={exc.code}")
    cause = exc.__cause__
    if isinstance(cause, ValidationError):
        fields = [
            f"{'.'.join(str(part) for part in error['loc'])}:{error['type']}"
            for error in cause.errors(include_input=False, include_url=False)[:5]
        ]
        parts.append(f"fields={','.join(fields)}")
    return " ".join(parts)


def _parse_schedule_check(payload: Any) -> ScheduleCheck:
    """The backend's ``ScheduleCheck`` as the contract, or a parse failure (FR-014).

    Unknown fields are ignored (FR-015). Go marshals a nil slice as ``null``, so a null ``day``,
    ``overlaps`` or visit ``services`` is an empty list, not a malformed answer.
    """
    if not isinstance(payload, dict):
        raise BackendError("the booking system returned an unreadable answer")
    shaped = dict(payload)
    for key in ("day", "overlaps"):
        if shaped.get(key) is None:
            shaped[key] = []
    # Advisory entries: one Go writes oddly is dropped (or its odd field), never the whole check.
    clashes = shaped.get("clashes")
    shaped["clashes"] = [
        {k: v for k, v in c.items() if k in _CLASH_FIELDS and isinstance(v, str)}
        for c in (clashes if isinstance(clashes, list) else [])
        if isinstance(c, dict) and isinstance(c.get("code"), str)
    ]
    day = shaped["day"]
    if isinstance(day, list):
        shaped["day"] = [
            {**row, "services": row.get("services") or [], "status": _visit_status(row)}
            if isinstance(row, dict)
            else row
            for row in day
        ]
    try:
        return ScheduleCheck.model_validate(shaped)
    except ValidationError as exc:
        raise BackendError("the booking system returned an unreadable answer") from exc


class _UnusableHold(BackendError):
    """A proposal the backend made that cannot be shown to the caller (FR-015).

    Carries the hold's id so the caller of :func:`_parse_hold` can release it: a proposal nobody
    will ever read back must not sit on the backend until its TTL runs out.
    """

    def __init__(self, message: str, hold_id: str | None) -> None:
        super().__init__(message)
        self.hold_id = hold_id


def _hold_price(
    lines: list[dict[str, Any]],
) -> tuple[float | None, str | None, Literal["fixed", "from", "free"]]:
    """``(total, currency, kind)`` of a hold's lines. Kinds are the backend's integers: 1 fixed,
    2 from, 3 free. All free is free; any "from" makes the total a starting price; else fixed."""
    kinds = [line.get("price_type") for line in lines]
    prices = [
        float(line["price"])
        for line in lines
        if isinstance(line.get("price"), (int, float)) and not isinstance(line.get("price"), bool)
    ]
    currency = lines[0].get("currency") if lines else None
    kind: Literal["fixed", "from", "free"] = "fixed"
    if kinds and all(k == 3 for k in kinds):
        kind = "free"
    elif any(k == 2 for k in kinds):
        kind = "from"
    return (
        sum(prices) if prices else None,
        currency if isinstance(currency, str) and currency else None,
        kind,
    )


def _parse_previous_start(previous: Any, action: HoldAction) -> datetime | None:
    """The booking's current start off a cancel/reschedule hold's ``previous``.

    Required for those two actions (FR-016: the response always carries it) because the readback
    names it; ignored for the others. A missing or unreadable one is a parse failure, never a guess.
    """
    if action not in (HoldAction.CANCEL, HoldAction.RESCHEDULE):
        return None
    if not isinstance(previous, dict):
        raise BackendError("backend returned a proposal with no current time for the booking")
    return _parse_datetime(previous.get("start_at"), "previous.start_at")


def _parse_waitlist_window(
    waitlist: Any, zone: str, action: HoldAction
) -> tuple[datetime, datetime] | None:
    """A waitlist hold's window as aware instants in the location's zone, off ``waitlist{date,
    timeslots[{from,to}]}`` (``YYYY-MM-DD`` and 24h ``HH:MM``, the location's own clock).

    The window runs from the earliest ``from`` to the latest ``to``. Required for a join and
    ignored for any other action; a block that is missing or malformed is a parse failure (the
    readback cannot name a window it cannot read).
    """
    if action is not HoldAction.JOIN_WAITLIST:
        return None
    slots = waitlist.get("timeslots") if isinstance(waitlist, dict) else None
    if not isinstance(slots, list) or not slots:
        raise BackendError("backend returned a waitlist proposal with no window")
    try:
        day = date.fromisoformat(str(waitlist.get("date")))
        tzinfo = ZoneInfo(zone)
        starts = [
            datetime.combine(day, datetime.strptime(slot["from"], "%H:%M").time(), tzinfo)
            for slot in slots
        ]
        ends = [
            datetime.combine(day, datetime.strptime(slot["to"], "%H:%M").time(), tzinfo)
            for slot in slots
        ]
    except (ValueError, KeyError, TypeError) as exc:
        raise BackendError(
            "backend returned a waitlist proposal with an unreadable window"
        ) from exc
    return min(starts), max(ends)


def _move_fee(fee: Any, action: HoldAction) -> tuple[float | None, str | None]:
    """A reschedule hold's late fee off Go's ``cancellation_fee`` (location-policies FR-027):
    ``(0, None)`` when it is absent, which the contract says is a free move; ``(amount,
    currency)`` when it is set; ``(None, None)`` for any other action, or a fee that cannot be
    read (then the readback says nothing of a fee rather than "no fee")."""
    if action is not HoldAction.RESCHEDULE:
        return None, None
    if fee is None:
        return 0.0, None
    if not isinstance(fee, dict):
        return None, None
    amount = fee.get("amount")
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        return None, None
    currency = fee.get("currency")
    return float(amount), currency if isinstance(currency, str) and currency else None


def _parse_hold(body: Any) -> Hold:
    """The backend's ``Hold`` as the contract, its readback composed here (FR-011, FR-015).

    The words the caller says yes to are built from the backend's own account of the proposal —
    its business, its lines, its times, its zone — never from what the model asked for. The zone
    is the location's (``location.timezone``); a proposal without a valid one raises
    :class:`_UnusableHold`, since a time spoken in the wrong zone is the wrong time (INV-001).

    ``start_at``/``end_at`` are read when present and NOT required: a waitlist hold has neither,
    and says its window in ``waitlist{date, timeslots}`` instead. A cancel or reschedule says the
    booking's current time in ``previous{start_at, end_at}``, which its readback names (FR-012,
    FR-013); one without it cannot be read back and is unusable. The hold's id stays on the
    returned :class:`Hold` (the gate commits by it) and nowhere in the summary (INV-003).
    """
    if not isinstance(body, dict):
        raise BackendError("the booking system returned an unreadable answer")
    raw_id = body.get("hold_id")
    hold_id = raw_id if isinstance(raw_id, str) and raw_id else None
    if hold_id is None:
        raise BackendError("backend returned a proposal with no id")
    try:
        action = HoldAction(str(body.get("action")))
    except ValueError as exc:
        raise _UnusableHold("backend returned a proposal for an unknown action", hold_id) from exc

    location = body.get("location")
    zone = _valid_zone(location.get("timezone") if isinstance(location, dict) else None)
    if zone is None:
        raise _UnusableHold("backend returned a proposal with no usable time zone", hold_id)

    try:
        expires_at = _parse_datetime(body.get("expires_at"), "expires_at")
        start_at = _parse_datetime(body["start_at"], "start_at") if body.get("start_at") else None
        end_at = _parse_datetime(body["end_at"], "end_at") if body.get("end_at") else None
        previous_start_at = _parse_previous_start(body.get("previous"), action)
        window = _parse_waitlist_window(body.get("waitlist"), zone, action)
    except BackendError as exc:
        raise _UnusableHold(str(exc), hold_id) from exc
    if action is HoldAction.RESCHEDULE and start_at is None:
        raise _UnusableHold("backend returned a reschedule proposal with no new time", hold_id)
    if action is HoldAction.CANCEL:
        # A cancel's top-level start/end are the appointment's CURRENT times (the same as
        # ``previous``, holdservice.go:224-228): not a slot anyone is taking, so the hold has none.
        start_at = end_at = None
    preferred_from, preferred_until = window if window is not None else (None, None)
    if window is not None:
        # A waitlist hold has no slot of its own: its window is its start and its end-of-window.
        start_at = preferred_from

    business = body.get("business")
    business = business if isinstance(business, dict) else {}
    lines = [line for line in (body.get("lines") or []) if isinstance(line, dict)]
    names = [
        str(line["service_name"])
        for line in lines
        if isinstance(line.get("service_name"), str) and line["service_name"]
    ]
    staff = lines[0].get("staff") if lines else None
    staff_name = staff.get("name") if isinstance(staff, dict) else None
    service = " + ".join(names) or None
    business_name = _speakable(business.get("name"))
    business_id = business.get("id")
    price, currency, kind = _hold_price(lines)
    move_fee, fee_currency = _move_fee(body.get("cancellation_fee"), action)

    return Hold(
        hold_id=hold_id,
        action=action,
        summary=_summarize(
            action,
            zone=zone,
            service=service,
            staff_name=staff_name if isinstance(staff_name, str) else "",
            start_at=start_at,
            booking_ref=None,
            preferred_from=preferred_from,
            preferred_until=preferred_until,
            price=price,
            currency=currency,
            business_name=business_name,
            price_kind=kind,
            previous_start_at=previous_start_at,
            move_fee=move_fee,
            fee_currency=fee_currency,
        ),
        expires_at=expires_at,
        timezone=zone,
        business_id=business_id if isinstance(business_id, str) and business_id else None,
        business_name=business_name,
        service=service,
        staff_name=staff_name if isinstance(staff_name, str) else "",
        start_at=start_at,
        end_at=end_at,
        preferred_until=preferred_until,
        booking_ref=body["booking_ref"]
        if isinstance(body.get("booking_ref"), str) and body["booking_ref"]
        else None,
        previous_start_at=previous_start_at,
        reason=body["reason"] if isinstance(body.get("reason"), str) and body["reason"] else None,
        quote_basis=_quote_basis(body, lines, business_id, price, kind)
        if action is HoldAction.CREATE
        else None,
    )


def _quote_basis(
    body: dict[str, Any],
    lines: list[dict[str, Any]],
    business_id: Any,
    price: float | None,
    kind: Literal["fixed", "from", "free"],
) -> QuoteBasis | None:
    """What a create hold's prepayment quote is asked from: the booking the backend itself
    proposed, in the body ``createMyAppointment`` takes (the quote route takes the same one).

    Built only from the hold as the backend returned it (its business, location, lines, bundle,
    note and reminders), never from what the model asked for, so the quote prices what the caller's
    yes will book. ``None`` when the hold carries no business, location or line to ask from: the
    quote is then refused for want of a basis, which reads as "unknown", never as "nothing due".
    ``total`` is the booking's own fixed price (a bundle's ``total``, else the lines summed when
    every one is fixed), kept only to tell a partial prepayment from a full one.
    """
    location = body.get("location")
    location_id = location.get("id") if isinstance(location, dict) else None
    if not isinstance(business_id, str) or not business_id or not lines:
        return None
    request: dict[str, Any] = {"business_id": business_id}
    if isinstance(location_id, str) and location_id:
        request["location_id"] = location_id

    bundle = body.get("bundle")
    total: float | None = None
    if isinstance(bundle, dict) and isinstance(bundle.get("id"), str) and bundle["id"]:
        bundle_total = bundle.get("total")
        if not isinstance(bundle_total, (int, float)) or isinstance(bundle_total, bool):
            return None
        request["bundle_id"] = bundle["id"]
        if isinstance(body.get("start_at"), str) and body["start_at"]:
            request["start_at"] = body["start_at"]
        request["accepted_total"] = bundle_total
        staff_pairs = []
        for line in lines:
            staff = line.get("staff")
            staff_id = staff.get("id") if isinstance(staff, dict) else None
            if isinstance(line.get("service_id"), str) and isinstance(staff_id, str) and staff_id:
                staff_pairs.append({"service_id": line["service_id"], "staff_id": staff_id})
        if staff_pairs:
            request["staff"] = staff_pairs
        total = float(bundle_total)
    else:
        services = []
        for line in lines:
            service_id = line.get("service_id")
            line_start = line.get("start_at") or body.get("start_at")
            if not isinstance(service_id, str) or not service_id or not isinstance(line_start, str):
                return None
            entry: dict[str, Any] = {"service_id": service_id, "start_at": line_start}
            staff = line.get("staff")
            if isinstance(staff, dict) and isinstance(staff.get("id"), str) and staff["id"]:
                entry["staff_id"] = staff["id"]
            variant = line.get("variant")
            if isinstance(variant, dict) and isinstance(variant.get("id"), str) and variant["id"]:
                entry["variant_id"] = variant["id"]
            services.append(entry)
        request["services"] = services
        priced = [
            line
            for line in lines
            if isinstance(line.get("price"), (int, float))
            and not isinstance(line.get("price"), bool)
        ]
        if kind == "fixed" and price is not None and len(priced) == len(lines):
            total = price

    if isinstance(body.get("note"), str) and body["note"]:
        request["note"] = body["note"]
    reminders = body.get("reminder_minutes")
    if isinstance(reminders, list) and reminders:
        request["reminder_minutes"] = [
            m for m in reminders if isinstance(m, int) and not isinstance(m, bool)
        ]
    return QuoteBasis(body=request, total=total)


def _parse_prepayment_quote(answer: Any, total: float | None) -> Prepayment:
    """Go's ``PrepaymentQuote`` as the outcome the concierge records, or a refusal to guess.

    Anything this cannot read RAISES: an amount that is missing, not a number or negative, a
    payment asked with no currency, a flag that is not a flag. The caller treats a raise as
    "unknown", which is never "nothing is due". ``in_effect`` false (the location cannot take
    cards) and a due of 0 are both a quote that asks for nothing. The figures are the backend's own,
    passed through as sent (INV-007).
    """
    if not isinstance(answer, dict):
        raise BackendError("the booking system returned an unreadable prepayment quote")
    due = answer.get("prepayment_due")
    in_effect = answer.get("in_effect")
    if (
        not isinstance(due, (int, float))
        or isinstance(due, bool)
        or due < 0
        or not isinstance(in_effect, bool)
    ):
        raise BackendError("the booking system returned an unreadable prepayment quote")
    if not in_effect or due == 0:
        return Prepayment(status=PrepaymentStatus.NONE)
    currency = answer.get("currency")
    if not isinstance(currency, str) or not currency:
        raise BackendError("the booking system returned a prepayment quote with no currency")
    return Prepayment(status=PrepaymentStatus.DUE, due=float(due), currency=currency, total=total)


def _window_params(window: SearchWindow) -> dict[str, str]:
    """A search window as the route's ``date``/``from_time``/``to_time`` query params.

    ``YYYY-MM-DD`` and 24h ``HH:MM`` are the exact layouts ``parseWhenWindow`` parses; the times
    are sent together or not at all, which is the route's own rule.
    """
    params = {"date": window.day.isoformat()}
    if window.from_time is not None and window.to_time is not None:
        params["from_time"] = window.from_time.strftime("%H:%M")
        params["to_time"] = window.to_time.strftime("%H:%M")
    return params


def _resolve_service_id(profile: Any, service: str) -> str:
    """The id of ``service`` on a marketplace profile, or a refusal naming what IS offered."""
    service_id = _service_row(profile, service).get("id")
    if not isinstance(service_id, str) or not service_id:
        raise BackendError("backend returned a service with no id")
    return service_id


def _service_row(profile: Any, service: str) -> dict[str, Any]:
    """The profile's service row named ``service``, or a refusal naming what IS offered.

    Deliberately identical in behaviour to ``StubBackend._resolve_service``: case- and
    whitespace-insensitive, and NOT fuzzy. "haircut" does not silently become "Men's Haircut" —
    a near-miss is how the concierge once offered one service's slots at another's price, and no
    prompt rule can undo a backend that answers a question it should have refused.

    The refusal names the real menu (ADR-0008's recovery-instruction style) so the model can offer
    a genuine choice in the same turn instead of dead-ending the call. Service NAMES are speakable
    values the caller needs to hear, so they pass the vendor boundary; the ids never appear in the
    text (INV-003).
    """
    if not isinstance(profile, dict):
        raise BackendError("the booking system returned an unreadable answer")
    services = profile.get("services")
    if not isinstance(services, list) or not services:
        # Published with an empty derived menu — exactly the seed defect described at
        # MARKETPLACE_SERVICE_STAFF_PATH. Truthful, and not something the caller can act on.
        raise BackendError(
            "that business has no bookable services listed, so nothing can be scheduled there yet"
        )

    wanted = service.strip().casefold()
    names: list[str] = []
    for row in services:
        if not isinstance(row, dict):
            continue
        name = row.get("name")
        if not isinstance(name, str) or not name:
            continue
        names.append(name)
        if name.casefold() == wanted:
            return row

    raise BackendError(
        f"that business does not offer {service!r}. It offers: {', '.join(names)}. "
        f"Ask whether they want one of these here, or a place that does {service} "
        "(find_openings finds one) — do not substitute one yourself."
    )


# Who a staff member with no name on file is asked about, and said back as. The same words the tool
# layer masks every unselected name with (FR-021d), so the caller hears one phrase either way.
_UNNAMED_STAFF = UNSELECTED_STAFF_NAME


def _parse_service_staff(payload: Any, staff_name: str | None) -> list[tuple[str, str]]:
    """The ``(staff_id, display_name)`` pairs able to perform a service, narrowed by name.

    ``staff_name`` matches the same way a service does — case-insensitive, not fuzzy — because the
    same reasoning applies: booking "Sarah" with a different Sarah is worse than asking which one.
    A named person nobody matches refuses and lists who IS available, rather than quietly widening
    to the whole shop, which would answer a question the caller did not ask.

    **A staff member with no name is still asked.** Recorded on dev, 6 Oct 2026: Glow Salon's only
    stylist came back ``{"display_name": ""}``, was skipped here, no availability read was ever
    made, and an open salon was reported as having no availability. So a nameless row is kept under
    ``_UNNAMED_STAFF`` and logged as the data problem it is. It never matches a requested name —
    not even "a stylist", which the model sees on masked slots and may echo back — because nobody
    can ask for a person by a name they do not have.

    An empty roster returns empty rather than raising: a real service with nobody assigned to it
    yet is an ordinary state of marketplace data, and "nobody can do that here" is a true answer
    the model should speak — not an error it should retry. A roster whose every row lacks an id is
    NOT empty, it is unreadable, and raises: nobody could be asked, so "no availability" would be
    a false fact about the business.
    """
    rows = payload if isinstance(payload, list) else None
    if rows is None and isinstance(payload, dict):
        for key in ("staff", "items", "data"):
            if isinstance(payload.get(key), list):
                rows = payload[key]
                break
    if rows is None:
        raise BackendError("the booking system returned an unreadable answer")

    found: list[tuple[str, str | None]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        staff_id = row.get("id")
        name = row.get("display_name") or row.get("name")
        if not isinstance(staff_id, str) or not staff_id:
            continue
        if not isinstance(name, str) or not name.strip():
            name = None
        found.append((staff_id, name))
    if rows and not found:
        raise BackendError("the booking system returned staff it could not identify")
    if any(name is None for _id, name in found):
        # No identifier in the log line (INV-003), same as the availability skip below.
        logger.warning(
            "a staff member has no name on file; asking for their times as %r", _UNNAMED_STAFF
        )

    roster = [(staff_id, name or _UNNAMED_STAFF) for staff_id, name in found]
    if staff_name is None:
        return roster

    wanted = staff_name.strip().casefold()
    narrowed = [
        (staff_id, name)
        for staff_id, name in found
        if name is not None and name.casefold() == wanted
    ]
    if narrowed:
        return narrowed
    if not roster:
        return []
    # Names stay in the refusal for the same reason service names do: speakable, and the whole
    # point of the boundary is that speakable values pass while identifiers do not (INV-003).
    available = dict.fromkeys(name for _id, name in roster)
    raise staff_name_miss(staff_name, available)


def _parse_slots(
    payload: Any, *, location_id: str, timezone: str, staff_id: str, staff_name: str
) -> list[Slot]:
    """Free slots off an availability response, stamped with who and where they belong to.

    The route answers ``{"slots": [{"start_at", "end_at"}]}`` and nothing more — no staff, no
    location, no zone — so those four are supplied by the caller from what it already READ (the
    profile's location and the service-staff roster). None is inferred.

    An empty ``slots`` list is a real, valid answer meaning nobody is free (verified against a
    running backend: a staff member simply not rostered that day returns exactly this), and must
    stay distinguishable from a failure — so it returns empty rather than raising. A body that is
    not a slot list at all IS a failure, and raises.
    """
    if not isinstance(payload, dict):
        raise BackendError("the booking system returned an unreadable answer")
    rows = payload.get("slots")
    if not isinstance(rows, list):
        raise BackendError("the booking system returned an unreadable answer")

    slots: list[Slot] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        start, end = row.get("start_at"), row.get("end_at")
        if not isinstance(start, str) or not isinstance(end, str):
            continue
        try:
            start_at = datetime.fromisoformat(start)
            end_at = datetime.fromisoformat(end)
        except ValueError as exc:
            raise BackendError("backend returned a slot with an unreadable time") from exc
        # The route already answers in the location's own offset (+10:00 for Brisbane, verified
        # on the wire). A naive value would be a backend contract change, and guessing which zone
        # it meant is precisely what INV-003 forbids.
        if start_at.tzinfo is None or end_at.tzinfo is None:
            raise BackendError("backend returned a slot with no timezone")
        slots.append(
            Slot(
                start_at=start_at,
                end_at=end_at,
                location_id=location_id,
                timezone=timezone,
                staff_id=staff_id,
                staff_name=staff_name,
            )
        )
    return slots


def _availability_failure(failures: list[BaseException]) -> BackendError:
    """The refusal for an availability question EVERY staff read of which failed, in words.

    The statuses are the route's own: 422 for a date beyond the business's booking horizon (or
    ``from`` after ``to``), 429 for its per-IP rate limit. Each message says what is true AND what
    is not: that nothing was learned about whether there are openings, so the model never reports
    "fully booked" for a question that was never answered. A failure with no status (a timeout, an
    unreadable body) is the generic case.
    """
    statuses = {f.status for f in failures if isinstance(f, BackendStatusError)}
    if 422 in statuses:
        return BackendError(
            "that date is outside how far ahead this business takes bookings (or the range is "
            "the wrong way round). Ask the caller for an earlier date. Nothing was found for the "
            "date asked, so do not say the business is fully booked."
        )
    if 429 in statuses:
        return BackendError(
            "the booking system is busy right now. Try again in a few moments. That says nothing "
            "about whether there are openings, so do not say the business is fully booked."
        )
    return BackendError(
        "the booking system could not read this business's availability; try again in a moment. "
        "That says nothing about whether there are openings."
    )


def _profile_area(payload: Any) -> str | None:
    """The speakable area of a marketplace profile's location, or ``None`` when there is not one.

    Separate from :func:`_parse_profile_location`, which raises: an id or a timezone the concierge
    cannot read is a genuine failure, while an address with no city is simply an address with no
    city. A provider with no area is still perfectly bookable.

    Reads ``city``, and ``region`` only to qualify it ("Brisbane, QLD"). It does NOT reach for the
    street address or the postcode — an area is the rough where a concierge says out loud, not a
    location; and it does not synthesise a SUBURB, because the backend stores none. In a recorded
    call the agent said a business was "around New Farm / Newstead area" with this field null: the
    suburb existed only inside the business's own NAME, and inferring one from a name is the same
    invention INV-003 forbids everywhere else. "Brisbane" is coarser than a caller might like and
    is the finest thing that is actually true.
    """
    if not isinstance(payload, dict):
        return None
    location = payload.get("location")
    if not isinstance(location, dict):
        return None

    city = location.get("city")
    if not isinstance(city, str) or not city.strip():
        return None
    city = city.strip()

    region = location.get("region")
    if isinstance(region, str) and region.strip() and region.strip().lower() != city.lower():
        return f"{city}, {region.strip()}"
    return city


def _parse_search_row(row: Any) -> tuple[str, str, dict[str, Any]]:
    """One row off ``GET /v1/search/businesses`` (``internal/search/handler.go:146-156``), split
    into ``(business_id, name, extra_fields)`` — the pieces :func:`HttpBackend.search_providers`
    needs before it can even attempt enrichment.

    A row that is not an object, or missing ``business_id``/``name``, is a parse failure (FR-014),
    matching every other row parser above. ``category_id``, ``average_rating`` and ``distance_km``
    are read here too so they can populate ``Provider`` without a second pass over the row.
    """
    if not isinstance(row, dict):
        raise BackendError("backend returned a search result that is not an object")

    business_id = row.get("business_id")
    if not isinstance(business_id, str) or not business_id:
        raise BackendError("backend returned a search result with no business id")

    name = row.get("name")
    if not isinstance(name, str) or not name:
        raise BackendError("backend returned a search result with no name")

    return business_id, name, row


def _https_logo(logo: Any) -> str | None:
    """A search row's logo as one ``https`` URL, or ``None``: the ``thumb`` variant when it is
    https, else the logo's own URL. Dev answers ``{"id", "url", "variants": [{"name", "url",
    ...}]}``; a bare URL string is read too. Never an ``http`` URL and never a guess: the app
    draws only https, and a missing logo draws the placeholder."""

    def https(value: Any) -> str | None:
        return (
            value.strip()
            if isinstance(value, str) and value.strip().startswith("https://")
            else None
        )

    if isinstance(logo, str):
        return https(logo)
    if not isinstance(logo, dict):
        return None
    for variant in logo.get("variants") or []:
        if isinstance(variant, dict) and variant.get("name") == "thumb":
            if (thumb := https(variant.get("url"))) is not None:
                return thumb
    return https(logo.get("url"))


def _matching_service_names(row: dict[str, Any]) -> list[str]:
    """The NAMES of the services the search matched at a venue (at most three, as the route caps
    them). Ids are dropped; prices are read separately by :func:`_matching_service_prices`."""
    services = row.get("matching_services")
    if not isinstance(services, list):
        return []
    names = [_speakable(item.get("name")) for item in services if isinstance(item, dict)]
    return [name for name in names if name is not None]


def _matching_service_prices(row: dict[str, Any], profile: Any) -> list[ServicePrice]:
    """Prices of the services the search matched at a venue, read ONLY from fields the existing
    search row and marketplace profile already carry (golden round 5, FX-19 (4), SD-11).

    ``GET /v1/search/businesses`` carries ``matching_services`` items with ``name``, ``price`` and
    ``duration_minutes``; the marketplace profile already fetched for enrichment carries
    ``business.currency`` and each service's ``price_type``. Nothing is invented: without a valid
    currency or numeric price, that service is skipped."""
    services = row.get("matching_services")
    if not isinstance(services, list) or not isinstance(profile, dict):
        return []
    business = profile.get("business")
    currency = _speakable(business.get("currency")) if isinstance(business, dict) else None
    if currency is None:
        return []
    profile_services: dict[str, ServicePrice] = {}
    for entry in profile.get("services") or []:
        try:
            parsed = _parse_service_price(entry, currency=currency)
        except BackendError:
            continue
        profile_services[parsed.service.casefold()] = parsed
    out: list[ServicePrice] = []
    for item in services:
        if not isinstance(item, dict):
            continue
        name = _speakable(item.get("name"))
        if name is None:
            continue
        profile_match = profile_services.get(name.casefold())
        price = item.get("price")
        duration = item.get("duration_minutes")
        if (
            isinstance(price, (int, float))
            and not isinstance(price, bool)
            and isinstance(duration, int)
            and not isinstance(duration, bool)
        ):
            raw_type = item.get("price_type")
            price_type = (
                _price_type(raw_type)
                if isinstance(raw_type, str) and raw_type.strip()
                else (profile_match.price_type if profile_match is not None else _price_type(None))
            )
            out.append(
                ServicePrice(
                    service=name,
                    duration_minutes=duration,
                    price=float(price),
                    currency=currency,
                    price_type=price_type,
                )
            )
        elif profile_match is not None:
            out.append(profile_match)
    return out


def _speakable(value: Any) -> str | None:
    """A non-blank string off the wire, stripped, or ``None``."""
    return value.strip() if isinstance(value, str) and value.strip() else None


def _fold_name(value: Any) -> str:
    """A place or state name as compared: whitespace-normalised and case-folded ("" if absent)."""
    return " ".join(value.split()).casefold() if isinstance(value, str) else ""


def _place_state(place: dict[str, Any]) -> tuple[str, str] | None:
    """A suggest row's (or a search envelope's place's) ``(country, state)``, folded, or ``None``
    when it names no country."""
    country = _fold_name(place.get("country_code"))
    return (country, _fold_name(place.get("admin1_name"))) if country else None


def _place_option(place: dict[str, Any], with_country: bool = False) -> str:
    """A place as the caller is asked about it, and as the model passes it back: "Name, State" —
    or "Name, State, Country" when the options span countries."""
    parts = [_speakable(place.get("label")), _speakable(place.get("admin1_name"))]
    if with_country:
        parts.append(_speakable(place.get("country_code")))
    return ", ".join(part for part in parts if part)


def _qualified(places: list[dict[str, Any]], qualifiers: list[str]) -> list[dict[str, Any]]:
    """The suggest rows every qualifier names: as the state listed ("Newstead, Queensland"), the
    city a suburb sits in ("West End, Brisbane", the shape a provider's own area is said in) or the
    country ("Marina, Dubai, AE")."""
    return [
        row
        for row in places
        if all(
            _fold_name(q)
            in (
                _fold_name(row.get("admin1_name")),
                _fold_name(row.get("settlement_name")),
                _fold_name(row.get("country_code")),
            )
            for q in qualifiers
        )
    ]


def _covered_city_named(
    city: CoverageCity, country: CoverageCountry, name: str, qualifiers: list[str]
) -> bool:
    """Whether a covered city is the one the caller named: its name exactly (folded, accents too),
    and every qualifier its region, its country's code or its country's name ("London, England")."""
    if fold_place_name(city.name) != fold_place_name(name):
        return False
    allowed = {fold_place_name(country.code), fold_place_name(country.name)}
    if city.region is not None:
        allowed.add(fold_place_name(city.region))
    return all(fold_place_name(q) in allowed for q in qualifiers)


def _covered_city_option(city: CoverageCity, country: CoverageCountry | None = None) -> str:
    """A covered city as the caller is asked about it, and as the model passes it back: "Name,
    Region" — or "Name, Region, CODE" when the options span countries, the shape
    :meth:`HttpBackend._resolve_place_id` already reads back."""
    parts = [city.name, city.region, country.code if country is not None else None]
    return ", ".join(part for part in parts if part)


def _parse_search_envelope(body: Any) -> tuple[list[Any], SearchResults]:
    """Split a search answer into its rows and an (empty) :class:`SearchResults` carrying what the
    backend says it searched.

    The route answers with the shared list envelope plus search's own keys (verified on the wire)::

        {"items": [...], "pgs": 1, "cnt": 10, "radius_km": 10,
         "place": {"id": "geonames:…", "name": "Brisbane central business district",
                   "country_code": "AU", "admin1_name": "Queensland"}}

    ``cnt`` is the TOTAL across every page, ``radius_km`` the radius actually applied (the stated
    one, or whichever default the backend chose), and ``place`` the place it resolved — for a
    ``lat``/``lng`` search, the nearest one it knows. These are what the caller is told back, so
    they are read from here and never reconstructed from what was sent.

    **The place's ``id`` is never read.** It is a backend identifier (``geonames:…``) with no
    business crossing the vendor boundary, and it is not on ``IDENTIFIER_FIELDS`` to be
    substituted — so it is dropped here, at the parse, where nothing downstream can forward it
    (INV-003). Only the speakable name and region survive.

    A bare array (the shape before the envelope, and what some fakes still return) is rows with
    nothing said about them. A missing or wrong-typed key is left as ``None`` rather than guessed.
    Anything that is neither shape is unreadable, and a dict with no ``items`` at all is not an
    empty page — it raises, as every other unreadable answer does.
    """
    if isinstance(body, list):
        return body, SearchResults()
    if not isinstance(body, dict) or "items" not in body:
        raise BackendError("the booking system returned an unreadable answer")
    items = body["items"]
    # A null `items` is an empty page, not a missing answer — Go marshals a nil slice as null.
    rows = [] if items is None else items
    if not isinstance(rows, list):
        raise BackendError("the booking system returned an unreadable answer")

    total = body.get("cnt")
    radius = body.get("radius_km")
    raw_place = body.get("place")
    place: dict[str, Any] = raw_place if isinstance(raw_place, dict) else {}
    return rows, SearchResults(
        total=(
            total if isinstance(total, int) and not isinstance(total, bool) and total >= 0 else None
        ),
        radius_km=(
            float(radius)
            if isinstance(radius, (int, float)) and not isinstance(radius, bool) and radius > 0
            else None
        ),
        place_name=_speakable(place.get("name")),
        place_region=_speakable(place.get("admin1_name")),
        place_country=_country_code(place.get("country_code")),
    )


def _country_code(value: Any) -> str | None:
    """A two-letter country code off the wire, upper-cased, or ``None``."""
    code = _speakable(value)
    return code.upper() if code is not None and len(code) == 2 and code.isalpha() else None


def _parse_appointment_detail(
    appointment: Any, business: dict[str, Any], location: dict[str, Any]
) -> Booking:
    """The committed appointment (Go's ``AppointmentDetail``) as a :class:`Booking` (FR-019).

    The business and the zone come from the confirmation's own ``business`` / ``location`` blocks;
    the times are put in that zone. Only the fields the contract names are read: ``customer_id``
    and ``rescheduled_from_id`` are never copied anywhere (INV-003), and the latter is an
    appointment id, not a booking reference, so ``rescheduled_from_ref`` stays unset. Raises
    :class:`BackendError` for anything unreadable; the caller turns that into an unknown outcome.
    """
    if not isinstance(appointment, dict):
        raise BackendError("a confirmation's appointment is not an object")
    booking_ref = appointment.get("booking_ref")
    if not isinstance(booking_ref, str) or not booking_ref:
        raise BackendError("a confirmation's appointment has no booking reference")
    zone = _valid_zone(location.get("timezone"))
    location_id = location.get("id")
    business_id = business.get("id")
    if zone is None or not isinstance(location_id, str) or not location_id:
        raise BackendError("a confirmation names no usable location")
    if not isinstance(business_id, str) or not business_id:
        raise BackendError("a confirmation names no business")
    try:
        status = BookingStatus(int(appointment.get("status")))  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise BackendError("a confirmation's appointment has an unknown status") from exc

    lines = [line for line in (appointment.get("services") or []) if isinstance(line, dict)]
    names = [
        str(line["service_name"])
        for line in lines
        if isinstance(line.get("service_name"), str) and line["service_name"]
    ]
    staff = lines[0].get("staff") if lines else None
    staff_name = staff.get("name") if isinstance(staff, dict) else None
    appointment_id = appointment.get("id")
    local = ZoneInfo(zone)
    return Booking(
        booking_ref=booking_ref,
        business_id=business_id,
        business_name=_speakable(business.get("name")),
        location_id=location_id,
        timezone=zone,
        service=" + ".join(names),
        staff_name=staff_name if isinstance(staff_name, str) else "",
        start_at=_parse_datetime(appointment.get("start_at"), "start_at").astimezone(local),
        end_at=_parse_datetime(appointment.get("end_at"), "end_at").astimezone(local),
        status=status,
        appointment_id=appointment_id
        if isinstance(appointment_id, str) and appointment_id
        else None,
    )


def _parse_waitlist_entry(
    entry: Any, business: dict[str, Any], location: dict[str, Any]
) -> WaitlistEntry:
    """The waitlist entry a confirm made (Go's ``waitlistEntryResponse``) as a contract record.

    Go's entry carries a local ``date`` and ``"HH:MM"`` timeslots; the window is read in the
    location's zone. It carries service ids, never names (``waitlistServiceResponse``), so
    ``service`` is left empty rather than guessed: the graph's ``confirm`` fills it from the hold's
    own line, the service the caller said yes to, without a second request.
    """
    if not isinstance(entry, dict):
        raise BackendError("a confirmation's waitlist entry is not an object")
    entry_id = entry.get("id")
    business_id = business.get("id")
    zone = _valid_zone(location.get("timezone"))
    if not isinstance(entry_id, str) or not entry_id:
        raise BackendError("a confirmation's waitlist entry has no identity")
    if zone is None or not isinstance(business_id, str) or not business_id:
        raise BackendError("a confirmation names no usable business and location")
    try:
        day = date.fromisoformat(str(entry.get("date")))
        slots = [s for s in (entry.get("timeslots") or []) if isinstance(s, dict)]
        starts = min(datetime.strptime(str(s["from"]), "%H:%M").time() for s in slots)
        ends = max(datetime.strptime(str(s["to"]), "%H:%M").time() for s in slots)
        status = WaitlistStatus(int(entry.get("status")))  # type: ignore[arg-type]
    except (KeyError, TypeError, ValueError) as exc:
        raise BackendError("a confirmation's waitlist entry is unreadable") from exc
    local = ZoneInfo(zone)
    return WaitlistEntry(
        waitlist_entry_id=entry_id,
        business_id=business_id,
        timezone=zone,
        service="",
        preferred_from=datetime.combine(day, starts, tzinfo=local),
        preferred_until=datetime.combine(day, ends, tzinfo=local),
        status=status,
    )


def _parse_confirmation(body: Any) -> Booking | WaitlistEntry:
    """Go's ``HoldConfirmation`` as the record the caller is told about (FR-019)."""
    if not isinstance(body, dict):
        raise BackendError("a confirmation is not an object")
    business = body.get("business")
    location = body.get("location")
    business = business if isinstance(business, dict) else {}
    location = location if isinstance(location, dict) else {}
    if body.get("appointment") is not None:
        return _parse_appointment_detail(body["appointment"], business, location)
    if body.get("waitlist_entry") is not None:
        return _parse_waitlist_entry(body["waitlist_entry"], business, location)
    raise BackendError("a confirmation carries neither an appointment nor a waitlist entry")


def _profile_given_name(body: dict[str, Any]) -> str | None:
    """The first word of the profile's first name, else of its display name, else ``None``."""
    for field in ("first_name", "display_name"):
        value = body.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip().split()[0]
    return None


def _profile_timezone(body: dict[str, Any]) -> str | None:
    """The profile's timezone when it is a well-formed IANA name, else ``None``."""
    value = body.get("timezone")
    if not isinstance(value, str) or not value.strip():
        return None
    candidate = value.strip()
    try:
        ZoneInfo(candidate)
    except (ZoneInfoNotFoundError, ValueError):
        logger.warning("caller profile carries an unusable timezone; ignoring it")
        return None
    return candidate


class HttpBackend:
    """The real ``BookingBackend``, over HTTP to ``squoot_be``.

    One instance per process (FR-016) — ``api._build_backend`` builds it, ``lifespan`` stashes it
    on ``app.state`` and every tool call reads it from there. It holds one transport, which holds
    one session.
    """

    # Class-level so an instance built without ``__init__`` (several suites construct one with
    # ``__new__`` and swap ``_get``) still searches with the documented default.
    _default_search_radius_km: float = DEFAULT_SEARCH_RADIUS_KM
    # Same reason: the taxonomy cache must exist on an instance built without ``__init__``.
    _taxonomy: Taxonomy | None = None
    _taxonomy_read_at: float = 0.0
    _taxonomy_ttl_seconds: float = 3600.0
    # The coverage cache, keyed by country code (``None`` = the country list): when each entry was
    # read, and what it said. Only ever REBOUND on an instance, never mutated in place, so this
    # class-level empty dict is never shared state.
    _coverage: dict[str | None, tuple[float, list[CoverageCountry] | list[CoverageCity]]] = {}
    _coverage_ttl_seconds: float = 600.0
    _clock: Any = staticmethod(time.monotonic)
    # The wall clock `my_bookings` dates its window from; injectable so "today" is testable.
    _now: Any = staticmethod(lambda: datetime.now(UTC))
    # Same reason: an instance built without ``__init__`` still writes with the documented bound.
    _write_timeout: float = DEFAULT_WRITE_TIMEOUT_SECONDS

    def __init__(
        self,
        *,
        base_url: str,
        transport: Any = None,
        recorder: Any = None,
        session_factory: Any = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,  # noqa: ASYNC109
        write_timeout: float = DEFAULT_WRITE_TIMEOUT_SECONDS,  # noqa: ASYNC109
        record_response_body: bool = False,
        default_search_radius_km: float = DEFAULT_SEARCH_RADIUS_KM,
        taxonomy_ttl_seconds: float = 3600.0,
        coverage_ttl_seconds: float = 600.0,
        clock: Any = None,
        now: Any = None,
        keepalive_seconds: float = DEFAULT_KEEPALIVE_SECONDS,
    ) -> None:
        if not base_url:
            raise ValueError("HttpBackend requires a base_url")
        self._base_url = base_url.rstrip("/")
        self._transport: Any = (
            transport
            if transport is not None
            else HttpxTransport(session_factory, keepalive_seconds=keepalive_seconds)
        )
        self._recorder = recorder
        self._timeout = timeout
        self._write_timeout = write_timeout
        # FR-023a's escape hatch, for the positive control ONLY. Never enabled in a deployed
        # configuration: a successful response body is caller data.
        self._record_response_body = record_response_body
        # How far a search around the caller's own position reaches when they state no distance
        # (``settings.search_default_radius_km``). Held to the backend's accepted range here too,
        # so a direct construction with a bad value degrades exactly as the setting does.
        self._default_search_radius_km = (
            stated_radius_km(default_search_radius_km) or DEFAULT_SEARCH_RADIUS_KM
        )
        self._taxonomy_ttl_seconds = taxonomy_ttl_seconds
        self._coverage_ttl_seconds = coverage_ttl_seconds
        if clock is not None:
            self._clock = clock
        if now is not None:
            self._now = now

    # --- the one request path ----------------------------------------------------

    def _url(self, path: str) -> str:
        return f"{self._base_url}{path}"

    def _emit(self, record: BackendCallRecord) -> None:
        if self._recorder is not None:
            self._recorder.record(record)

    async def _get(
        self,
        tool: str,
        path: str,
        principal: Principal,
        *,
        envelope: bool = False,
        timeout: float | None = None,  # noqa: ASYNC109
        **params: Any,
    ) -> Any:
        """One backend GET, recorded exactly once whatever happens to it.

        The outcome taxonomy is deliberate (FR-011/FR-012/FR-014): an authorization refusal, an
        unreachable backend and an unparseable body are three different outcomes a caller
        experiences differently, and none of them is an empty result.

        ``envelope=True`` returns the parsed body whole instead of unwrapping a list envelope to
        its ``items``. Search needs it: the envelope is where the backend says what it actually
        searched (``cnt``, ``radius_km``, ``place``), and unwrapping would throw that away. Every
        other caller wants the rows and keeps the default. Keyword-only and consumed here, so it is
        never sent as a query parameter. ``timeout`` is the same: ``None`` is the configured caller
        bound, and only a read nobody waits on (:meth:`warm_coverage`) passes a longer one.
        """
        parsed = await self._send(
            "GET",
            tool,
            path,
            principal,
            timeout=self._timeout if timeout is None else timeout,
            params={k: v for k, v in params.items() if v is not None},
        )
        return parsed if envelope else _unwrap_list_envelope(parsed)

    def _require_credential(self, principal: Principal) -> None:
        """FR-002: a write is made on the caller's behalf, so with no credential it is not made.

        Raised before any request exists: nothing is sent, so there is nothing to record.
        """
        if not principal.access_token:
            raise BackendError(
                "that needs the caller signed in, and no sign-in came with this request; "
                "it was not attempted"
            )

    async def _post(
        self,
        tool: str,
        path: str,
        principal: Principal,
        body: Any,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> Any:
        """One backend POST with a JSON body, on the caller's own credential (FR-002, FR-003).

        The write bound applies (NFR-001), and the call record names the tool and the outcome and
        nothing of the request or response body (INV-010). An empty success body returns ``None``.
        """
        self._require_credential(principal)
        return await self._send(
            "POST",
            tool,
            path,
            principal,
            timeout=self._write_timeout,
            body=body,
            extra_headers=extra_headers,
            write=True,
        )

    async def _delete(
        self,
        tool: str,
        path: str,
        principal: Principal,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> Any:
        """One backend DELETE, under the same rules as :meth:`_post`."""
        self._require_credential(principal)
        return await self._send(
            "DELETE",
            tool,
            path,
            principal,
            timeout=self._write_timeout,
            extra_headers=extra_headers,
            write=True,
        )

    async def _send(
        self,
        method: str,
        tool: str,
        path: str,
        principal: Principal,
        *,
        timeout: float,  # noqa: ASYNC109
        params: dict[str, Any] | None = None,
        body: Any = None,
        extra_headers: dict[str, str] | None = None,
        write: bool = False,
    ) -> Any:
        """The one request path every GET, POST and DELETE shares: one request, one record.

        A write differs from a read in three ways only. A 401/403 that carries a backend ``code``
        is raised WITH that code instead of the generic refusal (a refusal the caller can act on,
        like an incomplete profile, would otherwise be swallowed). An error body's code is kept on
        the exception. And an empty success body is ``None`` rather than unreadable.
        """
        # FR-003: the caller's token, and the concierge actor, ride every request made on their
        # behalf.
        headers = _caller_headers(principal, extra_headers)

        # httpx.TimeoutException does NOT subclass the builtin TimeoutError (verified directly;
        # T-2a's confirmed defect). Catching only TimeoutError let every production timeout from
        # the real HttpxTransport fall through to `except Exception` below and be recorded as
        # "unreachable", collapsing two outcomes FR-011/FR-012 require stay distinguishable.
        # httpx is imported lazily here, matching HttpxTransport above, which treats it as
        # substitutable rather than a hard module-level dependency of this file.
        try:
            import httpx

            timeout_exceptions: tuple[type[Exception], ...] = (
                TimeoutError,
                httpx.TimeoutException,
            )
        except ImportError:
            timeout_exceptions = (TimeoutError,)

        # `params` and `json` are passed only when they exist, so a GET is the exact call it has
        # always been (a transport double written before bodies existed has no `json` parameter).
        request_kwargs: dict[str, Any] = {"headers": headers, "timeout": timeout}
        if params is not None:
            request_kwargs["params"] = params
        if body is not None:
            request_kwargs["json"] = body
        try:
            if write:
                # NFR-001/NFR-002: a write's bound is enforced HERE, around the transport call,
                # not left to the transport's own timeout (which a substituted transport, or a
                # server that accepts the connection and then says nothing, never trips).
                async with asyncio.timeout(timeout):
                    status, response_body = await self._transport.request(
                        method, self._url(path), **request_kwargs
                    )
            else:
                status, response_body = await self._transport.request(
                    method, self._url(path), **request_kwargs
                )
        except timeout_exceptions as exc:
            self._emit(BackendCallRecord(tool, "timeout", f"backend timed out: {exc}"))
            raise _NoAnswer(
                "the booking system did not answer in time; try again in a moment"
            ) from exc
        except Exception as exc:
            self._emit(BackendCallRecord(tool, "unreachable", f"backend unreachable: {exc}"))
            raise _NoAnswer(
                "the booking system could not be reached; try again in a moment"
            ) from exc

        if status in (401, 403):
            self._emit(BackendCallRecord(tool, "refused", f"backend refused with {status}"))
            code = _error_code(response_body)
            if write and code:
                raise BackendStatusError(status, _error_detail(response_body), code=code)
            if code in REFUSALS:
                # A read has no hold route to translate its code, so a code the contract names is
                # translated here: an Incomplete account's 403 says "finish your profile" (FR-031),
                # never "not available". Our sentence, never the backend's text (INV-007).
                raise refusal(code)
            raise BackendError(
                "the booking system refused that request for this caller; it is not available"
            )
        if status >= 400:
            self._emit(BackendCallRecord(tool, "error", f"backend returned {status}"))
            raise BackendStatusError(
                status,
                _error_detail(response_body),
                code=_error_code(response_body) if write else "",
            )

        if write and not response_body.strip():
            self._emit(BackendCallRecord(tool, "ok", ""))
            return None

        try:
            parsed = json.loads(response_body)
        except (ValueError, TypeError) as exc:
            self._emit(
                BackendCallRecord(tool, "unparseable", f"backend response was not JSON: {exc}")
            )
            raise _Unreadable("the booking system returned an unreadable answer") from exc

        # FR-023a: the outcome, never the body — except under the positive control, whose whole
        # purpose is to prove this assertion can fail.
        if self._record_response_body:
            self._emit(BackendCallRecord(tool, f"ok:{json.dumps(parsed)}", ""))
        else:
            self._emit(BackendCallRecord(tool, "ok", ""))
        return parsed

    # --- Tier 0 reads ------------------------------------------------------------

    async def my_bookings(
        self,
        principal: Principal,
        include_past: bool = False,
        *,
        caller_timezone: str | None = None,
    ) -> list[Booking]:
        """The caller's own bookings, as the backend reports them (FR-001).

        ``include_past=False`` asks for UPCOMING ones: everything from the start of the caller's
        own day. Go reads ``from=`` as midnight UTC, so the request always asks from UTC's date
        minus a day, which is before local midnight in every zone, and a booking that ENDED by the
        caller's own midnight is then dropped here. That zone is ``caller_timezone``, which the
        caller of this method supplies (the tool layer already resolves it — the device's first, then
        the profile — for dates; this client does not spend a second request re-reading the
        profile). Without one nothing is dropped: the list may then include yesterday evening,
        which is harmless, where a window that starts late would silently hide a booking today.
        ``include_past=True`` asks for the last 365 days, which is what "book again" needs: what
        the caller had before, and where.

        Each row's ``location_id`` and ``timezone`` come from the row itself when the backend sends
        them. When it does not, the zone is read off the business's own marketplace profile, once
        per business — and a booking whose zone cannot be established is DROPPED with a log line,
        never given a guessed one: a booking read in the wrong zone is the wrong time, and the old
        hardcoded fallback did exactly that. A row whose profile names a different location than
        the row's own is treated the same way (the marketplace answers for one location per
        business, so its zone is not evidence about another).

        Scoping is the backend's (A-1): it authorizes against the token's subject, and this client
        never sends a user identifier of its own. An empty list is an empty answer, distinct from
        every failure above, which raises.
        """
        start = self._bookings_window_start(include_past)
        window: dict[str, Any] = {"from": start.isoformat()}
        rows = await self._get("my_bookings", MY_APPOINTMENTS_PATH, principal, **window)
        if not isinstance(rows, list):
            raise BackendError("the booking system returned an unreadable answer")
        if not include_past:
            # Go's upcoming window returns every status (it filters by ``from`` only): a booking
            # the business cancelled is kept, as cancelled (golden CR-08). The original a
            # reschedule replaced is the move, not a cancellation: left out. Its id is read here
            # to match and never copied anywhere (INV-003).
            replaced = {
                row.get("rescheduled_from_id")
                for row in rows
                if isinstance(row, dict) and row.get("rescheduled_from_id")
            }
            rows = [
                row
                for row in rows
                if not (
                    isinstance(row, dict)
                    and row.get("id") in replaced
                    and row.get("status") == int(BookingStatus.CANCELLED)
                )
            ]
        parsed = [_parse_booking_row(row) for row in rows]
        unknown = sum(1 for b in parsed if b.status is BookingStatus.UNKNOWN)
        if unknown:
            # A status Go added after this client is kept as unknown, never the whole list's
            # failure (one refunded booking once hid all of them). A count only (INV-003).
            logger.warning(
                "%d booking(s) have a status this client does not know; kept as unknown", unknown
            )
        midnight = None if include_past else self._callers_midnight(caller_timezone)
        if midnight is not None:
            parsed = [b for b in parsed if b.end_at > midnight]

        # One profile read per business that needs one, concurrently; a row that carries its own
        # zone never costs a request.
        needing = sorted({b.business_id for b in parsed if b.timezone is None and b.business_id})
        profiles = await asyncio.gather(
            *(
                self._get(
                    "my_bookings",
                    MARKETPLACE_PROFILE_PATH.format(business_id=business_id),
                    principal,
                )
                for business_id in needing
            ),
            return_exceptions=True,
        )
        zones: dict[str, tuple[str, str]] = {}
        for business_id, profile in zip(needing, profiles, strict=True):
            if isinstance(profile, BaseException):
                continue
            try:
                zones[business_id] = _parse_profile_location(profile)
            except BackendError:
                continue

        bookings: list[Booking] = []
        for b in parsed:
            location_id, zone = b.location_id, b.timezone
            if zone is None:
                resolved = zones.get(b.business_id)
                if resolved is None or (location_id is not None and location_id != resolved[0]):
                    # No identifier in the log line (INV-003).
                    logger.warning("a booking was left out: its time zone could not be established")
                    continue
                location_id, zone = resolved[0], resolved[1]
            bookings.append(
                Booking(
                    booking_ref=b.booking_ref,
                    business_id=b.business_id,
                    business_name=b.business_name,
                    location_id=location_id or "",
                    location_name=b.location_name,
                    timezone=zone,
                    service=b.service,
                    staff_name=b.staff_name,
                    start_at=b.start_at,
                    end_at=b.end_at,
                    status=b.status,
                    appointment_id=b.appointment_id,
                    service_ids=list(b.service_ids),
                )
            )
        return bookings

    def _bookings_window_start(self, include_past: bool) -> date:
        """The ``from=`` date of the window: UTC's date minus a day (upcoming), or 365 days before
        that (history).

        Go reads the date as MIDNIGHT UTC (``time.Parse("2006-01-02")``) and keeps ``start_at >=``
        it, so the caller's own date is wrong both ways: east of UTC it starts hours AFTER the
        caller's midnight and hides this morning, west of UTC it starts before and lets yesterday
        evening in. A day before UTC's date is before local midnight in every zone; what it lets
        in too early is trimmed by :meth:`_callers_midnight`.
        """
        now: datetime = self._now()
        today: date = (now.astimezone(UTC) - timedelta(days=1)).date()
        return today - timedelta(days=365) if include_past else today

    def _callers_midnight(self, caller_timezone: str | None) -> datetime | None:
        """The start of the caller's own today, or ``None`` with no valid zone to read it in."""
        zone = _valid_zone(caller_timezone)
        if zone is None:
            return None
        local: datetime = self._now().astimezone(ZoneInfo(zone))
        return local.replace(hour=0, minute=0, second=0, microsecond=0)

    async def caller_profile(self, principal: Principal) -> CallerProfile:
        """The caller's given name and timezone, from ONE read of their own profile.

        The voice context needs both, and read them as two requests of the same route, one after
        the other, inside a budget the gateway waits 2 s on (brain-voice-warm-path FR-014). Each
        field is read by the rules :meth:`caller_given_name` and :meth:`caller_timezone` describe.

        Unlike those two, a failed read raises :class:`BackendError` rather than answering
        ``None``: the voice context records whether its read answered, failed or ran out of time
        (FR-025), and degrades either way.
        """
        body = await self._get("caller_profile", CALLER_PROFILE_PATH, principal)
        if not isinstance(body, dict):
            return CallerProfile()
        return CallerProfile(given_name=_profile_given_name(body), timezone=_profile_timezone(body))

    async def caller_given_name(self, principal: Principal) -> str | None:
        """The caller's given name from their own profile, or ``None`` when there is not one.

        Read for the greeting, and for nothing else. Only the FIRST word is returned, matching
        ``api/auth.py::_display_name``: "Radik Mustafin" is addressed as "Radik".

        ``None`` is an ordinary answer, not a failure — a profile with no first name, or a backend
        that will not serve this route, means the concierge greets without a name. The caller
        hears a slightly plainer hello; nothing else about the call changes. That is why this
        raises nothing of its own: a greeting must never be able to fail a session.

        Scoping is the backend's, as everywhere else here: the route resolves the caller from the
        token's subject and this client sends no identifier of its own.
        """
        try:
            return (await self.caller_profile(principal)).given_name
        except BackendError:
            return None

    async def caller_timezone(self, principal: Principal) -> str | None:
        """The caller's IANA timezone from their own profile, or ``None`` when there is not one.

        Read so the concierge knows WHAT DAY IT IS at the moment the call opens. Without it the
        agent is date-blind until it spends a tool call finding out, which is what produced the
        incident this method exists for: asked about "this Friday", the agent could not resolve a
        weekday to a date, guessed aloud ("if today is 15 September..."), and made the caller
        confirm the calendar for it.

        ``users.timezone`` is the same profile row the greeting name comes from, so a caller who
        has set one gets their own clock with no extra request and nothing client-asserted in the
        path. ``country_code`` is NOT used as a fallback here: a country is not a timezone (AU
        spans five), and silently picking one of them is precisely the guess this is meant to
        replace. An unknown zone is answered as unknown, and the caller (whose device zone the
        voice stage supplies) or UTC fills the gap upstream.

        ``None`` is an ordinary answer, not a failure — same contract as
        :meth:`caller_given_name`, and for the same reason: a courtesy must never be able to fail
        a session. Only a well-formed IANA name is returned; anything else reads as absent, since
        a bad zone would crash ``ZoneInfo`` downstream at the exact moment it is needed.
        """
        try:
            return (await self.caller_profile(principal)).timezone
        except BackendError:
            return None

    async def raw_my_bookings(
        self,
        principal: Principal,
        include_past: bool = False,
        *,
        caller_timezone: str | None = None,
    ) -> list[dict[str, Any]]:
        """The backend's own appointment rows, unparsed, for the same window ``my_bookings`` asks.

        The live tier's independent check: comparing parsed records against these proves the
        client agrees with the backend rather than with itself. Deliberately does no parsing at
        all, so a parser bug cannot hide here too. Nor any trimming: the window no longer depends on
        ``caller_timezone``, which stays for the same call shape as ``my_bookings``.
        """
        start = self._bookings_window_start(include_past)
        window: dict[str, Any] = {"from": start.isoformat()}
        rows = await self._get("my_bookings", MY_APPOINTMENTS_PATH, principal, **window)
        if not isinstance(rows, list):
            raise BackendError("the booking system returned an unreadable answer")
        return [row for row in rows if isinstance(row, dict)]

    # --- The caller's calendar (squoot-calendar FR-039, FR-040; Orkateq/squoot#1704) -------

    async def data_consent(self, principal: Principal, kind: DataConsentKind) -> bool:
        """Whether the caller has granted ``kind``, off ``GET /v1/me/data-consents`` — read on
        every call and never cached, as the route itself asks, so a consent withdrawn in the app
        holds from the very next question.

        Granted only when the kind's row says ``"granted": true``; a kind left out reads as never
        given. A body that is not the list raises: unknown is neither yes nor no.
        """
        rows = await self._get("data_consents", DATA_CONSENTS_PATH, principal)
        if not isinstance(rows, list):
            raise BackendError("the booking system returned an unreadable answer")
        for row in rows:
            if isinstance(row, dict) and row.get("kind") in (kind.wire_name, int(kind)):
                return row.get("granted") is True
        return False

    # --- The caller's stated preferences (concierge-agent-parity Phase 1b, D14) ---------

    async def concierge_preferences(self, principal: Principal) -> list[LearnedPreference]:
        """``GET /v1/me/concierge/preferences``: the caller's own, newest first. A row that cannot
        be read is left out with a count in the log; a body that is not the list raises."""
        rows = await self._get("my_preferences", CONCIERGE_PREFERENCES_PATH, principal)
        if not isinstance(rows, list):
            raise BackendError("the booking system returned an unreadable answer")
        parsed = [_preference_row(row) for row in rows]
        kept = [p for p in parsed if p is not None]
        if len(kept) != len(rows):
            logger.info("preferences: %d row(s) unreadable, left out", len(rows) - len(kept))
        return sorted(kept, key=lambda p: p.stated_at, reverse=True)

    async def save_concierge_preference(
        self,
        principal: Principal,
        kind: PreferenceKind,
        value: str,
        *,
        source_session: str | None = None,
    ) -> LearnedPreference:
        """``POST /v1/me/concierge/preferences``. Go answers the row (``201``, or ``200`` for the
        same kind and value already saved), so a save with no answer is sent once more: the
        retry can only answer the first one's row. ``preference_limit`` and
        ``invalid_preference`` are refusals the model acts on; anything else raises."""
        body: dict[str, Any] = {"kind": kind.wire_name, "value": value}
        if source_session:
            body["source_session"] = source_session
        answer: Any = None
        for attempt in (1, 2):
            try:
                answer = await self._post(
                    "remember_preference", CONCIERGE_PREFERENCES_PATH, principal, body
                )
                break
            except _NoAnswer:
                if attempt == 2:
                    raise
                logger.info("a preference save got no answer; retrying once")
            except BackendStatusError as exc:
                if exc.code == "preference_limit":
                    raise PreferenceLimitReached() from exc
                if exc.code == "invalid_preference":
                    raise PreferenceRefused(
                        "Not saved: that is not something that can be saved as a preference. "
                        "Tell the caller plainly.",
                        code="invalid_preference",
                    ) from exc
                raise
        saved = _preference_row(answer)
        if saved is None:
            raise BackendError("the booking system returned an unreadable answer")
        return saved

    async def delete_concierge_preference(self, principal: Principal, preference_id: str) -> None:
        """``DELETE /v1/me/concierge/preferences/{id}``. A ``404`` is a row already gone (or not
        the caller's), which leaves nothing of theirs to delete; a delete with no answer is sent
        once more."""
        path = f"{CONCIERGE_PREFERENCES_PATH}/{quote(preference_id, safe='')}"
        for attempt in (1, 2):
            try:
                await self._delete("forget_preference", path, principal)
                return
            except _NoAnswer:
                if attempt == 2:
                    raise
                logger.info("a preference delete got no answer; retrying once")
            except BackendStatusError as exc:
                if exc.status == 404:
                    return
                raise

    async def delete_concierge_preferences(self, principal: Principal) -> int:
        """``DELETE /v1/me/concierge/preferences``: every one of the caller's. Answers Go's count,
        ``0`` when it sends none. With no answer it is sent once more: deleting all twice deletes
        nothing more (the retry's count is what is left, likely ``0``)."""
        answer: Any = None
        for attempt in (1, 2):
            try:
                answer = await self._delete(
                    "forget_preference", CONCIERGE_PREFERENCES_PATH, principal
                )
                break
            except _NoAnswer:
                if attempt == 2:
                    raise
                logger.info("a delete of every preference got no answer; retrying once")
        deleted = answer.get("deleted") if isinstance(answer, dict) else None
        return deleted if isinstance(deleted, int) and not isinstance(deleted, bool) else 0

    async def calendar_window(
        self, principal: Principal, *, start: datetime, end: datetime, time_zone: str
    ) -> CalendarWindow:
        """The caller's window, ``GET /v1/me/calendar-items?from&to&time_zone``, and their calendars'
        names off ``GET /v1/me/calendars``, the two read at once.

        Only ever reached past the consent check in ``capabilities.my_calendar`` (INV-009). The
        window is the answer: a 404 is a backend that serves no calendar (its switch is off,
        INV-011) and any other failure raises. The calendar list is only for naming: when it
        fails the items are still returned, unnamed. A row that cannot be placed is left out
        with a count in the log, never the whole read's failure.
        """
        window: dict[str, Any] = {
            "from": _rfc3339(start),
            "to": _rfc3339(end),
            "time_zone": time_zone,
        }
        answers: tuple[Any, Any] = await asyncio.gather(
            self._get("my_calendar", CALENDAR_ITEMS_PATH, principal, **window),
            self._get("my_calendar", CALENDARS_PATH, principal),
            return_exceptions=True,
        )
        rows, calendars = answers
        if isinstance(rows, BackendStatusError) and rows.status == 404:
            raise CalendarUnavailable() from rows
        if isinstance(rows, BaseException):
            raise rows
        if not isinstance(rows, list):
            raise BackendError("the booking system returned an unreadable answer")
        entries = [entry for entry in map(_parse_calendar_entry, rows) if entry is not None]
        if len(entries) < len(rows):
            # A count only (INV-003).
            logger.warning(
                "%d calendar row(s) could not be read; left out", len(rows) - len(entries)
            )
        names: dict[str, str] = {}
        if isinstance(calendars, BaseException):
            logger.warning(
                "reading the caller's calendar list failed: %s", type(calendars).__name__
            )
        else:
            names = _parse_calendar_names(calendars)
        return CalendarWindow(entries=tuple(entries), calendar_names=names)

    async def calendar_window_page(
        self, principal: Principal, *, start: datetime, end: datetime, time_zone: str, page: int
    ) -> CalendarWindow:
        """One page of the caller's window, ``GET /v1/me/calendar-items?from&to&time_zone&page``,
        with the window's page count off Squoot's list envelope (``pgs``; ``0`` for an empty
        window, and ``1`` when the envelope does not say). ``page`` is 1-based and is sent only
        past the first, so page 1 is the very request ``my_calendar`` makes. Go's window route
        answers every row on one page today (``pgs`` 1, the parameter unread); the paging is the
        contract's, followed so a paged answer is never cut short (concierge-calendar-write
        FR-040). No calendar names: the match search reads the calendar list once, not per page.

        Only reached past the consent check in the capability layer. A 404 is
        :class:`CalendarUnavailable`; any other failure raises.
        """
        window: dict[str, Any] = {
            "from": _rfc3339(start),
            "to": _rfc3339(end),
            "time_zone": time_zone,
        }
        if page > 1:
            window["page"] = page
        try:
            body = await self._get(
                "find_calendar_items", CALENDAR_ITEMS_PATH, principal, envelope=True, **window
            )
        except BackendStatusError as exc:
            if exc.status == 404:
                raise CalendarUnavailable() from exc
            raise
        rows = body.get("items") if isinstance(body, dict) else body
        if not isinstance(rows, list):
            raise BackendError("the booking system returned an unreadable answer")
        pages = body.get("pgs") if isinstance(body, dict) else None
        if not isinstance(pages, int) or isinstance(pages, bool) or pages < 0:
            pages = 1 if rows else 0
        entries = [entry for entry in map(_parse_calendar_entry, rows) if entry is not None]
        if len(entries) < len(rows):
            logger.warning(
                "%d calendar row(s) could not be read; left out", len(rows) - len(entries)
            )
        return CalendarWindow(entries=tuple(entries), pages=pages)

    # --- The caller's own calendar items: unheld writes (concierge-calendar-write) -------

    async def calendars(self, principal: Principal) -> CalendarList:
        """The caller's calendars off ``GET /v1/me/calendars``, read whole: the envelope carries
        ``default_calendar_id`` beside the rows. Reached only past the consent check."""
        body = await self._get("calendars", CALENDARS_PATH, principal, envelope=True)
        return _parse_calendar_list(body)

    async def create_calendar_item(
        self, principal: Principal, calendar_id: str, item: CalendarItemDraft
    ) -> CalendarItemSaved:
        """``POST /v1/me/calendars/{id}/items`` on the caller's own bearer, the body carrying only
        what the draft states. Go answers the item (``201``, or ``200`` for a ``uid`` it already
        holds); its ``id`` is the new item's.

        A create with no answer is sent once more, the same body — the same ``uid`` — to the same
        calendar (FR-028), so Go answers the item the first attempt made rather than making a
        second (FR-029, ``items_repository.go`` dedupes per calendar by ``uid``). A second silence,
        or a 2xx whose body cannot be read, is :class:`CalendarWriteOutcomeUnknown` (FR-030): the
        item may exist. Any answered refusal is the backend's answer and is not retried.
        """
        path = f"{CALENDARS_PATH}/{quote(calendar_id, safe='')}/items"
        body = _calendar_item_body(item)
        answer: Any = None
        for attempt in (1, 2):
            try:
                answer = await self._post("add_calendar_item", path, principal, body)
                break
            except _NoAnswer as exc:
                if attempt == 2:
                    raise CalendarWriteOutcomeUnknown() from exc
                logger.info("a calendar create got no answer; retrying once with the same uid")
            except _Unreadable as exc:
                raise CalendarWriteOutcomeUnknown() from exc
        # A yes in a shape that cannot be read: Go acted, so the item may well exist.
        item_id = answer.get("id") or answer.get("item_id") if isinstance(answer, dict) else None
        if not isinstance(answer, dict) or not isinstance(item_id, str) or not item_id:
            raise CalendarWriteOutcomeUnknown()
        saved_in = answer.get("calendar_id")
        return CalendarItemSaved(
            item_id=item_id,
            calendar_id=saved_in if isinstance(saved_in, str) and saved_in else calendar_id,
        )

    def _calendar_item_path(self, calendar_id: str, item_id: str) -> str:
        return f"{CALENDARS_PATH}/{quote(calendar_id, safe='')}/items/{quote(item_id, safe='')}"

    async def _send_item(
        self,
        method: str,
        tool: str,
        path: str,
        principal: Principal,
        *,
        params: dict[str, str] | None = None,
        body: Any = None,
        if_match: str | None = None,
    ) -> tuple[int, bytes, str | None]:
        """One request on a single calendar item, answered with its status, body and ``ETag``.

        The item routes need what :meth:`_send` does not keep — the answer's ``ETag`` (the version
        a change names, FR-046) and every refusal's status and words (FR-033) — so this is their
        own path, under the same rules: the caller's bearer, the write bound on a write, one call
        record naming only the tool and the outcome (INV-010). No answer is :class:`_NoAnswer`.
        """
        self._require_credential(principal)
        headers = _caller_headers(principal)
        if if_match is not None:
            headers["If-Match"] = if_match
        timeout = self._write_timeout if method != "GET" else self._timeout
        kwargs: dict[str, Any] = {"headers": headers, "timeout": timeout}
        if params:
            kwargs["params"] = params
        if body is not None:
            kwargs["json"] = body
        try:
            import httpx

            timeouts: tuple[type[Exception], ...] = (TimeoutError, httpx.TimeoutException)
        except ImportError:
            timeouts = (TimeoutError,)
        url = self._url(path)
        with_headers = getattr(self._transport, "request_with_headers", None)
        try:
            async with asyncio.timeout(timeout):
                if with_headers is not None:
                    status, answer, answered = await with_headers(method, url, **kwargs)
                else:
                    status, answer = await self._transport.request(method, url, **kwargs)
                    answered = {}
        except timeouts as exc:
            self._emit(BackendCallRecord(tool, "timeout", f"backend timed out: {exc}"))
            raise _NoAnswer(
                "the booking system did not answer in time; try again in a moment"
            ) from exc
        except Exception as exc:
            self._emit(BackendCallRecord(tool, "unreachable", f"backend unreachable: {exc}"))
            raise _NoAnswer(
                "the booking system could not be reached; try again in a moment"
            ) from exc
        if status >= 400:
            self._emit(BackendCallRecord(tool, "refused", f"backend refused with {status}"))
        else:
            self._emit(BackendCallRecord(tool, "ok", ""))
        etag = answered.get("etag")
        return status, answer, etag if etag else None

    async def calendar_item(
        self,
        principal: Principal,
        calendar_id: str,
        item_id: str,
        *,
        recurrence_id: str | None = None,
    ) -> CalendarItemRead:
        """``GET /v1/me/calendars/{id}/items/{item_id}`` (``?recurrence_id=`` for one occurrence,
        which Go answers as the window shows it, with the SERIES' version as its ETag). A refusal
        is :class:`CalendarChangeRefused` with its reason, a silence or an unreadable answer
        ``unreadable``: nothing is changed either way."""
        params = {"recurrence_id": recurrence_id} if recurrence_id else None
        try:
            status, answer, etag = await self._send_item(
                "GET",
                "change_calendar_item",
                self._calendar_item_path(calendar_id, item_id),
                principal,
                params=params,
            )
        except _NoAnswer as exc:
            raise CalendarChangeRefused("unreadable") from exc
        if status >= 400:
            raise _calendar_change_refusal(status, answer)
        try:
            parsed = json.loads(answer)
        except (ValueError, TypeError) as exc:
            raise CalendarChangeRefused("unreadable") from exc
        return _parse_calendar_item_read(parsed, etag)

    async def update_calendar_item(
        self,
        principal: Principal,
        calendar_id: str,
        item_id: str,
        change: CalendarItemChange,
        *,
        etag: str | None,
        recurrence_id: str | None = None,
        following: bool = False,
        retry_on_silence: bool = True,
    ) -> None:
        """``PATCH /v1/me/calendars/{id}/items/{item_id}`` with ``If-Match: <etag>`` (FR-046) and
        only the change's keys (FR-011). The scope is the query, exactly as named (FR-038, Go's
        ``occurrenceOf``): ``recurrence_id=<id>`` is that occurrence, ``&range=following`` that
        one and the later ones, neither the series.

        ``412`` is :class:`CalendarItemStale`; every other refusal :class:`CalendarChangeRefused`
        and is not retried (FR-033). A silence is sent once more, unchanged, when
        ``retry_on_silence`` (FR-028); a second silence is :class:`CalendarWriteOutcomeUnknown`, and
        so is a 412 on that retry: the first attempt may have landed and moved the version itself.
        """
        params: dict[str, str] = {}
        if recurrence_id:
            params["recurrence_id"] = recurrence_id
            if following:
                params["range"] = "following"
        path = self._calendar_item_path(calendar_id, item_id)
        body = _calendar_change_body(change)
        attempts = (1, 2) if retry_on_silence else (1,)
        for attempt in attempts:
            try:
                status, answer, _ = await self._send_item(
                    "PATCH",
                    "change_calendar_item",
                    path,
                    principal,
                    params=params,
                    body=body,
                    if_match=etag,
                )
            except _NoAnswer as exc:
                if attempt == attempts[-1]:
                    raise CalendarWriteOutcomeUnknown() from exc
                logger.info("a calendar change got no answer; retrying once with the same version")
                continue
            if status >= 400:
                refused = _calendar_change_refusal(status, answer)
                if attempt > 1 and isinstance(refused, CalendarItemStale):
                    raise CalendarWriteOutcomeUnknown()
                raise refused
            return

    async def delete_calendar_item(
        self,
        principal: Principal,
        calendar_id: str,
        item_id: str,
        *,
        etag: str | None,
        recurrence_id: str | None = None,
        following: bool = False,
        retry_on_silence: bool = True,
    ) -> None:
        """``DELETE /v1/me/calendars/{id}/items/{item_id}`` with ``If-Match: <etag>`` (FR-046). The
        scope is the query, exactly as named (FR-038, Go's ``occurrenceOf``): ``recurrence_id=<id>``
        is that occurrence, ``&range=following`` that one and the later ones; neither is the whole
        item — so a caller must pass ``recurrence_id`` for anything less (INV-003).

        ``412`` is :class:`CalendarItemStale`; every other refusal :class:`CalendarChangeRefused`
        and is not retried (FR-033). A silence is sent once more, unchanged, when
        ``retry_on_silence`` (FR-028). That retry finding the item gone (404) or the occurrence
        gone is the first attempt having landed: deleted (FR-047). A 412 on the retry is the first
        attempt having moved the series' version (an occurrence delete): the occurrence is read,
        and gone is deleted, still there is :class:`CalendarWriteOutcomeUnknown` — as is a second
        silence.
        """
        tool = "remove_calendar_item"
        params: dict[str, str] = {}
        if recurrence_id:
            params["recurrence_id"] = recurrence_id
            if following:
                params["range"] = "following"
        path = self._calendar_item_path(calendar_id, item_id)
        attempts = (1, 2) if retry_on_silence else (1,)
        for attempt in attempts:
            try:
                status, answer, _ = await self._send_item(
                    "DELETE", tool, path, principal, params=params, if_match=etag
                )
            except _NoAnswer as exc:
                if attempt == attempts[-1]:
                    raise CalendarWriteOutcomeUnknown() from exc
                logger.info("a calendar delete got no answer; retrying once with the same version")
                continue
            if status < 400:
                return
            refused = _calendar_change_refusal(status, answer)
            if attempt == 1:
                raise refused
            # The retry of a delete that got no answer: what it finds says whether that landed.
            if status == 404 or (
                isinstance(refused, CalendarChangeRefused) and refused.reason == "occurrence_gone"
            ):
                return
            if isinstance(refused, CalendarItemStale):
                try:
                    await self.calendar_item(
                        principal, calendar_id, item_id, recurrence_id=recurrence_id
                    )
                except CalendarChangeRefused as gone:
                    if gone.reason in ("item_gone", "occurrence_gone"):
                        return
                raise CalendarWriteOutcomeUnknown()
            raise refused

    # --- Wired by T-3b -------------------------------------------------------------

    async def search_providers(
        self,
        principal: Principal,
        query: str,
        category: str | None,
        near: tuple[float, float] | None = None,
        radius_km: float | None = None,
        area: str | None = None,
        accuracy_m: float | None = None,
        caller_position: tuple[float, float] | None = None,
        window: SearchWindow | None = None,
        country: str | None = None,
    ) -> SearchResults:
        """Providers for WHERE + WHAT + WHO, enriched with each one's real location/timezone, plus
        what the backend says it searched (T-3b, FR-001).

        ``GET /v1/search/businesses`` carries no ``location_id``/``timezone`` (module docstring);
        each returned row is enriched with a second call to ``MARKETPLACE_PROFILE_PATH``.

        **WHAT is a category NAME the model picked off the preset taxonomy** (``list_categories``),
        resolved here to the id the route filters on: a business category → ``category_id`` (the
        backend rolls a parent up over its children), else a treatment → ``treatment_type_id``. A
        name in neither list raises with the valid options and a pointer at ``list_categories``,
        BEFORE anything is searched — it is never quietly rounded to the nearest category, which
        would search the wrong thing and report it as the right one.

        **WHERE is one origin, never two** — the route 422s on a combination:

        * ``area`` (a place the caller NAMED) → the place is looked up with ``/v1/search/suggest``
          (a prefix match, scoped to the country the caller is in, else their profile's) and
          searched by ``place_id``, because ``place=<text>`` resolves to the most populous match
          WORLDWIDE and a suburb name is rarely unique. Only if suggest finds no place does it fall
          back to ``place=<area>``, the backend's own resolver. ``radius_km`` is sent only when the
          caller stated one; otherwise the place's own default applies (a suburb is narrower than a
          city). The caller's position is deliberately NOT sent: they asked about somewhere else.
          It only breaks a tie between places sharing the name (``caller_position``, see
          :meth:`_resolve_place_id`). A name that is no place in the caller's own country but is a
          city Squoot covers elsewhere ("London" asked from Brisbane) is searched there.
        * ``area`` with ``country`` (a country the caller NAMED) → the place is looked for in that
          country only (:meth:`_resolve_place_in_country`): a covered city by that name is
          searched by its own ``place_id`` with no suggest call, anything else is suggested with
          ``region=<that country's code>``. Never the caller's own country and never the
          worldwide ``place=`` resolver. A country off the coverage list is refused, naming the
          covered ones, and nothing is searched; a ``country`` with no ``area`` is refused too.
        * else ``near`` (the caller's own position) → ``lat``/``lng``, ``sort=distance``, and a
          radius of what the caller STATED, else the larger of the configured default and the
          fix's own ``accuracy_m`` — a search tighter than the position is accurate would exclude
          the caller's own street.
        * else no origin at all — a name-only (or unbounded) search, as it always was. The tool
          refuses a CATEGORY search with no origin before it gets here.

        **WHEN is ``window``** → ``date`` (and ``from_time``/``to_time`` together, ``HH:MM``),
        which the route reads in each venue's own local time and uses to DROP every venue where
        nobody is free in it. Its check is "anyone at that location has a free half-hour", not
        "someone who does this treatment has room for it" (``squoot_be``
        ``internal/search/availability``), so a hit is a venue worth asking, never a bookable time.

        **A range of days is one search per day** (:meth:`_search_each_day`): the route takes one
        ``date``, so "next week" is up to seven searches with the same WHERE/WHAT/WHO, merged here
        into one shortlist ordered by the earliest day someone is free, each business once, with
        that day kept (``SearchResults.first_free``). The place, the category and the enrichment
        are resolved once for the whole range, not once a day.

        **``q`` MATCHES THE BUSINESS NAME, NOT A PLACE** (``internal/search/repository.go``'s only
        text predicate is ``b.name ILIKE $2``). A place goes in ``area``, a kind of business in
        ``category``; ``query`` is for a business the caller NAMED.

        **An unrecognised place is not an empty place.** The backend answers an unknown ``place``
        with 422 ``place not recognized``; that is raised as :class:`PlaceNotRecognized`, so the
        caller hears "I couldn't find a place called that", never "nothing there" and never "the
        system is down".

        ``near`` is the caller's own approximate position, client-asserted and unsigned — a search
        hint only, never an authorization input.

        Every search asks for ``SEARCH_PAGE_SIZE`` rows, and the result carries the envelope's
        total, radius and resolved place (see :func:`_parse_search_envelope`), so "everything
        within 5 km" is reported as everything even though only a handful of rows are enriched.
        Rows are de-duplicated by business (the nearest location wins), then enriched concurrently
        in small batches until ``_SEARCH_ENRICH_LIMIT`` have succeeded or
        ``_SEARCH_ENRICH_ATTEMPTS`` have been tried — see :meth:`_enrich_rows`.
        """
        params: dict[str, Any] = {"page_size": SEARCH_PAGE_SIZE}
        if query:
            params["q"] = query
        if category is not None and category.strip():
            taxonomy = await self.taxonomy(principal)
            resolved = resolve_taxonomy_name(taxonomy, category)
            if resolved is None:
                raise unknown_category_refusal(taxonomy, category)
            kind, resolved_id = resolved
            params["category_id" if kind == "category" else "treatment_type_id"] = resolved_id

        radius = stated_radius_km(radius_km)
        place = area.strip() if isinstance(area, str) and area.strip() else None
        named_country = country.strip() if isinstance(country, str) and country.strip() else None
        if named_country is not None:
            if place is None:
                raise country_needs_a_city_refusal(named_country)
            params["place_id"] = await self._resolve_place_in_country(
                principal, place, named_country, caller_position
            )
            if radius is not None:
                params["radius_km"] = radius
        elif place is not None:
            place_id = await self._resolve_place_id(principal, place, caller_position)
            if place_id is not None:
                params["place_id"] = place_id
            else:
                params["place"] = place
            if radius is not None:
                params["radius_km"] = radius
        elif near is not None:
            lat, lng = near
            params["lat"] = lat
            params["lng"] = lng
            params["radius_km"] = radius if radius is not None else self._near_radius_km(accuracy_m)
            params["sort"] = "distance"
        if window is not None and window.is_range:
            rows, found, first_free = await self._search_each_day(principal, params, window, place)
        else:
            if window is not None:
                params.update(_window_params(window))
            rows, found = _parse_search_envelope(await self._search_once(principal, params, place))
            first_free = None
        attempted = await self._enrich_rows(principal, rows, found)
        if first_free is not None:
            found.first_free = {
                provider.business_id: first_free[provider.business_id]
                for provider in found
                if provider.business_id in first_free
            }

        # EVERY row failing is a different answer from "there is nothing there", and the caller
        # must not be told the second when the first is true. No rows attempted is a genuine
        # no-results (say so); rows that all failed to enrich is a failure (raise, so the agent
        # says it could not read the results rather than that the area has no salons).
        if attempted and not found:
            raise BackendError("the booking system returned results that could not be read")
        return found

    async def _search_once(
        self, principal: Principal, params: dict[str, Any], place: str | None
    ) -> Any:
        """One ``GET /v1/search/businesses``, with an unknown named place said for what it is."""
        try:
            return await self._get(
                "search_providers", SEARCH_BUSINESSES_PATH, principal, envelope=True, **params
            )
        except BackendStatusError as exc:
            if (
                place is not None
                and exc.status == 422
                and _PLACE_NOT_RECOGNIZED in exc.detail.casefold()
            ):
                raise PlaceNotRecognized(place) from exc
            raise

    async def _search_each_day(
        self,
        principal: Principal,
        params: dict[str, Any],
        window: SearchWindow,
        place: str | None,
    ) -> tuple[list[Any], SearchResults, dict[str, date]]:
        """A range of days searched one day at a time, merged into one list of rows.

        Each day is the same search (``params``) with that day's window, at most
        ``_RANGE_SEARCH_CONCURRENCY`` at once. The rows are merged in day order, the backend's own
        order kept within a day (nearest first, for a search around the caller), and a business
        already listed on an earlier day is dropped: each business appears once, at the earliest
        day someone is free there, which is returned beside the rows by ``business_id``.

        **One day failing fails the whole search.** A shortlist missing a day would say nobody was
        free on it, which nobody checked. The earliest day's error is raised, as a single-day search
        would have raised it.

        What the backend said it searched (radius, place) is the same every day; it is read from
        the first day that says it. The total is the number of distinct businesses across the
        days, exact unless a day had more matches than one page carries — then it is the largest
        of the days' own totals, a lower bound.
        """
        days = window.each_day()
        gate = asyncio.Semaphore(_RANGE_SEARCH_CONCURRENCY)

        async def one(day: SearchWindow) -> Any:
            async with gate:
                return await self._search_once(principal, {**params, **_window_params(day)}, place)

        answers = await asyncio.gather(*(one(day) for day in days), return_exceptions=True)
        for answer in answers:
            if isinstance(answer, BaseException):
                raise answer

        merged: list[Any] = []
        first_free: dict[str, date] = {}
        floor = 0
        truncated = False
        said = SearchResults()
        for day, answer in zip(days, answers, strict=True):
            rows, reported = _parse_search_envelope(answer)
            said = SearchResults(
                radius_km=said.radius_km if said.radius_km is not None else reported.radius_km,
                place_name=said.place_name or reported.place_name,
                place_region=said.place_region or reported.place_region,
                place_country=said.place_country or reported.place_country,
            )
            if reported.total is not None and reported.total > len(rows):
                truncated = True
                floor = max(floor, reported.total)
            for row in rows:
                business_id = row.get("business_id") if isinstance(row, dict) else None
                if not isinstance(business_id, str) or not business_id:
                    # Left for `_enrich_rows` to refuse, exactly where a one-day search would.
                    merged.append(row)
                    continue
                if business_id in first_free:
                    continue
                first_free[business_id] = day.day
                merged.append(row)

        total = max(floor, len(first_free)) if truncated else len(first_free)
        found = SearchResults(
            total=total,
            radius_km=said.radius_km,
            place_name=said.place_name,
            place_region=said.place_region,
            place_country=said.place_country,
        )
        return merged, found, first_free

    def _near_radius_km(self, accuracy_m: float | None) -> float:
        """The radius around the caller's position when they stated none: the configured default,
        widened to the fix's own accuracy when that is coarser (metres → km), held to the maximum.

        A 3 km fix searched with 1 km would exclude the caller's own street; the search is never
        tighter than the position is accurate.
        """
        accuracy_km = accuracy_m / 1000.0 if accuracy_m is not None else 0.0
        return min(max(self._default_search_radius_km, accuracy_km), MAX_SEARCH_RADIUS_KM)

    async def _caller_country(self, principal: Principal) -> str | None:
        """The caller's two-letter country from their own profile, or ``None`` when unknown.

        The fallback scope for a place lookup when the turn has no position to read a country
        from (:meth:`_resolve_place_id`). A hint: never raises, and an unknown country just means
        the lookup is not scoped.
        """
        try:
            body = await self._get("caller_profile", CALLER_PROFILE_PATH, principal)
        except BackendError:
            return None
        if not isinstance(body, dict):
            return None
        code = _speakable(body.get("country_code"))
        return code.upper() if code is not None and len(code) == 2 and code.isalpha() else None

    async def _resolve_place_id(
        self,
        principal: Principal,
        area: str,
        caller_position: tuple[float, float] | None = None,
    ) -> str | None:
        """The backend's own id for a NAMED place, or ``None`` to fall back to ``place=<area>``.

        ``GET /v1/search/suggest?prefix=<area>&region=<country>``: places are a prefix match. The
        country is the one the caller's position (live or last-known) lies in — a traveller with
        a Brisbane profile and a phone in Dubai means Dubai's "Marina" — else their profile's,
        else none; a country the caller names in the area ("Marina, Dubai, AE") wins over both,
        but only one the coverage list names, by code or name: "UK" is not a country code, and
        the backend is never sent one that is not.
        Unscoped, options from several countries are listed as "Name, State, Country". A place
        whose label is exactly the name wins — at home, an exact match beats any city abroad.

        **No exact place at home** → the covered cities in OTHER countries are checked for one
        with exactly that name (:meth:`_covered_abroad`): "London" asked from Brisbane is
        Londonderry and London Lakes at home, and London in the United Kingdom among the cities
        Squoot covers. One is searched; several raise :class:`PlaceAmbiguous` listed as "Name,
        Region, CODE". Only covered cities count, so a namesake with no venues is never picked.

        Failing both, a lone place at home is used (the prefix is what the caller said, so it
        starts with it, and the say-back names where it looked). SEVERAL places and none exact
        raise :class:`PlaceAmbiguous` so the caller is asked which — searching the most populous
        would answer about somewhere they may not have meant.

        **Several places with exactly the name** ("Newstead" is in Queensland and in Tasmania):
        suggest reports places by state, not by coordinates, so the one nearest the caller is the
        one in the state their position lies in — asked of the route once (:meth:`_place_at`).
        With no position, or a position in neither state, nothing is guessed: it raises
        :class:`PlaceAmbiguous` listing each as "Name, State". The model passes the chosen option
        back exactly as listed, so an area of the form "Name, State" is resolved as that name in
        that state (the part after the last comma is matched against the state, or against the
        city a suburb belongs to: "West End, Brisbane").

        Anything that goes wrong — a name under the two characters suggest accepts, an outage, no
        place in the answer — is ``None``: the ``place=`` path is the older, coarser mechanism and
        still answers, so a failed lookup must never fail the search.
        """
        parts = [part.strip() for part in area.split(",")]
        name, qualifiers = parts[0], [part for part in parts[1:] if part]
        if len(name) < 2:
            return None
        # Country, strongest first: where the caller IS (a traveller's phone in Dubai), else their
        # profile's, else none. A country the caller names in the answer ("…, AE") wins over both
        # — and, once it scopes the lookup, is no longer a qualifier to match rows against.
        here = await self._place_at(principal, caller_position)
        named_country: CoverageCountry | None = None
        if qualifiers:
            covered = await self._covered_countries(principal)
            for q in list(qualifiers):
                named_country = resolve_coverage_country(covered, q)
                if named_country is not None:
                    qualifiers.remove(q)
                    break
        region = (
            named_country.code
            if named_country is not None
            else here[0].upper()
            if here is not None
            else await self._caller_country(principal)
        )
        try:
            places = await self._suggested_places(principal, name, region)
        except BackendError:
            return None
        wanted = _fold_name(name)
        exact = [row for row in places if _fold_name(row["label"]) == wanted]
        if qualifiers:
            matching = _qualified(exact, qualifiers)
            if len(matching) == 1:
                return str(matching[0]["id"])
            if not matching:
                # "London, England" asked from Brisbane: no such place at home, one city abroad.
                abroad = await self._covered_abroad(principal, name, qualifiers, region)
                if len(abroad) == 1:
                    return abroad[0][1].place_id
                if abroad:
                    raise PlaceAmbiguous(area, [_covered_city_option(c, k) for k, c in abroad])
            # A qualifier that names none of them is not an answer this lookup can use: the plain
            # ``place=`` resolver gets the whole phrase, and its refusal says it was not found.
            return None
        if len(exact) == 1:
            return str(exact[0]["id"])
        # Unscoped, a name can belong to several countries: then each option says its country.
        candidates = exact or places
        countries = {_fold_name(row.get("country_code")) for row in candidates}
        with_country = region is None and len(countries) > 1
        if len(exact) > 1:
            if here is not None:
                mine = [row for row in exact if _place_state(row) == here]
                if len(mine) == 1:
                    return str(mine[0]["id"])
            raise PlaceAmbiguous(area, [_place_option(row, with_country) for row in exact])
        abroad = await self._covered_abroad(principal, name, [], region)
        if len(abroad) == 1:
            return abroad[0][1].place_id
        if abroad:
            raise PlaceAmbiguous(area, [_covered_city_option(c, k) for k, c in abroad])
        if not places:
            return None
        if len(places) == 1:
            return str(places[0]["id"])
        raise PlaceAmbiguous(area, [_place_option(row, with_country) for row in places])

    async def _resolve_place_in_country(
        self,
        principal: Principal,
        area: str,
        country: str,
        caller_position: tuple[float, float] | None = None,
    ) -> str:
        """The backend's own id for a place in a country the caller NAMED ("a salon in Soho,
        London, UK" → ``country="GB"``, ``area="Soho"``), or a refusal — never ``None``.

        ``country`` is resolved against the coverage list by name or code; one that is not on it
        is refused with the list, so the model can map the caller's word ("UK") to a row itself or
        tell them there is nothing there yet. Then, in order:

        * a covered CITY with exactly that name (and a qualifier, if given, naming its region) is
          searched by its own ``place_id`` — no suggest call, and no chance of a namesake;
        * otherwise suggest, with ``region`` set to that country's code (a suburb: "Soho"), picked
          the way :meth:`_resolve_place_id` picks (exact, then the caller's own state among exact
          namesakes, then a lone place).

        There is no fallback to the caller's own country and none to ``place=<area>``, whose
        resolver picks the most populous match worldwide: the caller said which country, and a
        search anywhere else would be reported as their answer. So not finding the place raises
        :class:`PlaceNotRecognized` naming the country, and an outage raises as an outage.
        """
        countries = await self.coverage(principal)
        covered = resolve_coverage_country(countries, country)
        if covered is None:
            raise uncovered_country_refusal(countries, country)
        parts = [part.strip() for part in area.split(",")]
        name, qualifiers = parts[0], [part for part in parts[1:] if part]
        cities = [
            city
            for city in await self.coverage(principal, covered.code)
            if _covered_city_named(city, covered, name, qualifiers)
        ]
        if len(cities) == 1:
            return cities[0].place_id
        if cities:
            raise PlaceAmbiguous(area, [_covered_city_option(city) for city in cities])
        if len(name) < 2:
            raise PlaceNotRecognized(area, covered.name)
        places = await self._suggested_places(principal, name, covered.code)
        exact = [row for row in places if _fold_name(row["label"]) == _fold_name(name)]
        if qualifiers:
            matching = _qualified(exact, qualifiers)
            if len(matching) == 1:
                return str(matching[0]["id"])
            if matching:
                raise PlaceAmbiguous(area, [_place_option(row) for row in matching])
            raise PlaceNotRecognized(area, covered.name)
        if len(exact) == 1:
            return str(exact[0]["id"])
        if len(exact) > 1:
            here = await self._place_at(principal, caller_position)
            mine = [row for row in exact if here is not None and _place_state(row) == here]
            if len(mine) == 1:
                return str(mine[0]["id"])
            raise PlaceAmbiguous(area, [_place_option(row) for row in exact])
        if len(places) == 1:
            return str(places[0]["id"])
        if places:
            raise PlaceAmbiguous(area, [_place_option(row) for row in places])
        raise PlaceNotRecognized(area, covered.name)

    async def _suggested_places(
        self, principal: Principal, name: str, region: str | None
    ) -> list[dict[str, Any]]:
        """The PLACE rows suggest offers for a name, scoped to ``region`` (an ISO code) or not.

        Venues and categories in the same answer are dropped, and so is a place with no id or no
        name — it can be neither searched nor said back. Raises on an outage: whether that is
        fatal is the caller's decision.
        """
        body = await self._get(
            "search_providers", SUGGEST_PATH, principal, prefix=name, region=region
        )
        return [
            row
            for row in (body if isinstance(body, list) else [])
            if isinstance(row, dict)
            and row.get("kind") == "place"
            and isinstance(row.get("id"), str)
            and row["id"]
            and _speakable(row.get("label")) is not None
        ]

    async def caller_place(
        self, principal: Principal, position: tuple[float, float] | None
    ) -> CallerPlace | None:
        """The country ``position`` lies in and, when exactly one covered city of that country is
        in the same state, that city (golden round 5, FX-19). One point search (:meth:`_place_at`)
        and the cached coverage lists; a hint, so any failure is ``None``."""
        here = await self._place_at(principal, position)
        if here is None:
            # No position to read: the caller's profile country, still worth having.
            home = await self._caller_country(principal)
            return CallerPlace(country=home) if home is not None else None
        country, state = here
        code = country.upper()
        try:
            covered = resolve_coverage_country(await self.coverage(principal), code)
            cities = await self.coverage(principal, covered.code) if covered is not None else []
        except BackendError:
            return CallerPlace(country=code)
        mine = [city for city in cities if state and _fold_name(city.region) == state]
        return CallerPlace(city=mine[0].name if len(mine) == 1 else None, country=code)

    async def _place_at(
        self, principal: Principal, position: tuple[float, float] | None
    ) -> tuple[str, str] | None:
        """The ``(country, state)`` a position lies in, or ``None`` when it cannot be told.

        Read off a one-row point search: the route reports the nearest place it knows to a
        ``lat``/``lng`` origin, with its country and first-level region. No filter, no radius —
        only the envelope's ``place`` is read; its rows are ignored. A hint like the position
        itself, so any failure is ``None`` (the caller is then asked which place), never an error.
        """
        if position is None:
            return None
        lat, lng = position
        try:
            body = await self._get(
                "search_providers",
                SEARCH_BUSINESSES_PATH,
                principal,
                envelope=True,
                lat=lat,
                lng=lng,
                page_size=1,
            )
        except BackendError:
            return None
        place = body.get("place") if isinstance(body, dict) else None
        return _place_state(place) if isinstance(place, dict) else None

    async def _enrich_rows(
        self, principal: Principal, rows: list[Any], found: SearchResults
    ) -> int:
        """Walk the search rows in order, appending an enriched :class:`Provider` per business to
        ``found``, until ``_SEARCH_ENRICH_LIMIT`` have succeeded or ``_SEARCH_ENRICH_ATTEMPTS``
        have been tried. Returns how many were attempted.

        **A business appears once.** A business with two locations is two rows; the first (the
        nearest, when sorted by distance) is kept and the rest dropped, so a shortlist of three
        is three businesses rather than one business three times.

        **Batches, not one wave.** Each batch asks for exactly as many as are still missing, all
        concurrently (``asyncio.gather`` — one round trip, not N), so the common case — every
        profile reads — is a single wave of five. The profile route 404s for a business whose
        required core data is incomplete (``publish.go::GetListingStatus`` demotes it on read):
        an ordinary state of real marketplace data, not an outage. That row is skipped, not fatal
        — and the next batch reaches further down the list to make up the shortfall, so a
        shortlist is not shortened by a venue that was never bookable online.
        """
        seen: set[str] = set()
        queue = iter(rows)
        attempted = 0
        while len(found) < _SEARCH_ENRICH_LIMIT and attempted < _SEARCH_ENRICH_ATTEMPTS:
            want = min(_SEARCH_ENRICH_LIMIT - len(found), _SEARCH_ENRICH_ATTEMPTS - attempted)
            batch: list[tuple[str, str, dict[str, Any]]] = []
            for raw in queue:
                business_id, name, row = _parse_search_row(raw)
                if business_id in seen:
                    continue
                seen.add(business_id)
                batch.append((business_id, name, row))
                if len(batch) == want:
                    break
            if not batch:
                break
            attempted += len(batch)

            # `return_exceptions=True` because ONE UNENRICHABLE ROW MUST NOT LOSE THE OTHERS: a
            # search that found eight good businesses must not report "no providers at all"
            # because the first one had no description.
            profiles = await asyncio.gather(
                *(
                    self._get(
                        "search_providers",
                        MARKETPLACE_PROFILE_PATH.format(business_id=business_id),
                        principal,
                    )
                    for business_id, _name, _row in batch
                ),
                return_exceptions=True,
            )
            for (business_id, name, row), profile in zip(batch, profiles, strict=True):
                if isinstance(profile, BaseException):
                    # No identifier in the log line (INV-003): the count is what matters
                    # operationally, and a business id is exactly what must not reach a log sink.
                    logger.info("search result skipped: its profile could not be read")
                    continue
                location_id, timezone = _parse_profile_location(profile)
                distance = row.get("distance_km")
                rating = row.get("average_rating")
                found.append(
                    Provider(
                        business_id=business_id,
                        name=name,
                        location_id=location_id,
                        timezone=timezone,
                        # The search row's own category NAME — speakable, unlike `category_id`,
                        # which is an identifier that must not cross the vendor boundary.
                        category=_speakable(row.get("category_name")),
                        rating=(float(rating) if isinstance(rating, (int, float)) else None),
                        distance_km=(
                            float(distance) if isinstance(distance, (int, float)) else None
                        ),
                        # The city off the profile already fetched above — no extra call. Absent
                        # when the location has no city; the agent then says nothing about where,
                        # rather than inferring a suburb out of the business's name.
                        area=_profile_area(profile),
                        matching_services=_matching_service_names(row),
                        matching_service_prices=_matching_service_prices(row, profile),
                        logo_url=_https_logo(row.get("logo")),
                    )
                )
        return attempted

    async def _marketplace_profile(self, tool: str, principal: Principal, business_id: str) -> Any:
        """A business's marketplace profile, with its 404 said for what it is.

        The profile route 404s for a business that is not published or whose required core data is
        incomplete (``publish.go::GetListingStatus`` demotes it on read). That is a stable fact
        about the business — "try again in a moment" would send the caller back to a door that is
        shut. Every other failure keeps the generic taxonomy: it may well clear on a retry.
        """
        try:
            return await self._get(
                tool, MARKETPLACE_PROFILE_PATH.format(business_id=business_id), principal
            )
        except BackendStatusError as exc:
            if exc.status == 404:
                raise BackendError(_NOT_BOOKABLE_ONLINE) from exc
            raise

    async def taxonomy(self, principal: Principal) -> Taxonomy:
        """The preset categories and treatment types, cached per process for the configured TTL.

        Both routes are read together, concurrently, with the CALLER'S bearer (they are
        authenticated routes) — but the answer is the same for everyone, so it is cached without a
        per-user key. A failed read is never cached: the next call asks again rather than serving
        an outage for an hour. A stale entry is not served past its TTL if the refresh fails —
        "the system could not be reached" is truer than a list that may have changed.
        """
        now = self._clock()
        if self._taxonomy is not None and now - self._taxonomy_read_at < self._taxonomy_ttl_seconds:
            return self._taxonomy
        categories, treatments = await asyncio.gather(
            self._get("list_categories", CATEGORIES_PATH, principal),
            self._get("list_categories", TREATMENT_TYPES_PATH, principal),
        )
        taxonomy = _parse_taxonomy(categories, treatments)
        self._taxonomy = taxonomy
        self._taxonomy_read_at = now
        return taxonomy

    @overload
    async def coverage(
        self, principal: Principal, country: None = None
    ) -> list[CoverageCountry]: ...

    @overload
    async def coverage(self, principal: Principal, country: str) -> list[CoverageCity]: ...

    async def coverage(
        self, principal: Principal, country: str | None = None
    ) -> list[CoverageCountry] | list[CoverageCity]:
        """The covered countries, or one country's covered cities, cached per process per key.

        Read with the CALLER'S bearer like every other read, cached without a per-user key because
        the answer is the same for everyone — the same rules as :meth:`taxonomy`: a failed read is
        never cached, and a stale entry is never served past its TTL. ``country`` is an ISO code
        off the country list; nothing the model typed is ever sent here unresolved. In the service
        the cache is kept warm in the background (:meth:`keep_coverage_warm`), so a caller reads
        the backend here only when the backend has not answered a refresh for a whole TTL.

        **A country the route refuses is not covered — never an outage.** Its 422 ("country must
        be a supported country") means the code was on the list when the list was read and is not
        now; that is raised as the not-covered refusal, so the caller hears there are no venues
        there rather than "try again", and the cached country list that still named it is dropped.
        """
        key = country.strip().upper() if country is not None else None
        cached = self._coverage.get(key)
        if cached is not None and self._clock() - cached[0] < self._coverage_ttl_seconds:
            return cached[1]
        if key == "":
            # The route reads a blank `country` as no country at all and answers with the country
            # list, which would parse here as no cities. A blank names no country: never sent.
            return []
        return await self._read_coverage(principal, key)

    async def _read_coverage(
        self,
        principal: Principal,
        key: str | None,
        timeout: float | None = None,  # noqa: ASYNC109
    ) -> list[CoverageCountry] | list[CoverageCity]:
        """One coverage list read from the backend into the cache, whatever the cache holds."""
        now = self._clock()
        rows: list[CoverageCountry] | list[CoverageCity]
        if key is None:
            rows = _parse_coverage_countries(
                await self._get("list_areas", COVERAGE_PATH, principal, timeout=timeout)
            )
        else:
            params: dict[str, Any] = {COVERAGE_COUNTRY_PARAM: key}
            try:
                body = await self._get(
                    "list_areas", COVERAGE_PATH, principal, timeout=timeout, **params
                )
            except BackendStatusError as exc:
                if exc.status != 422:
                    raise
                raise await self._no_longer_covered(principal, key) from exc
            rows = _parse_coverage_cities(body)
        self._coverage = {**self._coverage, key: (now, rows)}
        return rows

    async def warm_coverage(self) -> None:
        """Read the country list and every covered country's cities into the cache now.

        Every entry is re-read even when it is still fresh — that is the point: refreshed before it
        expires, no caller ever finds it expired. The route is public, so this runs with no caller
        and no token, under the longer background bound. A country whose cities cannot be read is
        logged and skipped; a country list that cannot be read raises, and nothing is cached.
        """
        countries = await self._read_coverage(
            _COVERAGE_WARMER, None, timeout=COVERAGE_WARM_TIMEOUT_SECONDS
        )
        codes = [c.code for c in countries if isinstance(c, CoverageCountry)]
        results = await asyncio.gather(
            *(
                self._read_coverage(_COVERAGE_WARMER, code, timeout=COVERAGE_WARM_TIMEOUT_SECONDS)
                for code in codes
            ),
            return_exceptions=True,
        )
        failed = [code for code, r in zip(codes, results, strict=True) if isinstance(r, Exception)]
        if failed:
            logger.warning("coverage warm-up: cities not read for %s", ", ".join(failed))

    async def keep_coverage_warm(self) -> None:
        """:meth:`warm_coverage` now and then every half TTL, for the life of the process.

        Started by the API's ``lifespan`` and never awaited: a backend that is down at startup
        delays nothing and fails nothing, it is logged and tried again next round. Coverage is the
        first read of every foreign search ("a haircut in London" from Brisbane), and on
        2026-10-08 a cold read of it cost a voice turn its 2.5s bound plus a model round.
        """
        while True:
            try:
                await self.warm_coverage()
            except BackendError as exc:
                logger.warning("coverage warm-up: country list not read (%s)", exc)
            except Exception:
                logger.exception("coverage warm-up failed")
            await asyncio.sleep(self._coverage_ttl_seconds / 2)

    async def _no_longer_covered(self, principal: Principal, code: str) -> BackendError:
        """The not-covered refusal for a code the cities read refused, named as the stale country
        list named it, listing what is covered NOW (the list is read again, without that code)."""
        stale = self._coverage.get(None)
        name = next(
            (
                row.name
                for row in (stale[1] if stale is not None else [])
                if isinstance(row, CoverageCountry) and row.code == code
            ),
            code,
        )
        self._coverage = {k: v for k, v in self._coverage.items() if k is not None}
        countries = [c for c in await self._covered_countries(principal) if c.code != code]
        return uncovered_country_refusal(countries, name)

    async def _covered_countries(self, principal: Principal) -> list[CoverageCountry]:
        """The covered countries, or none when they cannot be read. For the HINTS a home-country
        lookup takes from coverage; a search confined to a named country reads :meth:`coverage`
        itself, because there an outage must be said, not guessed around."""
        try:
            return await self.coverage(principal)
        except BackendError:
            return []

    async def _covered_abroad(
        self, principal: Principal, name: str, qualifiers: list[str], home: str | None
    ) -> list[tuple[CoverageCountry, CoverageCity]]:
        """Every covered city named ``name`` in a country other than ``home``, with its country.

        The second step of a home-first lookup: "London" asked from Brisbane is not a place in
        Australia, but it is a city Squoot covers in the United Kingdom. Only COVERED cities are
        candidates, so a namesake with no venues is never picked. Each country's cities are read
        concurrently and cached; a country whose list cannot be read is skipped, and no coverage at
        all is no candidates — the older lookup then answers exactly as it did before.
        """
        others = [c for c in await self._covered_countries(principal) if c.code != home]
        answers = await asyncio.gather(
            *(self.coverage(principal, c.code) for c in others), return_exceptions=True
        )
        return [
            (country, city)
            for country, cities in zip(others, answers, strict=True)
            if not isinstance(cities, BaseException)
            for city in cities
            if _covered_city_named(city, country, name, qualifiers)
        ]

    async def get_service_pricing(
        self, principal: Principal, business_id: str
    ) -> list[ServicePrice]:
        """The business's per-service pricing, off the marketplace profile route (FR-001, T-3a).

        Single route, no fan-out (issue #115's scope split from provider search, T-3b): one
        profile call names business, location and services together, so pricing needs no
        per-row enrichment the way search results do.
        """
        payload = await self._marketplace_profile("get_service_pricing", principal, business_id)
        if not isinstance(payload, dict):
            raise BackendError("the booking system returned an unreadable answer")

        business = payload.get("business")
        currency = business.get("currency") if isinstance(business, dict) else None
        if not isinstance(currency, str) or not currency:
            raise BackendError("backend returned a business with no currency")

        services = payload.get("services")
        if not isinstance(services, list):
            raise BackendError("the booking system returned an unreadable answer")

        return [_parse_service_price(row, currency=currency) for row in services]

    async def get_opening_hours(
        self,
        principal: Principal,
        business_id: str,
        location_id: str | None = None,
    ) -> OpeningHours:
        """Weekly opening hours and holiday closures off the marketplace profile route.

        Reads the same public ``GET /v1/marketplace/businesses/{id}/profile`` route as
        :meth:`get_service_pricing` and :meth:`get_availability` (no ``location_id`` query param,
        so always the primary venue). A non-primary ``location_id`` returns a typed
        :attr:`OpeningHoursStatus.UNAVAILABLE` result rather than attributing the primary venue's
        hours to another branch (Go gap H1 in ``companions/go-squoot-be.md``).
        """
        payload = await self._marketplace_profile("get_opening_hours", principal, business_id)
        return _parse_opening_hours(payload, business_id=business_id, location_id=location_id)

    async def location_timezone(self, location_id: str, business_id: str | None = None) -> str:
        """The IANA zone of ``location_id``, off the same marketplace profile route search
        enrichment uses (T-3b, FR-001).

        **Ask with the OWNING BUSINESS id.** ``MARKETPLACE_PROFILE_PATH`` is keyed by business and
        returns that business's location inline, ``location.id`` and ``location.timezone``
        together; there is no location-keyed route to call instead. So the business id is what
        goes in the path and the location id is what the response is CHECKED against — a profile
        naming a different location raises rather than returning some other location's zone
        (INV-003: never guess the clock a booking is made against).

        Without ``business_id`` this falls back to putting ``location_id`` in the business slot,
        which is what this method used to do unconditionally. That only ever worked for a business
        whose two ids coincide, and **404'd for every one where they differ** — which is every
        business in the local seed, so no zone could be resolved and no hold could be made. It was
        filed as a missing backend route (Orkateq/squoot#1133); the route was there, and the id
        being sent was simply the wrong one. The fallback is kept so a caller that genuinely holds
        only a location id degrades exactly as before instead of failing differently, but every
        caller in this codebase resolved the location FROM a business and passes it.

        There is no principal to send: this identifies a public business location, not a user, and
        the profile route is public (``OptionalAuthenticate``), so it is called unauthenticated via
        an anonymous principal, matching the route's own access model rather than inventing one.
        """
        payload = await self._get(
            "location_timezone",
            MARKETPLACE_PROFILE_PATH.format(
                business_id=business_id if business_id is not None else location_id
            ),
            Principal(user_id=""),
        )
        resolved_location_id, timezone = _parse_profile_location(payload)
        if resolved_location_id != location_id:
            raise BackendError(f"backend profile for {location_id!r} named a different location")
        return timezone

    async def area_timezone(self, area: str) -> str:
        # No backend counterpart exists (issue #116): the profile route resolves a known business
        # location, not a prose area name, and there is no geocoding endpoint to call instead.
        # Guessing a zone from area text would violate INV-003, so this stays raising.
        raise BackendError("the backend exposes no area timezone route")

    async def get_availability(
        self,
        principal: Principal,
        business_id: str,
        service: str,
        staff_name: str | None,
        date_from: datetime,
        date_to: datetime,
        location_id: str | None = None,
    ) -> list[Slot]:
        """Free slots for ``service`` at ``business_id`` between two dates (FR-001).

        Three reads, because the backend's availability route is keyed by (business, STAFF,
        SERVICE) ids while this protocol speaks in names: the profile resolves the service name to
        an id and hands over the governing location and zone; the service-staff route names who
        may perform it; the availability route is then asked once per candidate. Every one of the
        three is public (``OptionalAuthenticate``) and gated on the same derived service menu, so a
        service the business does not offer refuses at the first of them rather than part-way
        through.

        **A service the business does not sell is refused, never approximated.** Matching is
        case- and whitespace-insensitive but NOT fuzzy, mirroring ``StubBackend._resolve_service``
        exactly: "haircut" does not become "Men's Haircut". A near-miss is where the fabrications
        came from — slots for one service quoted against another's price — and the refusal names
        the real menu so the model can offer a genuine choice in the same turn.

        ``staff_name`` narrows to one person, by the same non-fuzzy name match. Without it, every
        eligible staff member is asked CONCURRENTLY and their slots merged, so "when can I get a
        cut on Friday" answers across the whole shop in one round trip rather than N. A staff
        member whose own availability read fails is dropped with a reason rather than losing
        everyone else's slots — the same posture as search enrichment above, and for the same
        reason: one unreadable row must not be reported as an empty shop.

        ``date_from``/``date_to`` become the route's ``from``/``to`` as plain local dates. They are
        formatted in the LOCATION's zone, not the caller's and not UTC: an instant at 23:30 in
        Brisbane is already tomorrow in UTC, and asking for the wrong day is exactly the class of
        error the whole date-resolution path exists to prevent (INV-001). A NAIVE datetime — what a
        model's "2026-08-22T12:00:00" parses to — is that location's wall-clock, attached to its
        zone exactly as the stub does (FR-010), never read in whatever zone this process runs in.

        **Every staff read failing is a failure, not an empty shop.** ``[]`` means nobody is free
        and a model says so; saying that when the truth is "the question was refused" tells the
        caller a false fact about the business. So when EVERY candidate's read failed this raises,
        with the reason in words: a 422 (a date beyond how far ahead the business takes bookings,
        or an inverted range) says so, a 429 (the route's per-IP rate limit) says the booking system
        is busy, anything else says the answer could not be read. A partial failure still returns
        the slots that did arrive.

        The returned slots carry no staff or location identity of their own — the route answers
        only ``start_at``/``end_at`` — so each is stamped with the staff member it was asked about
        and the location the profile named. Those are READ values, never inferred.
        """
        profile = await self._marketplace_profile("get_availability", principal, business_id)
        resolved_location_id, timezone = _parse_profile_location(profile)
        if location_id is not None and location_id != resolved_location_id:
            # The marketplace answers for one workspace per business by design (squoot_be
            # `marketplacestaffavailability.go`: "the marketplace has no branch chooser"). Asking
            # about a different one would silently return the primary's slots under the chosen
            # location's id, which is worse than refusing.
            raise BackendError(
                "that location is not the one this business takes online bookings at; "
                "ask about the business itself"
            )

        service_id = _resolve_service_id(profile, service)

        staff = await self._get(
            "get_availability",
            MARKETPLACE_SERVICE_STAFF_PATH.format(business_id=business_id, service_id=service_id),
            principal,
        )
        candidates = _parse_service_staff(staff, staff_name)

        # One request per candidate, concurrently — the same bounded fan-out search enrichment
        # uses, and for the same reason: sequential reads would add a round trip per staff member
        # to a question the caller asked once.
        tz = ZoneInfo(timezone)
        date_from = _as_local(date_from, timezone)
        date_to = _as_local(date_to, timezone)
        params: dict[str, Any] = {
            "service_id": service_id,
            "from": date_from.astimezone(tz).date().isoformat(),
            "to": date_to.astimezone(tz).date().isoformat(),
        }
        answers = await asyncio.gather(
            *(
                self._get(
                    "get_availability",
                    MARKETPLACE_STAFF_AVAILABILITY_PATH.format(
                        business_id=business_id, staff_id=staff_id
                    ),
                    principal,
                    **params,
                )
                for staff_id, _name in candidates
            ),
            return_exceptions=True,
        )

        if candidates and all(isinstance(answer, BaseException) for answer in answers):
            raise _availability_failure([a for a in answers if isinstance(a, BaseException)])

        slots: list[Slot] = []
        for (staff_id, name), answer in zip(candidates, answers, strict=True):
            if isinstance(answer, BaseException):
                # No identifier in the log line (INV-003), same as search enrichment.
                logger.info("availability skipped for one staff member: it could not be read")
                continue
            slots.extend(
                _parse_slots(
                    answer,
                    location_id=resolved_location_id,
                    timezone=timezone,
                    staff_id=staff_id,
                    staff_name=name,
                )
            )

        # Earliest first, so a model reading only the head of the list offers the soonest time.
        # Ties broken by staff name to keep repeated identical questions answering identically.
        slots.sort(key=lambda s: (s.start_at, s.staff_name))
        return slots

    async def check_schedule(
        self,
        principal: Principal,
        *,
        business_id: str,
        location_id: str | None,
        service: str,
        start_at: datetime,
        exclude_appointment_id: str | None = None,
        service_ids: list[str] | None = None,
    ) -> ScheduleCheck:
        """The caller's own day around ``start_at``, from the backend's shipped schedule check.

        One request to ``POST /v1/me/appointments/schedule-check`` (NFR-003), after the profile
        read that resolves the location's zone and the service's id. The slot is sent in the
        LOCATION's own offset, never the caller's and never UTC (INV-001): the backend reads "the
        slot's date" in the location's zone, and an instant sent in the wrong one lands on the
        wrong day. A naive ``start_at`` is that location's wall-clock, as everywhere else.

        The backend's request has no exclude field, so the booking being moved (FR-035) is dealt
        with here, exactly as ``StubBackend.check_schedule`` does: it stays in ``day`` but is never
        an overlap, and the neighbours are derived again without it.

        With no credential the call is refused before ANY request, the profile read included
        (FR-002). A malformed answer raises: a schedule that cannot be read is never "clear".
        """
        from concierge.tools.conflicts import ScheduleCheckFailed, derive_neighbours

        self._require_credential(principal)
        profile = await self._marketplace_profile("check_schedule", principal, business_id)
        resolved_location_id, timezone = _parse_profile_location(profile)
        if location_id is not None and location_id != resolved_location_id:
            # Same boundary as `get_availability`: the marketplace answers for one location per
            # business, so another one's day would be answered under the wrong location's name.
            raise BackendError(
                "that location is not the one this business takes online bookings at; "
                "ask about the business itself"
            )
        # A reschedule checks the booking's own lines by id: its ``service`` is every line's name
        # joined, or a name since changed, and would never resolve. Go holds each line by its id.
        checked_ids = list(service_ids) if service_ids else [_resolve_service_id(profile, service)]
        start = _as_local(start_at, timezone)

        # Only the READ is wrapped: the resolution above refuses the request by name (FR-006) and
        # must reach the model as it is. A failed read means nothing was learned (FR-037). Two
        # answers are not failed reads: a 401/403 with a code the contract names refuses this caller
        # (an Incomplete account's ``profile_incomplete``, FR-031), and a 422 for a service gone
        # from that location refuses the request; "try again" would change neither. A 401/403 with
        # no code we can name (an expired sign-in) says nothing about the slot: it is unchecked.
        try:
            payload = await self._post(
                "check_schedule",
                SCHEDULE_CHECK_PATH,
                principal,
                {
                    "location_id": resolved_location_id,
                    "start_at": start.isoformat(),
                    "service_ids": checked_ids,
                },
            )
            check = _parse_schedule_check(payload)
        except BackendStatusError as exc:
            if exc.status in (401, 403) and exc.code in REFUSALS:
                raise _write_refusal(exc, route="propose") from exc
            if exc.status == 422 and any(gone in exc.detail.casefold() for gone in _SERVICE_GONE):
                raise BackendError(
                    "that service is not offered at that location any more, so no time can be "
                    "checked or proposed for it there; nothing was booked or changed"
                ) from exc
            logger.warning("schedule check unreadable: %s", _schedule_failure_cause(exc))
            raise ScheduleCheckFailed("the caller's schedule could not be read") from exc
        except Exception as exc:
            logger.warning("schedule check unreadable: %s", _schedule_failure_cause(exc))
            raise ScheduleCheckFailed("the caller's schedule could not be read") from exc
        if exclude_appointment_id is None:
            return check

        day = [
            visit.model_copy(update={"overlaps": False})
            if visit.id == exclude_appointment_id
            else visit
            for visit in check.day
        ]
        previous, following = derive_neighbours(
            day,
            check.slot.start_at,
            check.slot.end_at,
            check.slot.location,
            margin=check.travel_margin_minutes,
            exclude=exclude_appointment_id,
        )
        return check.model_copy(
            update={
                "day": day,
                "overlaps": [i for i in check.overlaps if i != exclude_appointment_id],
                "previous": previous,
                "next": following,
            }
        )

    async def prepayment_quote(self, principal: Principal, hold: Hold) -> Prepayment:
        """What the create hold's booking will ask to be paid now, over
        ``POST /v1/me/appointments/prepayment-quote`` (concierge-prepaid-checkout; no new route).

        The request is the hold's own booking (:class:`QuoteBasis`, read off what the backend
        returned), so the answer prices what the caller's yes will book. A hold the client did not
        read, a refusal, a timeout, an unreachable backend or an answer it cannot read all RAISE:
        the capability reads a raise as "unknown", never as "nothing due". Nothing of the request
        or the answer is logged here beyond the call record ``_send`` already keeps (INV-008).
        """
        basis = hold.quote_basis
        if basis is None:
            raise BackendError("that proposal carries nothing to ask a prepayment quote from")
        answer = await self._post("prepayment_quote", PREPAYMENT_QUOTE_PATH, principal, basis.body)
        return _parse_prepayment_quote(answer, basis.total)

    async def requote_hold(self, principal: Principal, hold_id: str) -> Prepayment:
        """A new quote for an existing create hold: read the hold again, then quote what it holds.

        ``GET /v1/me/booking-holds/{id}`` returns the hold in the shape the proposal did, so the
        same parser rebuilds the quote basis (:class:`QuoteBasis`) from the backend's own account
        of the booking; it is never rebuilt from anything the model said. Read-only: neither
        request commits, releases or pays anything. A hold that cannot be read, is not a create,
        or carries nothing to quote from all RAISE, which the capability records as "unknown".
        """
        self._require_credential(principal)
        answer = await self._get(
            "requote_hold", HOLD_PATH.format(hold_id=hold_id), principal, envelope=True
        )
        try:
            hold = _parse_hold(answer)
        except _UnusableHold as exc:
            raise BackendError("that proposal cannot be read back to quote it") from exc
        return await self.prepayment_quote(principal, hold)

    async def appointment_status(
        self, principal: Principal, appointment_id: str
    ) -> BookingStatus | None:
        """The status of one of the caller's own appointments, over
        ``GET /v1/me/appointments/{id}`` (concierge-prepaid-checkout FR-009, A8; no new route).

        The caller's own credential, so another client's appointment is not found and a booking
        that is not there is ``None``, the same answer. An id is quoted so it cannot leave its
        path. Any other failure raises, and the capability reads a raise as "not confirmed".
        Nothing of the answer is logged here beyond the call record ``_send`` already keeps.
        """
        self._require_credential(principal)
        path = f"{MY_APPOINTMENTS_PATH}/{quote(appointment_id, safe='')}"
        try:
            answer = await self._get("appointment_status", path, principal, envelope=True)
        except BackendStatusError as exc:
            if exc.status == 404:
                return None
            raise
        if not isinstance(answer, dict):
            raise BackendError("the booking system returned an unreadable appointment")
        try:
            return BookingStatus(int(answer.get("status")))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return BookingStatus.UNKNOWN

    async def create_hold(
        self,
        principal: Principal,
        action: HoldAction,
        *,
        business_id: str | None = None,
        service: str | None = None,
        staff_name: str | None = None,
        start_at: datetime | None = None,
        booking_ref: str | None = None,
        preferred_from: datetime | None = None,
        preferred_until: datetime | None = None,
        location_id: str | None = None,
        staff_id: str | None = None,
        appointment_id: str | None = None,
        reason: str | None = None,
    ) -> Hold:
        """Propose over ``POST /v1/me/booking-holds``: the backend's own hold, read back as-is.

        A cancel or reschedule is addressed by the owned booking's ``appointment_id`` ALONE (FR-004;
        a reference can exist at two businesses), and one with no identity cannot be addressed:
        the caller is told to list the bookings again and NO request is made. A cancel's ``reason``
        goes in the body only when the caller gave one (FR-010). A waitlist join sends the date and
        ONE timeslot (the one local day the capability already insisted on, clipped to it).

        For a create, names become the backend's identities before anything is proposed (FR-005): the business's
        location (the one asked for, else its primary), the service off the menu, and the staff
        member when one was chosen. A service or a person that matches nothing there is refused,
        naming it, and NO proposal request is made (FR-006) — a near-miss is never substituted. With
        no staff chosen the body carries no staff key at all and the backend assigns (FR-007).
        The time goes out in the LOCATION's own offset (FR-008), and the body holds exactly the
        keys Go's schema lists: it refuses unknown ones, and an absent optional is omitted rather
        than sent null.
        """
        self._require_credential(principal)
        if action is HoldAction.CANCEL:
            return await self._propose_cancel(principal, appointment_id, reason)
        if action is HoldAction.RESCHEDULE:
            return await self._propose_reschedule(
                principal, appointment_id, business_id, location_id, start_at
            )
        if action is HoldAction.JOIN_WAITLIST:
            return await self._propose_waitlist(
                principal,
                business_id=business_id,
                service=service,
                staff_name=staff_name,
                staff_id=staff_id,
                location_id=location_id,
                preferred_from=preferred_from,
                preferred_until=preferred_until,
            )
        if not business_id or not service or start_at is None:
            raise BackendError("a booking proposal needs a business, a service and a time")

        profile = await self._marketplace_profile("create_hold", principal, business_id)
        resolved_location_id, timezone = _parse_profile_location(profile)
        if location_id is not None and location_id != resolved_location_id:
            raise BackendError(
                "that location is not the one this business takes online bookings at; "
                "ask about the business itself"
            )
        service_id = _resolve_service_id(profile, service)
        chosen_staff_id = staff_id or await self._resolve_staff_id(
            principal, business_id, service_id, staff_name
        )

        body: dict[str, Any] = {
            "action": HoldAction.CREATE.value,
            "business_id": business_id,
            "location_id": resolved_location_id,
            "service_id": service_id,
            "start_at": _as_local(start_at, timezone).isoformat(),
        }
        if chosen_staff_id is not None:
            body["staff_id"] = chosen_staff_id
        return await self._proposal(principal, body)

    @staticmethod
    def _require_appointment_id(appointment_id: str | None) -> str:
        if not appointment_id:
            raise BackendError(
                "that booking cannot be changed from here; "
                "list their bookings and ask which one they mean"
            )
        return appointment_id

    async def _propose_cancel(
        self, principal: Principal, appointment_id: str | None, reason: str | None
    ) -> Hold:
        body: dict[str, Any] = {
            "action": HoldAction.CANCEL.value,
            "appointment_id": self._require_appointment_id(appointment_id),
        }
        if reason and reason.strip():
            body["reason"] = reason.strip()
        return await self._proposal(principal, body)

    async def _propose_reschedule(
        self,
        principal: Principal,
        appointment_id: str | None,
        business_id: str | None,
        location_id: str | None,
        start_at: datetime | None,
    ) -> Hold:
        identity = self._require_appointment_id(appointment_id)
        if not business_id or start_at is None:
            raise BackendError("a reschedule proposal needs the booking's business and a new time")
        profile = await self._marketplace_profile("create_hold", principal, business_id)
        resolved_location_id, timezone = _parse_profile_location(profile)
        if location_id is not None and location_id != resolved_location_id:
            raise BackendError(
                "that location is not the one this business takes online bookings at; "
                "ask about the business itself"
            )
        return await self._proposal(
            principal,
            {
                "action": HoldAction.RESCHEDULE.value,
                "appointment_id": identity,
                "start_at": _as_local(start_at, timezone).isoformat(),
            },
        )

    async def _propose_waitlist(
        self,
        principal: Principal,
        *,
        business_id: str | None,
        service: str | None,
        staff_name: str | None,
        staff_id: str | None,
        location_id: str | None,
        preferred_from: datetime | None,
        preferred_until: datetime | None,
    ) -> Hold:
        if not business_id or not service or preferred_from is None or preferred_until is None:
            raise BackendError("a waitlist proposal needs a business, a service and a window")
        profile = await self._marketplace_profile("create_hold", principal, business_id)
        resolved_location_id, timezone = _parse_profile_location(profile)
        if location_id is not None and location_id != resolved_location_id:
            raise BackendError(
                "that location is not the one this business takes online bookings at; "
                "ask about the business itself"
            )
        service_id = _resolve_service_id(profile, service)
        chosen_staff_id = staff_id or await self._resolve_staff_id(
            principal, business_id, service_id, staff_name
        )

        first = _as_local(preferred_from, timezone)
        last = _as_local(preferred_until, timezone)
        # One local day, the window half-open: an end at the next midnight closes the day it ends.
        closing = last - timedelta(microseconds=1) if last > first else last
        if closing.date() != first.date():
            raise BackendError(
                "A waitlist request covers one day at a time and that window crosses midnight: "
                "ask the caller which day they want, then propose a window within it."
            )
        # The route's own layout is HH:MM and its day ends at 23:59 (A-6).
        to_text = "23:59" if last.date() != first.date() else last.strftime("%H:%M")
        from_text = first.strftime("%H:%M")
        if to_text <= from_text:
            raise BackendError(
                "A waitlist window must end after it starts: "
                "ask the caller for the times they can do, then propose again."
            )
        service_entry: dict[str, str] = {"service_id": service_id}
        if chosen_staff_id is not None:
            service_entry["staff_id"] = chosen_staff_id
        return await self._proposal(
            principal,
            {
                "action": HoldAction.JOIN_WAITLIST.value,
                "business_id": business_id,
                "location_id": resolved_location_id,
                "services": [service_entry],
                "date": first.date().isoformat(),
                "timeslots": [{"from": from_text, "to": to_text}],
            },
        )

    async def _resolve_staff_id(
        self, principal: Principal, business_id: str, service_id: str, staff_name: str | None
    ) -> str | None:
        """The staff id a NAMED person has for a service, or ``None`` for "no preference" (FR-007).

        Resolved off the service's own staff list, by the same non-fuzzy name match every read
        uses. Nobody by that name is a refusal naming them (FR-006) — never a quiet widening to
        whoever is free, which would answer a question the caller did not ask — and so is a name
        that fits two people, which only the caller can settle. Empty, "anyone" and the stand-in
        a masked slot carries are no preference (#283): none is a person to look up.
        """
        if is_no_staff_preference(staff_name):
            return None
        name = (staff_name or "").strip()
        roster = await self._get(
            "create_hold",
            MARKETPLACE_SERVICE_STAFF_PATH.format(business_id=business_id, service_id=service_id),
            principal,
        )
        matches = _parse_service_staff(roster, name)
        if not matches:
            raise BackendError(
                f"nobody called {name!r} does that service there. "
                f"Ask the user who they would like, or whether anyone will do."
            )
        if len({matched_id for matched_id, _name in matches}) > 1:
            raise BackendError(
                f"more than one person there is called {name!r}. Ask the user which one they mean."
            )
        return matches[0][0]

    async def _proposal(self, principal: Principal, body: dict[str, Any]) -> Hold:
        """POST a proposal body and read the backend's hold back (shared by every action).

        A hold that cannot be shown (no valid location zone, FR-015) is released at once and
        quietly: the caller is told nothing about it, and a failed release changes nothing about
        that — the hold simply runs out.
        """
        try:
            answer = await self._post("create_hold", HOLDS_PATH, principal, body)
        except BackendStatusError as exc:
            raise _write_refusal(exc, route="propose") from exc
        try:
            return _parse_hold(answer)
        except _UnusableHold as exc:
            if exc.hold_id is not None:
                try:
                    await self._delete(
                        "release_hold", HOLD_PATH.format(hold_id=exc.hold_id), principal
                    )
                except BackendError:
                    logger.info("an unusable proposal could not be released; it will expire")
            raise BackendError(
                "the booking system returned a proposal that cannot be read back; "
                "nothing was proposed, try again in a moment"
            ) from exc

    async def confirm_hold(
        self, principal: Principal, hold_id: str, idempotency_key: str
    ) -> Booking | WaitlistEntry:
        """Commit a hold over ``POST /v1/me/booking-holds/{id}/confirm`` (FR-016..FR-024).

        The same ``Idempotency-Key`` rides every attempt, so a retry can never make a second
        booking (INV-006). An attempt with no answer, or a 5xx, is tried once more; a second one is
        an unknown outcome, never a claim either way. Any 4xx is the backend's answer and ends it
        (no retry): mapped to its fixed sentence. Each attempt is bounded by the write timeout, so
        the outcome reaches the model within twice that (NFR-002).
        """
        self._require_credential(principal)
        path = HOLD_CONFIRM_PATH.format(hold_id=hold_id)
        headers = {"Idempotency-Key": idempotency_key}
        answer: Any = None
        for attempt in (1, 2):
            try:
                answer = await self._post(
                    "confirm_hold", path, principal, None, extra_headers=headers
                )
                break
            except BackendStatusError as exc:
                if exc.status < 500:
                    raise _write_refusal(exc, route="commit") from exc
                failure: BackendError = exc
            except _NoAnswer as exc:
                failure = exc
            except _Unreadable as exc:
                raise commit_outcome_unknown() from exc
            if attempt == 2:
                raise commit_outcome_unknown() from failure
            logger.info("a commit got no usable answer; retrying once with the same key")
        try:
            return _parse_confirmation(answer)
        except BackendError as exc:
            # The backend said yes in a shape we cannot read: it may well have committed.
            raise commit_outcome_unknown() from exc

    async def release_hold(self, principal: Principal, hold_id: str) -> None:
        """Drop a hold over ``DELETE /v1/me/booking-holds/{id}`` (FR-027).

        A hold that is already gone, lapsed, released or committed is a release that succeeded: the
        caller wanted it not to be waiting, and it is not. Anything else raises its fixed sentence
        (the graph's quiet release swallows it).
        """
        try:
            await self._delete("release_hold", HOLD_PATH.format(hold_id=hold_id), principal)
        except BackendStatusError as exc:
            if exc.status in (404, 410) or exc.code == "hold_already_committed":
                return
            raise _write_refusal(exc, route="release") from exc

    async def my_waitlist_entry_ids(self, principal: Principal) -> set[str]:
        """The ids of the caller's waiting entries (``GET /v1/me/waitlist``).

        Not on the ``BookingBackend`` protocol: the brain never lists or leaves a waitlist. The
        eval harness reads this to know which entries a real run created.
        """
        rows = await self._get("my_waitlist", MY_WAITLIST_PATH, principal)
        if not isinstance(rows, list):
            raise BackendError("the booking system returned an unreadable waitlist")
        return {
            row["id"] for row in rows if isinstance(row, dict) and isinstance(row.get("id"), str)
        }

    async def leave_waitlist(self, principal: Principal, entry_id: str) -> None:
        """Remove one of the caller's waitlist entries (``DELETE /v1/me/waitlist/{id}``).

        An entry that is already gone is a leave that succeeded. Eval teardown only.
        """
        try:
            await self._delete(
                "leave_waitlist", f"{MY_WAITLIST_PATH}/{quote(entry_id, safe='')}", principal
            )
        except BackendStatusError as exc:
            if exc.status == 404:
                return
            raise
