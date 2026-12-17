"""The capability layer — real logic, taking a VERIFIED principal (ADR-0004).

The capability/tool split: a capability is ``capability(principal, backend, ...)`` — it enforces
RBAC, data scoping, ownership checks, and the write-safety kit, keyed on the verified principal and
independent of anything the model produced. The ``@tool`` in ``tools/__init__`` is a thin wrapper
that reads the principal out-of-band and delegates here.

This is what makes the stub → real-MCP swap (P2) a wrapper change: these functions do not know
whether the backend is a stub or an MCP client.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from datetime import time as wall_time
from typing import Any, Never
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from concierge.config import get_settings
from concierge.observability.call_flow import call_flow_event
from concierge.tools import openings as openings_module
from concierge.tools import preferences as preferences_module
from concierge.tools.backend import (
    NO_FEE,
    BackendError,
    BookingBackend,
    CalendarChangeRefused,
    CalendarItemStale,
    CalendarNotPermitted,
    CalendarUnavailable,
    CalendarUnreadable,
    CalendarWriteNotPermitted,
    CalendarWriteUnchecked,
    CommitOutcomeUnknown,
    HoldExpired,
    PlaceNotRecognized,
    PreferenceRefused,
    _readback_datetime,
    _readback_time,
    _spoken_date,
    _spoken_day,
    _spoken_time,
    area_not_covered,
    draft_entry,
    fold_place_name,
    resolve_coverage_country,
    uncovered_country_refusal,
    with_prepayment,
)
from concierge.tools.conflicts import (
    ACTIVE_STATUSES,
    ScheduleCheckFailed,
    ScheduleConflict,
    booking_note,
    clash_message,
    event_note,
    overlapping,
    overlapping_pairs,
    same_clock,
    schedule_note,
    spoken_span,
    travel_note,
    usable_zone,
    zone_place,
)
from concierge.tools.contracts import (
    CALENDAR_EVENT_OVERLAP,
    CALENDAR_ITEM_KINDS,
    MAX_PREFERENCE_CHARS,
    Booking,
    BookingStatus,
    CalendarEntry,
    CalendarItemChange,
    CalendarItemDraft,
    CalendarItemRead,
    CalendarList,
    CallerPlace,
    ClashKind,
    ClashNote,
    DataConsentKind,
    Hold,
    HoldAction,
    LearnedPreference,
    OpeningHours,
    PreferenceKind,
    Prepayment,
    PrepaymentStatus,
    Provider,
    ScheduleCheck,
    ScheduleClash,
    ScheduledVisit,
    SearchResults,
    SearchWindow,
    ServicePrice,
    Slot,
)
from concierge.tools.contracts import WaitlistEntry as WaitlistEntryContract
from concierge.tools.principal import Principal

logger = logging.getLogger(__name__)


class ToolDisabledError(Exception):
    """A kill switch refused this call (FR-074) — global read-only or a per-tool flag."""


def check_enabled(tool_name: str, *, side_effecting: bool) -> None:
    """Enforce the kill switches before any side-effect (FR-074, ADR-0008).

    Read at call time, not import time, so flipping the flag takes effect without a redeploy.
    """
    settings = get_settings()
    if side_effecting and settings.read_only_mode:
        raise ToolDisabledError(
            f"{tool_name} is unavailable: the concierge is in read-only mode. "
            "Tell the user booking changes are temporarily disabled and offer to help another way."
        )
    if tool_name in settings.disabled_tool_names:
        raise ToolDisabledError(
            f"{tool_name} is currently disabled. Tell the user this action is temporarily "
            "unavailable and offer to help another way."
        )


def idempotency_key(thread_id: str, hold_id: str) -> str:
    """Derive the write's idempotency key from the graph thread + the hold (ADR-0008).

    Derived rather than random so a checkpoint replay or a retried turn produces the SAME key and
    the backend returns the cached first result instead of double-booking (INV-006).
    """
    digest = hashlib.sha256(f"{thread_id}:{hold_id}".encode()).hexdigest()
    return f"sq-{digest[:32]}"


def calendar_item_uid(thread_id: str, tool_call_id: str) -> str:
    """The ``uid`` a new calendar item is created with, derived from the conversation thread and
    the model's tool call (concierge-calendar-write FR-029, ADR-0008 addendum 2026-11-06).

    Derived, never drawn at random: a LangGraph replay of the same call, or the retry after a
    create with no answer, carries the same ``uid``, and Go — unique per calendar by ``uid`` —
    answers the item already made instead of making a second. A new call, or the same call id in
    another conversation, is a new item. A digest, so neither id reaches the backend as written.
    """
    digest = hashlib.sha256(f"calendar-item:{thread_id}:{tool_call_id}".encode()).hexdigest()
    return f"concierge-{digest}"


CALENDAR_READ_ONLY_REFUSAL = (
    "Not saved: changes to the caller's calendar are switched off for now, so nothing was "
    "written. Tell them their calendar cannot be changed from here just now, and offer to help "
    "another way."
)


def check_calendar_write_enabled(tool_name: str) -> None:
    """The kill switches for a calendar item write, read at call time (FR-048).

    Read-only mode refuses every calendar write with a plain sentence about the calendar — never
    the booking wording :func:`check_enabled` uses — before any request exists. A per-tool flag
    then refuses as it does for any tool.
    """
    if get_settings().read_only_mode:
        raise ToolDisabledError(CALENDAR_READ_ONLY_REFUSAL)
    check_enabled(tool_name, side_effecting=True)


# --- Tier 0: reads, no gate ------------------------------------------------------


async def current_date(
    principal: Principal,
    backend: BookingBackend,
    location_id: str | None,
    area: str | None,
    *,
    business_id: str | None = None,
    caller_timezone: str | None = None,
    now: datetime | None = None,
) -> dict:
    """Resolve the current date/weekday/next-day against a STATED zone (FR-004..007, INV-004).

    The model never picks a timezone (Constitution P4) — it supplies ``location_id`` or ``area``
    as intent, and this capability resolves the governing clock. Precedence: a business location,
    once established, always wins (FR-005); otherwise the search area (FR-006); otherwise the
    CALLER's own zone; otherwise UTC, with the source stated so the model can say which zone it
    used (FR-007).

    The caller's zone sits between the area and UTC because it is a real answer where UTC is only
    an admission. It is resolved out-of-band and passed in — never chosen by the model
    (Constitution P4) — and it is deliberately weaker than a business location: a booking is made
    against the business's clock, not the caller's. It exists because UTC was otherwise the ONLY
    remaining answer (squoot_be has no geocoding route, so the ``area`` branch always raises), and
    a caller at 23:30 local told the UTC date is told the wrong day.

    All four calendar values are derived from ``now.astimezone(ZoneInfo(tz))`` — never from the
    UTC date — so a caller at 23:30 UTC in a zone already into tomorrow gets tomorrow (TC-005).

    ``now`` is injectable for deterministic tests; the tool wrapper passes nothing, so production
    always uses the real clock. A ``BackendError`` from either lookup propagates to the caller
    (the tool wrapper turns it into text for the model, matching every other tool).
    """
    check_enabled("current_date", side_effecting=False)
    instant = now if now is not None else datetime.now(UTC)

    if location_id is not None:
        # The owning business travels with the location because the real backend's only profile
        # route is business-keyed (see `BookingBackend.location_timezone`). It is None whenever the
        # model named a location without one, which resolves exactly as it did before.
        tz = await backend.location_timezone(location_id, business_id)
        source = "location"
    elif area is not None:
        tz = await backend.area_timezone(area)
        source = "search_area"
    elif caller_timezone is not None:
        tz = caller_timezone
        source = "caller"
    else:
        tz = "UTC"
        source = "none_established"

    local = instant.astimezone(ZoneInfo(tz))
    tomorrow = local + timedelta(days=1)
    return {
        "iso": local.isoformat(),
        "date": local.date().isoformat(),
        "weekday": local.strftime("%A"),
        "tomorrow": tomorrow.date().isoformat(),
        "tomorrow_weekday": tomorrow.strftime("%A"),
        "weekday_dates": weekday_dates(local.date()),
        "this_weekday": this_weekday(local.date()),
        "timezone": tz,
        "timezone_source": source,
    }


def weekday_dates(today: date) -> dict[str, str]:
    """The date each weekday said ALONE stands for: the next seven days after ``today``, so
    today's own weekday is a week out ("Friday" said on a Friday is next Friday; only "today"
    means today). The golden set reads it so (v3, Friday 17 July: CQ-07, CQ-09, ME-05, ME-07
    all book Friday 24 July), and the model read "Friday" as today without it."""
    days = (today + timedelta(days=offset) for offset in range(1, 8))
    return {day.strftime("%A"): day.isoformat() for day in days}


def this_weekday(today: date) -> dict[str, str]:
    """The date "this" with today's own weekday stands for: today ("this Friday" said on a Friday,
    golden BK-17). A weekday said alone is still a week out (:func:`weekday_dates`); "this" before
    any other weekday is that weekday's date there too, so only today's own needs saying. The
    owner's reference checks today and asks once whether next week's was meant."""
    return {today.strftime("%A"): today.isoformat()}


async def search_providers(
    principal: Principal,
    backend: BookingBackend,
    query: str,
    category: str | None,
    near: tuple[float, float] | None = None,
    radius_km: float | None = None,
    area: str | None = None,
    accuracy_m: float | None = None,
    caller_position: tuple[float, float] | None = None,
    window: SearchWindow | None = None,
    country: str | None = None,
) -> list[Provider]:
    """Providers for WHERE (``area`` or ``near``) + WHAT (``category``) + WHO (``query``), and
    WHEN (``window``): only venues with someone free in it — one day, or up to a week of days, each
    venue then listed once at the earliest of them (``SearchResults.first_free``).

    ``near`` is the caller's approximate position (live, or last-known), supplied out-of-band by
    the client and passed through by the tool wrapper — never an argument the model chooses
    (Constitution P4). It is a search hint and nothing else: it narrows WHERE to look, never WHO
    may look. ``accuracy_m`` is how tight that fix is. ``caller_position`` is the same hint beside a
    named ``area``: never an origin there, only the tie-break between places sharing the name. ``area``, ``category`` and ``radius_km`` are
    the caller's own words (a place they named, a kind of business, a distance they stated) —
    intent, not identity, so they are ordinary arguments. So is ``country``, a country they named:
    it confines ``area`` to that country.
    """
    check_enabled("search_providers", side_effecting=False)
    try:
        return await backend.search_providers(
            principal,
            query,
            category,
            near,
            radius_km,
            area=area,
            accuracy_m=accuracy_m,
            caller_position=caller_position,
            window=window,
            country=country,
        )
    except PlaceNotRecognized as exc:
        await _place_not_recognized(
            principal,
            backend,
            exc,
            country=country,
            caller_position=caller_position or near,
        )


async def _place_not_recognized(
    principal: Principal,
    backend: BookingBackend,
    exc: PlaceNotRecognized,
    *,
    country: str | None,
    caller_position: tuple[float, float] | None,
) -> Never:
    """Enrich a :class:`PlaceNotRecognized` refusal with the right recovery: an uncovered country
    names the covered ones (SD-12), and when the caller's city is known and no country was named,
    suggest trying ``<city> <place>`` first before asking the caller (golden round 5, FX-19 (3),
    LT-05)."""
    if country is not None and country.strip():
        countries = await backend.coverage(principal)
        if resolve_coverage_country(countries, country) is None:
            raise uncovered_country_refusal(countries, country.strip()) from None
    if exc.country is None and exc.caller_city is None and caller_position is not None:
        place = await caller_place(principal, backend, caller_position)
        if place is not None and place.city is not None:
            raise PlaceNotRecognized(exc.area, caller_city=place.city) from None
    raise exc


async def caller_place(
    principal: Principal, backend: BookingBackend, position: tuple[float, float] | None
) -> CallerPlace | None:
    """Where the caller is (:meth:`BookingBackend.caller_place`), or ``None``. A search hint: a
    backend that cannot tell, or fails telling, is ``None`` and never fails the search."""
    try:
        return await backend.caller_place(principal, position)
    except Exception:  # noqa: BLE001 — a hint must never be able to fail a search
        return None


async def area_without_venues(
    principal: Principal,
    backend: BookingBackend,
    area: str,
    found: list[Provider] | None,
    *,
    country: str | None = None,
    caller_position: tuple[float, float] | None = None,
) -> str | None:
    """The coverage answer for a named ``area`` a search found nothing in, when the place has no
    venues on Squoot at all (golden round 5, FX-19 (2), LT-06: "Melbourne has no venues on Squoot
    yet; in Australia: Brisbane, Sydney."), else ``None`` and the empty answer stands.

    ``found`` is that empty search. When the backend reported the place it searched
    (:class:`SearchResults`), the place has no venues when its country is not covered, or no
    covered city of that country has its name or lies in its state; no second search. A backend
    that reports nothing (the stub) is asked once more with nothing but the place, and an empty
    answer is no venues; the country is then the one the caller named, else their own. Read off
    the coverage lists only (no alias table). Any failure is ``None``: a hint never fails a search.
    """
    try:
        countries = await backend.coverage(principal)
        if isinstance(found, SearchResults):
            code = found.place_country
            if code is None:
                return None
            covered = resolve_coverage_country(countries, code)
            if covered is None:
                return area_not_covered(area, None, [], countries)
            cities = await backend.coverage(principal, covered.code)
            name = fold_place_name(found.place_name or area)
            region = fold_place_name(found.place_region or "")
            if any(
                fold_place_name(c.name) == name
                or (region and fold_place_name(c.region or "") == region)
                for c in cities
            ):
                return None
            return area_not_covered(area, covered, cities, countries)
        again = await backend.search_providers(
            principal, "", None, area=area, caller_position=caller_position, country=country
        )
        if again:
            return None
        code = country
        if code is None:
            place = await caller_place(principal, backend, caller_position)
            code = place.country if place is not None else None
        covered = resolve_coverage_country(countries, code) if code else None
        cities = await backend.coverage(principal, covered.code) if covered is not None else []
        return area_not_covered(area, covered, cities, countries)
    except Exception:  # noqa: BLE001 — a hint must never be able to fail a search
        return None


async def list_categories(principal: Principal, backend: BookingBackend) -> dict[str, list[str]]:
    """The preset categories and treatments a search can be narrowed to, as NAMES only.

    The ids the search route filters on stay inside the backend (they never cross the vendor
    boundary, INV-003): the model picks a name, ``search_providers`` resolves it back. Names are
    de-duplicated in the backend's own order — a child category's name can repeat under two
    parents, and a list the model reads aloud-in-its-head should not offer the same word twice.
    """
    check_enabled("list_categories", side_effecting=False)
    taxonomy = await backend.taxonomy(principal)
    business_types = list(dict.fromkeys(c.name for c in taxonomy.categories))
    treatments = list(dict.fromkeys(t.name for t in taxonomy.treatments))
    return {"business_types": business_types, "treatments": treatments}


async def list_areas(principal: Principal, backend: BookingBackend, country: str | None) -> dict:
    """Where Squoot has bookable venues, as NAMES only: the countries, or one country's cities.

    ``country`` is the caller's country as the model passed it — a name or a code — resolved
    against the backend's own list, never against a table kept here. One that is not on it raises
    the refusal naming the covered countries, so the model can map the caller's word onto a row
    itself or tell them there is nothing there yet. City place ids stay inside the backend layer
    (INV-003): a search finds a city again by its name.
    """
    check_enabled("list_areas", side_effecting=False)
    countries = await backend.coverage(principal)
    if country is None:
        return {
            "countries": [
                {"country": c.name, "code": c.code, "venues": c.venue_count} for c in countries
            ]
        }
    covered = resolve_coverage_country(countries, country)
    if covered is None:
        raise uncovered_country_refusal(countries, country)
    cities = await backend.coverage(principal, covered.code)
    return {
        "country": covered.name,
        "cities": [{"city": c.name, "region": c.region, "venues": c.venue_count} for c in cities],
    }


async def get_service_pricing(
    principal: Principal, backend: BookingBackend, business_id: str
) -> list[ServicePrice]:
    check_enabled("get_service_pricing", side_effecting=False)
    return await backend.get_service_pricing(principal, business_id)


MAX_OPENING_HOURS_DAYS = 62


def check_opening_hours_days(date_from: date, date_to: date) -> None:
    """Validate the optional date window for :func:`get_opening_hours`."""
    if date_to < date_from:
        raise BackendError("`date_from` must be on or before `date_to`. Nothing was read.")
    if (date_to - date_from).days + 1 > MAX_OPENING_HOURS_DAYS:
        raise BackendError(
            f"Ask for at most {MAX_OPENING_HOURS_DAYS} days at a time. Nothing was read."
        )


async def get_opening_hours(
    principal: Principal,
    backend: BookingBackend,
    business_id: str,
    location_id: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
) -> OpeningHours:
    """Weekly opening hours, holiday closures, and special hours for a venue location."""
    check_enabled("get_opening_hours", side_effecting=False)
    if date_to is not None and date_from is None:
        raise BackendError("Pass `date_from` alongside `date_to` (YYYY-MM-DD). Nothing was read.")
    if date_from is not None:
        check_opening_hours_days(date_from, date_to or date_from)
    return await backend.get_opening_hours(principal, business_id, location_id=location_id)


async def get_availability(
    principal: Principal,
    backend: BookingBackend,
    business_id: str,
    service: str,
    date_from: datetime,
    date_to: datetime,
    staff_name: str | None,
    location_id: str | None = None,
) -> list[Slot]:
    check_enabled("get_availability", side_effecting=False)
    return await backend.get_availability(
        principal, business_id, service, staff_name, date_from, date_to, location_id=location_id
    )


async def find_openings(
    principal: Principal, backend: BookingBackend, **ask: Any
) -> openings_module.Openings:
    """The real free times for the caller's service near where they asked
    (`concierge-ask-first-booking` FR-003): one bounded search, menu match and availability check
    — see :mod:`concierge.tools.openings` for the bounds."""
    check_enabled("find_openings", side_effecting=False)
    try:
        return await openings_module.find_openings(principal, backend, **ask)
    except PlaceNotRecognized as exc:
        await _place_not_recognized(
            principal,
            backend,
            exc,
            country=ask.get("country"),
            caller_position=ask.get("caller_position") or ask.get("near"),
        )


HISTORY_NOT_SHARED = (
    "Past bookings were not read: the caller has not allowed their booking history to be used "
    "(or it could not be checked), so only upcoming bookings are listed. Do not guess what they "
    "had before; ask them which service and where."
)
"""What the model is told when ``include_past`` was asked without the caller's history consent."""


@dataclass(frozen=True)
class BookingsRead:
    """One ``my_bookings`` read: the bookings, and whether the past was withheld for want of the
    caller's previous-bookings consent."""

    bookings: list[Booking]
    history_withheld: bool


async def history_allowed(principal: Principal, backend: BookingBackend) -> bool:
    """Whether the caller lets their past bookings be used (``DataConsentKind.PREVIOUS_BOOKINGS``),
    read fresh. A consent that cannot be read is not a yes: history fails closed (ME-02)."""
    try:
        return await backend.data_consent(principal, DataConsentKind.PREVIOUS_BOOKINGS)
    except BackendError:
        logger.info("my_bookings: history consent unreadable, past bookings withheld")
        return False


async def read_my_bookings(
    principal: Principal,
    backend: BookingBackend,
    include_past: bool = False,
    caller_timezone: str | None = None,
    *,
    consented: bool | None = None,
) -> BookingsRead:
    """The signed-in user's bookings — scoped by the principal, never by a model-supplied user id.

    Upcoming by default; ``include_past`` is the history window ("book again"). Both are the
    caller's OWN bookings: the window changes how far back, never whose.

    **The history gate is here, not in a backend**, so it holds for every implementation, as the
    calendar's does: ``include_past`` reads the past only when the caller's previous-bookings
    consent is granted, read fresh; otherwise (not granted, or unreadable) the read is of upcoming
    bookings only and ``history_withheld`` says so (golden run 2026-12-11, ME-02: the stub and the
    HTTP route both returned past visits with the consent off). The upcoming list reads no consent.

    ``consented`` is the consent a caller of this read itself just before (the memory card, the
    worker), so it is not read twice in one step; ``None`` reads it here.
    """
    check_enabled("my_bookings", side_effecting=False)
    if include_past and consented is None:
        consented = await history_allowed(principal, backend)
    withheld = include_past and not consented
    bookings = await backend.my_bookings(
        principal, include_past and not withheld, caller_timezone=caller_timezone
    )
    return BookingsRead(bookings=bookings, history_withheld=withheld)


async def my_bookings(
    principal: Principal,
    backend: BookingBackend,
    include_past: bool = False,
    caller_timezone: str | None = None,
    *,
    consented: bool | None = None,
) -> list[Booking]:
    """:func:`read_my_bookings`'s bookings: past ones only with the caller's history consent."""
    read = await read_my_bookings(
        principal, backend, include_past, caller_timezone, consented=consented
    )
    return read.bookings


# The longest window one calendar read may cover: the backend's own bound (squoot-calendar FR-020,
# `calendar_window_too_long` past it). And how many entries one answer lists, so a two-month
# stretch of daily stand-ups does not fill the model's context; the rest are counted.
CALENDAR_WINDOW_MAX_DAYS = 62
CALENDAR_LIST_LIMIT = 50


def check_calendar_days(first_day: date, last_day: date) -> None:
    """Refuse a calendar window the backend would refuse, naming the fix. Raises before anything
    is read — the tool calls it even before the caller's clock is looked up."""
    if last_day < first_day:
        raise BackendError(
            f"`date_from` must be on or before `date_to`, and {first_day.isoformat()} is after "
            f"{last_day.isoformat()}. Nothing was read."
        )
    days = (last_day - first_day).days + 1
    if days > CALENDAR_WINDOW_MAX_DAYS:
        raise BackendError(
            f"One calendar read covers at most {CALENDAR_WINDOW_MAX_DAYS} days, and "
            f"{first_day.isoformat()} to {last_day.isoformat()} is {days}. Read a shorter "
            "stretch. Nothing was read."
        )


async def my_calendar(
    principal: Principal,
    backend: BookingBackend,
    first_day: date,
    last_day: date,
    *,
    caller_timezone: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """The caller's own calendar items for ``first_day`` to ``last_day`` (inclusive, their own
    local days), behind their calendar consent (squoot-calendar FR-039, FR-040, INV-009).

    **The consent gate is here, not in a backend**, so it holds for every implementation: the
    caller's calendar consent is read FIRST, fresh on every call (the backend's own contract: "read
    before each use, so a withdrawal holds at once"), and unless it says granted no calendar
    request is made at all — :class:`CalendarNotPermitted`. A consent that cannot be read is
    :class:`CalendarUnreadable`, never "not permitted": a failed read is not the caller's refusal.
    The window is checked before even the consent is read, so a bad one costs no request.

    Scoped by the principal alone: the backend reads the caller off their own token, and no
    identity is ever an argument. The days are read on the caller's own clock
    (``caller_timezone``, else UTC, said so in the answer) — the model never picks a zone.

    Booking items are COUNTED, not listed: ``my_bookings`` names the caller's bookings (with the
    refs a change needs), so listing them here too would have the model say each one twice.
    ``now`` decides only whether a spoken date names its year; injectable as in
    :func:`current_date`.
    """
    check_enabled("my_calendar", side_effecting=False)
    check_calendar_days(first_day, last_day)
    zone = _usable_zone(caller_timezone)
    tz = ZoneInfo(zone)
    start = datetime.combine(first_day, wall_time(), tzinfo=tz).astimezone(UTC)
    end = datetime.combine(last_day + timedelta(days=1), wall_time(), tzinfo=tz).astimezone(UTC)
    # Local days can add up to an hour more than the bound across a clock change: held to it.
    end = min(end, start + timedelta(days=CALENDAR_WINDOW_MAX_DAYS))

    try:
        granted = await backend.data_consent(principal, DataConsentKind.CALENDAR)
    except Exception as exc:
        # Only the class: an exception's text can carry identifiers (INV-003).
        logger.warning("reading the caller's calendar consent failed: %s", type(exc).__name__)
        raise CalendarUnreadable() from exc
    if not granted:
        raise CalendarNotPermitted()

    try:
        window = await backend.calendar_window(principal, start=start, end=end, time_zone=zone)
    except CalendarUnavailable:
        raise
    except Exception as exc:
        logger.warning("reading the caller's calendar failed: %s", type(exc).__name__)
        raise CalendarUnreadable() from exc

    instant = now if now is not None else datetime.now(UTC)
    items = [
        _calendar_item(entry, window.calendar_names, tz, instant)
        for entry in window.entries
        if not entry.is_booking
    ]
    bookings = sum(1 for e in window.entries if e.is_booking and e.status != "cancelled")
    answer: dict[str, Any] = {"timezone": zone, "items": items[:CALENDAR_LIST_LIMIT]}
    if len(items) > CALENDAR_LIST_LIMIT:
        answer["not_listed"] = (
            f"{len(items) - CALENDAR_LIST_LIMIT} more in this stretch are not listed: read a "
            "shorter stretch to hear them."
        )
    if bookings:
        answer["bookings"] = (
            f"{bookings} of the caller's bookings fall in this stretch too. They are not listed "
            "here: name them from my_bookings, and say each one once."
        )
    return answer


def _usable_zone(zone: str | None) -> str:
    """``zone`` when it is a real IANA name, else ``"UTC"`` — which the answer then states."""
    if zone:
        try:
            ZoneInfo(zone)
        except (ZoneInfoNotFoundError, ValueError):
            return "UTC"
        return zone
    return "UTC"


def _calendar_item(
    entry: CalendarEntry, names: dict[str, str], tz: ZoneInfo, now: datetime
) -> dict[str, Any]:
    """One item as the model reads it: title, kind, calendar and a spoken time — no identifier,
    no ISO time (INV-003). A state is said only when it is not the ordinary one."""
    item: dict[str, Any] = {"title": entry.title, "kind": entry.kind}
    calendar = names.get(entry.calendar_id) if entry.calendar_id else None
    if calendar:
        item["calendar"] = calendar
    item["when"] = _calendar_when(entry, tz, now)
    if entry.location_name:
        item["where"] = entry.location_name
    if entry.status != "confirmed":
        item["status"] = entry.status
    if entry.completed:
        item["done"] = True
    return item


def _spoken_calendar_date(day: date, tz: ZoneInfo, now: datetime) -> str:
    return _spoken_date(datetime.combine(day, wall_time(12), tzinfo=tz), now=now)


def _calendar_when(entry: CalendarEntry, tz: ZoneInfo, now: datetime) -> str:
    """When an item is, on the caller's own clock, as a person says it — and, for a timed item set
    on a clock that reads differently (its own ``time_zone``), on that clock too: "…, from four in
    the morning until five in the morning your time, which is Monday the sixteenth of November,
    from six in the evening until seven in the evening London time"
    (docs/timezone-system-proposal.md, rule 6). An all-day item is a date, the same everywhere.
    """
    here = _calendar_when_on(entry, tz, now)
    own = usable_zone(entry.time_zone)
    if entry.all_day or entry.start_at is None or own is None:
        return here
    own_tz = ZoneInfo(own)
    moments = [m for m in (entry.start_at, entry.end_at) if m is not None]
    if same_clock(moments, tz, own_tz):
        return here
    there = _calendar_when_on(entry, own_tz, now)
    if there.startswith("due ") and here.startswith("due "):
        there = there.removeprefix("due ")
    return f"{here} your time, which is {there} {zone_place(own)} time"


def _calendar_when_on(entry: CalendarEntry, tz: ZoneInfo, now: datetime) -> str:
    """When an item is, on ``tz``'s clock, as a person says it."""
    start = entry.start_at.astimezone(tz) if entry.start_at is not None else None
    first = entry.start_date or (start.date() if start is not None else None)
    if entry.kind in ("task", "reminder"):
        if entry.all_day or start is None:
            return f"due {_spoken_calendar_date(first, tz, now)}" if first else "with no due time"
        return f"due {_spoken_date(start, now=now)} at {_spoken_time(start)}"
    if entry.all_day and first is not None:
        last = entry.end_date - timedelta(days=1) if entry.end_date else first
        if last <= first:
            return f"{_spoken_calendar_date(first, tz, now)}, all day"
        return (
            f"all day from {_spoken_calendar_date(first, tz, now)} until "
            f"{_spoken_calendar_date(last, tz, now)}"
        )
    if start is None or entry.start_at is None:
        return "at a time that could not be read"
    if entry.end_at is None or entry.end_at <= entry.start_at:
        return f"{_spoken_date(start, now=now)} at {_spoken_time(start)}"
    end = entry.end_at.astimezone(tz)
    if start.date() == end.date():
        return (
            f"{_spoken_date(start, now=now)}, from {_spoken_time(start)} until {_spoken_time(end)}"
        )
    return (
        f"from {_spoken_date(start, now=now)} at {_spoken_time(start)} until "
        f"{_spoken_date(end, now=now)} at {_spoken_time(end)}"
    )


# --- Finding the item a calendar write is about (concierge-calendar-write T6) ------------------
#
# A write names an item the caller described ("move the dentist"), so the concierge first finds
# it: a READ over the caller's items, from 30 days back to a year ahead on their own clock (A4),
# every page of every window (FR-040). What it finds reaches the model only by handle (INV-002);
# the tool wrapper substitutes the ids this returns.

MATCH_DAYS_BACK = 30
MATCH_DAYS_AHEAD = 365
# Local days per window read. One under the backend's 62-day bound, so a window that gains an
# hour at a clock change still fits it, and consecutive windows meet with no gap between them.
MATCH_WINDOW_DAYS = CALENDAR_WINDOW_MAX_DAYS - 1
# A window that claims more pages than this is not read to the end: the result is uncertain.
MATCH_MAX_PAGES = 100

# Words that say nothing about which item is meant ("the dentist", "my yoga").
_FILLER_WORDS = frozenset({"a", "an", "the", "my", "our", "to", "with", "for", "at", "on", "of"})
# How a caller says an item, not a word of its title: "delete my gym session" means the item called
# "Gym" (golden CA-03). Dropped from what must match unless nothing else was said.
_SAID_NOT_TITLED = frozenset({"session", "event", "reminder", "task", "appointment"})

_MATCH_SAY = {
    "one": "One item fits. Nothing has been changed yet.",
    "several": (
        "Several items fit. Read each one to the caller with its when and calendar, and ask "
        "which one they mean. Nothing has been changed."
    ),
    "none": (
        "Nothing in the caller's calendar fits that, from a month ago to a year ahead. Tell them "
        "so and that nothing has been changed; offer to add it instead, and do not ask whether it "
        "is under another name or on another day."
    ),
    "uncertain": (
        "Part of the caller's calendar could not be read just now, so it is not known which items "
        "fit. Tell them it could not be fully checked, and change nothing for this request."
    ),
    "next_or_every": (
        "This item repeats. Ask the caller whether they mean the next one or every one. Nothing "
        "has been changed."
    ),
}
_BOOKING_FITS = (
    "A booking of the caller's fits this description too. A booking is not a calendar item: "
    "find it with my_bookings and change it with the booking tools."
)


def _title_words(text: str) -> list[str]:
    words = ["".join(ch for ch in w if ch.isalnum()) for w in text.casefold().split()]
    return [_singular(w) for w in words if w]


def _singular(word: str) -> str:
    if word.endswith("'s"):
        word = word[:-2]
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _title_fits(wanted: list[str], title: str) -> bool:
    """Every word the caller used for it is a word of the title (any case, plural or not)."""
    have = set(_title_words(title))
    return all(word in have for word in wanted)


def _on_day(entry: CalendarEntry, day: date, tz: ZoneInfo) -> bool:
    """Whether ``entry`` is on the caller's local ``day``: an all-day item over it, a moment in
    it, or a timed item overlapping it."""
    if entry.all_day and entry.start_date is not None:
        last = entry.end_date - timedelta(days=1) if entry.end_date else entry.start_date
        return entry.start_date <= day <= max(last, entry.start_date)
    if entry.start_at is None:
        return False
    begins = datetime.combine(day, wall_time(), tzinfo=tz)
    ends = datetime.combine(day + timedelta(days=1), wall_time(), tzinfo=tz)
    if entry.end_at is None or entry.end_at <= entry.start_at:
        return begins <= entry.start_at < ends
    return entry.start_at < ends and entry.end_at > begins


def _match_windows(
    first_day: date, last_day: date, tz: ZoneInfo
) -> list[tuple[datetime, datetime]]:
    """``[first_day, last_day]`` as consecutive UTC windows of at most :data:`MATCH_WINDOW_DAYS`
    local days, each starting where the one before ends."""
    windows: list[tuple[datetime, datetime]] = []
    day = first_day
    while day <= last_day:
        stop = min(day + timedelta(days=MATCH_WINDOW_DAYS), last_day + timedelta(days=1))
        windows.append(
            (
                datetime.combine(day, wall_time(), tzinfo=tz).astimezone(UTC),
                datetime.combine(stop, wall_time(), tzinfo=tz).astimezone(UTC),
            )
        )
        day = stop
    return windows


async def _read_match_window(
    principal: Principal, backend: BookingBackend, start: datetime, end: datetime, zone: str
) -> tuple[list[CalendarEntry], bool]:
    """Every page of one window, and whether it was read whole. A page that fails ends the
    window as cut off; a backend serving no calendar raises."""
    entries: list[CalendarEntry] = []
    page = 1
    while True:
        try:
            answer = await backend.calendar_window_page(
                principal, start=start, end=end, time_zone=zone, page=page
            )
        except CalendarUnavailable:
            raise
        except Exception as exc:
            # Only the class: an exception's text can carry identifiers (INV-002).
            logger.warning("reading a calendar window page failed: %s", type(exc).__name__)
            return entries, False
        entries.extend(answer.entries)
        if page >= answer.pages:
            return entries, True
        if page >= MATCH_MAX_PAGES:
            logger.warning("a calendar window has more than %d pages; not read", MATCH_MAX_PAGES)
            return entries, False
        page += 1


async def find_calendar_items(
    principal: Principal,
    backend: BookingBackend,
    *,
    kind: str | None = None,
    title: str | None = None,
    day: date | None = None,
    calendar: str | None = None,
    caller_timezone: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """The caller's own items that fit their description, for a write to act on (FR-039).

    Kind, title words, day (the caller's local day) and calendar (by name) each narrow the match,
    as far as stated. Read behind the calendar consent, fresh, exactly as ``my_calendar`` is;
    then the calendar list once (for names), then every page of every window from
    :data:`MATCH_DAYS_BACK` days back to :data:`MATCH_DAYS_AHEAD` ahead (FR-040). Read only:
    nothing is ever written here.

    ``outcome`` is ``one``, ``several`` (listed, ask which: FR-017), ``none`` (FR-018),
    ``uncertain`` (some page or window could not be read: never ``one`` or ``none``, FR-041) or
    ``next_or_every`` (a repeating item named with no day: ask, FR-037). A repeating item is one
    match; with a day named, the occurrence on it is the match and carries its ``recurrence_id``.
    A booking is never a match (FR-019); when one fits, ``bookings`` names the booking flow.

    Each match carries the REAL ``item_id``/``calendar_id``/``recurrence_id``: the tool wrapper
    swaps them for handles before anything reaches the model (INV-002).
    """
    check_enabled("find_calendar_items", side_effecting=False)
    wanted_kind = kind.strip().lower() if kind and kind.strip() else None
    if wanted_kind == "booking":
        return {"outcome": "none", "matches": [], "bookings": _BOOKING_FITS}
    if wanted_kind is not None and wanted_kind not in CALENDAR_ITEM_KINDS:
        raise BackendError(
            f"{kind!r} is not something a calendar holds: use event, task or reminder, or leave "
            "the kind out. Nothing was read."
        )
    words = _title_words(title) if title else []
    words = [w for w in words if w not in _FILLER_WORDS] or words
    words = [w for w in words if w not in _SAID_NOT_TITLED] or words
    wanted_calendar = calendar.strip().casefold() if calendar and calendar.strip() else None

    zone = _usable_zone(caller_timezone)
    tz = ZoneInfo(zone)
    instant = now if now is not None else datetime.now(UTC)

    try:
        granted = await backend.data_consent(principal, DataConsentKind.CALENDAR)
    except Exception as exc:
        logger.warning("reading the caller's calendar consent failed: %s", type(exc).__name__)
        raise CalendarUnreadable() from exc
    if not granted:
        raise CalendarNotPermitted()

    whole = True
    try:
        names = dict((await backend.calendars(principal)).names)
    except Exception as exc:
        logger.warning("reading the caller's calendar list failed: %s", type(exc).__name__)
        names = {}
        # Without names a calendar the caller named cannot be told apart from another.
        whole = wanted_calendar is None

    today = instant.astimezone(tz).date()
    windows = _match_windows(
        today - timedelta(days=MATCH_DAYS_BACK), today + timedelta(days=MATCH_DAYS_AHEAD), tz
    )
    reads = await asyncio.gather(
        *(_read_match_window(principal, backend, start, end, zone) for start, end in windows)
    )

    seen: set[tuple[str | None, str | None, datetime | None, date | None]] = set()
    series: dict[str, list[CalendarEntry]] = {}
    booking_fits = False
    for entries, read_whole in reads:
        whole = whole and read_whole
        for entry in entries:
            if not _title_fits(words, entry.title):
                continue
            if day is not None and not _on_day(entry, day, tz):
                continue
            if entry.is_booking:
                booking_fits = booking_fits or entry.status != "cancelled"
                continue
            if wanted_kind is not None and entry.kind != wanted_kind:
                continue
            name = names.get(entry.calendar_id or "")
            if wanted_calendar is not None and (name or "").casefold() != wanted_calendar:
                continue
            if entry.item_id is None or entry.calendar_id is None:
                # Fits, but cannot be acted on or told apart: not "the" item, not "none" either.
                whole = False
                continue
            key = (entry.item_id, entry.recurrence_id, entry.start_at, entry.start_date)
            if key in seen:  # an item over a window boundary is in both windows
                continue
            seen.add(key)
            series.setdefault(entry.item_id, []).append(entry)

    matches: list[tuple[datetime, dict[str, Any]]] = []
    for occurrences in series.values():
        occurrences.sort(key=lambda e: _entry_moment(e, tz))
        repeats = any(e.recurrence_id for e in occurrences)
        if repeats and day is None:
            upcoming = [e for e in occurrences if _entry_moment(e, tz) >= instant]
            shown = upcoming[0] if upcoming else occurrences[-1]
        else:
            shown = occurrences[0]
        match: dict[str, Any] = {"title": shown.title, "kind": shown.kind}
        if name := names.get(shown.calendar_id or ""):
            match["calendar"] = name
        match["when"] = _calendar_when(shown, tz, instant)
        match["item_id"] = shown.item_id
        match["calendar_id"] = shown.calendar_id
        if repeats and day is not None and shown.recurrence_id:
            match["recurrence_id"] = shown.recurrence_id
        match["repeats"] = repeats
        matches.append((_entry_moment(shown, tz), match))
    matches.sort(key=lambda pair: pair[0])
    listed = [match for _, match in matches]

    if not whole:
        outcome = "uncertain"
    elif not listed:
        outcome = "none"
    elif len(listed) > 1:
        outcome = "several"
    elif listed[0]["repeats"] and day is None:
        outcome = "next_or_every"
    else:
        outcome = "one"
    answer: dict[str, Any] = {"outcome": outcome, "matches": listed, "say": _MATCH_SAY[outcome]}
    if booking_fits:
        answer["bookings"] = _BOOKING_FITS
    return answer


def _entry_moment(entry: CalendarEntry, tz: ZoneInfo) -> datetime:
    """When ``entry`` begins, as an instant, for ordering (an all-day item at its day's start)."""
    if entry.start_at is not None:
        return entry.start_at
    if entry.start_date is not None:
        return datetime.combine(entry.start_date, wall_time(), tzinfo=tz)
    return datetime.max.replace(tzinfo=UTC)


# --- The caller's own calendar items: unheld writes (ADR-0008 addendum 2026-11-06) ------------
#
# A calendar item write is NOT a hold: it is saved when the capability returns, with no confirm
# step, and the answer is the report-back the reply is written from (Constitution P5's calendar
# exemption). Every write reads the calendar consent first, afresh (FR-025, FR-026).


async def require_calendar_write_consent(principal: Principal, backend: BookingBackend) -> None:
    """Refuse a calendar write unless the caller's calendar consent is granted RIGHT NOW.

    Read fresh before every write, never cached (FR-026): a consent withdrawn between two writes in
    one turn stops the second. Not granted (withdrawn or never given) is
    :class:`CalendarWriteNotPermitted`, which tells the caller where to turn calendar access on; a
    consent that cannot be read is :class:`CalendarWriteUnchecked` — unknown is not a yes. Either
    way no write request is made.
    """
    try:
        granted = await backend.data_consent(principal, DataConsentKind.CALENDAR)
    except Exception as exc:
        # Only the class: an exception's text can carry identifiers (INV-002).
        logger.warning("reading the caller's calendar consent failed: %s", type(exc).__name__)
        raise CalendarWriteUnchecked() from exc
    if not granted:
        raise CalendarWriteNotPermitted()


def resolve_write_calendar(calendars: CalendarList, name: str | None) -> tuple[str, str]:
    """The calendar a new item goes to, as ``(id, name)``: the one the caller named (any case),
    else their default. A name the caller does not have is refused with the names they do have,
    and nothing is written."""
    writable = calendars.writable()
    if name is not None and name.strip():
        wanted = name.strip().casefold()
        for calendar_id, calendar_name in writable.items():
            if calendar_name.casefold() == wanted:
                return calendar_id, calendar_name
        have = ", ".join(sorted(writable.values())) or "none they can add to"
        raise BackendError(
            f"Not saved: the caller has no calendar called {name.strip()!r}. Their calendars "
            f"are: {have}. Ask which one they mean."
        )
    if calendars.default_id is not None and calendars.default_id in writable:
        return calendars.default_id, writable[calendars.default_id]
    if len(writable) == 1:
        ((calendar_id, calendar_name),) = writable.items()
        return calendar_id, calendar_name
    have = ", ".join(sorted(writable.values())) or "none they can add to"
    raise BackendError(f"Not saved: ask which calendar to use. Their calendars are: {have}.")


def calendar_report(
    entry: CalendarEntry, calendar_name: str, tz: ZoneInfo, now: datetime
) -> dict[str, Any]:
    """The report-back for one saved write (FR-021): kind, title, when — said the way
    ``my_calendar`` says it, on the caller's own clock — and the calendar's name. No identifier
    and no ISO time (INV-002)."""
    return {
        "kind": entry.kind,
        "title": entry.title,
        "when": _calendar_when(entry, tz, now),
        "calendar": calendar_name,
    }


def new_item_draft(
    *,
    kind: str,
    title: str,
    zone: str,
    day: date | None,
    start: wall_time | None,
    end: wall_time | None,
    due: wall_time | None,
    all_day: bool,
    notes: str | None,
    location: str | None,
    alerts: tuple[int, ...] | None,
    repeat: str | None,
) -> CalendarItemDraft:
    """A new item from what the caller stated, on their own wall clock, filled the way the app
    fills one (FR-004..FR-009, FR-035). What cannot be placed is asked for, never guessed.

    - An event needs a day (FR-006). It is all day only when ``all_day`` says so, ending the next
      day as Go's exclusive end wants (FR-004); a day with no time and no ``all_day`` is asked
      about, never turned into a whole-day block. A start with no end ends one hour later on the
      wall clock (FR-005), so a clock change in between does not move it; an end before the start
      is past midnight only when that keeps it within 12 hours, else the pair is a misread and is
      asked about.
    - A task with no due date has none (FR-007); a day with no time is an all-day due date.
    - A reminder needs a time (FR-008) and a day; with no alert stated it carries one at its own
      time (FR-035), because Go refuses a reminder with none.
    - Notes, location, alerts and repeat are carried only as stated (FR-009).
    """
    if kind == "event":
        if day is None:
            raise BackendError(
                "Not saved: an event needs a day. Ask the caller which day it is on; nothing was "
                "written."
            )
        if all_day:
            first: datetime | date | None = day
            last: datetime | date | None = day + timedelta(days=1)
        elif start is None and end is None:
            # Never silently all day: a time the model dropped would otherwise become a whole-day
            # block. The caller says which — a time, or "all day".
            raise BackendError(
                "Not saved: no time was given for this event. Ask the caller what time it starts "
                "(and ends), or whether it is all day — then pass all_day only if they say so. "
                "Nothing was written."
            )
        elif start is None:
            raise BackendError(
                "Not saved: an end time needs a start time. Ask the caller what time it starts; "
                "nothing was written."
            )
        else:
            begins = datetime.combine(day, start)
            if end is None:
                ends = begins + timedelta(hours=1)
            else:
                ends = datetime.combine(day, end)
                if ends <= begins:
                    ends += timedelta(days=1)
                    # Past midnight is real (22:00 to 02:00); 17:00 to 08:00 is a half-day misread.
                    if ends - begins > _OVERNIGHT_MAX:
                        raise BackendError(
                            f"Not saved: it ends ({end.strftime('%H:%M')}) before it starts "
                            f"({start.strftime('%H:%M')}). Check both are 24-hour times on the "
                            "same half of the day — 5 to 8 pm is 17:00 to 20:00 — or ask the "
                            "caller. Nothing was written."
                        )
            first, last = begins, ends
        return CalendarItemDraft(
            kind=kind,
            title=title,
            time_zone=zone,
            all_day=isinstance(first, date) and not isinstance(first, datetime),
            start=first,
            end=last,
            notes=notes,
            location=location,
            alerts=alerts,
            repeat=repeat,
        )

    if kind == "reminder" and (due is None or all_day):
        what = "what time" if day is not None else "which day and what time"
        # Golden round 5, FX-17 (CA-10): "this evening" is a time to pick, not to ask about.
        raise BackendError(
            "Not saved: a reminder needs a time. If the caller named a part of the day, pick its "
            "time (morning 09:00, afternoon 15:00, evening 18:00), call add_calendar_item again "
            "with it, and say the time you chose. Ask the caller "
            f"{what} to remind them only when they gave no time words at all. Nothing was written."
        )
    if day is None and due is not None:
        raise BackendError(
            "Not saved: a time needs a day. Ask the caller which day they mean; nothing was "
            "written."
        )
    due_at: datetime | date | None = None
    if day is not None:
        due_at = day if (due is None or all_day) else datetime.combine(day, due)
    if kind == "reminder" and not alerts:
        alerts = (0,)
    return CalendarItemDraft(
        kind=kind,
        title=title,
        time_zone=zone,
        all_day=due_at is not None and not isinstance(due_at, datetime),
        due=due_at,
        notes=notes,
        location=location,
        alerts=alerts,
        repeat=repeat,
    )


# The longest an event may run past midnight from a stated start and end before the pair is
# treated as a misread rather than an overnight event.
_OVERNIGHT_MAX = timedelta(hours=12)


def draft_is_timed(draft: CalendarItemDraft) -> bool:
    """Whether ``draft`` carries a wall-clock time, and so needs the caller's zone (FR-050)."""
    return any(isinstance(v, datetime) for v in (draft.start, draft.end, draft.due))


def _known_zone(zone: str | None) -> str | None:
    """``zone`` when it is a real IANA name, else ``None``: unlike a read, a write never falls
    back to UTC (FR-050)."""
    if not zone or not zone.strip():
        return None
    try:
        ZoneInfo(zone.strip())
    except (ZoneInfoNotFoundError, ValueError):
        return None
    return zone.strip()


# Words that say nothing about WHICH item a title names, beyond the filler a match ignores.
_GENERIC_TITLE_WORDS = _FILLER_WORDS | frozenset({"event", "reminder", "task", "appointment"})


# A title's anchor: what it is before, after or ahead of is another item, not this one ("Buy
# flowers before dinner with Sam" is a reminder about the flowers, golden CQ-02).
_ANCHOR = re.compile(r"\b(?:before|after|ahead\s+of|until|till)\b", re.IGNORECASE)


def _own_words(title: str) -> set[str]:
    """The words of ``title`` that name it, not its anchor: those before "before", "after", "ahead
    of", "until" (the whole title when it starts with one, or has none)."""
    head = _ANCHOR.split(title, maxsplit=1)[0]
    return set(_title_words(head if head.strip() else title)) - _GENERIC_TITLE_WORDS


def _similar_titles(a: str, b: str) -> bool:
    """Whether two titles plausibly name the same thing: one's words all in the other ("Concert"
    / "School concert"), or at least half of all their words shared ("Swim class Ella" / "Ella
    swim lesson"). Case, plurals and filler words are ignored, and so is a title's anchor: "Buy
    flowers before dinner with Sam" is not "Dinner with Sam" (golden CQ-02, where the reminder
    was asked about as a possible duplicate and deferred)."""
    left = _own_words(a)
    right = _own_words(b)
    if not left or not right:
        return False
    shared = left & right
    return shared in (left, right) or len(shared) * 2 >= len(left | right)


def _entry_days(entry: CalendarEntry, tz: ZoneInfo) -> tuple[date, date] | None:
    """The first and last local day ``entry`` touches, or ``None`` when it has no date."""
    if entry.start_date is not None:
        last = entry.end_date - timedelta(days=1) if entry.end_date else entry.start_date
        return entry.start_date, max(last, entry.start_date)
    if entry.start_at is None:
        return None
    first = entry.start_at.astimezone(tz).date()
    ends = entry.end_at if entry.end_at and entry.end_at > entry.start_at else entry.start_at
    # An end at exactly midnight belongs to the day before.
    last = (
        (ends - timedelta(microseconds=1)).astimezone(tz).date() if ends > entry.start_at else first
    )
    return first, max(first, last)


def _blocks_time(entry: CalendarEntry) -> bool:
    """Whether ``entry`` occupies a stretch of the clock: a timed event or booking, live."""
    return (
        entry.kind in ("event", "booking")
        and not entry.all_day
        and entry.status != "cancelled"
        and entry.start_at is not None
        and entry.end_at is not None
        and entry.end_at > entry.start_at
    )


async def existing_conflicts(
    principal: Principal,
    backend: BookingBackend,
    new: CalendarEntry,
    zone: str,
    names: dict[str, str],
    now: datetime,
) -> dict[str, Any] | None:
    """What already on the caller's calendar could make ``new`` a mistake: ``{}`` when nothing,
    the ask (``outcome`` ``possible_duplicate`` or ``clash``) when something, and ``None`` when
    the day could not be read whole — the write then goes ahead, said to be unchecked.

    Reads every page of the new item's local day(s) across all of the caller's calendars. A
    duplicate is a live item (not a booking) on the same day with a similar title, whatever its
    kind — "add the school concert" twice is the same concert even if one was saved as a
    reminder. A clash is a timed event or live booking overlapping a timed event's own time; only
    an event takes up time, so a task or reminder never clashes. Only title, when and calendar
    are said (INV-002: no identifier leaves here).
    """
    tz = ZoneInfo(zone)
    days = _entry_days(new, tz)
    if days is None:
        return {}
    first, last = days
    start = datetime.combine(first, wall_time(), tzinfo=tz).astimezone(UTC)
    end = datetime.combine(last + timedelta(days=1), wall_time(), tzinfo=tz).astimezone(UTC)
    try:
        entries, whole = await _read_match_window(principal, backend, start, end, zone)
    except Exception as exc:  # noqa: BLE001 — a failed check never blocks the write
        logger.warning(
            "reading the day for a calendar duplicate check failed: %s", type(exc).__name__
        )
        return None
    if not whole:
        return None

    def said(entry: CalendarEntry) -> dict[str, Any]:
        item: dict[str, Any] = {"title": entry.title, "kind": entry.kind}
        item["when"] = _calendar_when(entry, tz, now)
        if name := names.get(entry.calendar_id or ""):
            item["calendar"] = name
        return item

    duplicates: list[dict[str, Any]] = []
    clashes: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for entry in entries:
        if entry.status == "cancelled":
            continue
        entry_days = _entry_days(entry, tz)
        same_day = entry_days is not None and entry_days[0] <= last and entry_days[1] >= first
        if not same_day:
            continue
        described = said(entry)
        key = (described["title"], described["when"])
        if key in seen:
            continue
        if not entry.is_booking and _similar_titles(new.title, entry.title):
            seen.add(key)
            duplicates.append(described)
            continue
        if (
            _blocks_time(new)
            and _blocks_time(entry)
            and entry.start_at < new.end_at  # type: ignore[operator]
            and entry.end_at > new.start_at  # type: ignore[operator]
        ):
            seen.add(key)
            clashes.append(described)

    if duplicates:
        return {
            "outcome": "possible_duplicate",
            "saved": False,
            "new_item": said(new),
            "already_there": duplicates[:CALENDAR_CONFLICT_LIMIT],
            "clashes_with": clashes[:CALENDAR_CONFLICT_LIMIT],
            "say": (
                "Not saved yet: something like this is already in their calendar that day. Tell "
                "them what is there (title, when, calendar) and ask whether it is the SAME one or "
                "a NEW one. Same one: add nothing — if its details differ, offer to change that "
                "one instead (find_calendar_items, then change_calendar_item). New one: call "
                "add_calendar_item again with the same details and add_anyway=true."
            ),
        }
    if clashes:
        return {
            "outcome": "clash",
            "saved": False,
            "new_item": said(new),
            "clashes_with": clashes[:CALENDAR_CONFLICT_LIMIT],
            "say": (
                "Not saved yet: this time overlaps what is listed in clashes_with. Tell them what "
                "it overlaps and ask what they want: add it anyway (call add_calendar_item again "
                "with add_anyway=true), pick another time, or move the other item."
            ),
        }
    return {}


# The most existing items one duplicate or clash answer lists.
CALENDAR_CONFLICT_LIMIT = 5


async def add_calendar_item(
    principal: Principal,
    backend: BookingBackend,
    *,
    kind: str,
    title: str,
    day: date | None = None,
    start: wall_time | None = None,
    end: wall_time | None = None,
    due: wall_time | None = None,
    calendar: str | None = None,
    all_day: bool = False,
    notes: str | None = None,
    location: str | None = None,
    alerts: tuple[int, ...] | None = None,
    repeat: str | None = None,
    caller_timezone: str | None = None,
    stated_timezone: str | None = None,
    uid: str | None = None,
    add_anyway: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Create one event, task or reminder in the caller's own calendar, saved at once and
    reported back (FR-001, FR-020, FR-021). Not a hold: there is no confirm step for an item.

    Order, each step before the next can cost anything: the kill switches (read-only mode refuses
    in calendar words, FR-048), the kind, then the calendar consent read afresh (FR-025, FR-026) —
    not granted, no calendar request at all — then the caller's calendars (the named one, else the
    default), then the one create. Scoped by the principal alone; times are the caller's wall
    clock in their own zone (``stated_timezone`` when the caller stated one, else
    ``caller_timezone``). An item that cannot be placed — no day for an event, no time for a
    reminder (FR-006, FR-008) — or a timed one with no known zone (FR-050, never UTC) is asked
    about before the calendars are read, and nothing is written. ``uid`` (from
    :func:`calendar_item_uid`) rides the create so a retried or replayed one lands once (FR-029).
    ``now`` decides only whether the spoken date names its year.

    Before the create, the caller's items on the same day(s) are read (every calendar, bookings
    included): an item with a similar title that day is a possible DUPLICATE, and a timed event
    overlapping this one's time is a CLASH. Either answers ``outcome`` ``possible_duplicate`` /
    ``clash`` with what was found and writes nothing, so the caller decides — same one, a new one,
    a different time. ``add_anyway`` (they heard it and still want it added) skips the check. A
    day that cannot be read does not block the write: the report says it was not checked.
    """
    check_calendar_write_enabled("add_calendar_item")
    if kind not in CALENDAR_ITEM_KINDS:
        raise BackendError(
            f"Not saved: {kind!r} is not something a calendar holds. Use event, task or reminder."
        )
    if not title.strip():
        raise BackendError("Not saved: the item needs a title. Ask the caller what to call it.")
    # Go reads only an RRULE: a spoken repeat is turned into one, as an edit's is.
    rule = calendar_repeat_rule(repeat, verb="saved") if repeat is not None else None
    await require_calendar_write_consent(principal, backend)

    if stated_timezone is not None:
        known_zone = _known_zone(stated_timezone)
        if known_zone is None:
            raise BackendError(
                f"Not saved: {stated_timezone!r} is not a time zone that can be used. Ask the "
                "caller which time zone they are in, by city; nothing was written."
            )
    else:
        known_zone = _known_zone(caller_timezone)
    # An untimed item (all-day, or a task with no due) needs no zone; UTC only names its dates.
    zone = known_zone or "UTC"
    draft = new_item_draft(
        kind=kind,
        title=title.strip(),
        zone=zone,
        day=day,
        start=start,
        end=end,
        due=due,
        all_day=all_day,
        notes=notes,
        location=location,
        alerts=alerts,
        repeat=rule,
    )
    if uid is not None:
        draft = replace(draft, uid=uid)
    if known_zone is None and draft_is_timed(draft):
        raise BackendError(
            "Not saved: the caller's time zone is not known, so the time cannot be placed on "
            "their calendar. Ask them which time zone they are in; nothing was written."
        )
    calendars = await backend.calendars(principal)
    calendar_id, calendar_name = resolve_write_calendar(calendars, calendar)
    instant = now if now is not None else datetime.now(UTC)
    checked = True
    if not add_anyway:
        conflicts = await existing_conflicts(
            principal, backend, draft_entry(draft), zone, dict(calendars.names), instant
        )
        if conflicts is None:
            checked = False
        elif conflicts:
            return conflicts
    saved = await backend.create_calendar_item(principal, calendar_id, draft)
    # Said on the caller's own clock, and on the item's too when the caller named another zone.
    report_zone = ZoneInfo(_known_zone(caller_timezone) or zone)
    report = calendar_report(
        draft_entry(draft, saved.calendar_id), calendar_name, report_zone, instant
    )
    if not checked:
        report["checked_for_duplicates"] = False
    # The REAL id, so a follow-up edit can name what was just made: the tool wrapper swaps it for
    # a handle before the report reaches the model (INV-002).
    report["item_id"] = saved.item_id
    return report


# --- Changing one of the caller's items (concierge-calendar-write T7) -------------------------
#
# The item is named by the handles ``find_calendar_items`` issued, resolved by the tool wrapper.
# Every change reads the item first and names the version read (FR-046); the scope is the one the
# caller named and never a wider one (FR-038).

CALENDAR_CHANGE_SCOPES = ("this", "following", "series")

# Go's iCalendar priority (``items.go`` ``validPriority``): 1 high, 5 medium, 9 low, 0 none.
_PRIORITIES = {
    "high": 1,
    "urgent": 1,
    "important": 1,
    "medium": 5,
    "normal": 5,
    "low": 9,
    "none": 0,
    "no": 0,
    "0": 0,
    "1": 1,
    "5": 5,
    "9": 9,
}

# A spoken repeat as an RFC 5545 RRULE, the only form Go's ``ParseRule`` reads.
_REPEATS = {
    "daily": "FREQ=DAILY",
    "every day": "FREQ=DAILY",
    "weekdays": "FREQ=WEEKLY;BYDAY=MO,TU,WE,TH,FR",
    "every weekday": "FREQ=WEEKLY;BYDAY=MO,TU,WE,TH,FR",
    "weekly": "FREQ=WEEKLY",
    "every week": "FREQ=WEEKLY",
    "fortnightly": "FREQ=WEEKLY;INTERVAL=2",
    "biweekly": "FREQ=WEEKLY;INTERVAL=2",
    "every two weeks": "FREQ=WEEKLY;INTERVAL=2",
    "every other week": "FREQ=WEEKLY;INTERVAL=2",
    "monthly": "FREQ=MONTHLY",
    "every month": "FREQ=MONTHLY",
    "yearly": "FREQ=YEARLY",
    "annually": "FREQ=YEARLY",
    "every year": "FREQ=YEARLY",
}

CALENDAR_CHANGE_NO_LONGER_MATCHES = (
    "Not changed: that item changed in the caller's calendar while this was being done (it was "
    "renamed, moved or deleted there), so it no longer matches what they described and nothing "
    "was changed. Tell them it changed, and ask what they want now."
)


def calendar_priority(value: str) -> int:
    """A stated priority as Go's value; anything else is asked about, before any request."""
    wanted = value.strip().casefold()
    if wanted in _PRIORITIES:
        return _PRIORITIES[wanted]
    raise BackendError(
        f"Not changed: {value.strip()!r} is not a priority the calendar keeps. Ask the caller "
        "whether it is high, medium or low; nothing was changed."
    )


def calendar_repeat_rule(value: str, *, verb: str = "changed") -> str:
    """A stated repeat as an RRULE — a spoken one from :data:`_REPEATS`, or an RRULE as given —
    since Go's ``ParseRule`` reads nothing else. Shared by every calendar write that sets a repeat
    (``verb`` is ``saved`` for a create, ``changed`` for an edit); anything else is asked about."""
    wanted = " ".join(value.strip().casefold().split())
    if wanted in _REPEATS:
        return _REPEATS[wanted]
    rule = value.strip().removeprefix("RRULE:").removeprefix("rrule:")
    if rule.upper().startswith("FREQ="):
        return rule.upper()
    raise BackendError(
        f"Not {verb}: {value.strip()!r} is not a repeat the calendar understands. Ask the caller "
        f"how often it repeats (daily, weekly, fortnightly, monthly or yearly); nothing was {verb}."
    )


def _resolve_target_calendar(calendars: CalendarList, name: str) -> tuple[str, str]:
    """The calendar the caller named to move an item to, as ``(id, name)``, among those that can
    be written; any other name is asked about with the names they do have."""
    wanted = name.strip().casefold()
    writable = calendars.writable()
    for calendar_id, calendar_name in writable.items():
        if calendar_name.casefold() == wanted:
            return calendar_id, calendar_name
    have = ", ".join(sorted(writable.values())) or "none that can be changed"
    raise BackendError(
        f"Not changed: the caller has no calendar called {name.strip()!r}. Their calendars are: "
        f"{have}. Ask which one they mean; nothing was changed."
    )


def _wall_in(value: datetime, source: ZoneInfo, target: ZoneInfo) -> datetime:
    """A naive wall time on ``source``'s clock as the same instant on ``target``'s clock (naive)."""
    return value.replace(tzinfo=source).astimezone(target).replace(tzinfo=None)


def _needs_zone() -> BackendError:
    return BackendError(
        "Not changed: the caller's time zone is not known, so the new time cannot be placed on "
        "their calendar. Ask them which time zone they are in; nothing was changed."
    )


def _moved_times(
    read: CalendarItemRead,
    *,
    day: date | None,
    start: wall_time | None,
    end: wall_time | None,
    due: wall_time | None,
    zone: str | None,
) -> dict[str, Any]:
    """The ``start``/``end``/``due`` (and, when an item turns timed, ``all_day``/``time_zone``)
    a change of day or time sets, on the item's own clock — the caller's times are on THEIR clock
    (``zone``) and are placed there first (FR-050: never a guessed zone). Unstated ends keep the
    item's length; an end before its start is the next day."""
    if day is None and start is None and end is None and due is None:
        return {}
    if read.kind != "event":
        return _moved_due(read, day=day, due=due or start, zone=zone)
    start = start or due
    if read.all_day and start is None and end is None:
        first = read.start if isinstance(read.start, date) else None
        last = read.end if isinstance(read.end, date) else None
        span = (last - first).days if first is not None and last is not None else 1
        assert day is not None
        return {"start": day, "end": day + timedelta(days=max(span, 1))}
    if zone is None:
        raise _needs_zone()
    caller = ZoneInfo(zone)
    if read.all_day or read.time_zone is None or not isinstance(read.start, datetime):
        # An all-day (or unplaced) event given a time becomes timed on the caller's clock.
        if start is None:
            raise BackendError(
                "Not changed: an end time needs a start time. Ask the caller what time it starts; "
                "nothing was changed."
            )
        base = day or (read.start if isinstance(read.start, date) else None)
        if base is None:
            raise BackendError(
                "Not changed: a time needs a day. Ask the caller which day they mean; nothing was "
                "changed."
            )
        begins = datetime.combine(base, start)
        ends = datetime.combine(base, end) if end is not None else begins + timedelta(hours=1)
        if ends <= begins:
            ends += timedelta(days=1)
        return {"all_day": False, "time_zone": zone, "start": begins, "end": ends}
    own = ZoneInfo(read.time_zone)
    old_start = read.start
    old_end = read.end if isinstance(read.end, datetime) else old_start + timedelta(hours=1)
    length = old_end - old_start if old_end > old_start else timedelta(hours=1)
    on_caller = _wall_in(old_start, own, caller)
    base = day or on_caller.date()
    if start is not None:
        begins_caller = datetime.combine(base, start)
    elif day is not None:
        begins_caller = datetime.combine(day, on_caller.time())
    else:
        begins_caller = on_caller
    begins = _wall_in(begins_caller, caller, own)
    if end is not None:
        ends_caller = datetime.combine(begins_caller.date(), end)
        if ends_caller <= begins_caller:
            ends_caller += timedelta(days=1)
        ends = _wall_in(ends_caller, caller, own)
    else:
        ends = begins + length
    return {"start": begins, "end": ends}


def _moved_due(
    read: CalendarItemRead, *, day: date | None, due: wall_time | None, zone: str | None
) -> dict[str, Any]:
    """A task's or reminder's new due, as :func:`_moved_times` places an event's."""
    old = read.due
    if due is None:
        if day is None:
            return {}
        if not isinstance(old, datetime):
            # Undated or all-day: the new due is a date.
            return {"due": day} if old is not None else {"due": day, "all_day": True}
        if read.time_zone is None:
            return {"due": datetime.combine(day, old.time())}
        if zone is None:
            raise _needs_zone()
        own, caller = ZoneInfo(read.time_zone), ZoneInfo(zone)
        on_caller = _wall_in(old, own, caller)
        return {"due": _wall_in(datetime.combine(day, on_caller.time()), caller, own)}
    if zone is None:
        raise _needs_zone()
    caller = ZoneInfo(zone)
    if isinstance(old, datetime) and read.time_zone is not None:
        own = ZoneInfo(read.time_zone)
        base = day or _wall_in(old, own, caller).date()
        return {"due": _wall_in(datetime.combine(base, due), caller, own)}
    on_day = day or (old if isinstance(old, date) else None)
    if on_day is None:
        raise BackendError(
            "Not changed: a time needs a day. Ask the caller which day they mean; nothing was "
            "changed."
        )
    return {"due": datetime.combine(on_day, due), "all_day": False, "time_zone": zone}


def _changed_entry(read: CalendarItemRead, change: CalendarItemChange) -> CalendarEntry:
    """The item as it is once ``change`` lands, as the calendar read would show it — for the
    report-back's ``when`` (FR-021), from what was read and what was sent, never re-read."""
    zone = change.time_zone or read.time_zone or "UTC"
    all_day = change.all_day if change.all_day is not None else read.all_day
    draft = CalendarItemDraft(
        kind=read.kind,
        title=change.title if change.title is not None else read.title,
        time_zone=zone,
        all_day=all_day,
        start=change.start if change.start is not None else read.start,
        end=change.end if change.end is not None else read.end,
        due=change.due if change.due is not None else read.due,
    )
    return draft_entry(draft)


async def _send_calendar_change(
    principal: Principal,
    backend: BookingBackend,
    *,
    calendar_id: str,
    item_id: str,
    change: CalendarItemChange,
    read: CalendarItemRead,
    recurrence_id: str | None,
    occurrence: str | None,
    following: bool,
) -> CalendarItemRead:
    """Send ``change`` naming the version ``read`` was served at (FR-046), at the scope given
    (``occurrence``, ``following``), and return the read it finally landed on.

    A stale version (FR-031) is read again; still the same kind and title, the same change is sent
    once more with the new version, else the caller is told and nothing more is sent (FR-032).
    Shared by every change to an existing item (an edit, a completion)."""

    async def send(version: str | None, *, retry_on_silence: bool) -> None:
        await backend.update_calendar_item(
            principal,
            calendar_id,
            item_id,
            change,
            etag=version,
            recurrence_id=occurrence,
            following=following,
            retry_on_silence=retry_on_silence,
        )

    return await _send_naming_version(
        principal,
        backend,
        calendar_id=calendar_id,
        item_id=item_id,
        read=read,
        recurrence_id=recurrence_id,
        send=send,
    )


async def _send_naming_version(
    principal: Principal,
    backend: BookingBackend,
    *,
    calendar_id: str,
    item_id: str,
    read: CalendarItemRead,
    recurrence_id: str | None,
    send: Callable[..., Awaitable[None]],
) -> CalendarItemRead:
    """Run one write on an existing item, ``send(version, retry_on_silence=...)``, naming the
    version ``read`` was served at (FR-046), and return the read it finally landed on.

    A stale version (FR-031) is read again; still the same kind and title, the same write is sent
    once more with the new version, else the caller is told and nothing more is sent (FR-032).
    Shared by every write to an existing item (an edit, a completion, a delete)."""
    try:
        await send(read.etag, retry_on_silence=True)
    except CalendarItemStale:
        # FR-031: read again; re-apply once only if it is still the item the caller described.
        try:
            again = await backend.calendar_item(
                principal, calendar_id, item_id, recurrence_id=recurrence_id
            )
        except CalendarChangeRefused as exc:
            raise BackendError(CALENDAR_CHANGE_NO_LONGER_MATCHES) from exc
        if again.kind != read.kind or again.title.casefold() != read.title.casefold():
            raise BackendError(CALENDAR_CHANGE_NO_LONGER_MATCHES) from None
        # The second write is the last: a second stale answer is not chased (FR-031).
        await send(again.etag, retry_on_silence=False)
        return again
    return read


async def change_calendar_item(
    principal: Principal,
    backend: BookingBackend,
    *,
    item_id: str,
    calendar_id: str,
    recurrence_id: str | None = None,
    scope: str = "this",
    title: str | None = None,
    day: date | None = None,
    start: wall_time | None = None,
    end: wall_time | None = None,
    due: wall_time | None = None,
    notes: str | None = None,
    location: str | None = None,
    alerts: tuple[int, ...] | None = None,
    repeat: str | None = None,
    priority: str | None = None,
    move_to_calendar: str | None = None,
    caller_timezone: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Change one of the caller's items, at the scope they named, and report it back (FR-011).

    Ids are the REAL ones the tool wrapper resolved from this conversation's handles. Order, each
    step before the next costs anything: the kill switches (FR-048), what was asked (scope,
    priority, repeat, a non-empty change), the calendar consent afresh (FR-025, FR-026), the
    caller's calendars (the move target, the report's calendar name), then the item read with its
    version, then the one change naming that version (FR-046).

    Scope (FR-014..016, FR-036, FR-038): ``this`` is the named occurrence (an item that does not
    repeat has only itself); ``following`` that occurrence and the later ones; ``series`` all of
    them. A repeat-rule change is from the named occurrence onward, or the series when none is
    named. Nothing is ever widened: ``this`` on a repeating item with no occurrence named, or
    ``following`` with none, is asked about and nothing is sent.

    A stale version (FR-031) is read again; still the same kind and title, the same change is sent
    once more with the new version, else the caller is told and nothing more is sent (FR-032).
    """
    check_calendar_write_enabled("change_calendar_item")
    wanted_scope = (scope or "this").strip().casefold()
    if wanted_scope not in CALENDAR_CHANGE_SCOPES:
        raise BackendError(
            f"Not changed: scope must be this, following or series, not {scope!r}. Nothing was "
            "changed."
        )
    if title is not None and not title.strip():
        raise BackendError("Not changed: the item needs a title. Ask the caller what to call it.")
    level = calendar_priority(priority) if priority is not None else None
    rule = calendar_repeat_rule(repeat) if repeat is not None else None
    moves = any(v is not None for v in (day, start, end, due))
    if not moves and all(
        v is None for v in (title, notes, location, alerts, level, rule, move_to_calendar)
    ):
        raise BackendError(
            "Not changed: nothing to change was given. Ask the caller what to change; nothing was "
            "changed."
        )

    # The scope as sent: a repeat rule changes from the named occurrence on, or the series.
    if rule is not None:
        occurrence = recurrence_id if wanted_scope != "series" else None
        following = occurrence is not None
    elif wanted_scope == "series":
        occurrence, following = None, False
    elif wanted_scope == "following":
        if recurrence_id is None:
            raise BackendError(
                "Not changed: from which one? Ask the caller which day's occurrence the change "
                "starts from; nothing was changed."
            )
        occurrence, following = recurrence_id, True
    else:
        occurrence, following = recurrence_id, False

    await require_calendar_write_consent(principal, backend)
    calendars = await backend.calendars(principal)
    target: tuple[str, str] | None = None
    if move_to_calendar is not None:
        target = _resolve_target_calendar(calendars, move_to_calendar)

    read = await backend.calendar_item(principal, calendar_id, item_id, recurrence_id=recurrence_id)
    if wanted_scope == "this" and occurrence is None and rule is None and read.repeats:
        raise BackendError(
            "Not changed: that item repeats. Ask the caller whether they mean one day's "
            "occurrence (which day) or all of them; nothing was changed."
        )
    zone = _known_zone(caller_timezone)
    times = _moved_times(read, day=day, start=start, end=end, due=due, zone=zone)
    change = CalendarItemChange(
        title=title.strip() if title is not None else None,
        notes=notes,
        location=location,
        alerts=alerts,
        priority=level,
        calendar_id=target[0] if target is not None else None,
        repeat=rule,
        **times,
    )

    read = await _send_calendar_change(
        principal,
        backend,
        calendar_id=calendar_id,
        item_id=item_id,
        change=change,
        read=read,
        recurrence_id=recurrence_id,
        occurrence=occurrence,
        following=following,
    )

    if target is not None:
        calendar_name = target[1]
    else:
        calendar_name = calendars.names.get(read.calendar_id or calendar_id, "")
    report_zone = ZoneInfo(zone or read.time_zone or "UTC")
    instant = now if now is not None else datetime.now(UTC)
    report = calendar_report(_changed_entry(read, change), calendar_name, report_zone, instant)
    # The REAL id: the tool wrapper swaps it for this conversation's handle (INV-002).
    report["item_id"] = item_id
    return report


# --- Marking a task or reminder done, or not done (concierge-calendar-write T8) ------------

# Go's ``progress`` values for a task or reminder (``items.go``).
CALENDAR_PROGRESS_DONE = "completed"
CALENDAR_PROGRESS_NOT_DONE = "needs-action"

CALENDAR_EVENT_NOT_COMPLETABLE = (
    "Not changed: that is an event, and only tasks and reminders can be marked done. Tell the "
    "caller so in plain words; nothing was changed."
)


async def mark_calendar_item_done(
    principal: Principal,
    backend: BookingBackend,
    *,
    item_id: str,
    calendar_id: str,
    recurrence_id: str | None = None,
    done: bool = True,
    caller_timezone: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Mark one of the caller's tasks or reminders done, or not done, and report it (FR-012).

    Ids are the REAL ones the tool wrapper resolved from this conversation's handles. The same
    order as an edit: the kill switches (FR-048), the calendar consent afresh, the caller's
    calendars (the report's calendar name), the item read with its version, then one ``progress``
    change naming that version (FR-046), re-read and re-sent once on a stale version (FR-031).

    An event is never changed (A3): it is answered plainly and nothing is written. A repeating
    item is completed one occurrence at a time — ``recurrence_id`` names it, and only it changes;
    with none named, the caller is asked which day's, and nothing is sent.
    """
    check_calendar_write_enabled("mark_calendar_item_done")
    await require_calendar_write_consent(principal, backend)
    calendars = await backend.calendars(principal)
    read = await backend.calendar_item(principal, calendar_id, item_id, recurrence_id=recurrence_id)
    if read.kind not in ("task", "reminder"):
        raise BackendError(CALENDAR_EVENT_NOT_COMPLETABLE)
    if recurrence_id is None and read.repeats:
        raise BackendError(
            f"Not changed: that {read.kind} repeats. Ask the caller which day's one to mark; "
            "nothing was changed."
        )
    change = CalendarItemChange(
        progress=CALENDAR_PROGRESS_DONE if done else CALENDAR_PROGRESS_NOT_DONE
    )
    read = await _send_calendar_change(
        principal,
        backend,
        calendar_id=calendar_id,
        item_id=item_id,
        change=change,
        read=read,
        recurrence_id=recurrence_id,
        occurrence=recurrence_id,
        following=False,
    )
    calendar_name = calendars.names.get(read.calendar_id or calendar_id, "")
    report_zone = ZoneInfo(_known_zone(caller_timezone) or read.time_zone or "UTC")
    instant = now if now is not None else datetime.now(UTC)
    entry = _changed_entry(read, change)
    report = calendar_report(entry, calendar_name, report_zone, instant)
    report = {"kind": report["kind"], "title": report["title"], "done": done, **report}
    # The REAL id: the tool wrapper swaps it for this conversation's handle (INV-002).
    report["item_id"] = item_id
    return report


# --- Deleting one item, within the scope the caller named (concierge-calendar-write T9) -----


async def remove_calendar_item(
    principal: Principal,
    backend: BookingBackend,
    *,
    item_id: str,
    calendar_id: str,
    recurrence_id: str | None = None,
    scope: str = "this",
    caller_timezone: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Delete one of the caller's items, at the scope they named, and report it (FR-013).

    Ids are the REAL ones the tool wrapper resolved from this conversation's handles. The same
    order as an edit: the kill switches (FR-048), the scope asked, the calendar consent afresh, the
    caller's calendars (the report's calendar name), the item read with its version, then one
    delete naming that version (FR-046), re-read and re-sent once on a stale version (FR-031).

    Scope (FR-014, FR-038, INV-003): ``this`` is the named occurrence (an item that does not repeat
    has only itself); ``following`` that occurrence and the later ones; ``series`` the whole item.
    Nothing is ever widened: ``this`` on a repeating item with no occurrence named, or
    ``following`` with none, is asked about (FR-037) and nothing is sent — a delete with no
    occurrence in its query removes every occurrence.

    A delete with no answer is retried once; the retry finding it gone is reported deleted
    (FR-047), two silences are :class:`CalendarWriteOutcomeUnknown`.
    """
    check_calendar_write_enabled("remove_calendar_item")
    wanted_scope = (scope or "this").strip().casefold()
    if wanted_scope not in CALENDAR_CHANGE_SCOPES:
        raise BackendError(
            f"Not deleted: scope must be this, following or series, not {scope!r}. Nothing was "
            "deleted."
        )
    if wanted_scope == "following" and recurrence_id is None:
        raise BackendError(
            "Not deleted: from which one? Ask the caller which day's occurrence to delete from; "
            "nothing was deleted."
        )
    occurrence = None if wanted_scope == "series" else recurrence_id
    following = wanted_scope == "following"

    await require_calendar_write_consent(principal, backend)
    calendars = await backend.calendars(principal)
    read = await backend.calendar_item(principal, calendar_id, item_id, recurrence_id=recurrence_id)
    if wanted_scope == "this" and occurrence is None and read.repeats:
        raise BackendError(
            "Not deleted: that item repeats. Ask the caller whether they mean the next one (which "
            "day) or every one; nothing was deleted."
        )

    async def send(version: str | None, *, retry_on_silence: bool) -> None:
        await backend.delete_calendar_item(
            principal,
            calendar_id,
            item_id,
            etag=version,
            recurrence_id=occurrence,
            following=following,
            retry_on_silence=retry_on_silence,
        )

    read = await _send_naming_version(
        principal,
        backend,
        calendar_id=calendar_id,
        item_id=item_id,
        read=read,
        recurrence_id=recurrence_id,
        send=send,
    )
    calendar_name = calendars.names.get(read.calendar_id or calendar_id, "")
    report_zone = ZoneInfo(_known_zone(caller_timezone) or read.time_zone or "UTC")
    instant = now if now is not None else datetime.now(UTC)
    entry = _changed_entry(read, CalendarItemChange())
    # No id at all: the item is gone, so there is nothing left to name (INV-002).
    return {"deleted": True, **calendar_report(entry, calendar_name, report_zone, instant)}


@dataclass(frozen=True)
class ScheduleReport:
    """What a standalone schedule check found (FR-040, FR-041), already spoken for the model.

    ``clashes`` (timed mode) and each of ``pairs`` (scan mode) are bookings as
    :func:`_visit_entry`/:func:`_booking_entry` describe them: service, business and a spoken time,
    plus the real ``booking_ref`` when one is known, which the tool wrapper swaps for a handle
    before anything reaches the model (INV-003). ``note`` is the one travel sentence a plausible
    driving shortfall earns when nothing clashes. All arithmetic (gaps, drives, shortfalls, zones)
    stays here: the model reads a verdict, never a figure.
    """

    clashes: list[dict[str, Any]] = field(default_factory=list)
    pairs: list[list[dict[str, Any]]] = field(default_factory=list)
    note: str | None = None
    # What a busy event of the caller's over the slot is said as (squoot-calendar FR-030): Go's
    # own sentence naming it, one per event, only behind the calendar consent. Advisory — it
    # never makes `clashes` and never carries a ref (a calendar item is not a booking).
    calendar: list[str] = field(default_factory=list)
    # Scan mode only (golden CL-03): each upcoming booking that overlaps a busy event in the
    # caller's own calendar, as ``{"booking": <booking entry>, "event": {"title", "when"}}``.
    # Read behind the calendar consent; the booking's ref is swapped for a handle by the wrapper,
    # and the event carries no identifier at all.
    event_clashes: list[dict[str, Any]] = field(default_factory=list)
    # Timed mode with a calendar event overlap (FX-06 follow-up: CL-01, CL-07): up to two nearest
    # free starts that day at the same venue and service that clash with nothing, and the slot's
    # IANA timezone so the tool wrapper can say them in words.
    free_instead: list[datetime] = field(default_factory=list)
    timezone: str | None = None
    # Timed mode with a calendar event overlap: the line that warns of it (:func:`clash_warning`),
    # the same one a released hold gives, so either way the caller hears one wording (CL-01).
    say: str | None = None


def booking_when(booking: Booking, *, now: datetime, caller_zone: str | None = None) -> str:
    """When ``booking`` is, as it is said to the caller: on their own clock (``caller_zone``, the
    device's zone first) and, when the business's clock reads differently, on that one too
    (:func:`spoken_span`). The booking itself stays in the business's zone; only the words move.
    """
    return spoken_span(
        booking.start_at, booking.end_at, booking.timezone, now=now, caller_zone=caller_zone
    )


def _visit_entry(
    visit: ScheduledVisit, booking_ref: str | None, now: datetime, caller_zone: str | None = None
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "service": visit.services[0].name if visit.services else "appointment",
        "business": visit.business.name,
        "when": spoken_span(
            visit.start_at,
            visit.end_at,
            visit.location.timezone,
            now=now,
            caller_zone=caller_zone,
        ),
    }
    if booking_ref:
        entry["booking_ref"] = booking_ref
    return entry


def _booking_entry(
    booking: Booking, now: datetime, caller_zone: str | None = None
) -> dict[str, Any]:
    entry: dict[str, Any] = {"service": booking.service}
    if booking.business_name:
        entry["business"] = booking.business_name
    entry["when"] = booking_when(booking, now=now, caller_zone=caller_zone)
    entry["booking_ref"] = booking.booking_ref
    return entry


async def _booking_refs(principal: Principal, backend: BookingBackend) -> dict[str, str]:
    """Each of the caller's upcoming bookings' ``booking_ref``, keyed by the id a schedule check's
    visit carries: the appointment's own id, or (the stub, with none) the booking ref, the same
    fallback :func:`hold_reschedule_booking` uses.

    Read from the very list :func:`_owned_booking` checks ownership against, so every ref handed
    out is one the reschedule and cancel tools accept. A read that fails gives no refs rather than
    no verdict: the clash is still true, it just cannot be pointed at.
    """
    try:
        bookings = await backend.my_bookings(principal)
    except Exception as exc:
        # Only the class: an exception's text can carry identifiers (INV-003).
        logger.warning("reading bookings to name a clash failed: %s", type(exc).__name__)
        return {}
    return {(b.appointment_id or b.booking_ref): b.booking_ref for b in bookings}


async def check_schedule_conflicts(
    principal: Principal,
    backend: BookingBackend,
    *,
    start_at: datetime | None = None,
    business_id: str | None = None,
    service: str | None = None,
    location_id: str | None = None,
    caller_timezone: str | None = None,
    now: datetime | None = None,
) -> ScheduleReport:
    """FR-040/041: does a time clash with the caller's own bookings, or do any of them clash.

    With ``start_at``: one schedule check for ``service`` at ``business_id``, reporting each clash,
    or, when nothing clashes, the drive note (:func:`schedule_note`, which says when the other
    booking ends; a drive too long to be real is never mentioned here either). Without: every
    pair of the caller's
    UPCOMING active bookings that overlap each other (EC-007). A schedule that cannot be read raises
    rather than reporting clear.

    ``now`` decides only whether a clash's spoken time names its year; injectable as in
    :func:`current_date`, and the tool wrapper passes nothing.
    """
    check_enabled("check_schedule_conflicts", side_effecting=False)
    instant = now if now is not None else datetime.now(UTC)
    if start_at is None:
        upcoming = await backend.my_bookings(principal, False, caller_timezone=caller_timezone)
        pairs = overlapping_pairs(upcoming)
        events, unread = await _bookings_over_events(
            principal, backend, upcoming, instant, caller_timezone
        )
        call_flow_event(
            "schedule_check", mode="scan", verdict="clash" if pairs or events else "no_clash"
        )
        return ScheduleReport(
            pairs=[
                [
                    _booking_entry(a, instant, caller_timezone),
                    _booking_entry(b, instant, caller_timezone),
                ]
                for a, b in pairs
            ],
            event_clashes=events,
            note=_CALENDAR_UNREAD if unread else None,
        )
    if not business_id or not service:
        raise BackendError(
            "To check a time, a business and a service are both needed: ask which "
            "booking the caller means to check, or leave the time out to scan their bookings."
        )
    try:
        check = await backend.check_schedule(
            principal,
            business_id=business_id,
            location_id=location_id,
            service=service,
            start_at=start_at,
        )
    except BackendError as exc:
        if isinstance(exc, ScheduleCheckFailed) or not exc.code:
            call_flow_event("schedule_check", mode="time", verdict="unchecked")
            raise BackendError(
                "The caller's schedule could not be checked. "
                "Do not say it is clear; tell them it could not be checked and ask to try again."
            ) from exc
        # A coded refusal of THIS CALLER (an Incomplete account, FR-031) is its own fixed
        # sentence: "try again" would send them round a loop no retry ever ends.
        call_flow_event("schedule_check", mode="time", verdict="refused")
        raise
    except Exception as exc:
        call_flow_event("schedule_check", mode="time", verdict="unchecked")
        raise BackendError(
            "The caller's schedule could not be checked. "
            "Do not say it is clear; tell them it could not be checked and ask to try again."
        ) from exc
    clashes = overlapping(check.day, check.slot.start_at, check.slot.end_at)
    call_flow_event("schedule_check", mode="time", verdict="clash" if clashes else "no_clash")
    consented = await _consented_events(principal, backend, check)
    calendar = _overlap_sentences(consented)
    if not clashes:
        free_instead: list[datetime] = []
        say: str | None = None
        if consented:
            zone = check.slot.timezone
            notes = [
                event_note(
                    event,
                    zone,
                    check.slot.start_at,
                    check.slot.end_at,
                    unnamed=_UNNAMED_EVENT_OVERLAP,
                )
                for event in consented
            ]
            free_instead = await _free_instead_for_slot(
                principal,
                backend,
                business_id=business_id,
                service=service,
                slot_start=check.slot.start_at,
                slot_end=check.slot.end_at,
                check=check,
                notes=notes,
                location_id=location_id,
            )
            say = clash_warning(notes, check.slot.start_at, free_instead, ZoneInfo(zone))
        return ScheduleReport(
            note=schedule_note(check),
            calendar=calendar,
            free_instead=free_instead,
            timezone=check.slot.timezone,
            say=say,
        )
    refs = await _booking_refs(principal, backend)
    return ScheduleReport(
        clashes=[_visit_entry(v, refs.get(v.id), instant, caller_timezone) for v in clashes],
        calendar=calendar,
    )


_CALENDAR_UNREAD = (
    "Their calendar could not be read just now, so only their bookings were checked: say so, "
    "and do not say their calendar is clear."
)


async def _bookings_over_events(
    principal: Principal,
    backend: BookingBackend,
    upcoming: list[Booking],
    now: datetime,
    caller_zone: str | None,
) -> tuple[list[dict[str, Any]], bool]:
    """Each of ``upcoming``'s live bookings that overlaps a busy event in the caller's own
    calendar, and whether the calendar went unread although the caller allows it (golden CL-03).

    Read only behind the calendar consent, fresh, as every calendar read is (INV-009): withdrawn
    or never given reads nothing and says nothing; a consent that cannot be read is treated the
    same, failing closed. One window read covers the bookings, from the first start to the last
    end, held to the backend's bound. Only a timed, live event takes up time: a task, a reminder,
    an all-day item or a booking's own entry never clashes here. Title and spoken time only."""
    # ``upcoming`` is already the backend's own upcoming read; ``now`` only words a year.
    live = [b for b in upcoming if b.status in ACTIVE_STATUSES and b.end_at > b.start_at]
    if not live:
        return [], False
    try:
        granted = await backend.data_consent(principal, DataConsentKind.CALENDAR)
    except Exception as exc:
        # Only the class: an exception's text can carry identifiers (INV-003).
        logger.warning("reading the calendar consent for a scan failed: %s", type(exc).__name__)
        return [], False
    if not granted:
        return [], False
    zone = _usable_zone(caller_zone)
    start = min(b.start_at for b in live).astimezone(UTC)
    end = min(
        max(b.end_at for b in live).astimezone(UTC),
        start + timedelta(days=CALENDAR_WINDOW_MAX_DAYS),
    )
    try:
        window = await backend.calendar_window(principal, start=start, end=end, time_zone=zone)
    except Exception as exc:
        logger.warning("reading the calendar for a scan failed: %s", type(exc).__name__)
        return [], True
    tz = ZoneInfo(zone)
    events = [
        e
        for e in window.entries
        if e.kind == "event"
        and not e.all_day
        and e.status != "cancelled"
        and e.start_at is not None
        and e.end_at is not None
        and e.end_at > e.start_at
    ]
    found: list[dict[str, Any]] = []
    for booking in live:
        for event in events:
            if event.start_at < booking.end_at and event.end_at > booking.start_at:  # type: ignore[operator]
                found.append(
                    {
                        "booking": _booking_entry(booking, now, caller_zone),
                        "event": {"title": event.title, "when": _calendar_when(event, tz, now)},
                    }
                )
    return found, False


# Said for an event overlap Go reports with no sentence of its own: still a warning, unnamed.
_UNNAMED_EVENT_OVERLAP = "This time overlaps something in the caller's calendar."
# The same, in the caller's own words: a hold's summary is the question put to them (FR-030).
_UNNAMED_EVENT_READBACK = "This time overlaps something in your calendar."
# Go's sentence is passed on as it is, but never at any length (it is free text off the wire).
_EVENT_MESSAGE_MAX_CHARS = 300


def _overlap_sentences(
    events: list[ScheduleClash], *, unnamed: str = _UNNAMED_EVENT_OVERLAP
) -> list[str]:
    """Deduplicated sentences for Go's ``calendar_event_overlap`` clashes."""
    said = [(c.message.strip()[:_EVENT_MESSAGE_MAX_CHARS] or unnamed) for c in events]
    return list(dict.fromkeys(said))


async def _calendar_overlaps(
    principal: Principal,
    backend: BookingBackend,
    check: ScheduleCheck,
    *,
    unnamed: str = _UNNAMED_EVENT_OVERLAP,
) -> list[str]:
    """The busy events of the caller's that Go found over the slot (``calendar_event_overlap``),
    each as Go's own sentence naming it, once — or ``[]`` (squoot-calendar FR-030, INV-009).

    An event's title is the caller's calendar data, so it is said only while their calendar
    consent is granted: the consent is read here, and only when Go reported such an overlap, so a
    check with none costs no extra request. Withdrawn, never given or unreadable all say nothing
    of the event — fail closed, and never a reason to call the check itself unread. The item's id
    and occurrence stay here (INV-003): nothing the model can do takes them. An overlap Go sent
    with no message is said as ``unnamed``.
    """
    return _overlap_sentences(await _consented_events(principal, backend, check), unnamed=unnamed)


async def _consented_events(
    principal: Principal, backend: BookingBackend, check: ScheduleCheck
) -> list[ScheduleClash]:
    """Go's ``calendar_event_overlap`` clashes of ``check``, only while the caller's calendar
    consent is granted, else ``[]`` (INV-009): see :func:`_calendar_overlaps`."""
    events = [c for c in check.clashes if c.code == CALENDAR_EVENT_OVERLAP]
    if not events:
        return []
    try:
        granted = await backend.data_consent(principal, DataConsentKind.CALENDAR)
    except Exception as exc:
        # Only the class: an exception's text can carry identifiers (INV-003).
        logger.warning("reading the calendar consent for a clash failed: %s", type(exc).__name__)
        return []
    return events if granted else []


# --- Tier 1: two-phase writes ----------------------------------------------------


async def _owned_booking(
    principal: Principal, backend: BookingBackend, booking_ref: str
) -> Booking:
    """Ownership check before acting on an existing booking (FR-014, INV-008).

    A ``booking_ref`` the model produced is untrusted input: it must belong to the acting principal.
    Checked here, in the capability, not in the prompt.
    """
    for booking in await backend.my_bookings(principal):
        if booking.booking_ref == booking_ref:
            return booking
    raise BackendError(
        f"booking {booking_ref!r} is not one of this user's bookings; "
        "list their bookings and ask which one they mean"
    )


async def hold_create_booking(
    principal: Principal,
    backend: BookingBackend,
    business_id: str,
    service: str,
    staff_name: str | None,
    start_at: datetime,
    location_id: str | None = None,
    staff_id: str | None = None,
    caller_timezone: str | None = None,
) -> Hold:
    check_enabled("hold_create_booking", side_effecting=True)
    check = await _check_slot(
        principal,
        backend,
        business_id=business_id,
        location_id=location_id,
        service=service,
        start_at=start_at,
    )
    hold = await backend.create_hold(
        principal,
        HoldAction.CREATE,
        business_id=business_id,
        service=service,
        staff_name=staff_name,
        start_at=start_at,
        location_id=location_id,
        staff_id=staff_id,
    )
    hold = with_venue_clock(hold, caller_timezone)
    hold = await _vetted_hold(principal, backend, hold, check)
    return await _quoted_hold(principal, backend, hold)


_READBACK_WORDS = 30
"""The owner's longest spoken sentence, which a readback with its extras keeps to."""


def with_venue_clock(hold: Hold, caller_timezone: str | None) -> Hold:
    """``hold`` with its readback saying the venue's own time with its city ("at three, Sydney
    time") when the venue's clock reads differently from the caller's at the held time (golden
    LT-09, L01). The times stay the venue's, as they always were; only the city is added, once.

    A create or a move only, and only when the caller's zone is known. To keep the sentence within
    30 words, a move first gives up ", no fee", then its old time's clock (its day still says
    which booking it is); never the new time or the city. Run on the backend's own summary,
    before any warning is put ahead of it."""
    caller = usable_zone(caller_timezone)
    start = hold.start_at
    if caller is None or start is None:
        return hold
    if hold.action not in (HoldAction.CREATE, HoldAction.RESCHEDULE):
        return hold
    venue = ZoneInfo(hold.timezone)
    moments = [start, *([hold.previous_start_at] if hold.previous_start_at else [])]
    if same_clock(moments, venue, ZoneInfo(caller)):
        return hold
    city = f", {zone_place(hold.timezone)} time"
    said = hold.summary
    local = start.astimezone(venue)
    if hold.action is HoldAction.CREATE:
        anchor = f" on {_readback_datetime(local)}"
        if said.count(anchor) != 1:
            return hold
        said = said.replace(anchor, anchor + city, 1)
    else:
        if not said.endswith("?"):
            return hold
        body = said[:-1]
        fee = ""
        for clause in (NO_FEE, ", with a late fee of "):
            at = body.rfind(clause)
            if at >= 0:
                body, fee = body[:at], body[at:]
                break
        said = f"{body}{city}{fee}?"
    _, said = fit_readback([], said, hold)
    return hold.model_copy(update={"summary": said})


# A spoken clash sentence's part of the day: 'Overlaps "Dinner with Sam" at six in the evening.'
_CLASH_PART_OF_DAY = re.compile(
    r'^(Overlaps "[^"]+" at [^".]+?) in the (?:morning|afternoon|evening)\.$'
)


def fit_readback(prefix: list[str], summary: str, hold: Hold) -> tuple[list[str], str]:
    """``prefix`` (the spoken clash sentences said ahead of it) and ``summary`` cut to 30 words
    together, by giving up, in order and only while still over.

    With a clash sentence ahead (golden round 5, FX-07, CL-07): first the staff member's name (it
    is never required, G-D6), then the clash time's part of the day ("at six", not "at six in the
    evening"). Then, as for any readback: a free move's ", no fee"; the moved booking's old clock
    (its day still says which one); with no clash ahead, the staff member's name last. Never the
    new time, the venue's city, a price or a fee, or a clash's title or time (G-D14: the clash is
    named with its time). What is left over 30 after all of that is said as it is.

    The order runs whenever the whole is over 30, with or without a city in the readback (golden
    CL-07, code record ``457e1efbb7b1``: a Brisbane caller's clash readback was 34 words)."""

    def over() -> bool:
        return sum(len(s.split()) for s in [*prefix, summary]) > _READBACK_WORDS

    def without_staff(text: str) -> str:
        if not hold.staff_name:
            return text
        return text.replace(f" with {hold.staff_name.strip()} ", " ", 1)

    if prefix and over():
        summary = without_staff(summary)
    if prefix and over():
        prefix = [_CLASH_PART_OF_DAY.sub(r"\1.", sentence) for sentence in prefix]
    if over() and summary.endswith(f"{NO_FEE}?"):
        summary = summary.removesuffix(f"{NO_FEE}?") + "?"
    if over() and hold.action is HoldAction.RESCHEDULE and hold.previous_start_at is not None:
        before = hold.previous_start_at.astimezone(ZoneInfo(hold.timezone))
        summary = summary.replace(
            f"from {_readback_datetime(before)} to", f"from {_spoken_day(before)} to", 1
        )
    if over():
        summary = without_staff(summary)
    return prefix, summary


async def _quoted_hold(principal: Principal, backend: BookingBackend, hold: Hold) -> Hold:
    """Ask the backend what this create will ask to be paid now, once, before the readback exists
    (concierge-prepaid-checkout).

    The quote is asked HERE, inside the tool call that proposes the hold, not in the graph's gate
    or confirm nodes: LangGraph replays a node on resume, a tool call never, so one readback is one
    quote however many unclear answers or resumes follow. The outcome rides on the hold
    (``Hold.prepayment``) and its readback gains the fixed amount-and-currency clause only when the
    quote said money is due. A quote that cannot be had (any failure, a timeout included) is
    ``UNKNOWN``: the readback states no amount, says nothing about what is or is not due, and the
    booking is still offered, because it is the caller's yes that books and the hold confirm that
    answers a payment it cannot take. Only the exception's class is logged, never its text.
    """
    try:
        prepayment = await backend.prepayment_quote(principal, hold)
    except Exception as exc:
        logger.warning("the prepayment quote could not be read: %s", type(exc).__name__)
        prepayment = Prepayment(status=PrepaymentStatus.UNKNOWN)
    return hold.model_copy(
        update={
            "prepayment": prepayment,
            "summary": with_prepayment(hold.summary, prepayment),
        }
    )


async def requote_hold(principal: Principal, backend: BookingBackend, hold_id: str) -> Prepayment:
    """A new quote for a create hold the hold confirm refused as prepaid (FR-006, EC-004).

    Asked once, in the pass of the confirm node that saw the refusal and then returns, so a replay
    of the node on resume never asks it again. A quote that cannot be had for any reason is
    ``UNKNOWN`` and says no amount (FR-005); only the exception's class is logged, never its text.
    The result is never ``NONE`` here: a hold the backend just refused as prepaid is not "nothing
    due", whatever a second quote says, so the caller maps ``NONE`` to ``UNKNOWN`` too.
    """
    try:
        prepayment = await backend.requote_hold(principal, hold_id)
    except Exception as exc:
        logger.warning("the prepayment requote could not be read: %s", type(exc).__name__)
        return Prepayment(status=PrepaymentStatus.UNKNOWN)
    if prepayment.status is PrepaymentStatus.DUE:
        return prepayment
    return Prepayment(status=PrepaymentStatus.UNKNOWN)


async def appointment_status(
    principal: Principal, backend: BookingBackend, appointment_id: str
) -> BookingStatus | None:
    """The backend's own status of the caller's appointment a payment report named (INV-006).

    Asked once, in the pass of the confirm node that finished the report, so a replay on resume
    never asks it again. ``None`` is an appointment that is not the caller's or not there, and a
    read that fails is ``None`` too: nothing the backend shows says the booking exists, so nothing
    is said as booked. Only the exception's class is logged, never its text or the id.
    """
    try:
        return await backend.appointment_status(principal, appointment_id)
    except Exception as exc:
        logger.warning("the appointment could not be read: %s", type(exc).__name__)
        return None


async def hold_reschedule_booking(
    principal: Principal,
    backend: BookingBackend,
    booking_ref: str,
    new_start_at: datetime,
    caller_timezone: str | None = None,
) -> Hold:
    check_enabled("hold_reschedule_booking", side_effecting=True)
    existing = await _owned_booking(principal, backend, booking_ref)
    # FR-035: the booking being moved never clashes with its own slot. The stub falls back to the
    # booking ref as a visit's id when a booking carries no appointment id.
    moved_id = existing.appointment_id or existing.booking_ref
    check = await _check_slot(
        principal,
        backend,
        business_id=existing.business_id,
        location_id=existing.location_id,
        service=existing.service,
        start_at=new_start_at,
        exclude_appointment_id=moved_id,
        # The booking's own lines, by id: its joined or since-renamed name would not resolve.
        service_ids=existing.service_ids or None,
    )
    hold = await backend.create_hold(
        principal,
        HoldAction.RESCHEDULE,
        business_id=existing.business_id,
        service=existing.service,
        staff_name=existing.staff_name,
        start_at=new_start_at,
        booking_ref=booking_ref,
        location_id=existing.location_id,
        # The backend addresses the booking by its own identity alone; a reference can exist at
        # more than one business (FR-004).
        appointment_id=existing.appointment_id,
    )
    hold = with_venue_clock(hold, caller_timezone)
    return await _vetted_hold(principal, backend, hold, check, exclude=moved_id)


def _unchecked() -> BackendError:
    """FR-037: the sentence for a schedule that could not be read. Carries no backend detail."""
    return BackendError(
        "The caller's schedule could not be checked, so nothing was proposed. "
        "Do not offer this booking; tell them it could not be checked and ask to try again."
    )


async def _check_slot(
    principal: Principal,
    backend: BookingBackend,
    *,
    business_id: str,
    location_id: str | None,
    service: str,
    start_at: datetime,
    exclude_appointment_id: str | None = None,
    service_ids: list[str] | None = None,
) -> ScheduleCheck:
    """FR-032: look at the caller's own day BEFORE asking for a proposal.

    A clash, or a schedule that cannot be read, means no proposal is requested at all (FR-033,
    FR-037), so no confirmation ever opens for a time the caller cannot take. ``exclude_appointment_id``
    is the booking being moved: the backend leaves it out, and it is skipped here too (FR-035).
    ``service_ids`` are that booking's own lines, checked by id rather than by ``service``'s name.
    """
    try:
        check = await backend.check_schedule(
            principal,
            business_id=business_id,
            location_id=location_id,
            service=service,
            start_at=start_at,
            exclude_appointment_id=exclude_appointment_id,
            service_ids=service_ids,
        )
    except ScheduleConflict:
        call_flow_event("schedule_check", mode="proposal", verdict="clash")
        raise
    except ScheduleCheckFailed as exc:
        call_flow_event("schedule_check", mode="proposal", verdict="unchecked")
        raise _unchecked() from exc
    except BackendError:
        # A refusal about the REQUEST (FR-006: an unknown service, an ambiguous or wrong location).
        # The check runs before the proposal, so this is the only place the model can hear it.
        # Nothing is proposed either way: the proposal is requested after this returns.
        call_flow_event("schedule_check", mode="proposal", verdict="refused")
        raise
    except Exception as exc:
        call_flow_event("schedule_check", mode="proposal", verdict="unchecked")
        raise _unchecked() from exc
    clashes = overlapping(
        check.day, check.slot.start_at, check.slot.end_at, exclude=exclude_appointment_id
    )
    call_flow_event("schedule_check", mode="proposal", verdict="clash" if clashes else "no_clash")
    if clashes:
        raise ScheduleConflict(
            clash_message(clashes[0], now=datetime.now(UTC)),
            clash=booking_note(
                clashes[0], check.slot.timezone, check.slot.start_at, check.slot.end_at
            ),
        )
    return check


async def _vetted_hold(
    principal: Principal,
    backend: BookingBackend,
    hold: Hold,
    check: ScheduleCheck,
    *,
    exclude: str | None = None,
) -> Hold:
    """What to do with a proposal once it exists: judge its own span, then say what to watch.

    FR-062/063: the backend ends the proposal at the staff member's effective duration, which can
    outlast the slot that was checked. The extra span is judged against the day already read (no
    second request, NFR-003); if it clashes the proposal is released and the clash reported as a
    normal clash, so no readback is ever asked for a time the caller cannot take.

    squoot-calendar FR-030 (Orkateq/squoot#1705): a busy event of the caller's over the slot is
    said first, in Go's own sentence from the check already read (no second check), and only while
    their calendar consent is granted. It is advisory: the question still asks to book, and a yes
    still books. FR-038/039: a driving shortfall to an adjacent booking is said next, ahead of the
    proposal itself; an unknown drive says nothing.
    """
    if hold.start_at is not None and hold.end_at is not None and hold.end_at > check.slot.end_at:
        clashes = overlapping(check.day, hold.start_at, hold.end_at, exclude=exclude)
        call_flow_event("schedule_check", mode="span", verdict="clash" if clashes else "no_clash")
        if clashes:
            try:
                await backend.release_hold(principal, hold.hold_id)
            except Exception as exc:
                # Only the class: an exception's text can carry identifiers (INV-003).
                logger.warning("releasing a clashing proposal failed: %s", type(exc).__name__)
            raise ScheduleConflict(
                clash_message(clashes[0], now=datetime.now(UTC)),
                clash=booking_note(clashes[0], check.slot.timezone, hold.start_at, hold.end_at),
            )
    slot_start = hold.start_at or check.slot.start_at
    slot_end = hold.end_at or check.slot.end_at
    zone = check.slot.timezone
    notes: dict[str, ClashNote] = {}
    for event in await _consented_events(principal, backend, check):
        note = event_note(event, zone, slot_start, slot_end, unnamed=_UNNAMED_EVENT_READBACK)
        notes.setdefault(note.key, note)
    travel = travel_note(check, slot_start, slot_end)
    if travel is not None:
        notes.setdefault(travel.key, travel)
    if notes:
        said, summary = fit_readback([note.sentence for note in notes.values()], hold.summary, hold)
        # A sentence cut to fit is the one said: the note keeps it, so a later readback that
        # leaves a clash already said out finds it (spoken once).
        kept = [
            note.model_copy(update={"sentence": sentence}) if note.sentence else note
            for note, sentence in zip(notes.values(), said, strict=True)
        ]
        free = await _free_instead(principal, backend, hold, check, kept, exclude=exclude)
        return hold.model_copy(
            update={"summary": " ".join([*said, summary]), "clashes": kept, "free_instead": free}
        )
    return hold


CLASH_NOT_HELD_PREFIX = "Not held: it overlaps"
"""How the gate's answer to a hold over a calendar clash the caller has not heard yet begins
(golden round 5, FX-06)."""


def clash_not_held(hold: Hold, notes: list[ClashNote]) -> str:
    """What the model is told when a hold met a calendar clash the caller has not heard yet
    (golden round 5, FX-06; owner decision on CL-01, CL-07): nothing is proposed; say the clash
    with its time and the other free times (``hold.free_instead``) in one reply, and hold the
    clashing time only once the caller, having heard it, still picks it. Times in words for the
    reply, with each ``start_at`` to pass unchanged; never an id (INV-003)."""
    zone = ZoneInfo(hold.timezone)
    start = (hold.start_at or datetime.now(UTC)).astimezone(zone)
    named = _named_events(notes, zone)
    clash = " and ".join(f'"{title}" at {at}' for title, at in named) or "something"
    free = [t.astimezone(zone) for t in hold.free_instead]
    line = (
        f"{CLASH_NOT_HELD_PREFIX} {clash} in the caller's calendar, so nothing was proposed for "
        f"{_readback_datetime(start)}. "
    )
    example = clash_warning(notes, start, free, zone)
    if free:
        line += (
            "Free that day instead, clashing with nothing: "
            + ", ".join(f"{_readback_time(t)} (start_at {t.isoformat()})" for t in free)
            + ". In one short reply, name the clash with its time and offer these times, "
            f'like: "{example}" '
        )
    else:
        line += (
            "No other time that day is free of it. In one short reply, name the clash with its "
            f"time and ask whether they still want {_readback_time(start)} or another day, "
            f'like: "{example}" '
        )
    return line + (
        "Propose nothing until the caller answers: hold this time again only if they still "
        "choose it after hearing the clash, or the time they pick instead, its start_at "
        "unchanged. The clash is on their screen as a card; say it once."
    )


def _named_events(notes: list[ClashNote], zone: ZoneInfo) -> list[tuple[str, str]]:
    """Each calendar event among ``notes`` with a title, as its title and its start in words."""
    return [
        (n.title, _readback_time(n.start_at.astimezone(zone)))
        for n in notes
        if n.title and n.start_at is not None
    ]


def clash_warning(
    notes: list[ClashNote], asked: datetime, free: list[datetime], zone: ZoneInfo
) -> str:
    """The one line that warns of a calendar clash the caller has not heard: the event by name and
    when it STARTS, the time asked, and the other free times, all in words ("That overlaps your
    Dentist at three. Still book three, or half past four or one?"). Both ways a clash is found
    say it: a hold the gate releases (:func:`clash_not_held`) and ``check_schedule_conflicts``.
    The event's end is left out: with it, the reply named four clock times (golden CL-01, Q03:
    "overlaps your dentist from 3 to 4pm … 3pm anyway, 4:30pm or 1pm?")."""
    named = _named_events(notes, zone)
    event = f"your {named[0][0]} at {named[0][1]}" if named else "something in your calendar"
    at = _readback_time(asked.astimezone(zone))
    if free:
        words = " or ".join(_readback_time(t.astimezone(zone)) for t in free)
        return f"That overlaps {event}. Still book {at}, or {words}?"
    return f"That overlaps {event}. Still book {at}, or another day?"


_FREE_INSTEAD = 2
"""The most other times offered beside a calendar clash (golden CL-01: "offer more than 2 other
times" is a must-never)."""


async def _free_instead_for_slot(
    principal: Principal,
    backend: BookingBackend,
    *,
    business_id: str | None,
    service: str | None,
    slot_start: datetime | None,
    slot_end: datetime | None,
    check: ScheduleCheck,
    notes: list[ClashNote],
    location_id: str | None = None,
    exclude: str | None = None,
) -> list[datetime]:
    """The nearest free starts on the slot's day, same venue and service, anyone free, that clash
    with none of the caller's calendar events or bookings: at most :data:`_FREE_INSTEAD`, nearest
    first, or ``[]`` (golden round 5, FX-06: CL-01 "QuickClips has 1 or 4:30").

    Read only when a calendar event is among ``notes``: one availability read, and a read that
    fails offers nothing (only the exception's class is logged, INV-003). An all-day event leaves
    no time that day free of it, so nothing is offered."""
    events = [n for n in notes if n.kind is ClashKind.CALENDAR_EVENT]
    if not events or slot_start is None or not business_id or not service:
        return []
    if any(n.all_day for n in events):
        return []
    zone = ZoneInfo(check.slot.timezone)
    local = slot_start.astimezone(zone)
    first = datetime.combine(local.date(), wall_time.min, tzinfo=zone)
    length = (slot_end or check.slot.end_at) - slot_start
    resolved_location = (
        check.slot.location.id if check.slot.location is not None else None
    ) or location_id
    try:
        slots = await backend.get_availability(
            principal,
            business_id,
            service,
            None,
            first,
            first + timedelta(days=1),
            resolved_location,
        )
    except Exception as exc:
        logger.warning("reading times beside a clash failed: %s", type(exc).__name__)
        return []
    busy = [(n.start_at, n.end_at) for n in events if n.start_at and n.end_at]
    free: set[datetime] = set()
    for slot in slots:
        start = slot.start_at
        end = start + length
        if start == slot_start or start.astimezone(zone).date() != local.date():
            continue
        if any(start < busy_end and end > busy_start for busy_start, busy_end in busy):
            continue
        if overlapping(check.day, start, end, exclude=exclude):
            continue
        free.add(start)
    nearest = sorted(free, key=lambda start: (abs(start - slot_start), start))
    return nearest[:_FREE_INSTEAD]


async def _free_instead(
    principal: Principal,
    backend: BookingBackend,
    hold: Hold,
    check: ScheduleCheck,
    notes: list[ClashNote],
    *,
    exclude: str | None = None,
) -> list[datetime]:
    return await _free_instead_for_slot(
        principal,
        backend,
        business_id=hold.business_id,
        service=hold.service,
        slot_start=hold.start_at,
        slot_end=hold.end_at,
        check=check,
        notes=notes,
        exclude=exclude,
    )


async def hold_cancel_booking(
    principal: Principal, backend: BookingBackend, booking_ref: str, reason: str | None = None
) -> Hold:
    """Propose cancelling one of the caller's own bookings.

    ``reason`` is what the caller said when asked why (FR-010); a blank one is none at all, so the
    backend is never sent an empty string it would store as a reason.
    """
    check_enabled("hold_cancel_booking", side_effecting=True)
    existing = await _owned_booking(principal, backend, booking_ref)
    return await backend.create_hold(
        principal,
        HoldAction.CANCEL,
        business_id=existing.business_id,
        service=existing.service,
        staff_name=existing.staff_name,
        booking_ref=booking_ref,
        location_id=existing.location_id,
        appointment_id=existing.appointment_id,
        reason=(reason or "").strip() or None,
    )


async def _require_one_local_day(
    backend: BookingBackend,
    business_id: str,
    location_id: str | None,
    preferred_from: datetime,
    preferred_until: datetime,
) -> None:
    """FR-009 / EC-008: a waitlist window is one local day, or the caller is asked which.

    Judged in the location's zone BEFORE any proposal is requested, so a window that crosses
    midnight costs no backend write. The window is half-open: an end at exactly midnight still
    belongs to the day it closes. With no location named the window is read in its own offset
    (a naive value is already local wall-clock).
    """
    zone = (
        ZoneInfo(await backend.location_timezone(location_id, business_id))
        if location_id is not None
        else None
    )

    def local(value: datetime) -> datetime:
        return value.astimezone(zone) if zone is not None and value.tzinfo else value

    first = local(preferred_from)
    last = local(preferred_until)
    if last > first:
        last -= timedelta(microseconds=1)
    if first.date() != last.date():
        raise BackendError(
            "A waitlist request covers one day at a time and that window crosses midnight: "
            "ask the caller which day they want, then propose a window within it."
        )


async def hold_join_waitlist(
    principal: Principal,
    backend: BookingBackend,
    business_id: str,
    service: str,
    preferred_from: datetime,
    preferred_until: datetime,
    location_id: str | None = None,
) -> Hold:
    check_enabled("hold_join_waitlist", side_effecting=True)
    await _require_one_local_day(backend, business_id, location_id, preferred_from, preferred_until)
    return await backend.create_hold(
        principal,
        HoldAction.JOIN_WAITLIST,
        business_id=business_id,
        service=service,
        start_at=preferred_from,
        preferred_from=preferred_from,
        preferred_until=preferred_until,
        location_id=location_id,
    )


async def confirm_hold(
    principal: Principal, backend: BookingBackend, hold_id: str, thread_id: str
) -> Booking | WaitlistEntryContract:
    """Commit a held action. Reachable only after the graph's gate (INV-005).

    The idempotency key is derived here from the thread — the model never supplies it, so it cannot
    defeat replay protection by varying it. Each outcome is a call-flow step: committed, refused
    (expired, refused, disabled) or unknown — the write may have happened.
    """
    try:
        check_enabled("confirm_hold", side_effecting=True)
        committed = await backend.confirm_hold(
            principal, hold_id, idempotency_key(thread_id, hold_id)
        )
    except CommitOutcomeUnknown:
        call_flow_event("hold_outcome_unknown", hold_id=hold_id)
        raise
    except Exception as exc:
        reason = (
            "expired"
            if isinstance(exc, HoldExpired)
            else "disabled"
            if isinstance(exc, ToolDisabledError)
            else "refused"
            if isinstance(exc, BackendError)
            else "error"
        )
        # Go's refusal code (``prepayment_required``, ``slot_taken``), so the line says why, not
        # only that it was refused. A code is an enum, never the backend's text.
        code = exc.code if isinstance(exc, BackendError) else None
        if code:
            call_flow_event("hold_commit_refused", hold_id=hold_id, reason=reason, code=code)
        else:
            call_flow_event("hold_commit_refused", hold_id=hold_id, reason=reason)
        raise
    status = getattr(getattr(committed, "status", None), "name", None)
    call_flow_event(
        "hold_committed",
        hold_id=hold_id,
        status=status.lower() if isinstance(status, str) else None,
    )
    return committed


async def release_hold(principal: Principal, backend: BookingBackend, hold_id: str) -> None:
    """Free a declined hold immediately rather than waiting out its TTL."""
    try:
        await backend.release_hold(principal, hold_id)
    except Exception:
        call_flow_event("hold_released", hold_id=hold_id, ok=False)
        raise
    call_flow_event("hold_released", hold_id=hold_id, ok=True)


# --- The caller's stated preferences (concierge-agent-parity Phase 1b, FR-040..FR-048) ---------
#
# Saving one is NOT a hold (D12a, A14): it is the caller's own data, undone by one sentence, so it
# runs inline like a calendar write and the reply says what was saved. The guards are structural
# instead, all before any write: the flag read now, the bounds, the sensitive-category filter, the
# caller's own words, then the consent read fresh. Listing and forgetting need no consent: they are
# the caller's data rights. No log line here ever carries a value.

PREFERENCES_OFF = (
    "Not available: remembering preferences is switched off just now, so nothing was saved, "
    "listed or forgotten. Tell the caller plainly."
)
_KIND_CHOICES = ", ".join(k.wire_name for k in PreferenceKind)


def check_preferences_enabled(tool_name: str) -> None:
    """The flag, read at call time (FR-050), then the per-tool kill switch. Not the booking
    read-only mode: that switch is about booking changes and is on wherever Go's holds are not."""
    if not get_settings().learned_preferences_enabled:
        raise ToolDisabledError(PREFERENCES_OFF)
    check_enabled(tool_name, side_effecting=False)


@dataclass(frozen=True)
class ForgetResult:
    """What :func:`forget_preference` did: the preferences it deleted, or, when the caller's words
    fit none or several, what was saved or matched so the model can ask (nothing deleted)."""

    forgotten: list[LearnedPreference]
    matches: list[LearnedPreference] = field(default_factory=list)
    saved: list[LearnedPreference] = field(default_factory=list)


async def remember_preference(
    principal: Principal,
    backend: BookingBackend,
    kind: str,
    value: str,
    *,
    caller_texts: list[str],
    source_session: str | None = None,
) -> LearnedPreference:
    """Save a preference the caller stated (FR-040), after every check (FR-041..FR-043).

    ``caller_texts`` are the caller's own messages of this conversation, handed over out of band
    by the graph, never by the model. A refusal raises :class:`PreferenceRefused` with the sentence
    the model should act on; nothing is written.
    """
    check_preferences_enabled("remember_preference")
    parsed = PreferenceKind.parse(kind)
    if parsed is None:
        raise PreferenceRefused(f"Not saved: `kind` must be one of {_KIND_CHOICES}.")
    cleaned = preferences_module.clean_value(value)
    if cleaned is None:
        raise PreferenceRefused(
            "Not saved: a preference is one short line of the caller's own words, at most "
            f"{MAX_PREFERENCE_CHARS} characters. Save the short version they said."
        )
    reason = preferences_module.refusal_reason(cleaned)
    if reason is not None:
        logger.info("preference refused: kind=%s reason=%s", parsed.wire_name, reason)
        raise PreferenceRefused(
            "Not saved: that is not something this assistant keeps (health, beliefs, background, "
            "other people, or numbers and contact details are never saved). Tell the caller "
            "plainly that you don't keep that kind of detail; do not repeat it back.",
            code="sensitive",
        )
    if not preferences_module.said_by_caller(cleaned, caller_texts):
        logger.info("preference refused: kind=%s reason=not said by the caller", parsed.wire_name)
        raise PreferenceRefused(
            "Not saved: the caller did not say that in this conversation. Save only a preference "
            "they stated themselves, in their own words; never one you inferred, and never "
            "anything from a search or another tool result.",
            code="not_stated",
        )
    try:
        granted = await backend.data_consent(principal, preferences_module.PREFERENCES_CONSENT)
    except Exception as exc:  # noqa: BLE001 — unknown is not a yes
        logger.warning("reading the preferences consent failed: %s", type(exc).__name__)
        raise PreferenceRefused(
            "Not saved: whether the caller allows their preferences to be kept could not be "
            "checked just now. Tell them it could not be saved this time."
        ) from exc
    if not granted:
        raise PreferenceRefused(
            "Not saved: the caller has not allowed the concierge to use their booking history "
            "and preferences. Tell them they can turn that on in the app's privacy settings, "
            "then ask again.",
            code="no_consent",
        )
    saved = await backend.save_concierge_preference(
        principal, parsed, cleaned, source_session=source_session
    )
    preferences_module.changed(principal.user_id)
    return saved


async def my_preferences(principal: Principal, backend: BookingBackend) -> list[LearnedPreference]:
    """The caller's own stated preferences, newest first (FR-045). No consent check: listing
    their own data is the caller's right."""
    check_preferences_enabled("my_preferences")
    return await backend.concierge_preferences(principal)


async def forget_preference(
    principal: Principal,
    backend: BookingBackend,
    what: str | None = None,
    *,
    everything: bool = False,
) -> ForgetResult:
    """Delete one preference named by the caller's words, or every one (FR-046).

    Words that fit none or several delete nothing: the result carries what was saved or what
    matched, so the model can ask which. No consent check: forgetting is the caller's right.
    """
    check_preferences_enabled("forget_preference")
    saved = await backend.concierge_preferences(principal)
    if everything:
        if saved:
            await backend.delete_concierge_preferences(principal)
            preferences_module.changed(principal.user_id)
        return ForgetResult(forgotten=list(saved))
    if not what or not what.strip():
        raise PreferenceRefused(
            "Not forgotten: say which preference, in the caller's words (`what`), or pass "
            "`everything` true when they asked to forget all of them."
        )
    found = preferences_module.matching(what, saved)
    if len(found) != 1:
        return ForgetResult(forgotten=[], matches=found, saved=list(saved))
    await backend.delete_concierge_preference(principal, found[0].id)
    preferences_module.changed(principal.user_id)
    return ForgetResult(forgotten=found)
