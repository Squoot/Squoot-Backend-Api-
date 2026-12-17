"""Tool wrappers exposed to the LangGraph brain.

Each ``@tool`` is a THIN wrapper: it reads the verified ``Principal`` out-of-band from the injected
``RunnableConfig`` (never an LLM argument) and delegates to a capability. The LLM supplies only
intent args. See ``docs/TOOL-CONTRACTS.md`` for the split rationale.

**Writes are two-phase** (ADR-0008). The model can only ever *propose*: the ``hold_*`` tools propose
and return a summary (a SOFT hold: it checks the request and binds its details, the time itself is
not held against other callers). Committing is ``confirm_hold``, which is deliberately **not in this catalog** —
it is invoked by the graph after the user's explicit yes resumes the interrupt. A model that decides
to "just book it" has no tool that can.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from datetime import time as wall_time
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolCallId, tool

from concierge.config import (
    LOCATION_ACCURACY_CONFIG_KEY,
    LOCATION_CONFIG_KEY,
    LOCATION_STATUS_CONFIG_KEY,
    TIMEZONE_CONFIG_KEY,
    get_settings,
)
from concierge.location import LOCATION_STATUSES, get_last_location_store, get_nudge_ledger
from concierge.tools import capabilities, openings
from concierge.tools import preferences as preferences_module
from concierge.tools.ask_first import (
    ASK_FIRST_PREFIX,
    CALLER_USUAL_CONFIG_KEY,
    ask_first_question,
    delegates_service,
    missing_for_booking,
    usual_question,
)
from concierge.tools.backend import (
    BackendError,
    BookingBackend,
    CalendarWriteOutcomeUnknown,
    _readback_time,
    _spoken_time,
    country_needs_a_city_refusal,
    resolve_taxonomy_name,
    stated_radius_km,
)
from concierge.tools.capabilities import ToolDisabledError
from concierge.tools.conflicts import ScheduleConflict, same_clock, usable_zone, zone_place
from concierge.tools.contracts import (
    UNSELECTED_STAFF_NAME,
    WEEKDAY_DISPLAY_ORDER,
    Hold,
    OpeningHours,
    OpeningHoursStatus,
    PrepaymentStatus,
    SearchResults,
    SearchWindow,
)
from concierge.tools.handles import (
    IDENTIFIER_FIELDS,
    HandleStore,
    UnresolvableHandle,
    conversation_id_of,
    get_handle_store,
    looks_like_a_handle,
    resolve_identifier_args,
    resolve_strict,
)
from concierge.tools.last_options import (
    OPTION_KINDS,
    SHOW_LAST_OPTIONS,
    THREAD_MESSAGES_CONFIG_KEY,
    last_options,
)
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

logger = logging.getLogger(__name__)


def _hold_content(hold: Hold) -> str:
    """What the model reads back from a hold — the summary, not the internals.

    The model needs the wording to restate and the fact that nothing is committed yet. It does not
    need the hold_id (the gate carries that), so it is not offered a chance to hallucinate one.
    """
    # The summary is a question and already ends in "?", so appending "." produced "?." (the
    # same bug the cascade's spoken gate prompt had, 2026-08-26).
    summary = hold.summary.rstrip()
    separator = "" if summary.endswith(("?", "!", ".")) else "."
    content = (
        f"Proposed, not yet booked: {summary}{separator} "
        f"Restate this to the user and ask them to confirm."
    )
    if hold.prepayment is not None and hold.prepayment.status is PrepaymentStatus.UNKNOWN:
        # What is asked to be paid could not be read (concierge-prepaid-checkout). Silence is not
        # "nothing is due": the model is told so, in the one case the summary cannot say it.
        content += (
            " What this booking asks to be paid in advance could not be checked: do not state an "
            "amount, and do not say that nothing is due or that there is no charge."
        )
    return content


def _principal(config: RunnableConfig) -> Principal:
    """Extract the out-of-band Principal from the RunnableConfig; fail closed if absent.

    ``config`` is injected by LangChain (a ``RunnableConfig`` param is not exposed to the model), so
    the Principal never appears in the tool schema the LLM sees.
    """
    principal = (config or {}).get("configurable", {}).get(PRINCIPAL_CONFIG_KEY)
    if not isinstance(principal, Principal):
        raise PermissionError("no verified principal in config — refusing to act")
    return principal


# FR-007/FR-008 (issue #118): tools that call no backend endpoint need no scope at all — the scope
# claim is about backend authority, and these three have none. `TOOL_SCOPES` maps them to
# `availability:read` only because ADR-0013 has no better bucket (see the comment there); enforcing
# that mapping literally would mean a token whose claim omits `availability:read` could not call
# `end_call` — the caller could not hang up. Checked BEFORE `TOOL_SCOPES` is consulted, so the map's
# placeholder entry for these three is never read as an actual requirement.
NO_SCOPE_REQUIRED = frozenset({"current_date", "where_am_i", "end_call"})


def _scope_refusal(tool_name: str, scope: str) -> str:
    return (
        f"the caller's token does not carry the '{scope}' scope required for '{tool_name}' — "
        "refusing to act"
    )


def _require_scope(principal: Principal, tool_name: str) -> str | None:
    """Return a refusal string if ``principal``'s token omits the scope ``tool_name`` requires.

    Returns ``None`` when the call may proceed — either because the tool needs no scope
    (`NO_SCOPE_REQUIRED`) or because ``Principal.has_scope`` allows it (absent claim, or claim
    with the scope present; see `tools/principal.py`'s docstring for the fail-open rationale).
    Never raises: a scope refusal is text for the model, not a `PermissionError` — that exception
    is reserved for a missing principal, a system fault, not a scope decision.
    """
    if tool_name in NO_SCOPE_REQUIRED:
        return None
    scope = TOOL_SCOPES.get(tool_name) or PREFERENCE_TOOL_SCOPES[tool_name]
    if principal.has_scope(scope):
        return None
    return _scope_refusal(tool_name, scope)


def _user_location(config: RunnableConfig) -> tuple[float, float] | None:
    """The caller's approximate location, or ``None`` when the client did not supply one.

    Read out-of-band from the config for the same reason as the principal, though not for the same
    stakes: this is a search hint, so the risk is not privilege escalation but a model that invents
    a plausible-sounding suburb. Keeping it off the message history means the only way the model can
    learn a location is by asking the caller or by calling the tool below.

    Absent is a first-class state, not an error — most callers will have declined the browser
    prompt, and the concierge is expected to simply ask.
    """
    location = (config or {}).get("configurable", {}).get(LOCATION_CONFIG_KEY)
    if isinstance(location, tuple) and len(location) == 2:
        return location
    return None


@dataclass(frozen=True)
class CallerLocation:
    """Where the caller is for a search, and how that is known.

    ``source`` is ``"device"`` for a position this turn carried, ``"last_known"`` for the one
    remembered from an earlier turn. The distinction is spoken back ("near where you were last
    time"): searching around a stale position and presenting it as live would send someone to the
    wrong suburb with no warning. ``age_hours`` is set only for last-known.
    """

    position: tuple[float, float]
    accuracy_m: float | None
    source: Literal["device", "last_known"]
    age_hours: float | None = None


async def _caller_location(config: RunnableConfig, principal: Principal) -> CallerLocation | None:
    """The caller's position for this turn: the live one, else the last one they shared, else none.

    Never a model argument (Constitution P4) — read out-of-band, here, from the config and the
    per-user store. A store failure reads as "no last-known position", never as an error: absent is
    a first-class state and the agent then asks which area to search.
    """
    live = _user_location(config)
    if live is not None:
        accuracy = (config or {}).get("configurable", {}).get(LOCATION_ACCURACY_CONFIG_KEY)
        return CallerLocation(
            live,
            float(accuracy) if isinstance(accuracy, (int, float)) else None,
            "device",
        )
    try:
        remembered = await get_last_location_store().recall(principal.user_id)
    except Exception:  # noqa: BLE001 — a store outage must read as "no last-known", not a failure
        return None
    if remembered is None:
        return None
    return CallerLocation(
        (remembered.lat, remembered.lng),
        remembered.accuracy_m,
        "last_known",
        max(0.0, (time.time() - remembered.at) / 3600.0),
    )


def _location_status(config: RunnableConfig) -> str | None:
    """Why the caller's device sent no precise position (``off``/``approximate``/``unavailable``),
    or ``None`` — read out-of-band like the position itself, and only ever used to word a tip."""
    status = (config or {}).get("configurable", {}).get(LOCATION_STATUS_CONFIG_KEY)
    return status if status in LOCATION_STATUSES else None


async def _first_time_in_this_call(config: RunnableConfig, nudge: str) -> bool:
    """Whether ``nudge`` has not yet been given in this conversation — and records that it now has.

    One conversation is one call. A tip repeated every turn is nagging, so this errs towards
    silence: a ledger that cannot be reached answers ``False`` (no tip), never a failed turn.
    """
    thread = (config or {}).get("configurable", {}).get("thread_id")
    if not isinstance(thread, str) or not thread:
        return False
    try:
        return await get_nudge_ledger().first(thread, nudge)
    except Exception:  # noqa: BLE001 — a tip must never be able to fail a search
        return False


# The tips, worded as instructions to the model (it says them in its own words, once).
_LOCATION_OFF_TIP = (
    " Their device has location turned off for Squoot: when you ask, also mention once, briefly, "
    "that turning on location for Squoot in Settings lets you find places right near them. Do "
    "not repeat that later in the call."
)
_APPROXIMATE_TIP = (
    " Their device shares only an approximate location: you may mention once, briefly, that "
    "turning on precise location for Squoot in Settings gives closer results. Do not repeat it."
)


async def _caller_timezone(
    config: RunnableConfig, principal: Principal, backend: Any
) -> str | None:
    """The caller's clock, best source first, or ``None`` when no zone is known.

    1. The zone the device reported on this request (``X-Timezone``) — where the caller IS right
       now. The iOS app renders the calendar in this zone and its own editor writes items in it
       (``CalendarStoreTypes.schedule(timeZone: .current)``), so a concierge write in any other
       zone shows up shifted by the difference: "5 to 8 pm" read on a ``UTC`` profile clock is
       4 to 7 am in Sydney.
    2. ``users.timezone`` from the caller's own profile — used only when the device sent nothing.
       It can be stale (they travelled) or a deliberate ``UTC`` picked at profile completion, so it
       is a fallback, not an override.

    Neither is an authorization input (see ``TIMEZONE_CONFIG_KEY``): this decides only which wall
    clock a date or time is read on, so trusting the unsigned device claim widens nothing.

    The profile is read here rather than passed in because the transport has no principal to look
    a profile up with. A backend without a ``caller_timezone`` reader (the stub) skips step 2.

    Never raises. A date that cannot be resolved degrades to UTC upstream, which is stated as UTC --
    losing the caller's clock is a worse answer, not a failure. A write never falls back to UTC.
    """
    asserted = (config or {}).get("configurable", {}).get(TIMEZONE_CONFIG_KEY)
    if isinstance(asserted, str) and asserted.strip():
        candidate = asserted.strip()
        try:
            ZoneInfo(candidate)
        except (ZoneInfoNotFoundError, ValueError):
            pass
        else:
            return candidate

    getter = getattr(backend, "caller_timezone", None)
    if getter is not None:
        try:
            profile_zone = await getter(principal)
        except Exception:  # noqa: BLE001 — a profile read must never fail a date resolution
            profile_zone = None
        if isinstance(profile_zone, str) and profile_zone.strip():
            return profile_zone.strip()
    return None


def _venue_zone_note(
    zone_moments: Sequence[tuple[str | None, Sequence[datetime]]], caller_tz: str | None
) -> str | None:
    """Guidance to state the venue's zone label when ``caller_tz`` is known and differs from the
    venue's clock at any offered slot (owner decision 2026-12-12, LT-03)."""
    caller = usable_zone(caller_tz)
    if caller is None:
        return None
    caller_zone = ZoneInfo(caller)
    labels: list[str] = []
    for venue_tz, moments in zone_moments:
        venue = usable_zone(venue_tz)
        if venue is None or not moments:
            continue
        if same_clock(moments, ZoneInfo(venue), caller_zone):
            continue
        label = f"{zone_place(venue)} time"
        if label not in labels:
            labels.append(label)
    if not labels:
        return None
    if len(labels) == 1:
        label = labels[0]
        return (
            f"Venue is on {label} (different from the caller's clock): "
            f'say "{label}" with every time you give.'
        )
    return (
        f"Venue times differ from the caller's clock ({', '.join(labels)}): "
        "say the venue's zone with every time you give."
    )


PLACE_WORDS = frozenset(
    {"suburb", "area", "region", "city", "town", "district", "near", "around", "in"}
)
"""Words that mark a `query` as naming a PLACE rather than a business. Only ever used to refuse —
never to rewrite the query into something the caller did not say."""


def _place_name_refusal(query: str) -> str | None:
    """Refuse a search whose ``query`` is a place phrase, and say where the place belongs instead.

    ``q`` matches ``b.name ILIKE`` and nothing else (squoot_be ``search/repository.go``). A suburb
    in ``q`` therefore returns 200 with zero rows — a well-formed, entirely truthful "no business is
    called Newstead" that a model reliably reads as "there is nothing in Newstead" and says so to
    the caller. That happened in a recorded call: `q=Newstead` came back empty and the caller was
    told there were no haircut providers in Newstead, while three sat within a few kilometres.

    The search CAN look up a place now — it goes in ``area``, which the backend resolves to a
    geometry. So this is no longer "that cannot be done" but "that is the wrong argument": refused
    HERE, where the shape of the query is still known, instead of downstream where only the empty
    list survives, with the one retry that actually works.

    Heuristic and deliberately narrow: it fires only on a MULTI-WORD query containing a place word
    — "Newstead Barbers" is a business, "near Newstead" is a place. A bare token ("Newstead") is let
    through, because nothing tells it from "Kwikcuts" by shape; its empty result is caught after
    the call instead (see the tool). Being wrong here costs one retry with the right argument; the
    alternative costs a false fact spoken as truth.
    """
    text = query.strip().lower()
    if not text:
        return None
    words = text.split()
    if len(words) < 2 or not PLACE_WORDS.intersection(words):
        return None
    return (
        f"'{query.strip()}' reads as a place, and `query` matches a BUSINESS NAME only — a place "
        f"there finds nothing and proves nothing about what is there. Search again with the place "
        f"itself as `area` (for example area='Newstead'), the kind of business as `category` (a "
        f"name from list_categories) and `query` left empty. Do not report an empty area: that "
        f"place has not been searched yet."
    )


async def _is_treatment(backend: Any, principal: Principal, name: str | None) -> bool:
    """Whether a ``category`` the model passed is a TREATMENT (Haircut) rather than a business type
    (Barbershops). A taxonomy that cannot be read answers ``False``: the plainer empty answer."""
    if name is None:
        return False
    try:
        resolved = resolve_taxonomy_name(await backend.taxonomy(principal), name)
    except BackendError:
        return False
    return resolved is not None and resolved[0] == "treatment"


def _treatment_miss(treatment: str) -> str:
    """What an EMPTY treatment search tells the model: no venue lists it — not that nobody does it.

    A venue's services often carry no treatment type at all (true of every service in the seed
    data, and possibly of real data), so "Haircut" can find nothing while barbers sit a street
    away. The recovery that works is the business type, so that is what it points at.
    """
    return (
        f"No venue here lists the treatment '{treatment.strip()}' — many venues do not tag their "
        "services with a treatment, so this does NOT mean nobody offers it. Search again now with "
        "`category` set to the business type that would offer it (a name from list_categories' "
        "business_types, e.g. 'Barbershops' or 'Hair salons' for a haircut) before telling the "
        "caller there is nothing."
    )


def _name_miss(query: str) -> str | None:
    """What an EMPTY business-name search tells the model: no name CONTAINS it as written — not
    that the business does not exist. ``None`` for a one-word name, which has no shorter form.

    The route matches a name letter for letter, as a substring, so "Sharp & Co Barbers" finds
    nothing when the venue is listed as "Sharp and Co. Barbers" — and a caller says a name however
    they say it. The recovery that works is the name's most distinctive word on its own.
    """
    name = query.strip()
    if len(name.split()) < 2:
        return None
    return (
        f"No business name contains '{name}' exactly as written — names are matched letter for "
        "letter, so '&' for 'and', a missing full stop or an extra word finds nothing. Search "
        "again now with `query` set to the most distinctive word of the name alone (not a word "
        "like 'barbers', 'salon', 'and', 'co' or 'the') before telling the caller it is not there."
    )


# How far ahead a search window can look. `squoot_be` keeps availability for this many days
# (`SEARCH_AVAILABILITY_HORIZON_DAYS`, default 60) and answers a date beyond it as "nobody free"
# rather than an error — so a window past it would be reported as an empty town. Refused here.
SEARCH_WINDOW_HORIZON_DAYS = 60


# The longest range one search may cover. The route takes one day, so a range is one search per
# day (`HttpBackend.search_providers`): a week is the most a caller means by "next week", and seven
# searches is the most one turn should make.
SEARCH_RANGE_MAX_DAYS = 7


class _DayHasPassed(str):
    """A refusal for a day that has already passed: a ``str`` like every other refusal, marked so
    the tool can say today's date in the caller's own zone, which may be on their profile and so
    out of reach of this synchronous check."""

    __slots__ = ()


def _today_phrase(zone: str | None) -> str:
    """Today's date as a person says it, in ``zone``: "Monday 12 October 2026". In UTC, and said
    so, when no zone is known or it is not one."""
    tz: Any = UTC
    suffix = " (UTC)"
    if zone:
        try:
            tz = ZoneInfo(zone)
            suffix = ""
        except (ZoneInfoNotFoundError, ValueError):
            pass
    today = datetime.now(tz).date()
    return f"{today.strftime('%A')} {today.day} {today.strftime('%B %Y')}{suffix}"


def _named(value: str | None) -> str | None:
    """A model argument stripped, or ``None`` when it was blank: blank is "not given"."""
    return value.strip() if isinstance(value, str) and value.strip() else None


def _search_window(
    day: str | None,
    from_time: str | None,
    to_time: str | None,
    date_from: str | None = None,
    date_to: str | None = None,
    *,
    zone: str | None = None,
) -> SearchWindow | str | None:
    """The caller's WHEN as a :class:`SearchWindow`, ``None`` when they gave none, or a refusal.

    One day (``day``), or a range for days the caller left open ("next week"): ``date_from`` to
    ``date_to``, inclusive, at most ``SEARCH_RANGE_MAX_DAYS``, with the same optional times each
    day. Checked HERE, before anything is searched, against the same shape the route enforces
    (``squoot_be internal/search/service.go::parseWhenWindow``): one day per search, times both or
    neither, the start before the end. A malformed window the route rejected would come back as a
    generic failure; one it accepted but cannot answer (a past date, one beyond the horizon) would
    come back as NO VENUES — the worst outcome, because the model reads it as a fact about the
    area. Each refusal names the fix, and nothing was searched, so there is nothing to report.

    A day that has passed is refused with TODAY in it (:class:`_DayHasPassed`), in ``zone`` when
    one is given, else UTC. Told only "that has passed", a model that sent April in October (local
    e2e, 12 Oct 2026) had nothing to correct itself with.
    """
    day, date_from, date_to = _named(day), _named(date_from), _named(date_to)
    if day is None and date_from is None and date_to is None:
        if _named(from_time) is None and _named(to_time) is None:
            return None
        return (
            "A time window needs its day: pass `date` (YYYY-MM-DD, from current_date), or "
            "`date_from` with `date_to` for a few days, with `from_time`/`to_time`. Nothing was "
            "searched."
        )
    if day is not None and (date_from is not None or date_to is not None):
        return (
            "Pass either `date` for one day or `date_from` with `date_to` for a few days, not "
            "both. Nothing was searched."
        )
    if day is None and (date_from is None or date_to is None):
        return (
            "`date_from` and `date_to` go together: pass both (YYYY-MM-DD, inclusive, at most "
            f"{SEARCH_RANGE_MAX_DAYS} days), or `date` alone for one day. Nothing was searched."
        )
    named = [("date", day)] if day is not None else [("date_from", date_from), ("date_to", date_to)]
    parsed: list[date] = []
    for name, text in named:
        try:
            parsed.append(datetime.strptime(str(text), "%Y-%m-%d").date())
        except ValueError:
            return f"`{name}` must be YYYY-MM-DD, not {text!r}. Nothing was searched."
    first, last = parsed[0], parsed[-1]
    if last < first:
        return (
            f"`date_from` must be on or before `date_to`, and {first.isoformat()} is after "
            f"{last.isoformat()}. Nothing was searched."
        )
    days = (last - first).days + 1
    if days > SEARCH_RANGE_MAX_DAYS:
        return (
            f"A search can cover at most {SEARCH_RANGE_MAX_DAYS} days, and {first.isoformat()} to "
            f"{last.isoformat()} is {days}. Search the first {SEARCH_RANGE_MAX_DAYS}, or ask the "
            "caller which days suit. Nothing was searched."
        )
    # A venue ahead of UTC can already be on tomorrow; one behind it still on yesterday. So the
    # bounds allow a day either side of UTC's today rather than guessing the venue's zone.
    today = datetime.now(UTC).date()
    if first < today - timedelta(days=1):
        return _DayHasPassed(
            f"That date is in the past: today is {_today_phrase(zone)}. {first.isoformat()} has "
            "already passed. Work the day out again from current_date and search again, no "
            "earlier than today. Nothing was searched."
        )
    if last > today + timedelta(days=SEARCH_WINDOW_HORIZON_DAYS):
        return (
            f"The booking system only knows openings up to {SEARCH_WINDOW_HORIZON_DAYS} days "
            "ahead. Tell the caller that, and offer to search a nearer date. Nothing was searched."
        )
    times = _time_window(from_time, to_time)
    if isinstance(times, str):
        return times
    start, end = times if times is not None else (None, None)
    return SearchWindow(
        day=first, from_time=start, to_time=end, last_day=last if last != first else None
    )


def _calendar_days(date_from: str, date_to: str | None) -> tuple[date, date] | str:
    """``my_calendar``'s first and last day as dates, or a refusal naming the fix. Only the
    format is checked here; the window's own rules are the capability's."""
    first_text = _named(date_from)
    last_text = _named(date_to) or first_text
    parsed: list[date] = []
    for name, text in (("date_from", first_text), ("date_to", last_text)):
        try:
            parsed.append(datetime.strptime(str(text), "%Y-%m-%d").date())
        except ValueError:
            return f"`{name}` must be YYYY-MM-DD, not {text!r}. Nothing was read."
    return parsed[0], parsed[1]


def _opening_hours_days(
    date_from: str | None, date_to: str | None
) -> tuple[date | None, date | None] | str:
    """Optional ``date_from``/``date_to`` for ``get_opening_hours`` as dates, or a refusal."""
    first_text = _named(date_from)
    last_text = _named(date_to)
    if first_text is None and last_text is None:
        return None, None
    if first_text is None:
        return "Pass `date_from` alongside `date_to` (YYYY-MM-DD). Nothing was read."
    return _calendar_days(first_text, last_text)


def _format_opening_hours(
    hours: OpeningHours, date_from: date | None, date_to: date | None
) -> dict[str, Any]:
    """Semantic, model-facing view of :class:`OpeningHours` (before handle substitution)."""
    out: dict[str, Any] = {
        "business_id": hours.business_id,
        "location_id": hours.location_id,
        "status": hours.status.value,
    }
    if hours.timezone is not None:
        out["timezone"] = hours.timezone

    if hours.status is OpeningHoursStatus.UNAVAILABLE:
        reason = hours.unavailable_reason or "Opening hours are not available for this location."
        out["say"] = (
            f"{reason} Tell the caller you cannot see their opening hours and never guess "
            "whether a day is open or closed."
        )
        return out

    if hours.status is OpeningHoursStatus.NOT_LISTED:
        out["say"] = (
            "This venue has not listed opening hours. Unknown is not closed: tell the caller "
            "their opening hours are not listed and never guess when they open or close."
        )
        if date_from is not None:
            end = date_to or date_from
            hits = hours.closures_in_range(date_from, end)
            if hits:
                out["closures"] = [
                    {
                        "date": day.isoformat(),
                        **({"reason": c.reason} if c.reason else {}),
                        "recurs_annually": c.recurs_annually,
                    }
                    for day, c in hits
                ]
        elif hours.closures:
            out["closures"] = [
                {
                    "date": c.closure_date.isoformat(),
                    **({"reason": c.reason} if c.reason else {}),
                    "recurs_annually": c.recurs_annually,
                }
                for c in hours.closures
            ]
        return out

    weekly: dict[str, Any] = {}
    for weekday in WEEKDAY_DISPLAY_ORDER:
        ivs = hours.intervals_for_weekday(weekday)
        weekly[weekday.label] = (
            [{"opens_at": iv.opens_at, "closes_at": iv.closes_at} for iv in ivs]
            if ivs
            else "closed"
        )
    out["weekly"] = weekly
    out["closed_weekdays"] = [day.label for day in hours.closed_weekdays()]

    if date_from is not None:
        end = date_to or date_from
        dates: list[dict[str, Any]] = []
        for offset in range((end - date_from).days + 1):
            day = date_from + timedelta(days=offset)
            sched = hours.day_schedule(day)
            entry: dict[str, Any] = {
                "date": day.isoformat(),
                "weekday": sched.weekday.label,
                "closed": sched.closed,
            }
            if not sched.closed:
                entry["hours"] = [{"opens_at": o, "closes_at": c} for o, c in sched.windows]
            if sched.holiday_closure:
                entry["holiday_closure"] = True
            if sched.special_hours:
                entry["special_hours"] = True
            if sched.reason:
                entry["reason"] = sched.reason
            dates.append(entry)
        out["dates"] = dates
        out["closures"] = [
            {
                "date": hit_day.isoformat(),
                **({"reason": c.reason} if c.reason else {}),
                "recurs_annually": c.recurs_annually,
            }
            for hit_day, c in hours.closures_in_range(date_from, end)
        ]
        specials = hours.special_hours_in_range(date_from, end)
    else:
        out["closures"] = [
            {
                "date": c.closure_date.isoformat(),
                **({"reason": c.reason} if c.reason else {}),
                "recurs_annually": c.recurs_annually,
            }
            for c in hours.closures
        ]
        specials = list(hours.special_hours)

    if specials:
        out["special_hours"] = [
            {
                "date": s.on_date.isoformat(),
                "opens_at": s.opens_at,
                "closes_at": s.closes_at,
                **({"reason": s.reason} if s.reason else {}),
            }
            for s in specials
        ]
    return out


@dataclass(frozen=True)
class _ItemWhen:
    """A calendar write's stated day and wall-clock times, parsed; ``None`` where unstated."""

    day: date | None
    start: wall_time | None
    end: wall_time | None
    due: wall_time | None


def _calendar_item_when(
    day: str | None, start: str | None, end: str | None, due: str | None
) -> _ItemWhen | str:
    """A calendar write's ``day`` (YYYY-MM-DD) and ``start``/``end``/``due`` (HH:MM, the caller's
    own clock) as values, or a refusal naming the fix. Only the format is checked here."""
    parsed_day: date | None = None
    if (day_text := _named(day)) is not None:
        try:
            parsed_day = datetime.strptime(day_text, "%Y-%m-%d").date()
        except ValueError:
            return f"`day` must be YYYY-MM-DD, not {day_text!r}. Nothing was saved."
    times: dict[str, wall_time | None] = {}
    for name, value in (("start", start), ("end", end), ("due", due)):
        text = _named(value)
        if text is None:
            times[name] = None
            continue
        parsed = _wall_clock(text)
        if isinstance(parsed, str):
            return f"`{name}` {parsed} Nothing was saved."
        times[name] = parsed
    return _ItemWhen(parsed_day, times["start"], times["end"], times["due"])


# "5pm", "5 pm", "5:30pm", "5:30 p.m.", "12am" — a 12-hour time with its half of the day stated.
_TWELVE_HOUR = re.compile(r"^(\d{1,2})(?::(\d{2}))?\s*([ap])\.?\s*m?\.?$", re.IGNORECASE)
# "17:00", "05:00" — a 24-hour time, the hour written with two digits.
_TWENTY_FOUR_HOUR = re.compile(r"^(\d{2}):(\d{2})(?::00)?$")
# "5:00" — one hour digit and no am/pm: the 12-hour habit, so 5 am or 5 pm cannot be told apart.
_BARE_HOUR = re.compile(r"^(\d):(\d{2})$")


def _wall_clock(text: str) -> wall_time | str:
    """A time of day on the caller's clock, or the reason it cannot be read.

    Takes 24-hour ``HH:MM`` (``17:00``) or a 12-hour time that names its half (``5pm``,
    ``5:30 pm``). Refuses ``5:00`` — one hour digit and no am/pm — rather than read it as 05:00:
    that is how "5 to 8 pm" became an event at 5 in the morning. A refusal costs one more tool
    round; a silent 12-hour shift costs the caller a wrong calendar.
    """
    candidate = text.strip()
    if match := _TWELVE_HOUR.match(candidate):
        hour, minute = int(match.group(1)), int(match.group(2) or 0)
        if not 1 <= hour <= 12 or minute > 59:
            return f"must be a real time of day, not {text!r}."
        hour = hour % 12 + (12 if match.group(3).lower() == "p" else 0)
        return wall_time(hour, minute)
    if match := _TWENTY_FOUR_HOUR.match(candidate):
        hour, minute = int(match.group(1)), int(match.group(2))
        if hour > 23 or minute > 59:
            return f"must be a real time of day, not {text!r}."
        return wall_time(hour, minute)
    if _BARE_HOUR.match(candidate):
        return (
            f"is ambiguous: {text!r} could be morning or evening. Send it as 24-hour HH:MM "
            '(05:00 or 17:00) — for "5 to 8 pm" that is 17:00 to 20:00 — and if the caller did '
            "not say which, ask them."
        )
    return f"must be 24-hour HH:MM on the caller's clock (17:00 for 5 pm), not {text!r}."


def _calendar_item_uid(config: RunnableConfig, tool_call_id: str) -> str:
    """The new item's ``uid``: derived from the conversation and the tool call (FR-029), so a
    replay of the same call dedupes at the backend. With no thread to derive from, a fresh one —
    it still rides both attempts of this call, so the retry after a silence still lands once."""
    thread = (config or {}).get("configurable", {}).get("thread_id")
    if isinstance(thread, str) and thread and tool_call_id:
        return capabilities.calendar_item_uid(thread, tool_call_id)
    return f"concierge-{uuid.uuid4().hex}"


def _log_calendar_write(operation: str, outcome: str, reason: str | None = None) -> None:
    """One line per calendar write attempt: operation, scope and outcome (FR-049).

    ``outcome`` is ``saved``, ``refused``, ``unknown`` (no answer, even after the retry) or
    ``failed``; ``reason`` is a fixed tag or an exception's class name. Never an argument, a
    message or an exception's text: the item's title, notes and location are the caller's own
    words and stay out of every log (INV-002).
    """
    logger.info(
        "calendar write operation=%s scope=%s outcome=%s reason=%s",
        operation,
        TOOL_SCOPES[operation],
        outcome,
        reason or "-",
    )


def _time_window(
    from_time: str | None, to_time: str | None
) -> tuple[wall_time, wall_time] | str | None:
    """The ``[from_time, to_time)`` stretch of a day, ``None`` for the whole day, or a refusal.

    The times half of :func:`_search_window`, shared with ``get_availability`` so a window is read
    the same way wherever the model sends one: both or neither, 24-hour ``HH:MM``, start before
    end within one day.
    """
    from_time = from_time.strip() if isinstance(from_time, str) and from_time.strip() else None
    to_time = to_time.strip() if isinstance(to_time, str) and to_time.strip() else None
    if (from_time is None) != (to_time is None):
        return (
            "`from_time` and `to_time` go together: pass both (e.g. afternoon = 12:00 to 17:00), "
            "or neither for the whole day. Nothing was searched."
        )
    if from_time is None or to_time is None:
        return None
    try:
        start = datetime.strptime(from_time, "%H:%M").time()
        end = datetime.strptime(to_time, "%H:%M").time()
    except ValueError:
        return (
            "`from_time` and `to_time` must be 24-hour HH:MM (e.g. 09:00, 17:30); use 23:59 for "
            "the end of the day. Nothing was searched."
        )
    if end <= start:
        return (
            "`from_time` must be before `to_time`, within one day. For a window past midnight, "
            "search each day separately. Nothing was searched."
        )
    return start, end


def _day_phrase(day: date) -> str:
    """``Monday 2026-10-19``: the weekday a person goes by, beside the date a tool takes."""
    return f"{day.strftime('%A')} {day.isoformat()}"


def _window_phrase(window: SearchWindow) -> str:
    """The window as the say-back states it — in each venue's local time, as the route reads it."""
    if window.last_day is not None and window.is_range:
        days = (
            f"on at least one day from {_day_phrase(window.day)} to {_day_phrase(window.last_day)}"
        )
    else:
        days = f"on {_day_phrase(window.day)}"
    if window.from_time is None or window.to_time is None:
        return days
    return (
        f"{days} between {window.from_time.strftime('%H:%M')} and "
        f"{window.to_time.strftime('%H:%M')} (each venue's local time)"
    )


def _format_km(radius_km: float) -> str:
    """``10.0`` → ``"10"``, ``0.5`` → ``"0.5"`` — how a person says a distance."""
    return f"{radius_km:g}"


SEARCH_GIVES_NO_TIMES = (
    "These are places, not free times: a venue is listed when someone there has an opening "
    "then, not yet one for this service. For times to offer, call find_openings with the same "
    "place, kind of service and day; never offer a time from this result."
)
"""What a ``search_providers`` answer with a day or window says, from either backend (golden round
5, FX-19 (1), SD-03): the search returns places, and the free times come from ``find_openings``."""


def _search_say_back(
    found: SearchResults,
    *,
    query: str,
    area: str | None,
    near_caller: bool,
    category: str | None = None,
    location_source: str | None = None,
    treatment_missed: bool = False,
    window: SearchWindow | None = None,
) -> str:
    """One sentence stating what the booking system ACTUALLY searched, for the model to say back.

    Built from what the SERVER reported — its total, the radius it applied, the place it resolved
    — never from what was sent. The difference is the whole point: "Newstead" resolves to Newstead,
    *Tasmania*, and a caller told "nothing within 3 km of Newstead" believes it is their Newstead.
    Naming the region is what lets the model (and the caller) catch that.

    Only this tool knows which KIND of origin it asked for (a named area, the caller's position,
    none), so that is the one thing taken from the request. The place identifier never reaches this
    function (``_parse_search_envelope`` drops it), so it cannot reach the model (INV-003).

    An empty result is stated as empty WITHIN THAT RADIUS, with the instruction not to widen on its
    own: a search that quietly doubled its radius would report somewhere the caller never agreed
    to travel to, and a caller told "nothing near you" when nothing was within 10 km has been told
    something false about 11 km.
    """
    total = found.total if found.total is not None else len(found)
    venues = "1 venue" if total == 1 else f"{total} venues"
    if category:
        venues += f" in the category '{category.strip()}'"
    if query.strip():
        venues += f" whose name matches '{query.strip()}'"
    if window is not None:
        venues += f" with someone free {_window_phrase(window)}"

    place = ", ".join(part for part in (found.place_name, found.place_region) if part)
    radius = f"{_format_km(found.radius_km)} km" if found.radius_km is not None else None
    if area is not None:
        around = place or f"'{area}' (the booking system did not say where it placed that)"
        where = f"within {radius} of {around}" if radius else f"around {around}"
    elif near_caller:
        # A remembered position is not a live one. The sentence says so, because the model repeats
        # it: searching around where the caller WAS and presenting it as where they ARE sends them
        # to the wrong suburb with no warning.
        who = (
            "where the caller was last time"
            if location_source == "last_known"
            else "the caller's position"
        )
        if radius:
            where = f"within {radius} of {who}"
        else:
            where = "near the caller" if location_source != "last_known" else f"near {who}"
        if place:
            where += f" (near {place})"
        if location_source == "last_known":
            where += (
                " — their device is not sharing a location right now. If they may have moved, "
                "check with them or ask for a suburb"
            )
    else:
        where = "with no area or distance limit"

    sentence = f"Found {venues} {where}."
    if area is not None and place:
        # A suburb name can exist in several states ("Newstead" resolves to Tasmania). The name is
        # already in the sentence; this makes checking it part of reading the result.
        sentence += " If that is not the place the caller meant, tell them where it looked."
    name_missed = _name_miss(query) if total == 0 else None
    if total == 0 and treatment_missed and category:
        # An empty TREATMENT search is not "nothing within that distance": see _treatment_miss.
        sentence += " " + _treatment_miss(category)
    elif name_missed is not None:
        # Nor is an empty NAME search: the name may just be written differently (_name_miss).
        sentence += " " + name_missed
    elif total == 0 and window is not None:
        # Empty WITH a window is "nobody free then", not "no venues there": the same search without
        # it may well find some. Said so, or the caller hears that their area has no salons.
        sentence += (
            " Nobody was free then — that says nothing about whether there are venues there. Tell "
            "the caller, and offer another time, the whole day, or a wider area. If that time has "
            "already passed today, say so in one short clause and search again without it, so the "
            "caller still gets a shortlist."
        )
    elif total == 0 and radius is not None:
        sentence += (
            " Nothing was searched beyond that. Tell the caller it found nothing within that "
            "distance and offer to look wider — search wider only after telling them."
        )
    elif len(found) < total:
        if window is not None and window.is_range:
            order = "free soonest"
        else:
            order = "nearest" if near_caller and area is None else "top-ranked"
        sentence += f" Listed below: the {len(found)} {order}."
    if total > 0 and window is not None and window.is_range:
        # A range is searched a day at a time and each venue is listed at its earliest free day
        # (HttpBackend._search_each_day). Said per venue, or "free next week" reads as any day.
        sentence += (
            " Each venue's `first_free_day` is the earliest of those days someone is free there: "
            "say that day for it, never the whole range as if any day would do."
        )
    if total > 0 and window is not None:
        # The route's check is "anyone there has a free half-hour" — not this treatment, not its
        # length, not who can do it (squoot_be internal/search/availability). A hit is a venue
        # worth asking, never a time to offer.
        sentence += " " + SEARCH_GIVES_NO_TIMES
    return sentence


def _unresolvable_refusal(exc: UnresolvableHandle) -> str:
    # Same shape as ``_require_scope``'s refusal: text for the model, never a raised exception past
    # this boundary (FR-021) — a handle the store cannot resolve must never fall through to the
    # backend standing in for a real identifier.
    return (
        f"the value given for '{exc.field}' is not a valid reference in this conversation — "
        "look it up again (e.g. search or list bookings) rather than reusing an old value"
    )


def _carries_a_handle(args: dict) -> bool:
    """Whether any enumerated identifier argument is actually a handle needing resolution."""
    return any(looks_like_a_handle(args.get(field)) for field in IDENTIFIER_FIELDS)


async def _resolve_args(store: HandleStore, config: RunnableConfig, args: dict) -> dict | str:
    """FR-019/FR-021: resolve every enumerated identifier argument back to its real value, or
    return a refusal string if one does not resolve. See ``resolve_identifier_args``'s docstring
    for why only an ``h_``-prefixed value is treated as a handle at all.

    The conversation id is read only when there is actually a handle to scope, because
    ``conversation_id_of`` fails closed on a config with no ``thread_id``. A tool invoked outside
    a conversation (``current_date`` with a bare ``location_id``, say) supplies no handle and must
    not be refused for want of a scope key it never needed.
    """
    if not _carries_a_handle(args):
        return args
    try:
        return await resolve_identifier_args(store, conversation_id_of(config), args)
    except UnresolvableHandle as exc:
        return _unresolvable_refusal(exc)


# FR-021d/A-6 (issue #110): a staff display name reaches a model vendor only for a staff member
# the caller has actually selected — never as part of an enumerated roster. `get_availability`'s
# `staff_name` argument is the caller's own filter: when it is set the caller named that person,
# so a slot for THAT person is exempt. Every other name in the response — including a name on a
# slot the backend returned despite the filter (the stub itself never actually filters its
# ["Marcus", "Devon"] roster by the requested name; see StubBackend.get_availability) — is a
# stranger the caller never asked about, so it is masked rather than trusted through. When no
# filter was given at all, nobody has been selected and every name is masked. A caller reading a
# masked slot back still hears a bookable time; they just cannot fish the roster.
_UNSELECTED_STAFF_PLACEHOLDER = UNSELECTED_STAFF_NAME


def _bound_staff_names(slots: list[dict], requested_staff_name: str | None) -> list[dict]:
    """Mask ``staff_name`` on every slot not for the caller's selected staff member (FR-021d).

    Enforced here rather than trusted to the backend having filtered, because it has not: this is
    the actual boundary a vendor-bound value crosses, so it is where the bound must be applied
    regardless of what the backend chose to return. Case-folded so "marcus" from the model still
    matches "Marcus" from the backend.

    Only the display name is masked — ``staff_id`` is an ``IDENTIFIER_FIELDS`` member and is
    already substituted for a handle by ``_substitute_all``, so the internal reference the gate
    later needs (e.g. to actually book with that stylist) survives unaffected.
    """
    if requested_staff_name is None:
        return [{**slot, "staff_name": _UNSELECTED_STAFF_PLACEHOLDER} for slot in slots]
    wanted = requested_staff_name.strip().casefold()
    return [
        slot
        if slot["staff_name"].strip().casefold() == wanted
        else {**slot, "staff_name": _UNSELECTED_STAFF_PLACEHOLDER}
        for slot in slots
    ]


# How many of a day's free slots the model is shown: the earliest few, then the day's last. Recorded
# on dev, 6 Oct 2026: one stylist over three days answered 141 fifteen-minute slots, resent on every
# later model round of the turn (10k tokens grew to 41k) to offer the caller two or three times.
# The rest are counted, never dropped silently, and a narrower window shows them.
_EARLIEST_SLOTS_PER_DAY = 6

# The fields every slot of one answer usually shares, said once at the top instead of per slot.
_HOISTED_SLOT_FIELDS = ("timezone", "location_id")


def _local_start(slot: dict) -> datetime:
    """A slot's start on its venue's own clock — the clock a day and a window are read on."""
    return datetime.fromisoformat(slot["start_at"]).astimezone(ZoneInfo(slot["timezone"]))


def _slots_by_day(
    slots: list[dict], window: tuple[wall_time, wall_time] | None
) -> dict[str, Any] | list:
    """Free slots as the model reads them: grouped by the venue's local day, the earliest
    ``_EARLIEST_SLOTS_PER_DAY`` and the day's last shown, the rest counted in ``not_listed``.

    ``window`` narrows each day FIRST, so "after five" sees every slot after five rather than
    whatever survived a cap of the whole day. The capability and the backend still return every
    slot; only what reaches the model is shortened, and a slot not shown is never in the result,
    so it cannot be offered. ``timezone``/``location_id`` are hoisted to the top when every slot
    shares them. Nothing free at all stays ``[]``, the answer the model already reads as "nothing".
    """
    if not slots:
        return []
    hoisted = {
        field: slots[0][field]
        for field in _HOISTED_SLOT_FIELDS
        if len({slot[field] for slot in slots}) == 1
    }
    timed = [(_local_start(slot), slot) for slot in slots]
    if window is not None:
        start, end = window
        inside = [(at, slot) for at, slot in timed if start <= at.time() < end]
        if not inside:
            return {
                **hoisted,
                "days": [],
                "outside_window": (
                    f"Nothing is free between {start:%H:%M} and {end:%H:%M} (the venue's local "
                    f"time) on those days, but {len(slots)} free times fall outside that window. "
                    "Ask again without `from_time`/`to_time`, or with a different window, to "
                    "see them."
                ),
            }
        timed = inside

    by_day: dict[str, list[tuple[datetime, dict]]] = {}
    for at, slot in sorted(timed, key=lambda pair: pair[0]):
        by_day.setdefault(f"{at:%A} {at.date().isoformat()}", []).append((at, slot))

    days = []
    for label, day in by_day.items():
        capped = len(day) > _EARLIEST_SLOTS_PER_DAY + 1
        shown = [*day[:_EARLIEST_SLOTS_PER_DAY], day[-1]] if capped else day
        entry: dict[str, Any] = {
            "day": label,
            "slots": [
                {
                    **{key: value for key, value in slot.items() if key not in hoisted},
                    # The time to SAY, worded here on the venue's clock. Dev call e1f78839
                    # (2026-11-27): handed only "2026-11-27T13:15:00Z" (London's zero offset
                    # serialises as "Z"), the model offered "one o'clock", a time no tool returned.
                    "when": _spoken_time(at),
                }
                for at, slot in shown
            ],
        }
        if capped:
            omitted = day[_EARLIEST_SLOTS_PER_DAY:-1]
            entry["not_listed"] = (
                f"{len(omitted)} more free times on {label} between {omitted[0][0]:%H:%M} and "
                f"{omitted[-1][0]:%H:%M} are not listed. To see them, ask again for that day "
                "with `from_time`/`to_time`."
            )
        days.append(entry)
    return {**hoisted, "days": days}


async def _substitute_all(store: HandleStore, config: RunnableConfig, records: list[dict]) -> list:
    """FR-017/INV-003: replace every enumerated identifier in each record with a handle scoped to
    this conversation (FR-020) before the list leaves this process for the model.

    The single call site every read tool's outbound seam (``[x.model_dump(mode="json") ...]``)
    routes through — see ``tools/handles.py``'s module docstring for the field list, the storage
    decision, and why the hold_* tools' ``artifact`` path is deliberately NOT routed through this
    (D-9/A-7: that path never reaches a vendor).
    """
    conversation_id = conversation_id_of(config)
    return [await store.substitute(conversation_id, record) for record in records]


# What the model does with a clash from `check_schedule_conflicts`: the same three ways forward a
# blocked proposal offers (`conflicts.clash_message`), and for a scan, the two that still apply.
_CLASH_NEXT_STEP = "Tell the caller; offer another time, moving that booking, or cancelling it."
_PAIR_NEXT_STEP = "Tell the caller which bookings overlap; offer moving or cancelling one of them."
_EVENT_NEXT_STEP = (
    "Warn the caller that this time overlaps what calendar_overlaps names in their calendar, then "
    "still offer to book it: the overlap does not stop the booking, and the choice is theirs."
)
# Golden CL-01 (Q03): told "including its time" beside Go's "15:00–16:00", the reply said the
# event's end too ("from 3 to 4pm … 3pm anyway, 4:30pm or 1pm?": four times). `say` is the same
# line a released hold gives: the event and when it starts, the time asked, the free times.
_EVENT_WITH_FREE_NEXT_STEP = (
    "Warn the caller that this time overlaps what calendar_overlaps names in their calendar, "
    "still offer to book it, and offer the times in free_instead in the same short reply: say "
    "`say`, in the caller's language, and no other time (not when the event ends): the overlap "
    "does not stop the booking, and the choice is theirs. If they pick a time from free_instead, "
    "pass its start_at unchanged; if they still choose the overlapping time, pass clash_ok true."
)
_ALSO_EVENT_NEXT_STEP = " Also warn them of what calendar_overlaps names in their calendar."
_CALENDAR_CLASH_NEXT_STEP = (
    "Tell the caller which booking overlaps which item in their calendar, naming both and the "
    "time; offer moving or cancelling the booking. Change nothing until they ask."
)


async def _with_refs(store: HandleStore, config: RunnableConfig, entries: list[dict]) -> list:
    """FR-017/INV-003: each entry's real ``booking_ref`` leaves as ``ref``, the very handle that
    booking carries in a ``my_bookings`` result (handles are per conversation and identifier), so
    the reschedule and cancel tools take it as their ``booking_ref``."""
    return [
        {("ref" if key == "booking_ref" else key): value for key, value in entry.items()}
        for entry in await _substitute_all(store, config, entries)
    ]


def _without_empty_logo(record: dict) -> dict:
    """A provider record without empty optional fields (``logo_url`` when absent,
    ``matching_service_prices`` when the backend reported none): nothing for the model to read."""
    if record.get("logo_url") is None:
        record.pop("logo_url", None)
    if not record.get("matching_service_prices"):
        record.pop("matching_service_prices", None)
    return record


def build_tools(backend: BookingBackend, handle_store: HandleStore | None = None) -> list:
    """Bind the backend into the list of LangChain tools the model may call.

    Tool errors are returned to the model as text, not raised: a refusal ("hold expired; create a
    new one") is information the model should act on. ``PermissionError`` is NOT caught — a missing
    principal is a system fault, not something to explain to the model.

    ``handle_store`` defaults to the process-wide store (``get_handle_store()``) and exists as a
    parameter so tests can inject an ``InMemoryHandleStore`` deterministically rather than reaching
    the module-level singleton.
    """
    store = handle_store if handle_store is not None else get_handle_store()

    @tool
    async def current_date(
        config: RunnableConfig,
        location_id: str | None = None,
        area: str | None = None,
        business_id: str | None = None,
    ) -> dict | str:
        """Return today's date and time, resolved against a STATED zone, so relative dates like
        "tomorrow" can be resolved correctly.

        Call this whenever the user says anything relative — "today", "tomorrow", "next Tuesday",
        "this week" — and resolve the date from its answer before you use a date anywhere; tools
        that do not need the date can be called alongside it. The model has no clock of its own and
        its training cut-off is not today, so without this it will invent a date (and a weekday
        that does not match it).

        Pass ``location_id`` once a business location has been chosen — its zone governs — and
        pass that location's ``business_id`` alongside it, exactly as they came back together from
        an earlier search result. Pass NOTHING otherwise: with no arguments this resolves the CALLER's own timezone, which is the
        right answer for "what day is it for them". ``area`` exists for a named search area, but
        there is no geocoding behind it today, so passing a place name makes this fail where
        passing nothing would have succeeded. The result always names the zone it used and where
        that zone came from; say which zone you resolved the date in. ``weekday_dates`` gives the
        date of a weekday the caller says alone: the NEXT one, so today's own weekday ("Friday"
        said on a Friday) is a week from today. Only "today" means today, and "this" with today's
        own weekday (``this_weekday``: "this Friday" said on a Friday): check today, say its date,
        and ask only "Or did you mean next Friday?".
        """
        p = _principal(config)
        # NO_SCOPE_REQUIRED: calls no backend endpoint — see the constant's docstring (FR-007/008).
        # FR-019/FR-021: location_id, if supplied, is a handle from an earlier search result.
        resolved = await _resolve_args(
            store, config, {"location_id": location_id, "business_id": business_id}
        )
        if isinstance(resolved, str):
            return resolved
        try:
            return await capabilities.current_date(
                p,
                backend,
                resolved["location_id"],
                area,
                business_id=resolved["business_id"],
                caller_timezone=await _caller_timezone(config, p, backend),
            )
        except (BackendError, ToolDisabledError) as exc:
            return str(exc)

    @tool
    async def where_am_i(config: RunnableConfig) -> dict:
        """Say whether the caller's own position is known, so you can choose to search near them.

        You do NOT need this before a search — ``search_providers`` already searches near the
        caller when no place is named, and tells you when it has no position. Use it to answer
        "where am I?" or to decide whether to ask which suburb they mean.

        ``source`` says how it is known: ``device`` is where their device says they are right now;
        ``last_known`` is the last position they shared, ``age_hours`` ago — their device is not
        sharing one this turn, so say "near where you were last time", never "where you are".
        ``{"known": false}`` means nothing is known: ASK which suburb or city, and never guess or
        search everywhere. The position is approximate, and where to look, never who they are.
        """
        # Fails closed with every other tool. Location is not identity, but a turn running without
        # a verified principal is a system fault, and no tool should be the one that answers
        # anyway — least of all one whose result steers where the concierge searches.
        # NO_SCOPE_REQUIRED: calls no backend endpoint — see the constant's docstring (FR-007/008).
        p = _principal(config)
        located = await _caller_location(config, p)
        if located is None:
            return {"known": False}
        lat, lng = located.position
        result: dict[str, Any] = {
            "known": True,
            "source": located.source,
            "latitude": lat,
            "longitude": lng,
        }
        if located.age_hours is not None:
            result["age_hours"] = round(located.age_hours, 1)
        return result

    @tool
    async def end_call(config: RunnableConfig) -> dict:
        """End the conversation, after the user has clearly finished.

        Call this ONLY when the user has signalled they are done — "that's it", "goodbye",
        "nothing else, thanks". Call it on its own. After the tool returns {"ended": true},
        give your one-line farewell as the final text reply. The call closes after the farewell.

        Never call this to escape a difficult turn, and never call it while anything is still
        unresolved — a pending confirmation, an unanswered question, or an offer the user has not
        replied to. If you are unsure whether they are finished, ask instead of calling this.
        Hanging up on someone mid-thought is unrecoverable: they cannot call back into this
        conversation.
        """
        # Fails closed with every other tool. Ending a session is not a booking side-effect (so it
        # is not gated behind a hold), but a turn with no verified principal is a system fault and
        # no tool should answer in one.
        # NO_SCOPE_REQUIRED (issue #118): ends the session locally, calls no backend endpoint. A
        # token whose scope claim omits availability:read must still be able to hang up — enforcing
        # the placeholder TOOL_SCOPES entry here would make that impossible.
        _principal(config)
        return {"ended": True}

    @tool(response_format="content_and_artifact")
    async def show_last_options(
        config: RunnableConfig, what: str | None = None
    ) -> tuple[str, dict | None]:
        """Put the options this conversation last offered back on the caller's screen: the places
        from the latest search, the times from the latest availability check, or a venue's
        services from the latest price list.

        Call this when the caller asks to see those options again, says they cannot see them, or
        asks for the list, the times or the services to be shown or sent again. ``what`` is
        ``places``, ``times`` or ``services`` to show the latest of that kind; leave it out for
        whichever came last. It searches nothing and checks nothing new: it shows again exactly
        what was already found. To look again — another day, area or service — call
        ``search_providers``, ``get_availability`` or ``get_service_pricing`` instead.

        Never use it for a booking waiting for a yes: that is shown again on its own whenever it is
        asked about.
        """
        p = _principal(config)
        if refusal := _require_scope(p, SHOW_LAST_OPTIONS):
            return refusal, None
        # The history comes out-of-band from the graph's gate (`with_thread_messages`), never from
        # the model; a call that somehow arrives without it finds nothing, rather than guessing.
        messages = (config or {}).get("configurable", {}).get(THREAD_MESSAGES_CONFIG_KEY) or []
        kind = what.strip().lower() if isinstance(what, str) and what.strip() else None
        if kind is not None and kind not in OPTION_KINDS:
            return (
                f"`what` is one of {', '.join(sorted(OPTION_KINDS))}, or left out for the latest "
                "options of any kind.",
                None,
            )
        found = last_options(messages, kind)
        if found is None:
            return (
                f"There are no earlier {kind or 'options'} in this conversation to show again: "
                "nothing has been searched or checked yet, or it was too long ago. Say so in a "
                "few words and offer to look. Do not say anything is on their screen.",
                None,
            )
        if found.kind == "service":
            listed = ", ".join(found.names[:5])
            shown = f"the services from the last price list ({listed})"
        elif found.names:
            listed = ", ".join(found.names[:5])
            shown = f"the {len(found.names)} places from the last search ({listed})"
        else:
            shown = "the times from the last availability check"
        return (
            f"Shown again on the caller's screen, where their app shows cards: {shown}. Tell them "
            "in a few words that they are back on screen, naming exactly that and nothing else as "
            "on screen; do not read them all out again unless they ask.",
            {"tool_call_id": found.tool_call_id, "tool": found.tool},
        )

    @tool
    async def search_providers(
        config: RunnableConfig,
        query: str = "",
        category: str | None = None,
        near_caller: bool = True,
        area: str | None = None,
        radius_km: float | None = None,
        date: str | None = None,
        from_time: str | None = None,
        to_time: str | None = None,
        country: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> dict | list | str:
        """Find businesses to book: WHERE + WHAT + WHEN, and WHO only if the caller named one.

        WHERE — one of:
        - ``area``: a suburb, city or region the caller NAMED ("Fortitude Valley", "Brisbane"),
          including somewhere they are not. The booking system finds that place and searches
          around it. A city alone is looked for in the caller's own country first, then among
          the cities Squoot covers elsewhere ("Paris" from Brisbane finds Paris, France).
        - ``area`` with ``country``: when the caller NAMED a country ("a salon in London, UK"),
          pass the city alone as ``area`` and the country's ISO 3166-1 alpha-2 code as
          ``country`` (area="London", country="GB") straight away — do not call ``list_areas``
          first. Only that country is searched. Never put the country inside ``area``. A country
          Squoot does not cover is refused with the ones it does: search again with a listed code
          if the caller meant one, otherwise tell them there are no venues there yet.
        - otherwise the caller's own position (``near_caller``, default true) — where their device
          says they are, or the last position they shared. This is the normal case: do not ask
          where to search first. If neither is known the result tells you to ask which suburb.

        WHAT — ``category``: the closest NAME from ``list_categories`` to the kind of place or
        treatment the caller wants ("a barber" → "Barbershops", "a skin fade" → "Barbering"). Get
        them from ``list_categories`` if you have not (in the same turn as ``current_date``); only
        those names work. A search for a kind of service always needs a place — it is
        never run across the whole country.

        WHO — ``query``: a business NAME, ONLY when the caller named one ("Sharp and Co."). Never
        a place and never a kind of service. Combine it with a place to find that business there.

        WHEN — ``date`` (YYYY-MM-DD) for one day the caller named ("Friday"), or ``date_from``
        and ``date_to`` (YYYY-MM-DD, inclusive, at most 7 days) for days they left open ("this
        weekend", "next week", "in the next few days"); optionally ``from_time``/``to_time`` (24h
        HH:MM, both or neither, the same hours each day). Set them whenever the caller said a day
        or time, unless they named the business (search it by name alone and give the day and
        time to ``get_availability``), and only venues where someone is free then come back. No
        day said: no date at all — never pick one for them. Resolve the days off
        ``current_date``. Morning = 08:00–12:00, (around) lunch = 11:00–14:00, afternoon =
        12:00–17:00, evening = 17:00–21:00, "at four" = 16:00–17:00; a day alone searches the
        whole day. Times are each venue's own
        local time. Over a range each venue says its ``first_free_day``.

        A general search is WHERE + WHAT + WHEN. A staff member's name never goes into a search:
        once the caller has picked a venue, pass it to ``get_availability`` as ``staff_name``.

        ``radius_km``: a distance the caller STATED ("within 5 km" → 5). Leave it unset otherwise
        and a sensible default applies. At most 100.

        The result's ``searched`` line says what was ACTUALLY searched: the place found (with its
        state), the radius and the total number of venues. Say the place and radius back. If the
        place is not the one the caller meant (a suburb name can exist in several states), tell
        them where it looked and ask for a nearby larger place to search instead. If it says the
        search used where the caller WAS last time, say that, not "near you".

        Each provider lists the services that matched (``matching_services``) — use them to say why
        a venue fits — and their prices when available (``matching_service_prices``, say each by
        its ``price_type``: ``fixed`` as "$40", ``from`` as "from $40", ``free`` as "free"). When a
        provider carries no prices, get them from ``find_openings`` or ``get_service_pricing``;
        never guess a price.

        Empty means nothing within THAT radius. Never widen on your own: offer the caller a wider
        radius, and search wider only once you have told them. If a place cannot be found, the
        result says so — ask for a nearby suburb or city, and never report that place as empty.
        If the name matches several places, the result lists them: ask which one, then search again
        with ``area`` set to that option exactly as listed ("Newstead, Queensland").
        """
        p = _principal(config)
        if refusal := _require_scope(p, "search_providers"):
            return refusal
        window = _search_window(date, from_time, to_time, date_from, date_to)
        if isinstance(window, _DayHasPassed):
            # Said again with today's date in the caller's own zone, which may need their profile.
            window = _search_window(
                date,
                from_time,
                to_time,
                date_from,
                date_to,
                zone=await _caller_timezone(config, p, backend),
            )
        if isinstance(window, str):
            return window
        # A place the caller named outranks their own position: they asked about somewhere else,
        # and the backend refuses a search given two origins. Blank is "not named".
        named_area = area.strip() if isinstance(area, str) and area.strip() else None
        named_category = (
            category.strip() if isinstance(category, str) and category.strip() else None
        )
        named_country = country.strip() if isinstance(country, str) and country.strip() else None
        if refusal := _place_name_refusal(query):
            return refusal
        if named_country is not None and named_area is None:
            # The caller named a country and no city in it. Searching near them would search the
            # wrong country, and searching the whole country would read its first page out as the
            # answer — so neither runs; the recovery is to ask which city.
            return str(country_needs_a_city_refusal(named_country))
        # The caller's coordinates are read from the config (or the last-known store), NEVER taken
        # as a model argument (Constitution P4): the model chooses WHETHER to search near the
        # caller, never WHERE the caller is.
        located = (
            await _caller_location(config, p) if near_caller or named_area is not None else None
        )
        # Beside a named area the position is never an origin (the route takes one): it only
        # chooses between places that share the name ("Newstead": Queensland or Tasmania).
        beside_area = None
        if named_area is not None:
            beside_area = located.position if located is not None else None
            located = None
        if not query.strip() and named_area is None and located is None:
            # A search with no business name and no origin — a kind of service, or nothing at all
            # — would run across every business in the country, and its first page would be read
            # out as "near you". Refused HERE, with the one recovery that works. A search by
            # business NAME stays allowed, with or without a category ("a haircut at Sharp and
            # Co."): a named business is findable anywhere.
            refusal = (
                "There is no place to search around: the caller's device is not sharing a "
                "location and they have not named one. Ask which suburb or city they want, then "
                "search again with that as `area`. Nothing was searched, so say nothing about "
                "what is or is not there."
            )
            # Location switched OFF earns one Settings tip per call; "unavailable" (permission on,
            # no fix in time) does not — there is nothing for the caller to switch on.
            if _location_status(config) == "off" and await _first_time_in_this_call(
                config, "location_off"
            ):
                refusal += _LOCATION_OFF_TIP
            return refusal
        near = located.position if located is not None else None
        try:
            found = await capabilities.search_providers(
                p,
                backend,
                query,
                named_category,
                near,
                stated_radius_km(radius_km),
                area=named_area,
                accuracy_m=located.accuracy_m if located is not None else None,
                caller_position=beside_area,
                window=window,
                country=named_country,
            )
        except (BackendError, ToolDisabledError) as exc:
            # Includes PlaceNotRecognized, whose message is its own recovery instruction: "couldn't
            # find a place called X; ask for a nearby suburb or city" — never "nothing there" — an
            # unknown category, which names the valid ones and points at list_categories, and an
            # uncovered country, which names the covered ones.
            return str(exc)
        if not found and named_area is not None and not query.strip():
            # A place with no venues on Squoot at all is answered with where Squoot has them, never
            # an empty list read as "nobody free there" (golden round 5, FX-19 (2), LT-06).
            uncovered = await capabilities.area_without_venues(
                p, backend, named_area, found, country=named_country, caller_position=beside_area
            )
            if uncovered is not None:
                return {"searched": uncovered, "providers": []}
        if not found and query.strip() and near is None and named_area is None:
            # A NAME search that matched nothing, with no position and no place to bound it. The
            # empty list is truthful — no business is CALLED that — but it is indistinguishable
            # from "there is nothing there", and that is how a model reports it: in a recorded call
            # (15 Sep 2026) `q=Newstead` came back empty and the caller was told there were no
            # providers near Newstead, while three sat within a few kilometres.
            #
            # The bare-token case cannot be caught BEFORE the call, because nothing tells
            # "Newstead" from "Kwikcuts" by shape — refusing every lone word breaks searching by
            # a real business name. It can be caught HERE, where the query and the emptiness are
            # both in hand, and the recovery is now a real one: search that word as a place.
            return (
                f"Nothing is NAMED '{query.strip()}'. `query` matches a business NAME only, so if "
                f"that was a place it has not been searched yet and you have learned nothing about "
                f"what is there. Search again with area='{query.strip()}' and `query` empty (and "
                f"`category` set to the kind of business, from list_categories). DO NOT say the "
                f"place is empty or has nothing in it."
            )
        records = [_without_empty_logo(x.model_dump(mode="json")) for x in found]
        first_free = found.first_free if isinstance(found, SearchResults) else None
        if first_free:
            # A range: each venue's earliest day in it with someone free, said as a day, and read
            # off the business id before that id becomes a handle.
            for record, provider in zip(records, found, strict=True):
                if (day := first_free.get(provider.business_id)) is not None:
                    record["first_free_day"] = _day_phrase(day)
        # FR-017/INV-003: substitute before this reaches the model — see _substitute_all.
        providers = await _substitute_all(store, config, records)
        treatment_missed = not found and await _is_treatment(backend, p, named_category)
        if not isinstance(found, SearchResults):
            # A backend that reports nothing about what it searched (the stub): the rows are the
            # whole answer, exactly as before — nothing is invented to say back. An empty
            # treatment or name search is the exception, since the empty list alone reads as
            # "nobody".
            if treatment_missed and named_category is not None:
                return {"searched": _treatment_miss(named_category), "providers": providers}
            if not found and (name_missed := _name_miss(query)) is not None:
                return {"searched": name_missed, "providers": providers}
            if found and window is not None:
                # The same sentence the real search's say-back ends with (FX-19 (1)).
                return {"searched": SEARCH_GIVES_NO_TIMES, "providers": providers}
            return providers
        searched = _search_say_back(
            found,
            query=query,
            area=named_area,
            near_caller=near is not None,
            category=named_category,
            location_source=located.source if located is not None else None,
            treatment_missed=treatment_missed,
            window=window,
        )
        # Searched around an APPROXIMATE live fix: one tip per call that precise location gives
        # closer results. Never beside a place the caller named — they chose where to look.
        if (
            located is not None
            and located.source == "device"
            and _location_status(config) == "approximate"
            and await _first_time_in_this_call(config, "location_approximate")
        ):
            searched += _APPROXIMATE_TIP
        return {"searched": searched, "providers": providers}

    @tool
    async def list_categories(config: RunnableConfig) -> dict | str:
        """List the business types and treatments the booking system can search by.

        You need its answer before you use a ``category`` to search for a kind of service ("a
        barber", "a skin fade", "a massage"), so call it alongside ``current_date`` or any other
        tool that does not need it. Then pick the CLOSEST name to the caller's own words and pass
        it as ``category`` to ``search_providers``: "skin fade" → "Barbershops" (or the treatment
        "Barbering"), "mani" → "Nail salons". Only these names work — a word that is not on the
        list finds nothing. If nothing is close, say so and ask the caller what kind of place they
        want rather than picking a loose match. You do not need it again within one conversation.

        Returns names only, in two lists: ``business_types`` and ``treatments``.
        """
        p = _principal(config)
        if refusal := _require_scope(p, "list_categories"):
            return refusal
        try:
            return await capabilities.list_categories(p, backend)
        except (BackendError, ToolDisabledError) as exc:
            return str(exc)

    @tool
    async def list_areas(config: RunnableConfig, country: str | None = None) -> dict | str:
        """List where Squoot has bookable venues: the countries, or one country's cities.

        Call it only when the caller asks where Squoot is available, or which cities it covers in a
        country. A search in a country the caller named does NOT need it first:
        ``search_providers`` takes that country's ISO code as ``country`` and, if it is not
        covered, says which countries are. You never need it for a plain "near me" search or for
        a city in the caller's own country either.

        With no ``country``: ``countries``, each with its name, ISO ``code`` and number of
        ``venues``. Match the caller's own word to one yourself ("UK" or "Britain" → United
        Kingdom, GB).

        With ``country`` (a name or code from that list): that country's ``cities`` with venues,
        each with its ``region`` and number of ``venues``.

        A country that is not listed has no bookable venues yet: tell the caller so, and do not
        search it. Returns names only.
        """
        p = _principal(config)
        if refusal := _require_scope(p, "list_areas"):
            return refusal
        named_country = country.strip() if isinstance(country, str) and country.strip() else None
        try:
            return await capabilities.list_areas(p, backend, named_country)
        except (BackendError, ToolDisabledError) as exc:
            return str(exc)

    @tool
    async def get_service_pricing(business_id: str, config: RunnableConfig) -> list | str:
        """Return the services a business offers, with duration and price.

        Say each price by its ``price_type``: ``fixed`` → "$40", ``from`` → "from $40" (it varies —
        never state it as the exact price), ``free`` → "free". If the business "isn't taking online
        bookings", that is final for now: tell the caller and offer another venue.
        """
        p = _principal(config)
        if refusal := _require_scope(p, "get_service_pricing"):
            return refusal
        # FR-019/FR-021: business_id arrives as a handle issued by an earlier read.
        resolved = await _resolve_args(store, config, {"business_id": business_id})
        if isinstance(resolved, str):
            return resolved
        try:
            prices = await capabilities.get_service_pricing(p, backend, resolved["business_id"])
        except (BackendError, ToolDisabledError) as exc:
            return str(exc)
        # FR-017/INV-003: substitute before this reaches the model — see _substitute_all.
        return await _substitute_all(store, config, [x.model_dump(mode="json") for x in prices])

    @tool
    async def get_opening_hours(
        business_id: str,
        config: RunnableConfig,
        location_id: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> dict | str:
        """Return a venue's weekly opening hours, closed days, and holiday closures on the venue's
        own local clock. Read-only.

        Use this when the caller asks when a place opens or closes, whether they are open on a
        given weekday or holiday, or to tell a closed day apart from a fully booked day when
        ``get_availability`` returned no free slots.

        Pass ``location_id`` from the search result for the place the caller named, or the
        location they chose, when the business has more than one location. Optional ``date_from``
        (YYYY-MM-DD, worked out from ``current_date``) and ``date_to`` (inclusive, at most 62 days;
        omit ``date_to`` for one day) evaluate those exact calendar dates against weekly hours,
        holiday closures, and special hours.

        Check ``status`` before answering:
        - ``known``: ``weekly`` lists every weekday's open/close windows or ``"closed"``,
          ``closed_weekdays`` names closed days, ``closures`` lists holiday closures, and ``dates``
          (when a date range was asked) says whether each specific day is open or closed. Only call
          a day closed when this result says it is closed.
        - ``not_listed``: the venue has not listed opening hours. Unknown is NOT closed: say their
          opening hours are not listed and never guess.
        - ``unavailable``: opening hours cannot be read for this location. Tell the caller you
          cannot see their opening hours and never guess.
        """
        p = _principal(config)
        if refusal := _require_scope(p, "get_opening_hours"):
            return refusal
        days = _opening_hours_days(date_from, date_to)
        if isinstance(days, str):
            return days
        first_day, last_day = days
        resolved = await _resolve_args(
            store, config, {"business_id": business_id, "location_id": location_id}
        )
        if isinstance(resolved, str):
            return resolved
        try:
            hours = await capabilities.get_opening_hours(
                p,
                backend,
                resolved["business_id"],
                location_id=resolved["location_id"],
                date_from=first_day,
                date_to=last_day,
            )
        except (BackendError, ToolDisabledError) as exc:
            return str(exc)
        formatted = _format_opening_hours(hours, first_day, last_day)
        substituted: dict[str, Any] = (await _substitute_all(store, config, [formatted]))[0]
        return substituted

    @tool
    async def get_availability(
        business_id: str,
        service: str,
        date_from: datetime,
        date_to: datetime,
        config: RunnableConfig,
        staff_name: str | None = None,
        location_id: str | None = None,
        from_time: str | None = None,
        to_time: str | None = None,
    ) -> dict | list | str:
        """Return free appointment slots for a service (and optional staff) in a date range.

        Pass ``location_id`` when the business operates more than one location and the caller has
        chosen one (e.g. from ``search_providers``) — otherwise a multi-location business refuses
        and names its locations so you can ask which one the caller means.

        ``from_time``/``to_time`` (24h HH:MM, both or neither, the venue's local time) narrow every
        day to that stretch: "after five" = 17:00 to 23:59, "at four" = 16:00 to 17:00, "(around)
        lunch" = 11:00 to 14:00 (golden CQ-01: 11:30 to 12:30 found one time of the two).

        Slots come grouped by day: each day lists its earliest few times and its last, and
        ``not_listed`` says how many more there are and between which times. A time not listed may
        still be free — to check one, ask again for that day with ``from_time``/``to_time``
        around it. Never offer a time that was not listed.

        Each slot's ``when`` is its start on the venue's clock, as a person says it ("quarter past
        one in the afternoon"): say that, exactly, and never a time you work out or round from
        ``start_at``. Pass ``start_at`` unchanged to a ``hold_*`` call.
        """
        p = _principal(config)
        if refusal := _require_scope(p, "get_availability"):
            return refusal
        # Checked before anything is asked, with the search window's own rules.
        window = _time_window(from_time, to_time)
        if isinstance(window, str):
            return window
        # FR-019/FR-021: business_id/location_id arrive as handles from an earlier read.
        resolved = await _resolve_args(
            store, config, {"business_id": business_id, "location_id": location_id}
        )
        if isinstance(resolved, str):
            return resolved
        try:
            slots = await capabilities.get_availability(
                p,
                backend,
                resolved["business_id"],
                service,
                date_from,
                date_to,
                staff_name,
                resolved["location_id"],
            )
        except (BackendError, ToolDisabledError) as exc:
            return str(exc)
        # FR-021d: mask staff names the caller never selected BEFORE substitution, since
        # substitution never touches staff_name (it is speakable, not an identifier) — see
        # _bound_staff_names.
        bounded = _bound_staff_names([s.model_dump(mode="json") for s in slots], staff_name)
        by_day = _slots_by_day(bounded, window)
        if isinstance(by_day, list):
            return by_day
        # FR-017/INV-003: substitute before this reaches the model — see _substitute_all. The
        # store substitutes a record's top-level fields, so each day's slots go through on their
        # own and the hoisted location_id with the result itself.
        for day in by_day["days"]:
            day["slots"] = await _substitute_all(store, config, day["slots"])
        substituted: dict[str, Any] = (await _substitute_all(store, config, [by_day]))[0]
        if by_day["days"]:
            by_zone: dict[str, list[datetime]] = {}
            for slot in slots:
                by_zone.setdefault(slot.timezone, []).append(slot.start_at)
            zone_note = _venue_zone_note(
                list(by_zone.items()), await _caller_timezone(config, p, backend)
            )
            if zone_note is not None:
                substituted["time_zone_note"] = zone_note
        return substituted

    @tool
    async def find_openings(
        config: RunnableConfig,
        what: str = "",
        date: str = "",
        around: str | None = None,
        from_time: str | None = None,
        to_time: str | None = None,
        near_me: bool = False,
        area: str | None = None,
        country: str | None = None,
        service: str | None = None,
        any_service: bool = False,
    ) -> dict | str:
        """Find REAL free times to book a service: the way to answer "book me a haircut tomorrow
        around midday near me" when the caller named no business.

        It searches the place, matches the service on each venue's own menu, and checks real
        availability at the nearest few venues at once. Only venues with a free time for that
        service inside the asked window come back, with their times and prices. Never name a venue
        as free from anything else: a search hit only means SOMEONE there is free.

        It needs, from the caller's own words, WHAT, WHEN (a day is enough) and WHERE. If they
        did not say one of them, it searches nothing and gives you the one question to ask: ask
        just that, in the language of the call.

        WHAT — ``what``: the closest NAME from ``list_categories`` (a treatment like "Haircut",
        or a business type). ``service``: only a specific service the caller named ("skin fade").
        ``any_service``: true when the caller left the kind to you ("any haircut", "I don't
        mind") — the standard (cheapest) one is picked for them and no menu is shown.

        WHEN — ``date`` (YYYY-MM-DD, off ``current_date``) and either ``around`` (24h HH:MM, the
        rough time they said: "around midday" is 12:00, "at four" is 16:00) or ``from_time`` and
        ``to_time`` for a part of the day (morning 08:00–12:00, (around) lunch 11:00–14:00,
        afternoon 12:00–17:00, evening 17:00–21:00). Neither for a day they left open.

        WHERE — ``near_me`` true when they said near them or named no place (a location their
        device shares is the where; with none this tool says to ask), or ``area`` for a place
        they named (with ``country``, its ISO code, only when they named a country).

        The result's ``offer`` says what to put to the caller and ``say`` is the line to say:
        say it, in your words if you must, and nothing more. The app shows the matching card by
        itself. ``openings`` has each venue's ``services`` with their ``slots``; ``nearest`` the
        closest free times outside the window when nothing is free in it. Pass a slot's
        ``start_at``, ``staff_id`` and ``staff_name``, the venue's ``business_id``/``location_id``
        and the service name unchanged to ``hold_create_booking`` once the caller has chosen.
        """
        p = _principal(config)
        if refusal := _require_scope(p, "find_openings"):
            return refusal
        named_what, named_area = _named(what), _named(area)
        # Ask first (FR-001): what the caller has not SAID is asked for, never filled in. The
        # history arrives out-of-band from the gate, never from the model.
        messages = (config or {}).get("configurable", {}).get(THREAD_MESSAGES_CONFIG_KEY) or []
        # With the model deciding (#286) the caller's words are its to read: no word check here,
        # only that the arguments name a what, a day and a where (below).
        decides = get_settings().model_decides
        # A location the caller's device shares answers WHERE when no place is named: the search
        # is near them, never "near you or somewhere else?" (golden run 2026-12-11).
        located_now = _user_location(config) is not None
        if located_now and named_area is None:
            near_me = True
        # "Near me" with no live position is still a where when a last-known one is on file.
        remembered = (
            not decides
            and not located_now
            and named_area is None
            and await _caller_location(config, p) is not None
        )
        missing = (
            []
            if decides
            else missing_for_booking(
                messages,
                what=named_what,
                area=named_area,
                located=located_now,
                remembered=remembered,
                date=_named(date),
            )
        )
        if not missing:
            if named_what is None:
                missing.append("what")
            if _named(date) is None:
                missing.append("day")
            if not near_me and named_area is None:
                missing.append("where")
        if missing:
            logger.info("find_openings: asked first missing=%s", missing)
            # No service named and a usual on the caller's card: the usual is put to them, not
            # asked for again (golden RE-12, Q07). Out-of-band from the gate, never the model.
            usual = (config or {}).get("configurable", {}).get(CALLER_USUAL_CONFIG_KEY)
            if (offer := usual_question(missing, usual)) is not None:
                return (
                    f"{ASK_FIRST_PREFIX} Nothing was searched. The caller named no service; their "
                    "booking history has a usual. Ask the caller only this one short question, in "
                    f'the language of the call, as your whole reply: "{offer}" Then, if they '
                    "accept, find that venue by name with `search_providers` and check it with "
                    "`get_availability`; anything else, call find_openings with their answer."
                )
            return (
                f"{ASK_FIRST_PREFIX} Nothing was searched. Ask the caller only this one short "
                "question, in the language of the call, as your whole reply: "
                f'"{ask_first_question(missing)}" Then call find_openings with their answer.'
            )
        around_at: wall_time | None = None
        if _named(around) is not None:
            if _named(from_time) is not None or _named(to_time) is not None:
                return (
                    "Pass either `around` or `from_time`/`to_time`, not both. Nothing was searched."
                )
            try:
                around_at = datetime.strptime(str(around).strip(), "%H:%M").time()
            except ValueError:
                return f"`around` must be 24-hour HH:MM, not {around!r}. Nothing was searched."
            middle = around_at.hour * 60 + around_at.minute
            low = max(0, middle - openings.AROUND_MINUTES)
            high = min(23 * 60 + 59, middle + openings.AROUND_MINUTES)
            from_time, to_time = (
                f"{low // 60:02d}:{low % 60:02d}",
                f"{high // 60:02d}:{high % 60:02d}",
            )
        window = _search_window(date, from_time, to_time)
        if isinstance(window, _DayHasPassed):
            window = _search_window(
                date, from_time, to_time, zone=await _caller_timezone(config, p, backend)
            )
        if isinstance(window, str):
            return window
        if window is None or window.is_range:
            return "Pass `date` (one day, YYYY-MM-DD, off current_date). Nothing was searched."
        named_country = _named(country)
        located = await _caller_location(config, p) if near_me or named_area else None
        beside_area = None
        if named_area is not None:
            beside_area = located.position if located is not None else None
            located = None
        if named_area is None and located is None:
            return (
                "There is no place to search around: the caller's device is not sharing a "
                "location. Ask which suburb or city they want, then call find_openings with that "
                "as `area`. Nothing was searched, so say nothing about what is or is not there."
            )
        try:
            found = await capabilities.find_openings(
                p,
                backend,
                what=named_what or "",
                window=window,
                service=_named(service),
                # "Any haircut" said is the standard one, whatever the model passed (FR-005).
                any_service=bool(any_service) or (not decides and delegates_service(messages)),
                near=located.position if located is not None else None,
                area=named_area,
                accuracy_m=located.accuracy_m if located is not None else None,
                caller_position=beside_area,
                country=named_country,
                # A child's service only for a caller who asked for a child (#287).
                said=" ".join(
                    m.content
                    for m in messages
                    if getattr(m, "type", None) == "human" and isinstance(m.content, str)
                ),
            )
        except (BackendError, ToolDisabledError) as exc:
            return str(exc)
        if not found.checked and named_area is not None:
            # No venue at all there, with or without the time: a place Squoot does not cover is
            # said so, with where it does (golden round 5, FX-19 (2), LT-06).
            uncovered = await capabilities.area_without_venues(
                p,
                backend,
                named_area,
                found.searched,
                country=named_country,
                caller_position=beside_area,
            )
            if uncovered is not None:
                return uncovered
        logger.info(
            "find_openings: offer=%s venues_checked=%d openings=%d",
            openings.offer_kind(found),
            found.checked,
            len(found.openings),
        )
        result = openings.as_records(found, around_at)
        # FR-021d: nobody is selected by a search, so every slot's staff name is masked; the slot
        # still carries a staff_name to pass to the hold as given (#283). FR-017/INV-003: every
        # identifier becomes a handle before it reaches the model, the nested slots' staff
        # included.
        for venue in result["openings"]:
            for entry in venue["services"]:
                bounded = _bound_staff_names(entry["slots"], None)
                entry["slots"] = await _substitute_all(store, config, bounded)
        result["openings"] = await _substitute_all(store, config, result["openings"])
        result["nearest"] = await _substitute_all(
            store, config, _bound_staff_names(result["nearest"], None)
        )
        zone_moments = [
            (venue.provider.timezone, [slot.start_at for s in venue.services for slot in s.slots])
            for venue in found.openings
        ] + [(alt.provider.timezone, [alt.slot.start_at]) for alt in found.nearest]
        zone_note = _venue_zone_note(zone_moments, await _caller_timezone(config, p, backend))
        if zone_note is not None:
            result["time_zone_note"] = zone_note
        return result

    @tool
    async def my_bookings(config: RunnableConfig, include_past: bool = False) -> list | dict | str:
        """Return the signed-in user's bookings (for clash-checking / 'what have I booked').

        Only appointments booked through Squoot (a salon, a barber, a clinic). A class, a gym
        session, a round of golf, a reminder or anything else the caller keeps themselves ("my
        yoga", "my gym", "my golf") is in their own calendar, not here: find it with
        ``find_calendar_items`` (to change, move or delete it) or ``my_calendar`` (to list it).

        By default only UPCOMING ones; one with ``status`` cancelled was cancelled, by them or by
        the business, and is not on: say so when they ask about it. Pass ``include_past=true`` for their history over the last
        year — what they booked before, where and with whom — which is what "book again", "the
        same barber as last time" or "where did I go for my nails" needs. The history is read only
        while the caller allows it: otherwise the answer is ``bookings`` (upcoming only) with a
        ``history`` line saying why; never guess what they had. Past entries carry a
        ``status`` such as completed or cancelled: only a completed, refunded or partially_refunded
        one is somewhere they actually went. An ``unknown`` status is one this assistant cannot
        read: say you cannot tell its state, never guess. Each booking's ``start_at``/``end_at``
        are in the BUSINESS's own zone (``timezone``); say its time as ``when`` words it, which is
        on the caller's own clock and adds the business's clock when that reads differently.

        For "does anything clash?" or "can I fit this in?" use ``check_schedule_conflicts``.
        """
        p = _principal(config)
        if refusal := _require_scope(p, "my_bookings"):
            return refusal
        zone = await _caller_timezone(config, p, backend)
        try:
            read = await capabilities.read_my_bookings(
                p, backend, include_past, caller_timezone=zone
            )
        except (BackendError, ToolDisabledError) as exc:
            return str(exc)
        now = datetime.now(UTC)
        rows = [
            {
                **b.model_dump(mode="json"),
                "when": capabilities.booking_when(b, now=now, caller_zone=zone),
            }
            for b in read.bookings
        ]
        # FR-017/INV-003: substitute before this reaches the model — see _substitute_all.
        listed = await _substitute_all(store, config, rows)
        if read.history_withheld:
            # No history consent (ME-02): upcoming only, and the line that says why.
            return {"bookings": listed, "history": capabilities.HISTORY_NOT_SHARED}
        return listed

    @tool
    async def my_calendar(
        date_from: str, config: RunnableConfig, date_to: str | None = None
    ) -> dict | str:
        """Return what is on in the signed-in user's OWN calendar — their events, tasks and
        reminders — for one day or a stretch of days. Read-only.

        Use it for "what's on tomorrow?", "am I free Friday evening?", "what does my week look
        like?". ``date_from`` (YYYY-MM-DD, worked out from ``current_date``) is the first day and
        ``date_to`` the last, inclusive; leave ``date_to`` out for one day. At most 62 days.

        Call ``my_bookings`` in the same turn: bookings are NOT listed here — ``bookings`` says
        how many fall in the stretch — so say each booking once, from ``my_bookings``. Each item
        has a ``title``, ``kind`` (event, task or reminder), ``calendar`` and ``when`` to say as
        given; ``status`` (tentative, cancelled) and ``done`` appear only when they apply, and a
        cancelled event is not on.

        The calendar is read only while the caller allows it. "Not permitted" means nothing was
        read: answer from their bookings and never guess what their calendar holds.
        """
        p = _principal(config)
        if refusal := _require_scope(p, "my_calendar"):
            return refusal
        days = _calendar_days(date_from, date_to)
        if isinstance(days, str):
            return days
        try:
            # The window's own rules first: a bad one costs no request, the profile's included.
            capabilities.check_calendar_days(*days)
            return await capabilities.my_calendar(
                p,
                backend,
                days[0],
                days[1],
                caller_timezone=await _caller_timezone(config, p, backend),
            )
        except (BackendError, ToolDisabledError) as exc:
            return str(exc)

    @tool
    async def find_calendar_items(
        config: RunnableConfig,
        kind: str | None = None,
        title: str | None = None,
        day: str | None = None,
        calendar: str | None = None,
    ) -> dict | str:
        """Find the item in the signed-in user's OWN calendar that they mean, before changing,
        completing or deleting it. Read-only: it changes nothing. A class, a gym session, a round
        of golf, "my yoga", "my gym", "my golf" are the caller's own items: look here,
        not my_bookings, which holds only appointments booked through Squoot.

        Pass what the caller said, and only that: ``kind`` (event, task or reminder), ``title``
        (their words for it), ``day`` (YYYY-MM-DD, worked out from ``current_date``) and
        ``calendar`` (the NAME of one of their calendars). It looks from a month back to a year
        ahead.

        ``outcome`` says what to do, and ``say`` says it: ``one`` — the one match; ``several`` —
        read each match (``title``, ``when``, ``calendar``) and ask which one they mean;
        ``none`` — tell them nothing fits; ``uncertain`` — their calendar could not be fully
        read, so change nothing; ``next_or_every`` — the item repeats, so ask whether they mean
        the next one or every one. Each match's ``item_id``, ``calendar_id`` and, for one
        occurrence of a repeating item, ``recurrence_id`` are references to pass to the change,
        exactly as given. Bookings are never matches: ``bookings`` points to my_bookings.
        """
        p = _principal(config)
        if refusal := _require_scope(p, "find_calendar_items"):
            return refusal
        on_day: date | None = None
        if (day_text := _named(day)) is not None:
            try:
                on_day = datetime.strptime(day_text, "%Y-%m-%d").date()
            except ValueError:
                return f"`day` must be YYYY-MM-DD, not {day_text!r}. Nothing was read."
        try:
            found = await capabilities.find_calendar_items(
                p,
                backend,
                kind=_named(kind),
                title=_named(title),
                day=on_day,
                calendar=_named(calendar),
                caller_timezone=await _caller_timezone(config, p, backend),
            )
        except (BackendError, ToolDisabledError) as exc:
            return str(exc)
        # INV-002: every item, calendar and occurrence id leaves as a handle.
        found["matches"] = await _substitute_all(store, config, found["matches"])
        return found

    @tool
    async def add_calendar_item(
        kind: str,
        title: str,
        config: RunnableConfig,
        tool_call_id: Annotated[str, InjectedToolCallId],
        day: str | None = None,
        start: str | None = None,
        end: str | None = None,
        due: str | None = None,
        calendar: str | None = None,
        all_day: bool = False,
        notes: str | None = None,
        location: str | None = None,
        alerts: list[int] | None = None,
        repeat: str | None = None,
        time_zone: str | None = None,
        add_anyway: bool = False,
    ) -> dict | str:
        """Add an event, task or reminder to the signed-in user's OWN calendar. It is saved
        straight away — do not ask them to approve it first — and the answer is what to tell them.

        Use it for "remind me to…", "add … to my calendar", "put … in for Friday". Before
        calling, pin down from their words: WHAT it is (``title`` — short, in their words, e.g.
        "School concert", not "Event"), WHEN (day and times) and, if they said, WHERE
        (``location``), WHICH calendar (``calendar``, the NAME they used: "my school calendar" →
        ``School``) and any detail worth keeping (``notes``: who, what to bring).

        ``kind`` is ``event`` (happens over a stretch of time), ``task`` (a to-do) or
        ``reminder`` (a nudge at a moment). ``day`` is YYYY-MM-DD, worked out from
        ``current_date``. ``start``/``end`` (an event) and ``due`` (a task or reminder) are
        24-hour HH:MM on the caller's own clock: "5 to 8 pm" is start 17:00, end 20:00 — an
        am/pm stated once covers both ends; "at 9" with no am/pm and no obvious reading is
        asked, never guessed. ``all_day`` true only when they said all day or it is a whole-day
        thing (a birthday, a holiday); an event with a day and no time is otherwise asked about.
        ``alerts`` (minutes before) and ``repeat`` only when they said so. ``time_zone`` is an
        IANA name only when the caller stated their zone; otherwise their own zone is used.
        Never for a booking: bookings are made, moved and cancelled with the booking tools.
        Pass only what they said — never make up an end, a time, an alert or a zone.

        The tool first checks that day of their calendar. ``outcome: possible_duplicate`` or
        ``clash`` means NOTHING was saved: tell them what is already there and ask, as its
        ``say`` describes. Only after they say it is a new one / add it anyway, call again with
        the same details and ``add_anyway`` true. Never set ``add_anyway`` on a first attempt.

        After it is saved, tell the caller in one sentence what was saved: its ``kind``,
        ``title``, ``when`` and ``calendar``, as given. "Not saved" means nothing was written:
        ask or say why, as given. "Could not confirm" means it may or may not be there: say so,
        as given, and do not add it again.
        """
        operation = "add_calendar_item"
        try:
            p = _principal(config)
        except PermissionError:
            _log_calendar_write(operation, "refused", "no_verified_caller")
            raise
        if refusal := _require_scope(p, operation):
            _log_calendar_write(operation, "refused", "scope")
            return refusal
        when = _calendar_item_when(day, start, end, due)
        if isinstance(when, str):
            _log_calendar_write(operation, "refused", "invalid_arguments")
            return when
        try:
            report = await capabilities.add_calendar_item(
                p,
                backend,
                kind=kind.strip().lower(),
                title=title,
                day=when.day,
                start=when.start,
                end=when.end,
                due=when.due,
                calendar=_named(calendar),
                all_day=all_day,
                notes=_named(notes),
                location=_named(location),
                alerts=tuple(alerts) if alerts is not None else None,
                repeat=_named(repeat),
                caller_timezone=await _caller_timezone(config, p, backend),
                stated_timezone=_named(time_zone),
                uid=_calendar_item_uid(config, tool_call_id),
                add_anyway=add_anyway,
            )
        except CalendarWriteOutcomeUnknown as exc:
            _log_calendar_write(operation, "unknown", type(exc).__name__)
            return str(exc)
        except (BackendError, ToolDisabledError) as exc:
            _log_calendar_write(operation, "refused", type(exc).__name__)
            return str(exc)
        except Exception as exc:
            _log_calendar_write(operation, "failed", type(exc).__name__)
            raise
        if report.get("saved") is False:
            _log_calendar_write(operation, "refused", str(report.get("outcome")))
            return report
        _log_calendar_write(operation, "saved")
        # INV-002: the new item's id leaves as a handle a later edit resolves in this conversation.
        handled: dict = await store.substitute(conversation_id_of(config), report)
        return handled

    @tool
    async def change_calendar_item(
        item_id: str,
        calendar_id: str,
        config: RunnableConfig,
        recurrence_id: str | None = None,
        scope: Literal["this", "following", "series"] = "this",
        title: str | None = None,
        day: str | None = None,
        start: str | None = None,
        end: str | None = None,
        due: str | None = None,
        notes: str | None = None,
        location: str | None = None,
        alerts: list[int] | None = None,
        repeat: str | None = None,
        priority: str | None = None,
        move_to_calendar: str | None = None,
    ) -> dict | str:
        """Change one item in the signed-in user's OWN calendar: its title, day or time, notes,
        location, alerts, repeat, priority or calendar. It is changed straight away — do not ask
        them to approve it first — and the answer is what to tell them.

        First find the item with find_calendar_items, then pass its match's ``item_id``,
        ``calendar_id`` and (for one occurrence of a repeating item) ``recurrence_id`` exactly as
        given. ``scope`` is ``this`` (the default: that occurrence only), ``following`` (when they
        say "from now on" or "this and later") or ``series`` (only when they say all of them /
        every one). Pass only what they want changed: ``title``; ``day`` (YYYY-MM-DD, from
        ``current_date``); ``start``/``end`` (an event) or ``due`` (a task or reminder), HH:MM on
        the caller's own clock; ``notes``; ``location``; ``alerts`` (minutes before); ``repeat``
        (e.g. weekly, fortnightly); ``priority`` (high, medium or low); ``move_to_calendar`` (the
        NAME of another of their calendars). Never for a booking.

        After it is changed, tell the caller in one sentence what it is now: its ``kind``,
        ``title``, ``when`` and ``calendar``, as given. "Not changed" means nothing was changed:
        ask or say why, as given. "Could not confirm" means the change may or may not have gone
        in: say so, as given, and do not try it again.
        """
        operation = "change_calendar_item"
        try:
            p = _principal(config)
        except PermissionError:
            _log_calendar_write(operation, "refused", "no_verified_caller")
            raise
        if refusal := _require_scope(p, operation):
            _log_calendar_write(operation, "refused", "scope")
            return refusal
        # INV-007: the item is named only by handles find_calendar_items issued in this
        # conversation, each for its own field. Anything else fails closed: nothing is sent.
        conversation = conversation_id_of(config)
        real_item = await resolve_strict(store, conversation, item_id, field="item_id")
        real_calendar = await resolve_strict(store, conversation, calendar_id, field="calendar_id")
        real_occurrence: str | None = None
        if _named(recurrence_id) is not None:
            real_occurrence = await resolve_strict(
                store, conversation, recurrence_id, field="recurrence_id"
            )
        if (
            real_item is None
            or real_calendar is None
            or (_named(recurrence_id) is not None and real_occurrence is None)
        ):
            _log_calendar_write(operation, "refused", "unresolved_reference")
            return (
                "Not changed: that item is not one found in this conversation. Find it first with "
                "find_calendar_items and pass its references exactly as given; nothing was changed."
            )
        when = _calendar_item_when(day, start, end, due)
        if isinstance(when, str):
            _log_calendar_write(operation, "refused", "invalid_arguments")
            return when.replace("Nothing was saved.", "Nothing was changed.")
        try:
            report = await capabilities.change_calendar_item(
                p,
                backend,
                item_id=real_item,
                calendar_id=real_calendar,
                recurrence_id=real_occurrence,
                scope=scope,
                title=title,
                day=when.day,
                start=when.start,
                end=when.end,
                due=when.due,
                notes=_named(notes),
                location=_named(location),
                alerts=tuple(alerts) if alerts is not None else None,
                repeat=_named(repeat),
                priority=_named(priority),
                move_to_calendar=_named(move_to_calendar),
                caller_timezone=await _caller_timezone(config, p, backend),
            )
        except CalendarWriteOutcomeUnknown as exc:
            _log_calendar_write(operation, "unknown", type(exc).__name__)
            return str(exc)
        except (BackendError, ToolDisabledError) as exc:
            _log_calendar_write(operation, "refused", type(exc).__name__)
            return str(exc)
        except Exception as exc:
            _log_calendar_write(operation, "failed", type(exc).__name__)
            raise
        _log_calendar_write(operation, "saved")
        # INV-002: the item's id leaves as this conversation's handle, never raw.
        handled: dict = await store.substitute(conversation, report)
        return handled

    @tool
    async def mark_calendar_item_done(
        item_id: str,
        calendar_id: str,
        config: RunnableConfig,
        recurrence_id: str | None = None,
        done: bool = True,
    ) -> dict | str:
        """Mark a task or reminder in the signed-in user's OWN calendar done, or not done
        (``done=false``, when they say it is not done after all). It is changed straight away — do
        not ask them to approve it first — and the answer is what to tell them. Only tasks and
        reminders can be marked done, never an event or a booking.

        First find the item with find_calendar_items, then pass its match's ``item_id``,
        ``calendar_id`` and (for one day's occurrence of a repeating task or reminder)
        ``recurrence_id`` exactly as given.

        After it is changed, tell the caller in one sentence: its ``title`` and whether it is now
        ``done``. "Not changed" means nothing was changed: ask or say why, as given. "Could not
        confirm" means the change may or may not have gone in: say so, as given, and do not try
        it again.
        """
        operation = "mark_calendar_item_done"
        try:
            p = _principal(config)
        except PermissionError:
            _log_calendar_write(operation, "refused", "no_verified_caller")
            raise
        if refusal := _require_scope(p, operation):
            _log_calendar_write(operation, "refused", "scope")
            return refusal
        # INV-007: the item is named only by handles find_calendar_items issued in this
        # conversation, each for its own field. Anything else fails closed: nothing is sent.
        conversation = conversation_id_of(config)
        real_item = await resolve_strict(store, conversation, item_id, field="item_id")
        real_calendar = await resolve_strict(store, conversation, calendar_id, field="calendar_id")
        real_occurrence: str | None = None
        if _named(recurrence_id) is not None:
            real_occurrence = await resolve_strict(
                store, conversation, recurrence_id, field="recurrence_id"
            )
        if (
            real_item is None
            or real_calendar is None
            or (_named(recurrence_id) is not None and real_occurrence is None)
        ):
            _log_calendar_write(operation, "refused", "unresolved_reference")
            return (
                "Not changed: that item is not one found in this conversation. Find it first with "
                "find_calendar_items and pass its references exactly as given; nothing was changed."
            )
        try:
            report = await capabilities.mark_calendar_item_done(
                p,
                backend,
                item_id=real_item,
                calendar_id=real_calendar,
                recurrence_id=real_occurrence,
                done=done,
                caller_timezone=await _caller_timezone(config, p, backend),
            )
        except CalendarWriteOutcomeUnknown as exc:
            _log_calendar_write(operation, "unknown", type(exc).__name__)
            return str(exc)
        except (BackendError, ToolDisabledError) as exc:
            _log_calendar_write(operation, "refused", type(exc).__name__)
            return str(exc)
        except Exception as exc:
            _log_calendar_write(operation, "failed", type(exc).__name__)
            raise
        _log_calendar_write(operation, "saved")
        # INV-002: the item's id leaves as this conversation's handle, never raw.
        handled: dict = await store.substitute(conversation, report)
        return handled

    @tool
    async def remove_calendar_item(
        item_id: str,
        calendar_id: str,
        config: RunnableConfig,
        recurrence_id: str | None = None,
        scope: Literal["this", "following", "series"] = "this",
    ) -> dict | str:
        """Delete ONE item from the signed-in user's OWN calendar. It is deleted straight away —
        do not ask them to approve it first — and the answer is what to tell them. One item per
        call, never several at once, never a whole calendar, never a booking (cancel a booking
        instead).

        First find the item with find_calendar_items, then pass its match's ``item_id``,
        ``calendar_id`` and (for one day's occurrence of a repeating item) ``recurrence_id``
        exactly as given. ``scope`` is ``this`` (the default: that occurrence only), ``following``
        (when they say "this and later" or "from now on") or ``series`` (only when they say every
        one / all of them).

        After it is deleted, tell the caller in one sentence what went: its ``kind``, ``title``,
        ``when`` and ``calendar``, as given. "Not deleted" means nothing was deleted: ask or say
        why, as given. "Could not confirm" means it may or may not have been deleted: say so, as
        given, and do not try it again.
        """
        operation = "remove_calendar_item"
        try:
            p = _principal(config)
        except PermissionError:
            _log_calendar_write(operation, "refused", "no_verified_caller")
            raise
        if refusal := _require_scope(p, operation):
            _log_calendar_write(operation, "refused", "scope")
            return refusal
        # INV-007: the item is named only by handles find_calendar_items issued in this
        # conversation, each for its own field. Anything else fails closed: nothing is sent.
        conversation = conversation_id_of(config)
        real_item = await resolve_strict(store, conversation, item_id, field="item_id")
        real_calendar = await resolve_strict(store, conversation, calendar_id, field="calendar_id")
        real_occurrence: str | None = None
        if _named(recurrence_id) is not None:
            real_occurrence = await resolve_strict(
                store, conversation, recurrence_id, field="recurrence_id"
            )
        if (
            real_item is None
            or real_calendar is None
            or (_named(recurrence_id) is not None and real_occurrence is None)
        ):
            _log_calendar_write(operation, "refused", "unresolved_reference")
            return (
                "Not deleted: that item is not one found in this conversation. Find it first with "
                "find_calendar_items and pass its references exactly as given; nothing was deleted."
            )
        try:
            report = await capabilities.remove_calendar_item(
                p,
                backend,
                item_id=real_item,
                calendar_id=real_calendar,
                recurrence_id=real_occurrence,
                scope=scope,
                caller_timezone=await _caller_timezone(config, p, backend),
            )
        except CalendarWriteOutcomeUnknown as exc:
            _log_calendar_write(operation, "unknown", type(exc).__name__)
            return str(exc)
        except (BackendError, ToolDisabledError) as exc:
            _log_calendar_write(operation, "refused", type(exc).__name__)
            return str(exc)
        except Exception as exc:
            _log_calendar_write(operation, "failed", type(exc).__name__)
            raise
        _log_calendar_write(operation, "saved")
        # INV-002: the report names no id; substitution is the last guard all the same.
        handled: dict = await store.substitute(conversation, report)
        return handled

    @tool
    async def check_schedule_conflicts(
        config: RunnableConfig,
        start_at: datetime | None = None,
        business_id: str | None = None,
        service: str | None = None,
        location_id: str | None = None,
    ) -> dict | str:
        """Check the signed-in user's OWN schedule for clashes. Read-only; it books nothing.

        With ``start_at`` (plus ``business_id`` and ``service``, and ``location_id`` for a
        multi-location business): would a booking of that service at that time clash with one they
        already have? With no ``start_at``: do any of their UPCOMING bookings clash with each other?

        ``{"clash": false}`` means nothing clashes; pass on its ``note`` if there is one. A clash
        lists the bookings in ``with`` (or, with no ``start_at``, ``pairs``), each with its service,
        business and time to say as given, and a ``ref`` to pass as ``booking_ref`` to reschedule
        or cancel it. ``calendar_overlaps`` names busy events in their own calendar over that
        time: warn them, and still offer to book — an event never stops a booking. Follow its
        ``next_step``.
        """
        p = _principal(config)
        if refusal := _require_scope(p, "check_schedule_conflicts"):
            return refusal
        resolved = await _resolve_args(
            store, config, {"business_id": business_id, "location_id": location_id}
        )
        if isinstance(resolved, str):
            return resolved
        try:
            report = await capabilities.check_schedule_conflicts(
                p,
                backend,
                start_at=start_at,
                business_id=resolved["business_id"],
                service=service,
                location_id=resolved["location_id"],
                caller_timezone=await _caller_timezone(config, p, backend)
                if start_at is None
                else None,
            )
        except (BackendError, ToolDisabledError) as exc:
            return str(exc)
        if report.pairs or report.event_clashes:
            # INV-003: `_substitute_all` only walks a record's top-level keys, so each booking is
            # substituted BEFORE it is nested in a pair (#122).
            scan: dict[str, Any] = {"clash": True}
            if report.pairs:
                scan["pairs"] = [await _with_refs(store, config, pair) for pair in report.pairs]
            if report.event_clashes:
                # Golden CL-03: a booking over a busy event in the caller's own calendar.
                bookings = await _with_refs(
                    store, config, [c["booking"] for c in report.event_clashes]
                )
                scan["calendar_clashes"] = [
                    {"booking": booking, "event": clash["event"]}
                    for booking, clash in zip(bookings, report.event_clashes, strict=True)
                ]
            if report.note:
                scan["note"] = report.note
            steps = [_PAIR_NEXT_STEP] if report.pairs else []
            if report.event_clashes:
                steps.append(_CALENDAR_CLASH_NEXT_STEP)
            scan["next_step"] = " ".join(steps)
            return scan
        # squoot-calendar FR-030: a busy event over the slot is a warning beside the verdict,
        # never a clash — the booking can still be made — and never given a ref.
        events = {"calendar_overlaps": report.calendar} if report.calendar else {}
        if report.clashes:
            clashes = await _with_refs(store, config, report.clashes)
            next_step = _CLASH_NEXT_STEP + (_ALSO_EVENT_NEXT_STEP if events else "")
            return {"clash": True, "with": clashes, **events, "next_step": next_step}
        verdict: dict[str, Any] = {"clash": False}
        if report.note:
            verdict["note"] = report.note
        if events:
            verdict.update(events)
            if report.say:
                verdict["say"] = report.say
            if report.free_instead:
                zone = ZoneInfo(report.timezone) if report.timezone else None
                local_free = [t.astimezone(zone) if zone else t for t in report.free_instead]
                verdict["free_instead"] = [
                    {"time": _readback_time(t), "start_at": t.isoformat()} for t in local_free
                ]
                verdict["next_step"] = _EVENT_WITH_FREE_NEXT_STEP
            else:
                verdict["next_step"] = _EVENT_NEXT_STEP
        return verdict

    def _clash_of(exc: Exception) -> dict | None:
        """A refusal over one of the caller's own bookings, as the artifact the gate and the API
        read for its clash card (owner decision 2026-12-12): ``{"clashes": [<ClashNote>]}``, no
        ``hold_id``. Any other refusal has no artifact. The model reads only the refusal text."""
        if isinstance(exc, ScheduleConflict) and exc.clash is not None:
            return {"clashes": [exc.clash.model_dump(mode="json")]}
        return None

    # The hold_* tools use ``content_and_artifact``: the model reads the summary text, while the
    # gate reads the typed hold off ``ToolMessage.artifact``. That split matters — the gate must act
    # on the backend's hold_id, never on something re-serialized through the model's view.
    @tool(response_format="content_and_artifact")
    async def hold_create_booking(
        business_id: str,
        service: str,
        start_at: datetime,
        config: RunnableConfig,
        location_id: str | None = None,
        staff_id: str | None = None,
        staff_name: str | None = None,
        clash_ok: bool = False,
    ) -> tuple[str, dict | None]:
        """Propose a booking, pending the user's confirmation. Does NOT book.

        Call this once you know the service and exact time. It returns a summary to restate to the
        user; the booking only happens after they explicitly say yes. The time is not held for them
        meanwhile: it can be taken before they answer. Pass ``location_id`` when the business
        operates more than one location and the caller has chosen one. Pass the chosen slot's
        ``staff_id`` and ``staff_name`` as given (from ``find_openings`` or ``get_availability``);
        ``staff_name`` alone only for a person the caller named. With neither, anyone free at that
        time will do. Pass ``clash_ok`` true only when the caller, told the time overlaps something
        in their calendar, still chose it.
        """
        # ``clash_ok`` is read by the graph's gate off the call itself (golden round 5, FX-06).
        del clash_ok
        p = _principal(config)
        if refusal := _require_scope(p, "hold_create_booking"):
            return refusal, None
        # FR-019/FR-021: business_id/location_id arrive as handles from an earlier read. Resolved
        # BEFORE the capability runs, so the hold artifact the gate later reads always carries the
        # real ids (FR-021a) — never something re-derived from a handle after the fact.
        resolved = await _resolve_args(
            store,
            config,
            {"business_id": business_id, "location_id": location_id, "staff_id": staff_id},
        )
        if isinstance(resolved, str):
            return resolved, None
        try:
            hold = await capabilities.hold_create_booking(
                p,
                backend,
                resolved["business_id"],
                service,
                staff_name,
                start_at,
                resolved["location_id"],
                resolved["staff_id"],
                # The readback names the venue's city when its clock is not the caller's (LT-09).
                caller_timezone=await _caller_timezone(config, p, backend),
            )
        except (BackendError, ToolDisabledError) as exc:
            return str(exc), _clash_of(exc)
        return _hold_content(hold), hold.model_dump(mode="json")

    @tool(response_format="content_and_artifact")
    async def hold_reschedule_booking(
        booking_ref: str, new_start_at: datetime, config: RunnableConfig, clash_ok: bool = False
    ) -> tuple[str, dict | None]:
        """Propose a move of an existing booking, pending the user's confirmation. Does NOT commit.
        Pass ``clash_ok`` true only when the caller, told the new time overlaps something in their
        calendar, still chose it."""
        # ``clash_ok`` is read by the graph's gate off the call itself (golden round 5, FX-06).
        del clash_ok
        p = _principal(config)
        if refusal := _require_scope(p, "hold_reschedule_booking"):
            return refusal, None
        # FR-019/FR-021: booking_ref arrives as a handle from an earlier my_bookings read.
        resolved = await _resolve_args(store, config, {"booking_ref": booking_ref})
        if isinstance(resolved, str):
            return resolved, None
        try:
            hold = await capabilities.hold_reschedule_booking(
                p,
                backend,
                resolved["booking_ref"],
                new_start_at,
                caller_timezone=await _caller_timezone(config, p, backend),
            )
        except (BackendError, ToolDisabledError) as exc:
            return str(exc), _clash_of(exc)
        return _hold_content(hold), hold.model_dump(mode="json")

    @tool(response_format="content_and_artifact")
    async def hold_cancel_booking(
        booking_ref: str, config: RunnableConfig, reason: str | None = None
    ) -> tuple[str, dict | None]:
        """Propose a cancellation, pending the user's confirmation. Does NOT commit.

        Pass ``reason`` only when the caller has said why they are cancelling; never invent one.
        """
        p = _principal(config)
        if refusal := _require_scope(p, "hold_cancel_booking"):
            return refusal, None
        # FR-019/FR-021: booking_ref arrives as a handle from an earlier my_bookings read.
        resolved = await _resolve_args(store, config, {"booking_ref": booking_ref})
        if isinstance(resolved, str):
            return resolved, None
        try:
            hold = await capabilities.hold_cancel_booking(
                p, backend, resolved["booking_ref"], reason
            )
        except (BackendError, ToolDisabledError) as exc:
            return str(exc), None
        return _hold_content(hold), hold.model_dump(mode="json")

    @tool(response_format="content_and_artifact")
    async def hold_join_waitlist(
        business_id: str,
        service: str,
        preferred_from: datetime,
        preferred_until: datetime,
        config: RunnableConfig,
        location_id: str | None = None,
    ) -> tuple[str, dict | None]:
        """Propose a waitlist join for a preferred window, pending confirmation. Does NOT commit.

        A waitlist has no priority and no queue position: never promise either ("the top of the
        list"); say plainly you can't, and offer this normal join.

        The window must fall on ONE local day at the location (a whole day is 00:00 to 23:59). If
        the caller gives a range of days, ask which day they mean.

        Pass ``location_id`` when the business operates more than one location and the caller has
        chosen one.
        """
        p = _principal(config)
        if refusal := _require_scope(p, "hold_join_waitlist"):
            return refusal, None
        # FR-019/FR-021: business_id/location_id arrive as handles from an earlier read.
        resolved = await _resolve_args(
            store, config, {"business_id": business_id, "location_id": location_id}
        )
        if isinstance(resolved, str):
            return resolved, None
        try:
            hold = await capabilities.hold_join_waitlist(
                p,
                backend,
                resolved["business_id"],
                service,
                preferred_from,
                preferred_until,
                resolved["location_id"],
            )
        except (BackendError, ToolDisabledError) as exc:
            return str(exc), None
        return _hold_content(hold), hold.model_dump(mode="json")

    # --- The caller's stated preferences (concierge-agent-parity Phase 1b) -------------------
    # In the catalog only with `learned_preferences_enabled` (FR-050); each capability reads the
    # flag again when called. Not held: saving runs inline and the reply says what was saved
    # (D12a). Never in a routine's catalog (FR-048): see PREFERENCE_TOOL_SCOPES.

    @tool
    async def remember_preference(
        kind: Literal["time_of_day", "staff", "location", "service", "payment", "note"],
        value: str,
        config: RunnableConfig,
    ) -> str:
        """Save a preference the caller has just clearly stated about how THEY like to book, so
        it is remembered next time: "I prefer mornings" (time_of_day, "mornings"), "only with
        Marcus" (staff, "only with Marcus"), "never the Paddington branch" (location), "no beard
        trim" (service), "I pay by card on arrival" (payment), anything else short (note).

        ``value`` is the caller's OWN words, short (at most 80 characters). Only what they said
        about themselves: never one you inferred from their bookings, from an option they
        declined or did not answer, or from a search or other tool result. Never health,
        beliefs, background, other people, or numbers and contact details. Saved straight away,
        with no question first; then tell them in plain words what you saved. A result that
        begins "Not saved" means nothing was saved.
        """
        p = _principal(config)
        if refusal := _require_scope(p, "remember_preference"):
            return refusal
        messages = (config or {}).get("configurable", {}).get(THREAD_MESSAGES_CONFIG_KEY) or []
        caller_texts = [str(m.text) for m in messages if isinstance(m, HumanMessage)]
        try:
            saved = await capabilities.remember_preference(
                p,
                backend,
                kind,
                value,
                caller_texts=caller_texts,
                source_session=_source_session(config),
            )
        except (BackendError, ToolDisabledError) as exc:
            return str(exc)
        return (
            f'Saved ({preferences_module.KIND_WORDS[saved.kind]}): "{saved.value}". Tell the '
            "caller in one short sentence, in plain words, what you will remember, and that they "
            "can ask you to forget it. It helps you suggest; it never picks a booking for them."
        )

    @tool
    async def my_preferences(config: RunnableConfig) -> dict | str:
        """The preferences the caller asked you to remember (what they said they prefer: times,
        staff, places, services, payment, notes), newest first. Use it when they ask "what do
        you remember about me?" or before forgetting one. Say them back plainly, in words."""
        p = _principal(config)
        if refusal := _require_scope(p, "my_preferences"):
            return refusal
        try:
            saved = await capabilities.my_preferences(p, backend)
        except (BackendError, ToolDisabledError) as exc:
            return str(exc)
        if not saved:
            return "The caller has no saved preferences."
        return {
            "preferences": [
                {
                    "kind": preferences_module.KIND_WORDS[pref.kind],
                    "value": pref.value,
                    "saved_on": f"{pref.stated_at.day} {pref.stated_at:%B %Y}",
                }
                for pref in saved
            ]
        }

    @tool
    async def forget_preference(
        config: RunnableConfig, what: str | None = None, everything: bool = False
    ) -> str:
        """Forget a saved preference when the caller asks ("forget that I prefer mornings"):
        ``what`` is their words for it. ``everything`` true forgets all of them, only when they
        asked for all. Deleted straight away, with no question first; then say what you forgot.
        When their words fit several, the result lists them: ask which one."""
        p = _principal(config)
        if refusal := _require_scope(p, "forget_preference"):
            return refusal
        try:
            result = await capabilities.forget_preference(p, backend, what, everything=everything)
        except (BackendError, ToolDisabledError) as exc:
            return str(exc)

        def quoted(prefs: list[Any]) -> str:
            return "; ".join(f'"{pref.value}"' for pref in prefs)

        if result.forgotten:
            return (
                f"Forgotten: {quoted(result.forgotten)}. Tell the caller plainly what you forgot."
            )
        if everything:
            return "Nothing to forget: the caller has no saved preferences."
        if result.matches:
            return (
                f"Not forgotten: those words fit several saved preferences: "
                f"{quoted(result.matches)}. Ask which one they mean."
            )
        if result.saved:
            return (
                f"Not forgotten: nothing saved matches that. Saved now: {quoted(result.saved)}. "
                "Ask which one they mean."
            )
        return "Nothing to forget: the caller has no saved preferences."

    catalog = [
        current_date,
        where_am_i,
        end_call,
        show_last_options,
        search_providers,
        list_categories,
        list_areas,
        get_service_pricing,
        get_opening_hours,
        get_availability,
        find_openings,
        my_bookings,
        my_calendar,
        find_calendar_items,
        add_calendar_item,
        change_calendar_item,
        mark_calendar_item_done,
        remove_calendar_item,
        check_schedule_conflicts,
        hold_create_booking,
        hold_reschedule_booking,
        hold_cancel_booking,
        hold_join_waitlist,
    ]
    if get_settings().learned_preferences_enabled:
        catalog += [remember_preference, my_preferences, forget_preference]
    return catalog


def _source_session(config: RunnableConfig) -> str | None:
    """The session part of the thread id (``<user_id>:<session_id>``), for the saved
    preference's audit field; never the user id, never shown to the model."""
    thread_id = (config or {}).get("configurable", {}).get("thread_id")
    if not isinstance(thread_id, str) or ":" not in thread_id:
        return None
    session = thread_id.split(":", 1)[1].strip()
    return session[:64] or None


# Tools that propose a side-effect — the graph gates these behind confirm-before-act (ADR-0008).
# They do not themselves write: each returns a hold. The commit (``confirm_hold``) is not a tool.
SIDE_EFFECTING_TOOLS = frozenset(
    {
        "hold_create_booking",
        "hold_reschedule_booking",
        "hold_cancel_booking",
        "hold_join_waitlist",
    }
)

# Writes to the caller's OWN calendar items (ADR-0008 addendum 2026-11-06, Constitution P5's
# calendar exemption). Side-effecting, but deliberately NOT in `SIDE_EFFECTING_TOOLS`: they are not
# held for `confirm`. The graph's `gate` runs each one inline, in the order asked, and answers its
# `tool_call_id` with the report-back. Never a booking tool; never a `hold_*` or `create_*` name.
CALENDAR_WRITE_TOOLS = frozenset(
    {
        "add_calendar_item",
        "change_calendar_item",
        "mark_calendar_item_done",
        "remove_calendar_item",
    }
)

# FR-008a: the single scope each tool requires, from ADR-0013's `scopes[]` claim (ADR-0008's
# origin of the same four: `availability:read`, `bookings:read`, `bookings:write`,
# `waitlist:write` — verbatim, not inferred from tool names). Declaration only: T-4b (#118) is
# what makes the delegation token's scopes actually gate a call; nothing here enforces anything.
#
# ADR-0008's Tier 0 (`availability:read`, `bookings:read`) is glossed as "find slots, my
# bookings, service/staff/pricing lookup" — so provider/pricing lookups sit under
# `availability:read`, not a fifth bucket of our own invention.
#
# `current_date`, `where_am_i`, and `end_call` call no backend endpoint at all (they only need the
# principal check every tool already performs — see `_principal()` above), so no scope is truly
# "required" by them. ADR-0013 defines exactly four scopes and none is a real fit; of the four,
# `availability:read` is the least-privileged, so these three are declared under it rather than
# inventing a scope ADR-0013 does not name. Flag for T-4b: this is the one place in this map that
# is a judgement call, not a read straight off the ADR.
TOOL_SCOPES: dict[str, str] = {
    "current_date": "availability:read",
    "where_am_i": "availability:read",
    "end_call": "availability:read",
    # Shows again what a search or an availability check already found, from the thread's own
    # history: no backend call, but it shows availability data, so it rides on the scope that
    # found it in the first place.
    "show_last_options": "availability:read",
    "search_providers": "availability:read",
    "list_categories": "availability:read",
    "list_areas": "availability:read",
    "get_service_pricing": "availability:read",
    "get_opening_hours": "availability:read",
    # Real against `HttpBackend` (profile → service-staff → staff availability), like every other read.
    "get_availability": "availability:read",
    # One bounded search + menu match + availability check (concierge-ask-first-booking FR-003):
    # the same reads as the three tools it composes, under the same scope.
    "find_openings": "availability:read",
    "my_bookings": "bookings:read",
    # The caller's calendar is not their bookings: it is read only behind its own consent
    # (squoot-calendar FR-040), so it is attenuated by its own scope rather than riding on
    # `bookings:read` — a token minted for bookings alone must not open it. ADR-0008's 2026-10-31
    # addendum adds it beside the four.
    "my_calendar": "calendar:read",
    # Finding the item a calendar write is about is a READ of the calendar (concierge-calendar-
    # write FR-039): the match is not folded into the write tools.
    "find_calendar_items": "calendar:read",
    # Writing the caller's own items is its own scope (ADR-0008 addendum 2026-11-06): a token
    # that may read the calendar must not thereby write it, and bookings never ride on it.
    "add_calendar_item": "calendar:write",
    "change_calendar_item": "calendar:write",
    "mark_calendar_item_done": "calendar:write",
    "remove_calendar_item": "calendar:write",
    "check_schedule_conflicts": "bookings:read",
    "hold_create_booking": "bookings:write",
    "hold_reschedule_booking": "bookings:write",
    "hold_cancel_booking": "bookings:write",
    "hold_join_waitlist": "waitlist:write",
}

# The caller's stated preferences (concierge-agent-parity Phase 1b), built into the catalog only
# with `learned_preferences_enabled`. Kept OUT of `TOOL_SCOPES` on purpose: that map describes the
# default catalog (and `ROUTINE_TOOLS` is derived from it), so none of these can ever reach a
# background run (FR-048). Their own scopes, beside ADR-0013's: a token that may read bookings
# must not thereby write what the caller asked to be remembered. Declaration only, like the rest.
PREFERENCE_TOOL_SCOPES: dict[str, str] = {
    "remember_preference": "preferences:write",
    "my_preferences": "preferences:read",
    "forget_preference": "preferences:write",
}
PREFERENCE_TOOLS = frozenset(PREFERENCE_TOOL_SCOPES)

# Tools with a read scope that still have no place in a background run (concierge-agent-parity
# A7): ``end_call`` closes a live session, and a routine has no one on the line; the calendar
# reads (``my_calendar``, ``find_calendar_items``) sit behind the calendar's own consent, while a
# routine runs under the suggestions opt-in and the previous-bookings consent only (INV-003);
# ``where_am_i`` is the caller's client-asserted position, a hint a routine never uses (INV-006).
_NOT_FOR_ROUTINES = frozenset({"end_call", "my_calendar", "find_calendar_items", "where_am_i"})

# The catalog a background routine run gets (concierge-agent-parity FR-024, INV-001). An ALLOWLIST
# built from the declared scopes: a tool is in only when its scope is a read and it is neither a
# `hold_*` nor a calendar write. A tool added later with no scope, or with a write scope, stays out
# by construction, so no new write can ever slip into a routine unnoticed.
ROUTINE_TOOLS = frozenset(
    name
    for name, scope in TOOL_SCOPES.items()
    if scope.endswith(":read")
    and name not in SIDE_EFFECTING_TOOLS
    and name not in CALENDAR_WRITE_TOOLS
    and name not in _NOT_FOR_ROUTINES
)


def routine_catalog(tools: list[Any]) -> list[Any]:
    """``tools`` narrowed to ``ROUTINE_TOOLS``, in their original order. The commit (``confirm``)
    is never a tool, so with no ``hold_*`` here there is nothing a routine could ever confirm."""
    return [t for t in tools if getattr(t, "name", None) in ROUTINE_TOOLS]
