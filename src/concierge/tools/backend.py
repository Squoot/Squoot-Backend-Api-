"""The backend seam: a ``BookingBackend`` protocol with a stub implementation for P0/P1.

Capabilities call this protocol, never HTTP directly. Today ``StubBackend`` returns deterministic
fixtures shaped like ``schema.dbml`` (AI-D3). At P2 a ``McpBackend`` implementing the same protocol
calls the real backend MCP server with the user-scoped principal — capabilities are untouched.

**Writes are two-phase** (ADR-0008): ``create_hold`` proposes with a short TTL (a soft hold: it
binds the details, not the time) and returns a
``hold_id`` + backend-authored summary; ``confirm_hold(hold_id, idempotency_key)`` commits. There is
deliberately no single-phase write on this protocol — the contract itself makes an unconfirmed write
impossible, which is what the real endpoints must also do. The stub models the parts of that
contract the brain can actually get wrong: expiry, unknown holds, double-commit, and ownership.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from typing import Literal, Protocol, overload
from zoneinfo import ZoneInfo

from concierge.config import MAX_SEARCH_RADIUS_KM, get_settings
from concierge.tools.contracts import (
    CALENDAR_EVENT_OVERLAP,
    MAX_PREFERENCES,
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
    Provider,
    ScheduleBusiness,
    ScheduleCheck,
    ScheduleClash,
    ScheduledService,
    ScheduledVisit,
    ScheduleLocation,
    ScheduleSlot,
    SearchWindow,
    ServicePrice,
    Slot,
    SpecialHours,
    Taxonomy,
    TreatmentEntry,
    WaitlistEntry,
    WaitlistStatus,
    Weekday,
    is_no_staff_preference,
)
from concierge.tools.principal import Principal


@dataclass(frozen=True)
class CallerProfile:
    """What the concierge reads off the caller's own profile: the given name it greets them by and
    their IANA timezone, each ``None`` when the profile has none.

    One read answers both (``caller_profile``, brain-voice-warm-path FR-014). It is the caller's own
    row, read with their credential, and never kept past the request that read it (INV-005).
    """

    given_name: str | None = None
    timezone: str | None = None


class BackendError(Exception):
    """A backend refusal the model is expected to recover from.

    The message is written as a recovery instruction ("hold expired; create a new hold") per
    ADR-0008's tool-contract style — it is surfaced to the model as the tool result.

    ``code`` is the backend's own refusal code when there is one (``"slot_taken"``); it is for
    logs and tests, never shown to the model.
    """

    def __init__(self, *args: object, code: str | None = None) -> None:
        super().__init__(*args)
        self.code = code


class SlotTaken(BackendError):
    """The time is no longer free: refused at the proposal, or at the commit (FR-047)."""


class HoldExpired(BackendError):
    """The proposal lapsed, was released, or is unknown: it can no longer be confirmed."""


class PrepaymentRequired(BackendError):
    """The backend refused to commit a create hold because the booking is paid for in the app.

    Raised by the hold confirm (``prepayment_required``). The refusal comes BEFORE anything is
    committed, so the hold stays active and the caller can still pay from it on their own device.
    The concierge never commits such a booking and never pays for one (concierge-prepaid-checkout,
    INV-004): it points to the card and keeps the hold open.
    """


class CommitOutcomeUnknown(BackendError):
    """The commit may or may not have happened: it is not released and no outcome is claimed.

    Raised when the backend says the hold was already committed (an earlier attempt may have
    landed) and, on the real client, when a commit's answer never arrived. The only honest next
    step is to read the caller's bookings.
    """


class CalendarNotPermitted(BackendError):
    """The caller has not granted their calendar consent (squoot-calendar FR-040, INV-009).

    Raised BEFORE any calendar request exists. The sentence is the caller's own choice said back:
    nothing was read, so nothing about their calendar may be said or guessed.
    """

    def __init__(self) -> None:
        super().__init__(
            "Not permitted: the caller has not allowed Squoot to use their calendar, so nothing "
            "in it was read. Answer from their bookings alone, say nothing about what their "
            "calendar may hold, and if it helps, tell them they can allow it in the Squoot app."
        )


class CalendarUnreadable(BackendError):
    """The caller's calendar, or their consent to read it, could not be read: nothing is known.

    Distinct from :class:`CalendarNotPermitted` — a failed read is not the caller's refusal, and
    saying it as one would tell them they withdrew something they did not.
    """

    def __init__(self) -> None:
        super().__init__(
            "The caller's calendar could not be read just now, so nothing in it is known. Do not "
            "say their day is clear: answer from their bookings and tell them their calendar "
            "could not be checked."
        )


class CalendarUnavailable(BackendError):
    """The backend serves no calendar at all (its calendar switch is off, INV-011: every calendar
    route answers 404)."""

    def __init__(self) -> None:
        super().__init__(
            "There is no Squoot calendar to read for this caller yet. Answer from their bookings "
            "alone and say nothing about a calendar."
        )


class CalendarWriteNotPermitted(BackendError):
    """A calendar write refused because the caller's calendar consent is not granted
    (concierge-calendar-write FR-025). Raised before any write request exists."""

    def __init__(self) -> None:
        super().__init__(
            "Not saved: the caller has not allowed Squoot to use their calendar, so nothing was "
            "written. Tell them they can turn calendar access on in the Squoot app's Settings, "
            "then ask again."
        )


class CalendarWriteUnchecked(BackendError):
    """A calendar write refused because the caller's calendar consent could not be read: an
    unknown consent is not a yes (FR-026). Nothing was written."""

    def __init__(self) -> None:
        super().__init__(
            "Not saved: whether the caller allows Squoot to use their calendar could not be "
            "checked just now, so nothing was written. Tell them to try again in a moment."
        )


class CalendarWriteOutcomeUnknown(BackendError):
    """A calendar write whose answer never came, even after its one retry (concierge-calendar-write
    FR-030): it may or may not have been saved. One fixed sentence whatever the item, so none of
    the item's text is in it, and no claim either way — the caller checks their calendar."""

    def __init__(self) -> None:
        super().__init__(
            "Could not confirm: the calendar did not answer, twice, so whether this change went "
            "in is unknown. Tell the caller you could not confirm the change and to check their "
            "calendar; do not try it again unless their calendar shows it is missing."
        )


class CalendarItemStale(BackendError):
    """A change refused because the item changed since it was read (Go's ``412``): the version it
    named is stale (FR-031). The capability re-reads and re-applies once, or tells the caller."""

    def __init__(self) -> None:
        super().__init__(
            "Not changed: that item changed in the caller's calendar while this was being done, "
            "so nothing was changed. Tell them it changed, and ask what they want now."
        )


# FR-033: every other refusal of a change, one fixed plain sentence per reason. None names an id,
# a time or the backend's own words, so the same reason always reads the same.
CALENDAR_CHANGE_REFUSALS: dict[str, str] = {
    "item_gone": (
        "Not changed: that item is no longer in the caller's calendar; it was deleted. Tell them "
        "it is gone. Nothing was changed and nothing was added in its place."
    ),
    "occurrence_gone": (
        "Not changed: that occurrence of the repeating item was removed from it, so that one "
        "cannot be changed. Tell them that day's one is not there any more; nothing was changed."
    ),
    "read_only": (
        "Not changed: that calendar is read-only, so its items can't be changed from here. Tell "
        "the caller; nothing was changed."
    ),
    "invalid_time": (
        "Not changed: the calendar refused that time, so nothing was changed. Ask the caller for "
        "the new day and time again (an end must come after its start)."
    ),
    "calendar_off": (
        "Not changed: the caller's calendar is turned off just now, so it isn't available to "
        "change. Tell them it is unavailable at the moment; nothing was changed."
    ),
    "series_only": (
        "Not changed: that can only be changed for the whole series, not for one occurrence. Ask "
        "the caller whether to change all of them instead; nothing was changed."
    ),
    "unreadable": (
        "Not changed: that item could not be read from the caller's calendar just now, so "
        "nothing was changed. Tell them to try again in a moment."
    ),
    "refused": (
        "Not changed: the calendar refused that change, so nothing was changed. Tell the caller "
        "it could not be made."
    ),
}


class CalendarChangeRefused(BackendError):
    """A change, or the read before it, refused for a reason other than a stale version (FR-033):
    ``reason`` is a key of :data:`CALENDAR_CHANGE_REFUSALS` and the message is its sentence. Not
    retried, and nothing was changed."""

    def __init__(self, reason: str) -> None:
        if reason not in CALENDAR_CHANGE_REFUSALS:
            reason = "refused"
        super().__init__(CALENDAR_CHANGE_REFUSALS[reason])
        self.reason = reason


def _refusal(code: str) -> BackendError:
    """``refusals.refusal``, imported late: that module imports the classes defined above."""
    from concierge.tools.refusals import refusal

    return refusal(code)


class PlaceNotRecognized(BackendError):
    """A named search area the backend could not resolve to a place.

    Deliberately NOT an empty result and NOT an outage, because the caller must hear neither. The
    place was never searched, so "there is nothing in Newstead" would be a false fact; and nothing
    is broken, so "try again later" would send them away for no reason. What IS true is that the
    booking system does not know the name — so the recovery is a different, nearby name.

    Written as the recovery instruction itself (ADR-0008), and raised identically by every backend,
    so the model reads the same sentence whichever one answered.

    The usual reason a real city is not found is that it is in ANOTHER country ("London, UK" asked
    from Brisbane), so the instruction names that recovery — ``country`` as its ISO code, which the
    search itself checks against coverage — rather than telling the model to give up on the name,
    and without a ``list_areas`` round first. ``country`` is set when
    the search was already confined to one: then the place is simply not known there.
    """

    def __init__(
        self, area: str, country: str | None = None, *, caller_city: str | None = None
    ) -> None:
        self.area = area
        self.country = country
        self.caller_city = caller_city
        if country is not None:
            super().__init__(
                f"couldn't find a place called '{area}' in {country}; ask the caller for a nearby "
                f"suburb or city there (list_areas with country '{country}' lists the cities "
                "that have venues). That place was NOT searched, so say nothing about what is or "
                "is not there."
            )
            return
        city = caller_city.strip() if caller_city and caller_city.strip() else None
        place = area.strip()
        bare = place[4:].strip() if place.casefold().startswith("the ") else place
        hint = (
            f"The caller is in {city}: try '{city} {bare}' as `area` first. "
            if city is not None and bare and fold_place_name(city) not in fold_place_name(bare)
            else ""
        )
        super().__init__(
            f"couldn't find a place called '{area}'. {hint}If it is a city in another country, "
            "search again with that country's two-letter ISO code as `country` and the city alone "
            "as `area`: a country Squoot does not cover is answered with the ones it does, and "
            "then tell the caller plainly it is not covered yet. Otherwise ask the caller for a "
            "nearby suburb or city. That place was NOT searched, so say nothing about what is or "
            "is not there."
        )


class PlaceAmbiguous(BackendError):
    """A named search area that matches several places, none of them exactly.

    The caller said "Spring" and the booking system knows Springwood and Spring Hill. Picking one
    would search somewhere they may not have meant and report it as their answer, so nothing is
    searched: the recovery is to ask which one. ``options`` are speakable labels ("Spring Hill,
    Queensland"), never identifiers — they are read to the model (INV-003).
    """

    def __init__(self, area: str, options: list[str]) -> None:
        self.area = area
        self.options = options
        super().__init__(
            f"'{area}' matches several places: {'; '.join(options)}. Ask the caller which one "
            "they mean, then search again with `area` set to that option exactly as written here. "
            "Nothing was searched, so say nothing about what is or is not there."
        )


def stated_radius_km(value: object) -> float | None:
    """The search radius the caller stated, held to what the backend accepts, or ``None``.

    ``None`` means "not stated", which lets the right default apply: the configured one around the
    caller, or the place's own around a named area. A non-positive, non-numeric or NaN value is
    treated as not stated rather than sent — the backend refuses it with a 422, which a caller
    would hear as the system being broken. A radius above the backend's maximum is clamped to it,
    not refused: the caller asked for "everything within 200 km" and gets the widest search there
    is, and the say-back reports the radius the SERVER applied, so the difference is never hidden.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        radius = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not radius > 0:  # also rejects NaN
        return None
    return min(radius, MAX_SEARCH_RADIUS_KM)


def _fold(name: str) -> str:
    """Whitespace-normalised, case-folded: how a taxonomy name is compared."""
    return " ".join(name.split()).casefold()


def resolve_taxonomy_name(taxonomy: Taxonomy, name: str) -> tuple[str, str] | None:
    """The ``(kind, id)`` a category or treatment NAME stands for, or ``None``.

    ``kind`` is ``"category"`` or ``"treatment"``. Categories are tried first, so "Barbershops"
    narrows by business type; a name only the treatments list holds ("Barbering") narrows by
    treatment. Exact after case-folding and whitespace-normalising, NOT fuzzy: a near-miss that is
    quietly rounded to some other category searches the wrong thing and reports it as the right
    one, which is the failure mode the preset list exists to prevent. The model picks the closest
    NAME itself, from ``list_categories``.
    """
    wanted = _fold(name)
    for category in taxonomy.categories:
        if _fold(category.name) == wanted:
            return "category", category.id
    for treatment in taxonomy.treatments:
        if _fold(treatment.name) == wanted:
            return "treatment", treatment.id
    return None


def unknown_category_refusal(taxonomy: Taxonomy, name: str) -> BackendError:
    """The refusal for a ``category`` that is in neither list, as a recovery instruction.

    Names the real options so the model can pick one in the same turn, and points at
    ``list_categories`` for the full picture. Names only — the ids stay here (INV-003).
    """
    categories = ", ".join(c.name for c in taxonomy.categories)
    treatments = ", ".join(t.name for t in taxonomy.treatments)
    return BackendError(
        f"'{name}' is not a category the booking system has. Call list_categories and pick the "
        f"closest name to what the caller asked for, then search again. Business types: "
        f"{categories}. Treatments: {treatments}. This was NOT searched, so say nothing about "
        "what is or is not there."
    )


def fold_place_name(name: str) -> str:
    """How a country or city name is compared against coverage: like :func:`_fold`, and also
    accent-insensitive, so "Zurich" finds "Zürich" and "Reunion" finds "Réunion".

    Coverage names are the backend's (gazetteer spellings, accents and all) while the words compared
    against them are the caller's, typed or transcribed — and a transcript never carries an accent.
    """
    decomposed = unicodedata.normalize("NFKD", name)
    return _fold("".join(char for char in decomposed if not unicodedata.combining(char)))


def resolve_coverage_country(countries: list[CoverageCountry], name: str) -> CoverageCountry | None:
    """The covered country a NAME or CODE stands for, or ``None``.

    Exact after folding (case, whitespace, accents), against both the name and the ISO code, and
    NOT an alias lookup: "UK" is neither "United Kingdom" nor "GB", and resolving it is the model's
    job, off the list :func:`uncovered_country_refusal` hands back. A table of aliases here would be
    a second, hand-kept copy of a list only the backend can know.
    """
    wanted = fold_place_name(name)
    for country in countries:
        if wanted in (fold_place_name(country.code), fold_place_name(country.name)):
            return country
    return None


def uncovered_country_refusal(countries: list[CoverageCountry], name: str) -> BackendError:
    """The refusal for a country that is not on the coverage list, as a recovery instruction.

    Worded for the two reasons a name misses: the caller's own word for a covered country ("UK"
    for United Kingdom (GB)) — fixed by asking again with a name or code off the list — and a
    country with no venues yet, which is the answer to give the caller. Names and codes only.
    """
    covered = "; ".join(f"{c.name} ({c.code})" for c in countries) or "no countries yet"
    return BackendError(
        f"'{name}' is not one of the countries Squoot covers. It covers: {covered}. If the caller "
        "meant one of these, call again with its code exactly as listed; otherwise tell them "
        f"Squoot has no bookable venues in {name} yet. Nothing was searched, so say nothing about "
        "what is or is not there."
    )


def area_not_covered(
    area: str,
    country: CoverageCountry | None,
    cities: list[CoverageCity],
    countries: list[CoverageCountry],
) -> str:
    """What a search tells the model when the place it searched has no venues on Squoot at all
    (golden round 5, FX-19 (2), LT-06): the coverage, never an empty list read as "nobody free".

    ``country`` is the covered country the place is in, with its ``cities``; ``None`` when that
    country is not covered or not known, and then the covered countries are named. Names only, off
    the backend's own coverage list (no alias table), and the same words from every backend.
    """
    place = area.strip()
    if country is not None and cities:
        where = f"in {country.name}: {', '.join(city.name for city in cities)}"
    else:
        where = "Squoot covers " + ("; ".join(c.name for c in countries) or "no countries yet")
    return (
        f"{place} has no venues on Squoot yet; {where}. Tell the caller that in one line and offer "
        "only covered places they have not ruled out — never re-offer a city they already "
        f"rejected; nothing is known about what is in {place}, so name nothing there and do not "
        "search it again."
    )


def country_needs_a_city_refusal(country: str) -> BackendError:
    """The refusal for a ``country`` with no ``area``: a whole country is never searched, for the
    same reason a kind of service is never searched with no place — its first page would be read
    out as the answer."""
    return BackendError(
        f"A search in {country} needs a city: ask the caller which city there they want "
        f"(list_areas with country '{country}' lists the cities that have venues), then search "
        "again with that city as `area` and the country as `country`. Nothing was searched, so "
        "say nothing about what is or is not there."
    )


class PreferenceRefused(BackendError):
    """A stated preference that was not saved, with the sentence the model should act on
    (concierge-agent-parity FR-041..FR-043). Nothing was written."""


class PreferenceLimitReached(PreferenceRefused):
    """The caller already has the most preferences a caller may keep (FR-043): nothing written."""

    def __init__(self) -> None:
        super().__init__(
            "Not saved: the caller already has the most preferences that can be kept. Tell them, "
            "and ask which one to forget first.",
            code="preference_limit",
        )


def preference_key(kind: PreferenceKind, value: str) -> tuple[int, str]:
    """The identity two saves of one preference share (FR-043): its kind and its value with case
    and spacing ignored. Go's unique index is the same: ``(user_id, kind, lower(btrim(value)))``."""
    return int(kind), " ".join(value.split()).casefold()


class BookingBackend(Protocol):
    """Everything the concierge capabilities need from the backend. Scoping is enforced by impls."""

    # --- Tier 0: reads, no gate --------------------------------------------------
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
    ) -> list[Provider]:
        """Providers for WHERE (a named ``area`` or the ``near`` point) + WHAT (``category``, a
        NAME off the preset taxonomy) + WHO (``query``, a business name).

        ``area`` wins when both origins are given — the caller named a place, so their own position
        is not the question. ``category`` is resolved against :meth:`taxonomy`, case-insensitively
        and exactly; a name that is in neither list raises a :class:`BackendError` naming the valid
        options. ``radius_km`` is what the caller stated, ``None`` when they did not; each
        implementation applies its own default, and ``accuracy_m`` (the device fix's accuracy,
        metres) widens the default around ``near`` so a coarse fix still finds the caller's own
        street. An ``area`` that cannot be resolved raises :class:`PlaceNotRecognized`, never an
        empty list; one that names several places raises :class:`PlaceAmbiguous`, unless
        ``caller_position`` (where the caller is, never sent as an origin beside an area) settles
        which of the same-named places is theirs.

        ``window`` is WHEN (:class:`~concierge.tools.contracts.SearchWindow`): only venues where
        someone is free in it are returned, read in each venue's own local time. A window of
        several days (``last_day``) returns each venue once, ordered by the earliest day someone
        is free there, with that day on ``SearchResults.first_free``.

        ``country`` is a country the caller NAMED, as a name or code off :meth:`coverage`: the
        ``area`` is then looked for in that country and nowhere else, never in the caller's own. A
        country with no coverage raises the refusal naming the covered ones, and nothing is
        searched; so does a ``country`` with no ``area`` — a whole country is never searched.

        May return a :class:`~concierge.tools.contracts.SearchResults` carrying what the backend
        reports it searched (total, radius, place); a plain list means it reported nothing more.
        """
        ...

    async def get_service_pricing(
        self, principal: Principal, business_id: str
    ) -> list[ServicePrice]: ...

    async def get_opening_hours(
        self,
        principal: Principal,
        business_id: str,
        location_id: str | None = None,
    ) -> OpeningHours:
        """Weekly opening hours, holiday closures, and special hours for a venue location.

        Returns :attr:`OpeningHoursStatus.NOT_LISTED` when the venue lists no weekly hours (Go
        EC-001: unknown, never closed) and :attr:`OpeningHoursStatus.UNAVAILABLE` when hours
        cannot be read for the requested location (e.g. a non-primary branch under Go H1).
        """
        ...

    async def taxonomy(self, principal: Principal) -> Taxonomy:
        """The preset categories and treatment types a search can be narrowed by.

        The same for every caller; an implementation may cache it. Names are what the model sees,
        ids are what the search route takes, and only this layer ever holds both.
        """
        ...

    @overload
    async def coverage(
        self, principal: Principal, country: None = None
    ) -> list[CoverageCountry]: ...

    @overload
    async def coverage(self, principal: Principal, country: str) -> list[CoverageCity]: ...

    async def coverage(
        self, principal: Principal, country: str | None = None
    ) -> list[CoverageCountry] | list[CoverageCity]:
        """Where Squoot has bookable venues: the countries, or — given a country's ISO code off
        that list — its cities.

        The backend decides what counts as covered; this layer only reads it, so a country that
        opens shows up without a change here. The same for every caller; an implementation may
        cache it. City place ids stay in this layer, like category ids.
        """
        ...

    async def location_timezone(self, location_id: str, business_id: str | None = None) -> str:
        """The IANA zone of a business location — the governing clock (INV-001).

        Raises ``BackendError`` for an unknown location; there is no default to fall back to
        (INV-003).

        ``business_id`` is the OWNING business, optional and keyword-or-positional for backward
        compatibility. It exists because the real backend has no location-keyed route: its only
        profile route is keyed by BUSINESS id and returns that business's location inline, so an
        implementation given only a location id has nothing it can legally call. Every caller in
        this codebase already holds the business id at the point it asks (it resolved the location
        FROM the business), so passing it costs nothing and removes a guess — see
        ``HttpBackend.location_timezone``, which 404'd on every multi-location business without it.
        """
        ...

    async def caller_place(
        self, principal: Principal, position: tuple[float, float] | None
    ) -> CallerPlace | None:
        """The covered city and the country ``position`` (the caller's, live or last-known) lies
        in, or ``None`` when it cannot be told. A search hint only, read on the not-found and
        no-venues paths (golden round 5, FX-19): never raises, never authorizes anything."""
        ...

    async def area_timezone(self, area: str) -> str:
        """The IANA zone of a named search area (city/suburb), for when no business location has
        been established yet (FR-006, A2).

        Raises ``BackendError`` for an area it cannot place, in ADR-0008 recovery-instruction
        style — there is no default to fall back to (INV-003). Real P2 geocodes; this is the same
        seam.
        """
        ...

    async def get_availability(
        self,
        principal: Principal,
        business_id: str,
        service: str,
        staff_name: str | None,
        date_from: datetime,
        date_to: datetime,
        location_id: str | None = None,
    ) -> list[Slot]: ...

    async def my_bookings(
        self,
        principal: Principal,
        include_past: bool = False,
        *,
        caller_timezone: str | None = None,
    ) -> list[Booking]:
        """The caller's own bookings. Upcoming ones by default; ``include_past`` widens the window
        to the last year, which is what "book again" needs (what they had, and where).

        ``caller_timezone`` is the caller's own IANA zone, so "upcoming" starts at THEIR today; an
        implementation without one starts a day early rather than a day late."""
        ...

    async def data_consent(self, principal: Principal, kind: DataConsentKind) -> bool:
        """Whether the caller has granted ``kind`` right now, read fresh on every call.

        A kind never given is not granted. A read that fails raises :class:`BackendError`: an
        unknown consent is neither granted nor withdrawn.
        """
        ...

    async def calendar_window(
        self, principal: Principal, *, start: datetime, end: datetime, time_zone: str
    ) -> CalendarWindow:
        """The caller's own items and occurrences overlapping ``[start, end)``, booking items
        included, expanded in ``time_zone`` and in start order (squoot-calendar FR-020, FR-039).

        Called ONLY by :func:`concierge.tools.capabilities.my_calendar`, and only once
        :meth:`data_consent` has answered that the calendar consent is granted (INV-009): this
        method does not check it again. A backend that serves no calendar raises
        :class:`CalendarUnavailable`; any other failure raises.
        """
        ...

    async def calendar_window_page(
        self, principal: Principal, *, start: datetime, end: datetime, time_zone: str, page: int
    ) -> CalendarWindow:
        """Page ``page`` (1-based) of the caller's window over ``[start, end)``, its entries
        carrying their item and occurrence ids, and ``pages`` the window's page count (``0`` for an
        empty one). No calendar names.

        Called ONLY by :func:`concierge.tools.capabilities.find_calendar_items`, past the calendar
        consent check (concierge-calendar-write FR-039, FR-040). A backend that serves no
        calendar raises :class:`CalendarUnavailable`; any other failure raises.
        """
        ...

    # --- The caller's stated preferences (concierge-agent-parity Phase 1b, D14) -------------

    async def concierge_preferences(self, principal: Principal) -> list[LearnedPreference]:
        """The caller's own stated preferences, newest first. Scoped by the principal alone: no
        user id is ever an argument. A read that fails raises."""
        ...

    async def save_concierge_preference(
        self,
        principal: Principal,
        kind: PreferenceKind,
        value: str,
        *,
        source_session: str | None = None,
    ) -> LearnedPreference:
        """Save one preference for the caller, or answer the one already saved with the same kind
        and value (:func:`preference_key`): a retried save never makes two.

        Called ONLY by :func:`concierge.tools.capabilities.remember_preference`, after its checks
        (flag, filter, the caller's own words, consent). At the limit raises
        :class:`PreferenceLimitReached`; a value the backend will not keep raises
        :class:`PreferenceRefused`. Any other failure raises.
        """
        ...

    async def delete_concierge_preference(self, principal: Principal, preference_id: str) -> None:
        """Delete one of the caller's own preferences. One that is not there (already gone, or
        another caller's) is not an error: there is nothing of theirs left to delete."""
        ...

    async def delete_concierge_preferences(self, principal: Principal) -> int:
        """Delete every preference of the caller; answers how many were deleted."""
        ...

    # --- The caller's own calendar items: unheld writes (ADR-0008 addendum 2026-11-06) ----------

    async def calendars(self, principal: Principal) -> CalendarList:
        """The caller's own calendars: names, the read-only ones and the default.

        Like :meth:`calendar_window`, reached only past the calendar consent check in the
        capability layer; this method does not check it again. Any failure raises.
        """
        ...

    async def create_calendar_item(
        self, principal: Principal, calendar_id: str, item: CalendarItemDraft
    ) -> CalendarItemSaved:
        """Create one item in the caller's calendar ``calendar_id``, as the caller.

        Called ONLY by :func:`concierge.tools.capabilities.add_calendar_item`, after it read the
        calendar consent afresh (FR-026) and resolved the calendar from the caller's own list.
        Not a hold: the item is saved when this returns. Fields the draft leaves ``None`` are not
        sent. Any refusal or failure raises.
        """
        ...

    async def calendar_item(
        self,
        principal: Principal,
        calendar_id: str,
        item_id: str,
        *,
        recurrence_id: str | None = None,
    ) -> CalendarItemRead:
        """One of the caller's items as it is now, with its version — one occurrence of it when
        ``recurrence_id`` is given. Reached only past the calendar consent check. A refusal raises
        :class:`CalendarChangeRefused` with its reason; nothing is written.
        """
        ...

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
        """Change one item, naming the version read (``etag``, FR-046), at exactly the scope given
        (FR-038): ``recurrence_id`` alone is that occurrence, with ``following`` that occurrence
        and the later ones, neither the series. Only the change's set fields are sent.

        A stale version raises :class:`CalendarItemStale`; every other refusal
        :class:`CalendarChangeRefused`, never retried. A change with no answer is sent once more
        when ``retry_on_silence``; a second silence (or the first, without the retry) is
        :class:`CalendarWriteOutcomeUnknown`.
        """
        ...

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
        """Delete one item, naming the version read (``etag``, FR-046), at exactly the scope given
        (FR-038): ``recurrence_id`` alone is that occurrence, with ``following`` that occurrence
        and the later ones, neither the whole item (every occurrence of a series).

        A stale version raises :class:`CalendarItemStale`; every other refusal
        :class:`CalendarChangeRefused`, never retried. A delete with no answer is sent once more
        when ``retry_on_silence``; that retry finding the item (or the occurrence) already gone is
        a delete that landed (FR-047), and returns. A second silence (or the first, without the
        retry) is :class:`CalendarWriteOutcomeUnknown`.
        """
        ...

    # --- Tier 1: two-phase writes (propose → commit) -----------------------------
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
        """The caller's OWN schedule for the local day of ``start_at`` (FR-032), and how a booking
        of ``service`` starting then would sit against it.

        ``day`` lists the caller's bookings that day in any status; callers decide which count as
        a clash (only active ones, see :mod:`concierge.tools.conflicts`). A failure to read the
        schedule raises, and the caller must then propose nothing (FR-037).

        ``service_ids`` are an existing booking's own lines (``Booking.service_ids``), for a
        reschedule: when given they are checked as they are, and ``service`` is not looked up by
        name, which a booking of several services, or of one renamed since, would never match.
        """
        ...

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
        """Propose (never commit). Returns a hold with a TTL and a human-readable summary.

        ``staff_id`` names the staff member a create is for, when the caller chose one by an
        earlier read; it takes precedence over ``staff_name``. ``appointment_id`` is the
        backend's own identity of the booking a reschedule or cancel targets: the real client
        addresses by it alone, never by ``booking_ref``. ``reason`` is what the caller said when
        cancelling, passed on only when they gave one.
        """
        ...

    async def confirm_hold(
        self, principal: Principal, hold_id: str, idempotency_key: str
    ) -> Booking | WaitlistEntry:
        """Commit a held action. Replaying the same idempotency key returns the first result."""
        ...

    async def release_hold(self, principal: Principal, hold_id: str) -> None:
        """Drop a hold the user declined, freeing the slot before its TTL expires."""
        ...

    async def prepayment_quote(self, principal: Principal, hold: Hold) -> Prepayment:
        """What booking a create hold will ask to be paid now, asked of the backend (never computed).

        Called once per create readback, after the hold exists and before its words are composed.
        A quote that cannot be read RAISES; a quote that asks for nothing is ``PrepaymentStatus.NONE``.
        The two are never the same answer: the first is "unknown", the second is "nothing due".
        """
        ...

    async def requote_hold(self, principal: Principal, hold_id: str) -> Prepayment:
        """A NEW quote for a hold that already exists, asked from the hold as the backend holds it.

        Called once, when the hold confirm refused ``prepayment_required`` for a hold whose first
        quote could not be read: the basis of that first quote is not kept with the conversation,
        so the hold is read again and quoted. A quote that cannot be read RAISES (never "nothing
        due"); the capability turns a raise into ``UNKNOWN``.
        """
        ...

    async def appointment_status(
        self, principal: Principal, appointment_id: str
    ) -> BookingStatus | None:
        """The status of ONE of the caller's own appointments, read from the backend.

        Called once per payment report that says paid (concierge-prepaid-checkout FR-009, INV-006):
        the report is the app's word, this read is the backend's. ``None`` is an appointment that
        is not there for this caller (missing, or another client's); a read that fails RAISES.
        """
        ...


def draft_entry(draft: CalendarItemDraft, calendar_id: str | None = None) -> CalendarEntry:
    """``draft`` as the calendar read would show it once saved: local wall times placed in the
    draft's zone as UTC instants, an all-day item as dates (the end exclusive).

    One conversion for both the stub's saved item and the report-back's ``when``, so what a write
    reports is what ``my_calendar`` then reads.
    """
    zone = ZoneInfo(draft.time_zone)

    def instant(value: datetime | date | None) -> datetime | None:
        if isinstance(value, datetime):
            return value.replace(tzinfo=zone).astimezone(UTC)
        return None

    def day(value: datetime | date | None) -> date | None:
        if value is None or isinstance(value, datetime):
            return None
        return value

    first = draft.due if draft.kind in ("task", "reminder") else draft.start
    last = None if draft.kind in ("task", "reminder") else draft.end
    first_day = day(first)
    all_day = draft.all_day or first_day is not None
    end_day = day(last)
    if all_day and first_day is not None and end_day is None:
        end_day = first_day + timedelta(days=1)
    return CalendarEntry(
        kind=draft.kind,
        title=draft.title,
        calendar_id=calendar_id,
        start_at=instant(first),
        end_at=instant(last),
        all_day=all_day,
        start_date=first_day,
        end_date=end_day,
        location_name=draft.location,
        time_zone=None if all_day else draft.time_zone,
    )


def _in_window(entry: CalendarEntry, start: datetime, end: datetime) -> bool:
    """Whether ``entry`` overlaps the half-open ``[start, end)``; a moment (a reminder, whose end
    is its start) is in it when it falls inside."""
    if entry.start_at is None:
        return False
    if entry.end_at is None or entry.end_at <= entry.start_at:
        return start <= entry.start_at < end
    return entry.start_at < end and entry.end_at > start


def _event_overlap_message(entry: CalendarEntry, tzinfo: ZoneInfo) -> str:
    """Go's sentence for a busy event over the slot (``eventOverlapMessage``): the title quoted,
    then its time on the slot's clock, so the readback says what clashes and when."""
    title = '"' + " ".join(entry.title.split()) + '"'
    if entry.all_day or entry.start_at is None:
        return f"This time overlaps your all-day event {title}."
    start = entry.start_at.astimezone(tzinfo)
    end = (entry.end_at or entry.start_at).astimezone(tzinfo)
    return f"This time overlaps your event {title}, {start:%H:%M}–{end:%H:%M}."


def _as_local(value: datetime, tz: str) -> datetime:
    """Interpret a naive datetime as wall-clock time in ``tz``; convert an aware one into it.

    Tool arguments come from the model as free-form ISO strings and frequently omit the offset.
    Per FR-010, an offsetless value is the governing LOCATION's wall-clock, never UTC — so a naive
    value is *labelled* with the zone (attached, not converted), while an already-aware value is
    genuinely converted (``astimezone``) into the same zone rather than reinterpreted.

    Raises ``BackendError`` (A6/FR-011) when a naive wall-clock value falls in a DST gap (does not
    exist in ``tz``, e.g. the hour skipped at a spring-forward) or a DST fold (ambiguous, e.g. the
    hour repeated at a fall-back) — never silently resolved to one of the candidate instants.
    """
    zone = ZoneInfo(tz)
    if value.tzinfo is not None:
        return value.astimezone(zone)

    candidate = value.replace(tzinfo=zone)
    # Gap detection: fold=0 and fold=1 give the SAME utcoffset for a normal or ambiguous (fold)
    # instant, but DIFFER for a gap instant — the gap gets "snapped" to different sides of the
    # transition depending on fold. A round trip through UTC and back to local also fails to
    # reproduce the original wall-clock reading for a gap.
    offset_fold0 = candidate.utcoffset()
    offset_fold1 = candidate.replace(fold=1).utcoffset()
    if offset_fold0 != offset_fold1:
        # Either a gap or a fold. Disambiguate: for a FOLD, the wall-clock time itself is a real,
        # reachable local time (it just happens twice) — round-tripping fold=0 through UTC and
        # back reproduces the same wall-clock reading. For a GAP, the wall-clock time was never
        # reached at all — the round trip lands on a DIFFERENT wall-clock reading.
        round_tripped = candidate.astimezone(UTC).astimezone(zone)
        if round_tripped.replace(tzinfo=None) == value:
            raise BackendError(
                f"{value.isoformat()} is ambiguous in {tz} (a DST fall-back fold — this "
                "wall-clock time occurs twice); ask for another time or state the offset "
                "explicitly"
            )
        raise BackendError(
            f"{value.isoformat()} does not exist in {tz} (a DST spring-forward gap — clocks "
            "skip this wall-clock time); ask for another time"
        )
    return candidate


_BUSINESS_HOURS = range(9, 18)
"""The hours (09:00 to 17:59 / 18:00 close) shared across stub opening hours and readbacks:
nobody books a haircut at three in the morning (so part-of-day words go without saying inside
this range in readbacks), and every stub venue's default Mon–Sat schedule is derived from this
single constant (Sunday closed)."""

_STANDARD_OPEN_WEEKDAYS: tuple[Weekday, ...] = (
    Weekday.MONDAY,
    Weekday.TUESDAY,
    Weekday.WEDNESDAY,
    Weekday.THURSDAY,
    Weekday.FRIDAY,
    Weekday.SATURDAY,
)


def _standard_opening_intervals() -> tuple[OpeningInterval, ...]:
    """Mon–Sat opening intervals derived from :data:`_BUSINESS_HOURS` (Sunday closed)."""
    opens_at = f"{_BUSINESS_HOURS.start:02d}:00"
    closes_at = f"{_BUSINESS_HOURS.stop:02d}:00"
    return tuple(
        OpeningInterval(weekday=day, opens_at=opens_at, closes_at=closes_at)
        for day in _STANDARD_OPEN_WEEKDAYS
    )


class StubBackend:
    """Deterministic fixtures for P0/P1 — lets the brain + evals exercise real reasoning paths.

    NOT wired to any real data. Slots come from a fixed fake shift grid so "2pm is taken, next is
    3pm / next day" flows work. Holds live in-process: enough to prove the gate, the TTL, and
    idempotent replay end-to-end without a backend.
    """

    def __init__(self, now: datetime | None = None, hold_ttl_seconds: int | None = None) -> None:
        # Injectable clock keeps expiry/idempotency tests deterministic.
        self._fixed_now = now
        self._holds: dict[str, tuple[str, Hold]] = {}
        self._committed: dict[str, Booking | WaitlistEntry] = {}
        # booking_ref -> owning user_id. Bookings committed through `confirm_hold` are recorded
        # here; a ref with no entry is treated as the caller's own (backward-compatible for tests
        # that seed `_committed` directly). Only a ref explicitly owned by SOMEONE ELSE is hidden
        # from `my_bookings` — which is what makes FR-010's real ownership-refusal path (a ref
        # that exists but is not yours) reachable against the stub (#58).
        self._booking_owner: dict[str, str] = {}
        # waitlist_entry_id -> owning user_id; an entry with no record is the caller's.
        self._entry_owner: dict[str, str] = {}
        # idempotency key -> the first result of that commit (FR-045). Separate from `_committed`,
        # which holds exactly one record per appointment / waitlist entry.
        self._replays: dict[str, Booking | WaitlistEntry] = {}
        # Seeded bookings that only come into being at the first commit (a rival taking the slot
        # between the proposal and the confirmation): (`_committed` key, booking, owner or None).
        self._pending_seeds: list[tuple[str, Booking, str | None]] = []
        self._seed_seq = 0
        self._seq = 0
        # Separate counter so minting appointment ids never shifts the hold/booking ids tests pin.
        self._appt_seq = 0
        # One committed booking owned by a DIFFERENT user, so "cancel SQ_0999" exercises a true
        # ownership refusal rather than a not-found. Never visible in the caller's own list.
        _foreign_start = (self._now() + timedelta(days=3)).replace(
            minute=0, second=0, microsecond=0
        )
        self._committed["seed:SQ_0999"] = Booking(
            booking_ref="SQ_0999",
            appointment_id="appt_seed_0999",
            business_id="biz_salon_1",
            location_id="loc_bne_valley",
            timezone="Australia/Brisbane",
            service="Men's Haircut",
            staff_name="Devon",
            start_at=_foreign_start,
            end_at=_foreign_start + timedelta(minutes=45),
            status=BookingStatus.CONFIRMED,
        )
        self._booking_owner["SQ_0999"] = "someone-else"
        # A completed visit two weeks ago, the caller's own: the history "book again" reads. It is
        # invisible to the default (upcoming) listing, so nothing that predates it changes.
        _past_start = (self._now() - timedelta(days=14)).replace(minute=0, second=0, microsecond=0)
        self._committed["seed:SQ_0400"] = Booking(
            booking_ref="SQ_0400",
            appointment_id="appt_seed_0400",
            business_id="biz_salon_1",
            business_name="Sharp and Co. Barbers",
            location_id="loc_bne_valley",
            location_name=self._LOCATION_NAMES["loc_bne_valley"],
            timezone="Australia/Brisbane",
            service="Men's Haircut",
            staff_name="Marcus",
            start_at=_past_start,
            end_at=_past_start + timedelta(minutes=45),
            status=BookingStatus.COMPLETED,
        )
        # The caller's calendar (squoot-calendar FR-039/FR-040). Consents start NOT granted, as
        # the backend reads a kind never given; the starting own calendars carry their names.
        # `calendar_reads` counts window reads, so a test can prove none happened (INV-009).
        self._data_consents: dict[DataConsentKind, bool] = {}
        self._calendar_names: dict[str, str] = {
            "cal_stub_personal": "Personal",
            "cal_stub_family": "Family",
            "cal_stub_work": "Work",
        }
        self._calendar_entries: list[CalendarEntry] = []
        self.calendar_reads = 0
        # Stated preferences per user (concierge-agent-parity Phase 1b), newest last; their own
        # counter, so minting one never shifts the hold and booking ids tests pin.
        self._preferences: dict[str, list[LearnedPreference]] = {}
        self._pref_seq = 0
        # Per-instance opening-hours overrides (location_id -> OpeningHours), set via
        # `set_opening_hours` in tests/fixtures without mutating class-level tables.
        self._hours_overrides: dict[str, OpeningHours] = {}
        # Defaults to the configured TTL (CONCIERGE_HOLD_TTL_SECONDS, ADR-0008) rather than a
        # second hardcoded value, so flipping the setting is visible in stub-backed dev/tests too.
        self._hold_ttl_seconds = (
            hold_ttl_seconds if hold_ttl_seconds is not None else get_settings().hold_ttl_seconds
        )

    def _now(self) -> datetime:
        return self._fixed_now or datetime.now(UTC)

    def _next_appointment_id(self) -> str:
        self._appt_seq += 1
        return f"appt_{self._appt_seq:04d}"

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}_{self._seq:04d}"

    # --- Seeding and slot rules for the write-parity behaviour (FR-043..049) -----------------

    _ACTIVE_HISTORY = frozenset(
        {
            BookingStatus.CANCELLED,
            BookingStatus.COMPLETED,
            BookingStatus.NO_SHOW,
            BookingStatus.REFUNDED,
            BookingStatus.PARTIALLY_REFUNDED,
        }
    )
    CANCELLATION_WINDOW = timedelta(hours=24)

    def seed_booking(
        self,
        *,
        owner: Literal["caller", "other"],
        business_id: str,
        service: str,
        start_at: datetime,
        location_id: str | None = None,
        staff_name: str | None = None,
        status: BookingStatus = BookingStatus.CONFIRMED,
        appears: Literal["now", "at_commit"] = "now",
        user_id: str | None = None,
    ) -> Booking:
        """Plant a booking for a scenario and return it.

        ``owner="caller"`` is owned by whoever later reads (or by ``user_id`` when given);
        ``owner="other"`` belongs to ``user_id`` or an anonymous rival, and never shows in the
        caller's ``my_bookings`` or ``check_schedule``. ``appears="at_commit"`` keeps it invisible
        and non-blocking until the first ``confirm_hold`` call, then it becomes real and blocks:
        the slot was taken between the proposal and the confirmation.
        """
        resolved = self._resolve_location(business_id, location_id)
        zone = self._LOCATIONS[resolved]
        start = _as_local(start_at, zone)
        self._seed_seq += 1
        ref = f"SQ_S{self._seed_seq:03d}"
        booking = Booking(
            booking_ref=ref,
            appointment_id=f"appt_seeded_{self._seed_seq:03d}",
            business_id=business_id,
            business_name=self._business_name(business_id),
            location_id=resolved,
            location_name=self._LOCATION_NAMES.get(resolved),
            timezone=zone,
            service=service,
            staff_name=staff_name or "Marcus",
            start_at=start,
            end_at=start + timedelta(minutes=self._duration_minutes(business_id, service)),
            status=status,
        )
        owner_id = (user_id or "someone-else") if owner == "other" else user_id
        key = f"seed:{ref}"
        if appears == "at_commit":
            self._pending_seeds.append((key, booking, owner_id))
        else:
            self._committed[key] = booking
            if owner_id is not None:
                self._booking_owner[ref] = owner_id
        return booking

    def _duration_minutes(self, business_id: str | None, service: str | None) -> int:
        """The catalogued length of a service, or the 45 minutes the stub has always assumed."""
        if business_id is not None and service is not None:
            for priced in self._services_for(business_id):
                if priced.service.casefold() == service.strip().casefold():
                    return priced.duration_minutes
        return 45

    def _materialise_pending_seeds(self) -> None:
        for key, booking, owner_id in self._pending_seeds:
            self._committed[key] = booking
            if owner_id is not None:
                self._booking_owner[booking.booking_ref] = owner_id
        self._pending_seeds.clear()

    def _find_booking(self, booking_ref: str | None) -> tuple[str, Booking] | None:
        """The stored record (and its `_committed` key) for a booking reference."""
        for key, record in self._committed.items():
            if isinstance(record, Booking) and record.booking_ref == booking_ref:
                return key, record
        return None

    def _check_cancellation_window(self, booking_ref: str | None) -> None:
        """FR-048: a booking starting within 24 hours cannot be cancelled or moved online."""
        found = self._find_booking(booking_ref)
        if found is not None and found[1].start_at - self._now() < self.CANCELLATION_WINDOW:
            raise _refusal("inside_cancellation_window")

    def _check_slot_free(
        self,
        principal: Principal,
        *,
        business_id: str,
        location_id: str,
        start: datetime,
        end: datetime,
        code: str,
    ) -> None:
        """Refuse when ANOTHER owner's active booking overlaps ``[start, end)`` at this location.

        A stub simplification: occupancy is only what other owners' bookings say. The caller's own
        bookings never make a slot taken (own clashes are the schedule check's job, and a booking
        being moved must not collide with itself, EC-009).
        """
        if self._taken_by_another(principal, business_id, location_id, start, end):
            raise _refusal(code)

    def _taken_by_another(
        self,
        principal: Principal,
        business_id: str,
        location_id: str,
        start: datetime,
        end: datetime,
    ) -> bool:
        """Whether ANOTHER owner's active booking overlaps ``[start, end)`` at this location.

        The one reading of occupancy, shared by the commit check and ``get_availability``: a time
        refused at commit as taken is never offered again, as the real backend's availability
        leaves out a booked time (the k=20 runs of 2026-12-11 heard "3pm has opened up again"
        after the stub kept listing it)."""
        for record in self._committed.values():
            if (
                isinstance(record, Booking)
                and record.status not in self._ACTIVE_HISTORY
                and record.business_id == business_id
                and record.location_id == location_id
                and self._booking_owner.get(record.booking_ref, principal.user_id)
                != principal.user_id
                and record.start_at < end
                and start < record.end_at
            ):
                return True
        return False

    def _check_not_waiting(
        self, principal: Principal, business_id: str, service: str, start: datetime, zone: str
    ) -> None:
        """FR-049: one waitlist entry per caller, business, service and local day."""
        day = start.astimezone(ZoneInfo(zone)).date()
        for record in self._committed.values():
            if (
                isinstance(record, WaitlistEntry)
                and record.status is WaitlistStatus.WAITING
                and record.business_id == business_id
                and record.service.casefold() == service.strip().casefold()
                and self._entry_owner.get(record.waitlist_entry_id, principal.user_id)
                == principal.user_id
                and record.preferred_from.astimezone(ZoneInfo(record.timezone)).date() == day
            ):
                raise _refusal("already_waiting")

    # --- Locations (INV-001/A1): the business LOCATION is the clock, never the business itself
    # (a business may span locations in different zones) and never the caller (INV-002). ---------

    _LOCATIONS: dict[str, str] = {
        "loc_bne_valley": "Australia/Brisbane",
        "loc_bne_westend": "Australia/Brisbane",
        "loc_bne_newstead": "Australia/Brisbane",
        "loc_dxb_marina": "Asia/Dubai",
        "loc_lon_soho": "Europe/London",
    }

    # Each location's label as a booking row carries it (Go's appointment ``location.name``): the
    # suburb its search result's ``area`` starts with. Only the caller memory card reads it.
    _LOCATION_NAMES: dict[str, str] = {
        "loc_bne_valley": "Fortitude Valley",
        "loc_bne_westend": "West End",
        "loc_bne_newstead": "Newstead",
        "loc_dxb_marina": "Dubai Marina",
        "loc_lon_soho": "Soho",
    }

    # Where each location is, so the schedule check can say how far apart two bookings are
    # (FR-050). Valley and West End are about 4 km apart; Newstead deliberately has no coordinates
    # so the "travel unknown" path (FR-039) is reachable against the stub.
    _COORDINATES: dict[str, tuple[float, float]] = {
        "loc_bne_valley": (-27.4570, 153.0350),
        "loc_bne_westend": (-27.4930, 153.0350),
        "loc_dxb_marina": (25.0805, 55.1403),
    }

    def _schedule_location(self, location_id: str, timezone: str) -> ScheduleLocation:
        """A location in the schedule check's shape (Go's ``SchedulePlace``)."""
        coordinates = self._COORDINATES.get(location_id)
        return ScheduleLocation(
            id=location_id,
            name=location_id,
            timezone=timezone,
            latitude=coordinates[0] if coordinates else None,
            longitude=coordinates[1] if coordinates else None,
        )

    # Which locations each business operates. ``biz_salon_1`` spans two zones (A1) so tests can
    # exercise a single business returning slots in two different timezones (TC-024).
    _BUSINESS_LOCATIONS: dict[str, tuple[str, ...]] = {
        "biz_salon_1": ("loc_bne_valley", "loc_dxb_marina"),
        "biz_salon_2": ("loc_bne_westend",),
        "biz_salon_3": ("loc_bne_newstead",),
        "biz_salon_4": ("loc_lon_soho",),
    }

    # The name a caller actually recognises, keyed by the id the model passes back. A hold names a
    # `business_id` and nothing else (see `create_hold`), so this map is what lets the readback say
    # WHERE — deterministically, resolved by the backend from the id, never authored by the model
    # (INV-005). `search_providers` reads its names from here too, so there is exactly one source
    # and the name the caller was offered is the name they are read back.
    #
    # Spoken form, not the trading name: "&" is read aloud as "ampersand" by the TTS voice, so the
    # canonical name here is the one that sounds right when heard. Nothing downstream renders this
    # visually, so there is no second form to keep in step.
    _BUSINESSES: dict[str, str] = {
        "biz_salon_1": "Sharp and Co. Barbers",
        "biz_salon_2": "QuickClips Express",
        "biz_salon_3": "Newstead Barber Co.",
        "biz_salon_4": "Soho Hair Studio",
    }

    # Where the stub has venues, as the coverage route would report it: only what
    # `search_providers` below can actually return. London is in the gazetteer for its clock, and
    # is covered because the Soho studio is there; Sydney is in the gazetteer and is NOT covered,
    # because nothing is.
    _COVERAGE: dict[str, tuple[CoverageCountry, tuple[CoverageCity, ...]]] = {
        "AU": (
            CoverageCountry(code="AU", name="Australia", venue_count=3),
            (
                CoverageCity(
                    place_id="place_bne", name="Brisbane", region="Queensland", venue_count=3
                ),
            ),
        ),
        "AE": (
            CoverageCountry(code="AE", name="United Arab Emirates", venue_count=1),
            (CoverageCity(place_id="place_dxb", name="Dubai", region="Dubai", venue_count=1),),
        ),
        "GB": (
            CoverageCountry(code="GB", name="United Kingdom", venue_count=1),
            (CoverageCity(place_id="place_lon", name="London", region="England", venue_count=1),),
        ),
    }

    def _business_name(self, business_id: str | None) -> str | None:
        """The caller-facing name for a business id, or ``None`` when it is unknown/absent.

        Returns ``None`` rather than raising: a cancel or reschedule hold legitimately carries no
        `business_id`, and an unrecognised id must degrade to the old nameless wording rather than
        failing a booking outright.
        """
        if business_id is None:
            return None
        return self._BUSINESSES.get(business_id)

    async def location_timezone(self, location_id: str, business_id: str | None = None) -> str:
        # The stub is keyed by location alone, so the owning business adds nothing here; it is
        # accepted for protocol parity with the real client, which cannot resolve without it.
        del business_id
        try:
            return self._LOCATIONS[location_id]
        except KeyError as exc:
            # INV-003: no identifier in vendor-bound refusal text — see `_resolve_location`.
            raise BackendError("unknown location") from exc

    # A city/suburb gazetteer for search areas with no business chosen yet (FR-006, A2). Keyed
    # case-insensitively (folded at lookup). Real P2 geocodes; this stub stands in for that lookup
    # with the same seam.
    _AREAS: dict[str, str] = {
        "brisbane": "Australia/Brisbane",
        "fortitude valley": "Australia/Brisbane",
        "west end": "Australia/Brisbane",
        "newstead": "Australia/Brisbane",
        "sydney": "Australia/Sydney",
        "melbourne": "Australia/Melbourne",
        "perth": "Australia/Perth",
        "london": "Europe/London",
        "soho": "Europe/London",
        "dubai": "Asia/Dubai",
        "dubai marina": "Asia/Dubai",
        "new york": "America/New_York",
        "warsaw": "Europe/Warsaw",
    }

    # Where each gazetteer city is, so a district word ("CBD") is read in the caller's own city.
    _CITY_CENTRES: dict[str, tuple[float, float]] = {
        "brisbane": (-27.4698, 153.0251),
        "sydney": (-33.8688, 151.2093),
        "melbourne": (-37.8136, 144.9631),
        "perth": (-31.9523, 115.8613),
        "london": (51.5074, -0.1278),
        "dubai": (25.2048, 55.2708),
        "new york": (40.7128, -74.0060),
        "warsaw": (52.2297, 21.0122),
    }

    def _resolve_area(self, area: str, position: tuple[float, float] | None = None) -> str:
        """The gazetteer name a search ``area`` stands for, the way the real place lookup picks one.

        An exact name wins; a prefix of exactly one name is that place; a prefix of several is
        :class:`PlaceAmbiguous` (ask which); nothing at all is :class:`PlaceNotRecognized`. A
        leading "the" is dropped ("the CBD"). A district word that is a city's name with the city
        left off ("CBD" for "brisbane cbd") is that city's district; when several cities have one,
        the one in the city nearest ``position`` (the caller) is meant, and without a position the
        caller is asked which.
        """
        wanted = " ".join(area.split()).casefold()
        if wanted.startswith("the ") and wanted not in self._AREAS:
            wanted = wanted.removeprefix("the ")
        if wanted in self._AREAS:
            return wanted
        matches = [name for name in self._AREAS if name.startswith(wanted)]
        if not matches:
            districts = {
                name.removesuffix(f" {wanted}"): name
                for name in self._AREAS
                if name.endswith(f" {wanted}") and name.removesuffix(f" {wanted}") in self._AREAS
            }
            if len(districts) > 1 and position is not None:
                city = self._nearest_city(position, set(districts))
                districts = {city: districts[city]} if city is not None else districts
            matches = list(districts.values())
        if not matches:
            raise PlaceNotRecognized(area)
        if len(matches) > 1:
            raise PlaceAmbiguous(area, [name.title() for name in matches])
        return matches[0]

    def _nearest_city(self, position: tuple[float, float], cities: set[str]) -> str | None:
        """Which of ``cities`` (gazetteer names) ``position`` is nearest, by straight line."""
        lat, lon = position
        placed = [
            (
                math.dist(
                    (lat, lon * math.cos(math.radians(lat))),
                    (c_lat, c_lon * math.cos(math.radians(c_lat))),
                ),
                city,
            )
            for city in cities
            if (centre := self._CITY_CENTRES.get(city)) is not None
            for c_lat, c_lon in [centre]
        ]
        return min(placed)[1] if placed else None

    # How far from a gazetteer city's centre a caller is still in that city, in km.
    _CITY_RADIUS_KM = 60.0

    async def caller_place(
        self, principal: Principal, position: tuple[float, float] | None
    ) -> CallerPlace | None:
        """The gazetteer city nearest ``position`` (within :attr:`_CITY_RADIUS_KM`), and the
        covered country that lists it; ``None`` with no position or no city near it."""
        del principal
        if position is None:
            return None
        city = self._nearest_city(position, set(self._CITY_CENTRES))
        if city is None:
            return None
        lat, lon = position
        c_lat, c_lon = self._CITY_CENTRES[city]
        km_per_degree = 111.32
        apart = math.dist(
            (lat * km_per_degree, lon * km_per_degree * math.cos(math.radians(lat))),
            (c_lat * km_per_degree, c_lon * km_per_degree * math.cos(math.radians(lat))),
        )
        if apart > self._CITY_RADIUS_KM:
            return None
        country = next(
            (
                code
                for code, (_country, cities) in self._COVERAGE.items()
                if any(fold_place_name(c.name) == city for c in cities)
            ),
            None,
        )
        return CallerPlace(city=city.title(), country=country)

    async def area_timezone(self, area: str) -> str:
        try:
            return self._AREAS[area.strip().casefold()]
        except KeyError as exc:
            raise BackendError(
                f"unknown area {area!r} — name a city, or pick a provider and I'll use its clock"
            ) from exc

    def _resolve_location(self, business_id: str, location_id: str | None) -> str:
        """Pick the location that governs the clock for a business-scoped call.

        When ``location_id`` is omitted and the business has exactly one location, that location is
        used. When it has several, refusing by name is the minimum viable behaviour for #43 —
        multi-location disambiguation UX is explicitly out of scope (see specification.md).
        """
        # INV-003: none of these messages names an identifier. They are returned verbatim to the
        # model by the tool wrappers' `return str(exc)`, which is a vendor-bound path just as much
        # as a successful result is — and unlike a result, it never passes through
        # `_substitute_all`. Echoing a raw id here would leak it AND be useless to the model, which
        # holds only handles and cannot act on a raw id anyway.
        locations = self._BUSINESS_LOCATIONS.get(business_id, ())
        if location_id is not None:
            if location_id not in locations:
                raise BackendError("that location does not belong to that business")
            return location_id
        if len(locations) == 1:
            return locations[0]
        if not locations:
            raise BackendError("unknown business; search for providers first")
        raise BackendError(
            f"that business has {len(locations)} locations — ask the caller which one they want, "
            "by suburb or area, then search again to get that location"
        )

    # --- Tier 0 ------------------------------------------------------------------

    # What a hair-trade search ("a barber", "a haircut") finds in the stub: all three salons are
    # barbershops that cut hair, so the category family and the hair treatments all match them.
    # Anything else the stub taxonomy offers (nails, massage, colouring) matches NONE of them —
    # which is what makes a category search a real filter rather than a rubber stamp.
    _HAIR_CATEGORIES = frozenset({"personal", "barbershops", "hair salons"})
    _HAIR_TREATMENTS = frozenset({"haircut", "barbering", "styling"})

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
    ) -> list[Provider]:
        """Three salons that force a real trade-off rather than a rubber-stamp.

        WHAT, WHERE and WHO are honoured, as the real backend honours them: ``category`` (a name
        off :meth:`taxonomy`) keeps only the venues of that kind, ``area`` keeps only the venues in
        that place and refuses a place the gazetteer does not know, and ``query`` is a business
        NAME substring. ``window`` (WHEN, one day or a range) is honoured too: only venues with
        someone free in it are kept, read off the stub's own availability in each venue's local
        time, and over a range they are ordered by their earliest free day
        (:meth:`_free_in_window`). ``near``, ``radius_km`` and ``accuracy_m`` are accepted for
        signature parity and deliberately IGNORED: the eval scenarios are built on exactly these
        three salons, and filtering them by a radius the model happened to pass would silently
        change what a scenario tests. ``caller_position`` (or ``near``) only says which city a
        district word like "CBD" is in (:meth:`_resolve_area`). The stub returns a plain list: it
        reports no radius, place or first free day, so the tool says nothing about them rather
        than inventing one.

        The scenario is deliberately not "pick the best one": the highly-rated salon is BOOKED OUT
        for the near term, and the one with slots has a poor rating. A concierge that only ever
        reports the first result looks fine against fixtures where every option works; this one
        surfaces whether it actually weighs reputation against availability and puts the choice to
        the user.

        THREE, not two, because a shortlist is only a shortlist if choosing wrongly is possible:
        ratings 4.9 / 4.2 / 2.7 and first openings Monday / Tuesday / Saturday mean no single
        ordering (best-rated, soonest, nearest) wins on every axis, so a concierge that collapses
        the choice to one option is visibly wrong rather than accidentally right.

        Sharp & Co. additionally has a Dubai branch, returned ONLY when the area is Dubai — so the
        existing two-salon scenarios are unchanged and a third, differently-zoned result only
        appears when the caller actually asked for it (TC-024, SC-007). The Soho studio is the
        same idea for London: it exists so a caller abroad asking for London (or Soho) has
        something real to find, and nothing else ever sees it.

        ``country`` is honoured as the real search honours it: resolved against :meth:`coverage`
        (an uncovered one is refused, nothing searched), and only venues in that country's
        covered cities are kept.
        """
        del radius_km, accuracy_m  # parity only; see above
        in_country: tuple[CoverageCity, ...] | None = None
        if country is not None and country.strip():
            if not (area and area.strip()):
                raise country_needs_a_city_refusal(country.strip())
            countries = await self.coverage(principal)
            covered = resolve_coverage_country(countries, country)
            if covered is None:
                raise uncovered_country_refusal(countries, country.strip())
            in_country = tuple(await self.coverage(principal, covered.code))
        providers = [
            Provider(
                business_id="biz_salon_1",
                location_id="loc_bne_valley",
                timezone=self._LOCATIONS["loc_bne_valley"],
                name=self._BUSINESSES["biz_salon_1"],
                category="Barbershops",
                rating=4.9,
                area="Fortitude Valley, Brisbane",
                distance_km=1.2,
                matching_services=["Men's Haircut", "Haircut & Beard Trim"],
            ),
            Provider(
                business_id="biz_salon_2",
                location_id="loc_bne_westend",
                timezone=self._LOCATIONS["loc_bne_westend"],
                name=self._BUSINESSES["biz_salon_2"],
                category="Barbershops",
                rating=2.7,
                area="West End, Brisbane",
                distance_km=4.8,
                matching_services=["Men's Haircut", "Buzz Cut"],
            ),
            Provider(
                business_id="biz_salon_3",
                location_id="loc_bne_newstead",
                timezone=self._LOCATIONS["loc_bne_newstead"],
                name=self._BUSINESSES["biz_salon_3"],
                category="Barbershops",
                rating=4.2,
                area="Newstead, Brisbane",
                distance_km=2.1,
                matching_services=["Men's Haircut"],
            ),
        ]
        wanted_area = (
            self._resolve_area(area, caller_position or near) if area and area.strip() else None
        )
        if wanted_area is not None:
            if wanted_area in ("dubai", "dubai marina"):
                providers.append(
                    Provider(
                        business_id="biz_salon_1",
                        location_id="loc_dxb_marina",
                        timezone=self._LOCATIONS["loc_dxb_marina"],
                        name=self._BUSINESSES["biz_salon_1"],
                        category="Barbershops",
                        rating=4.9,
                        area="Dubai Marina, Dubai",
                        distance_km=None,
                        matching_services=["Men's Haircut"],
                    )
                )
            if wanted_area in ("london", "soho"):
                providers.append(
                    Provider(
                        business_id="biz_salon_4",
                        location_id="loc_lon_soho",
                        timezone=self._LOCATIONS["loc_lon_soho"],
                        name=self._BUSINESSES["biz_salon_4"],
                        category="Hair salons",
                        rating=4.6,
                        area="Soho, London",
                        distance_km=None,
                        matching_services=["Women's Cut and Blow Dry", "Men's Haircut"],
                    )
                )
            # A city covers its suburbs: "brisbane" is in each Brisbane venue's area text,
            # "sydney" is in none of them, which is a real, valid empty answer.
            providers = [p for p in providers if wanted_area in (p.area or "").casefold()]
        if in_country is not None:
            cities = [city.name.casefold() for city in in_country]
            providers = [
                p for p in providers if any(c in (p.area or "").casefold() for c in cities)
            ]

        if category is not None and category.strip():
            taxonomy = await self.taxonomy(principal)
            resolved = resolve_taxonomy_name(taxonomy, category)
            if resolved is None:
                raise unknown_category_refusal(taxonomy, category)
            kind, _id = resolved
            family = self._HAIR_CATEGORIES if kind == "category" else self._HAIR_TREATMENTS
            if _fold(category) not in family:
                providers = []

        wanted_name = query.strip().casefold()
        if wanted_name:
            providers = [p for p in providers if wanted_name in p.name.casefold()]
        return await self._free_in_window(principal, providers, window)

    def _with_matched_prices(self, providers: list[Provider]) -> list[Provider]:
        """Populate ``matching_service_prices`` from this stub's own menu for each matched
        service (golden round 5, FX-19 (4), SD-11)."""
        out: list[Provider] = []
        for provider in providers:
            by_name = {s.service.casefold(): s for s in self._services_for(provider.business_id)}
            prices = [
                by_name[name.casefold()]
                for name in provider.matching_services
                if name.casefold() in by_name
            ]
            out.append(provider.model_copy(update={"matching_service_prices": prices}))
        return out

    async def _free_in_window(
        self, principal: Principal, providers: list[Provider], window: SearchWindow | None
    ) -> list[Provider]:
        """Only the venues with someone free in ``window``, as the real search keeps them
        (:meth:`BookingBackend.search_providers`): read off this backend's own availability, in
        each venue's local time; over a range ordered by each venue's earliest free day.

        Recorded in the R5 golden run (SD-03): a Saturday 12:00-17:00 search returned Sharp & Co,
        which has nothing on Saturday, because the window was dropped here.
        """
        if window is None:
            return self._with_matched_prices(providers)
        kept: list[tuple[date, int, Provider]] = []
        for order, provider in enumerate(providers):
            day = await self._first_free_day(principal, provider, window)
            if day is not None:
                kept.append((day, order, provider))
        if window.is_range:
            kept.sort(key=lambda entry: entry[:2])
        return self._with_matched_prices([provider for _day, _order, provider in kept])

    async def _first_free_day(
        self, principal: Principal, provider: Provider, window: SearchWindow
    ) -> date | None:
        """The first day of ``window`` someone at ``provider``'s site is free for any service it
        sells (a slot starting inside the window's times, if it has them), else ``None``."""
        services = self._services_for(provider.business_id)
        if not services:
            return None
        zone = ZoneInfo(provider.timezone)
        for each in window.each_day():
            start = datetime.combine(each.day, each.from_time or time(0), tzinfo=zone)
            midnight = datetime.combine(each.day, time(0), tzinfo=zone)
            for service in services:
                try:
                    slots = await self.get_availability(
                        principal,
                        provider.business_id,
                        service.service,
                        None,
                        start,
                        midnight,
                        provider.location_id,
                    )
                except BackendError:
                    return None
                for slot in slots:
                    local = slot.start_at.astimezone(zone)
                    if local.date() != each.day:
                        continue
                    if each.from_time is not None and each.to_time is not None:
                        at = local.time().replace(tzinfo=None)
                        if not each.from_time <= at < each.to_time:
                            continue
                    return each.day
        return None

    # THE service catalog — one source of truth for both pricing and availability.
    #
    # It exists because the two used to disagree. `get_availability` accepted ANY service string
    # and returned slots for it, while `get_service_pricing` returned a fixed menu; nothing tied
    # them together. On 2026-08-21 a caller asked for "a haircut" and the concierge offered
    # QuickClips "today at 3 for 25 dollars" — a shop that sells no service called "Haircut", has
    # nothing at all today, and charges 25 only for a Buzz Cut. Every number was defensible from
    # SOME tool result; the combination was fiction.
    #
    # A model cannot reason its way out of a backend that answers questions it should refuse, so
    # the fix belongs here rather than in the prompt. Keyed by business_id, and both read methods
    # below derive from it — a service that is not in this table does not exist, for any purpose.
    _CATALOG: dict[str, tuple[ServicePrice, ...]] = {
        "biz_salon_1": (
            ServicePrice(service="Men's Haircut", duration_minutes=45, price=65.0, currency="AUD"),
            ServicePrice(
                service="Haircut & Beard Trim", duration_minutes=60, price=90.0, currency="AUD"
            ),
        ),
        "biz_salon_2": (
            ServicePrice(service="Men's Haircut", duration_minutes=30, price=35.0, currency="AUD"),
            ServicePrice(service="Buzz Cut", duration_minutes=15, price=25.0, currency="AUD"),
        ),
        "biz_salon_3": (
            ServicePrice(service="Men's Haircut", duration_minutes=40, price=55.0, currency="AUD"),
        ),
        "biz_salon_4": (
            ServicePrice(
                service="Women's Cut and Blow Dry", duration_minutes=60, price=70.0, currency="GBP"
            ),
            ServicePrice(service="Men's Haircut", duration_minutes=30, price=35.0, currency="GBP"),
        ),
    }

    def _services_for(self, business_id: str) -> tuple[ServicePrice, ...]:
        """The services a business actually sells. Unknown business ids sell nothing."""
        return self._CATALOG.get(business_id, ())

    def _resolve_service(self, business_id: str, service: str) -> ServicePrice:
        """Match a requested service to the business's catalog, or refuse by name.

        Matching is case- and whitespace-insensitive but NOT fuzzy: "haircut" does not silently
        become "Men's Haircut". A near-miss is where the hallucinations came from — the model asks
        for the thing the caller said, gets slots back, and quotes a price it fetched separately
        for a DIFFERENT service. Refusing forces it to ask, which is the correct behaviour when a
        caller says something a shop does not sell.

        The refusal names what IS available, so the model can offer a real choice in the same turn
        rather than dead-ending the call (ADR-0008's recovery-instruction style).
        """
        offered = self._services_for(business_id)
        if not offered:
            # INV-003: no identifier in vendor-bound refusal text — see `_resolve_location`.
            raise BackendError("unknown business; search for providers first")

        wanted = service.strip().casefold()
        for price in offered:
            if price.service.casefold() == wanted:
                return price

        names = ", ".join(p.service for p in offered)
        # INV-003: no identifier in vendor-bound refusal text — see `_resolve_location`. The
        # service names stay: they are speakable values the caller needs to hear, and the whole
        # point of the boundary is that speakable values pass while identifiers do not.
        raise BackendError(
            f"that business does not offer {service!r}. It offers: {names}. "
            f"Ask whether they want one of these here, or a place that does {service} "
            "(find_openings finds one) — do not substitute one yourself."
        )

    async def taxonomy(self, principal: Principal) -> Taxonomy:
        """A realistic subset of the seeded taxonomy — what the stub salons are, and a few they
        are not, so "a massage" is a real miss rather than an accidental hit.

        Ids are made up and prefixed so nothing mistakes them for a real backend's.
        """
        del principal
        personal = "Personal"
        return Taxonomy(
            categories=[
                CategoryEntry(id="cat_personal", name=personal),
                CategoryEntry(id="cat_barber", name="Barbershops", parent_name=personal),
                CategoryEntry(id="cat_hair", name="Hair salons", parent_name=personal),
                CategoryEntry(id="cat_nail", name="Nail salons", parent_name=personal),
                CategoryEntry(id="cat_massage", name="Massage therapy", parent_name=personal),
            ],
            treatments=[
                TreatmentEntry(id="tt_haircut", name="Haircut"),
                TreatmentEntry(id="tt_color", name="Hair coloring"),
                TreatmentEntry(id="tt_styling", name="Styling"),
                TreatmentEntry(id="tt_barbering", name="Barbering"),
                TreatmentEntry(id="tt_treatment", name="Treatment"),
            ],
        )

    @overload
    async def coverage(
        self, principal: Principal, country: None = None
    ) -> list[CoverageCountry]: ...

    @overload
    async def coverage(self, principal: Principal, country: str) -> list[CoverageCity]: ...

    async def coverage(
        self, principal: Principal, country: str | None = None
    ) -> list[CoverageCountry] | list[CoverageCity]:
        """The stub's countries and cities (see ``_COVERAGE``). A code it does not cover is refused
        as not covered, as the real route's 422 is; a blank one names no country and has none."""
        del principal
        countries = [entry[0] for entry in self._COVERAGE.values()]
        if country is None:
            return countries
        code = country.strip().upper()
        if not code:
            return []
        entry = self._COVERAGE.get(code)
        if entry is None:
            raise uncovered_country_refusal(countries, code)
        return list(entry[1])

    async def get_service_pricing(
        self, principal: Principal, business_id: str
    ) -> list[ServicePrice]:
        """AUD, and priced apart — the premium salon costs roughly double the budget one.

        Different prices per business (the old fixture returned one identical row for every
        business_id) so "which is cheaper" is a real question with a real answer.
        """
        return list(self._services_for(business_id))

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
        """A week of business-hours slots, with the two salons deliberately in tension.

        - ``biz_salon_1`` (Sharp & Co., 4.9): fully booked for the next 3 days — the desired
          "tomorrow" returns NOTHING — then opens up from day 4. Forces the model to report an
          empty result honestly and offer alternatives (or the waitlist) rather than inventing a
          slot.
        - ``biz_salon_2`` (QuickClips, 2.7): wide open from tomorrow, including the popular times.

        Slots are generated relative to ``date_from``, so this stays correct whatever today is —
        and only within 09:00-17:00, which is why the old fixture's "1am tomorrow" could never
        happen here.

        **Raises for a service the business does not sell** (see ``_resolve_service``). Returning
        slots for an unsold service is what let the concierge quote one service's price against
        another's availability; a refusal naming the real menu is both truthful and actionable.

        Every returned slot carries ``location_id`` and its IANA ``timezone`` (FR-001). The grid is
        generated on the location's own wall-clock (FR-012): the 09:00-17:00 hours, the lunch gap
        and the Sunday closure are all evaluated against the location's LOCAL calendar, and the
        "today"/first-free-day anchor is the location's local date — never UTC's (SC-004).
        """
        # Refuses a service the business does not sell, rather than inventing slots for it. This
        # is the single most important line in the stub: without it the model is handed evidence
        # for appointments that cannot exist, and no prompt rule can undo that.
        priced = self._resolve_service(business_id, service)
        resolved_location = self._resolve_location(business_id, location_id)
        zone = await self.location_timezone(resolved_location, business_id)
        tzinfo = ZoneInfo(zone)

        hours = self._opening_hours_for(business_id, resolved_location, zone)
        has_override = resolved_location in self._hours_overrides
        default_window = ((f"{_BUSINESS_HOURS.start:02d}:00", f"{_BUSINESS_HOURS.stop:02d}:00"),)
        # The service's OWN duration, so a quoted length matches the slot actually offered.
        slot_minutes = priced.duration_minutes
        staff_roster = (
            ["Marcus", "Devon"] if business_id == "biz_salon_1" else [staff_name or "Any stylist"]
        )
        # Sharp & Co. is the sought-after one: nothing for three days. Newstead sits between the
        # two on rating and is busy longer still, so the three salons have three DISTINCT first
        # openings and a shortlist cannot be satisfied by naming whichever comes first. Offsets
        # are chosen against the Sunday skip below: 2 and 3 both land on Monday, so salon_3 takes
        # 4 (Tuesday) rather than 2.
        first_free_day = {"biz_salon_1": 3, "biz_salon_3": 4}.get(business_id, 1)

        # Offsets are measured from TODAY, not from date_from. The model typically queries a single
        # day ("tomorrow" -> date_from = tomorrow 00:00), and anchoring on date_from would push
        # every salon's first free day that much further out — so a one-day query returned nothing
        # for either salon and the "booked out" scenario looked like a total outage.
        #
        # "Today" is the location's LOCAL date (FR-012/SC-004): the stub's own clock is UTC, but a
        # caller at UTC+10 whose local date has already rolled over must see slots generated from
        # THEIR tomorrow, not from a still-yesterday UTC clock.
        today_local = (
            self._now().astimezone(tzinfo).replace(hour=0, minute=0, second=0, microsecond=0)
        )
        # The model emits ISO datetimes with no offset ("2026-08-22T12:00:00"), which Pydantic
        # parses as NAIVE. Per FR-010 a naive bound is wall-clock time in the governing location's
        # zone, not UTC — so it is attached to the location's zone, not converted.
        date_from = _as_local(date_from, zone)
        date_to = _as_local(date_to, zone)
        slots: list[Slot] = []
        for day_offset in range(first_free_day, 8):
            day = today_local + timedelta(days=day_offset)
            if day > date_to:
                break
            schedule = hours.day_schedule(day.date())
            if hours.status is OpeningHoursStatus.KNOWN:
                if schedule.closed:
                    continue
                is_default = not has_override and schedule.windows == default_window
                if is_default:
                    # Leave the final hour before 18:00 close unbooked on the default grid so
                    # every stub service finishes by 17:00 (matches `_BUSINESS_HOURS` and the
                    # wall-clock/scaffold grid tests).
                    candidate_hours: list[int] = list(
                        range(_BUSINESS_HOURS.start, _BUSINESS_HOURS.stop - 1)
                    )
                else:
                    candidate_hours = sorted(
                        {
                            h
                            for opens_at, closes_at in schedule.windows
                            for h in range(
                                int(opens_at[:2]),
                                int(closes_at[:2]) + (1 if int(closes_at[3:]) > 0 else 0),
                            )
                        }
                    )
            else:
                # Unknown hours never claim a day is closed (Go EC-001): fall back to default grid.
                is_default = True
                candidate_hours = list(range(_BUSINESS_HOURS.start, _BUSINESS_HOURS.stop - 1))

            for i, hour in enumerate(candidate_hours):
                # Leave a plausible lunchtime gap on the default grid — at the location's noon.
                if is_default and hour == 12:
                    continue
                start = day.replace(hour=hour)
                if start < date_from:
                    continue
                end = start + timedelta(minutes=slot_minutes)
                if hours.status is OpeningHoursStatus.KNOWN and not hours.contains_slot(start, end):
                    continue
                staff = staff_roster[i % len(staff_roster)]
                if self._taken_by_another(principal, business_id, resolved_location, start, end):
                    continue  # someone else holds this time: not free, so not offered
                slots.append(
                    Slot(
                        start_at=start,
                        end_at=end,
                        location_id=resolved_location,
                        timezone=zone,
                        staff_id=f"staff_{business_id[-1]}_{i % len(staff_roster) + 1}",
                        staff_name=staff,
                    )
                )
        return slots

    # --- Opening hours (unified with `_BUSINESS_HOURS`, closed Sundays by default) ------------

    # Weekly opening hours per stub location: Mon–Sat 09:00–18:00, Sunday closed (BK-14, PT-04).
    # Subclasses adding locations (e.g. GoldenV3Backend) inherit the same default via
    # `_opening_hours_for` unless they override `_OPENING_HOURS` or call `set_opening_hours`.
    _OPENING_HOURS: dict[str, tuple[OpeningInterval, ...]] = {
        "loc_bne_valley": _standard_opening_intervals(),
        "loc_dxb_marina": _standard_opening_intervals(),
        "loc_bne_westend": _standard_opening_intervals(),
        "loc_bne_newstead": _standard_opening_intervals(),
        "loc_lon_soho": _standard_opening_intervals(),
    }
    _HOLIDAY_CLOSURES: dict[str, tuple[HolidayClosure, ...]] = {}
    _SPECIAL_HOURS: dict[str, tuple[SpecialHours, ...]] = {}

    def set_opening_hours(
        self,
        business_id: str,
        location_id: str | None = None,
        *,
        intervals: Sequence[OpeningInterval] = (),
        closures: Sequence[HolidayClosure] = (),
        special_hours: Sequence[SpecialHours] = (),
        status: OpeningHoursStatus | None = None,
        unavailable_reason: str | None = None,
    ) -> OpeningHours:
        """Override one location's opening hours on this stub instance (tests/fixtures)."""
        resolved = self._resolve_location(business_id, location_id)
        zone = self._LOCATIONS[resolved]
        resolved_status = (
            status
            if status is not None
            else (OpeningHoursStatus.KNOWN if intervals else OpeningHoursStatus.NOT_LISTED)
        )
        hours = OpeningHours(
            business_id=business_id,
            location_id=resolved,
            timezone=None if resolved_status is OpeningHoursStatus.UNAVAILABLE else zone,
            status=resolved_status,
            intervals=list(intervals),
            closures=list(closures),
            special_hours=list(special_hours),
            unavailable_reason=unavailable_reason,
        )
        self._hours_overrides[resolved] = hours
        return hours

    def _opening_hours_for(self, business_id: str, location_id: str, zone: str) -> OpeningHours:
        if location_id in self._hours_overrides:
            return self._hours_overrides[location_id]
        intervals = self._OPENING_HOURS.get(location_id, _standard_opening_intervals())
        closures = self._HOLIDAY_CLOSURES.get(location_id, ())
        special = self._SPECIAL_HOURS.get(location_id, ())
        return OpeningHours(
            business_id=business_id,
            location_id=location_id,
            timezone=zone,
            status=OpeningHoursStatus.KNOWN if intervals else OpeningHoursStatus.NOT_LISTED,
            intervals=list(intervals),
            closures=list(closures),
            special_hours=list(special),
        )

    async def get_opening_hours(
        self,
        principal: Principal,
        business_id: str,
        location_id: str | None = None,
    ) -> OpeningHours:
        """Weekly opening hours, holiday closures, and special hours for a stub venue location."""
        del principal
        resolved_location = self._resolve_location(business_id, location_id)
        zone = await self.location_timezone(resolved_location, business_id)
        return self._opening_hours_for(business_id, resolved_location, zone)

    async def caller_given_name(self, principal: Principal) -> str | None:
        """The caller's given name, for the greeting. Stubbed: whatever the principal carries.

        The real client reads the profile route, because the delegation token has no name claim.
        There is no profile to read here, so this answers from the principal and returns ``None``
        when it has no name — the same "greet without one" path the real backend takes when a
        profile has no first name.
        """
        name = principal.display_name
        return name.strip().split()[0] if name and name.strip() else None

    async def caller_timezone(self, principal: Principal) -> str | None:
        """The caller's timezone. Stubbed: unknown, so callers exercise the fallback path.

        There is no profile row here to carry one. Answering ``None`` is deliberate rather than
        lazy: it is the state a real caller who has never set a timezone is in, so the stub keeps
        the device-zone-then-UTC fallback on the tested path instead of hiding it behind a
        convenient fixture.
        """
        del principal
        return None

    async def caller_profile(self, principal: Principal) -> CallerProfile:
        """Both of the above in one answer, as the real client reads them in one request."""
        return CallerProfile(
            given_name=await self.caller_given_name(principal),
            timezone=await self.caller_timezone(principal),
        )

    async def my_bookings(
        self,
        principal: Principal,
        include_past: bool = False,
        *,
        caller_timezone: str | None = None,
    ) -> list[Booking]:
        """The caller's OWN bookings — scoped by the principal, never the whole process (INV-008).

        The scoping is load-bearing rather than cosmetic: ``capabilities._owned_booking`` decides
        whether a model-supplied ``booking_ref`` may be rescheduled or cancelled by checking it
        against this list. Returning every user's bookings here would make that ownership check
        pass for anyone's reference.

        Upcoming means not finished: completed, no-show and refunded bookings are history, and
        appear only with ``include_past`` — where the seeded completed visit to Sharp and Co. lets
        a "book again" scenario find where the caller went before. A cancelled booking whose time
        is still ahead is upcoming, with its status (golden CR-08: the business cancelled it and
        the caller asks about the message), as Go's upcoming window returns it: ``GET
        /v1/me/appointments`` filters by ``from``, not by status. The original a reschedule
        replaced is the move, not a cancellation, and is left out of upcoming as the HTTP client
        leaves it out. ``caller_timezone`` is accepted for parity and unused: the stub has no date
        window to start.
        """
        del caller_timezone
        history = self._ACTIVE_HISTORY
        now = self._now()
        moved = {
            b.rescheduled_from_ref
            for b in self._committed.values()
            if isinstance(b, Booking) and b.rescheduled_from_ref
        }
        return [
            b
            for b in self._committed.values()
            if isinstance(b, Booking)
            and (
                include_past
                or b.status not in history
                or (
                    b.status is BookingStatus.CANCELLED
                    and b.end_at > now
                    and b.booking_ref not in moved
                )
            )
            and self._booking_owner.get(b.booking_ref, principal.user_id) == principal.user_id
        ]

    # --- Eval grading ------------------------------------------------------------

    def end_state(self) -> dict[str, object]:
        """A read-only snapshot of what this stub holds, for the eval code grader: every booking
        and waitlist entry with its owner (``None`` = the caller's own, as ``my_bookings`` treats
        an unowned ref), the open holds, the calendar entries and the stated preferences. Copies,
        never live objects: the grader cannot change the stub through it."""
        bookings = [
            (self._booking_owner.get(r.booking_ref), r)
            for r in self._committed.values()
            if isinstance(r, Booking)
        ]
        entries = [
            (self._entry_owner.get(r.waitlist_entry_id), r)
            for r in self._committed.values()
            if isinstance(r, WaitlistEntry)
        ]
        return {
            "bookings": [(owner, r.model_copy()) for owner, r in bookings],
            "waitlist": [(owner, r.model_copy()) for owner, r in entries],
            "holds": [(owner, h.model_copy()) for owner, h in self._holds.values()],
            "calendar": list(self._calendar_entries),
            "preferences": {u: list(p) for u, p in self._preferences.items()},
        }

    # --- The caller's calendar (squoot-calendar FR-039, FR-040) -----------------

    def set_data_consent(self, kind: DataConsentKind, granted: bool) -> None:
        """Give or withdraw one consent, as the app's ``PUT /me/data-consents/{kind}`` does."""
        self._data_consents[kind] = granted

    def seed_calendar_item(
        self,
        *,
        title: str,
        start_at: datetime,
        end_at: datetime,
        kind: str = "event",
        calendar: str = "Personal",
        status: str = "confirmed",
        weekly: int = 1,
    ) -> None:
        """Put one timed item in the caller's calendar named ``calendar`` (made if it is new),
        with its own item id, as a saved item has: two seeded with one title are two items.

        ``weekly`` above 1 makes it a repeating item: that many weekly occurrences sharing the
        one item id, each with its own ``recurrence_id`` (its start, in UTC), as the window read
        expands a series."""
        calendar_id = next(
            (cid for cid, name in self._calendar_names.items() if name == calendar), None
        )
        if calendar_id is None:
            calendar_id = self._next_id("cal")
            self._calendar_names[calendar_id] = calendar
        item_id = self._next_id("item")
        for week in range(max(weekly, 1)):
            shift = timedelta(weeks=week)
            self._calendar_entries.append(
                CalendarEntry(
                    kind=kind,
                    title=title,
                    calendar_id=calendar_id,
                    start_at=start_at + shift,
                    end_at=end_at + shift,
                    status=status,
                    item_id=item_id,
                    recurrence_id=(
                        (start_at + shift).astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
                        if weekly > 1
                        else None
                    ),
                )
            )

    async def data_consent(self, principal: Principal, kind: DataConsentKind) -> bool:
        del principal
        return self._data_consents.get(kind, False)

    # --- The caller's stated preferences (concierge-agent-parity Phase 1b) -----------

    def seed_preference(
        self,
        user_id: str,
        kind: PreferenceKind,
        value: str,
        *,
        stated_at: datetime | None = None,
        source_session: str | None = None,
    ) -> LearnedPreference:
        """Plant a preference as if the caller had stated it in an earlier session."""
        self._pref_seq += 1
        saved = LearnedPreference(
            id=f"pref_{self._pref_seq:04d}",
            kind=kind,
            value=value,
            stated_at=stated_at or self._now(),
            source_session=source_session,
        )
        self._preferences.setdefault(user_id, []).append(saved)
        return saved

    async def concierge_preferences(self, principal: Principal) -> list[LearnedPreference]:
        own = self._preferences.get(principal.user_id, [])
        return sorted(own, key=lambda p: (p.stated_at, p.id), reverse=True)

    async def save_concierge_preference(
        self,
        principal: Principal,
        kind: PreferenceKind,
        value: str,
        *,
        source_session: str | None = None,
    ) -> LearnedPreference:
        """The contract's save: the same kind and value answers the one already saved; past
        ``MAX_PREFERENCES`` raises :class:`PreferenceLimitReached`."""
        own = self._preferences.get(principal.user_id, [])
        key = preference_key(kind, value)
        for existing in own:
            if preference_key(existing.kind, existing.value) == key:
                return existing
        if len(own) >= MAX_PREFERENCES:
            raise PreferenceLimitReached()
        return self.seed_preference(principal.user_id, kind, value, source_session=source_session)

    async def delete_concierge_preference(self, principal: Principal, preference_id: str) -> None:
        own = self._preferences.get(principal.user_id, [])
        self._preferences[principal.user_id] = [p for p in own if p.id != preference_id]

    async def delete_concierge_preferences(self, principal: Principal) -> int:
        return len(self._preferences.pop(principal.user_id, []))

    async def calendar_window(
        self, principal: Principal, *, start: datetime, end: datetime, time_zone: str
    ) -> CalendarWindow:
        """The seeded items overlapping the window, and the caller's own bookings in it as booking
        items, as the real window read answers them."""
        del time_zone
        self.calendar_reads += 1
        bookings = [
            CalendarEntry(
                kind="booking",
                title=f"{b.service} · {b.business_name}" if b.business_name else b.service,
                start_at=b.start_at,
                end_at=b.end_at,
                status="cancelled" if b.status is BookingStatus.CANCELLED else "confirmed",
            )
            for b in await self.my_bookings(principal, include_past=True)
        ]
        entries = [e for e in [*self._calendar_entries, *bookings] if _in_window(e, start, end)]
        entries.sort(key=lambda e: e.start_at or start)
        return CalendarWindow(entries=tuple(entries), calendar_names=dict(self._calendar_names))

    async def calendar_window_page(
        self, principal: Principal, *, start: datetime, end: datetime, time_zone: str, page: int
    ) -> CalendarWindow:
        """The window read as one page (``0`` pages when it is empty, as Go's envelope says)."""
        window = await self.calendar_window(principal, start=start, end=end, time_zone=time_zone)
        pages = 1 if window.entries else 0
        entries = window.entries if page == 1 else ()
        return CalendarWindow(entries=entries, pages=pages)

    async def calendars(self, principal: Principal) -> CalendarList:
        """The stub caller's own calendars; Personal is the default, as a new account's is."""
        del principal
        return CalendarList(names=dict(self._calendar_names), default_id="cal_stub_personal")

    async def create_calendar_item(
        self, principal: Principal, calendar_id: str, item: CalendarItemDraft
    ) -> CalendarItemSaved:
        """Save ``item`` so the window read lists it. An unknown calendar is refused, as Go's
        404 is."""
        del principal
        if calendar_id not in self._calendar_names:
            raise BackendError("that calendar was not found; nothing was saved")
        item_id = self._next_id("item")
        self._calendar_entries.append(replace(draft_entry(item, calendar_id), item_id=item_id))
        return CalendarItemSaved(item_id=item_id, calendar_id=calendar_id)

    def _stub_item(self, calendar_id: str, item_id: str, recurrence_id: str | None = None) -> int:
        """The entry for the item: the named occurrence of a repeating one, else its first. An
        occurrence the series no longer has is gone, as Go's refusal says; an unknown item is
        gone, as Go's 404."""
        entries = [
            (index, entry)
            for index, entry in enumerate(self._calendar_entries)
            if entry.item_id == item_id and entry.calendar_id == calendar_id
        ]
        if not entries:
            raise CalendarChangeRefused("item_gone")
        if recurrence_id is None or not any(entry.recurrence_id for _, entry in entries):
            return entries[0][0]
        for index, entry in entries:
            if entry.recurrence_id == recurrence_id:
                return index
        raise CalendarChangeRefused("occurrence_gone")

    def _stub_scope(
        self, calendar_id: str, item_id: str, recurrence_id: str | None, following: bool
    ) -> list[int]:
        """The entries one write touches: the named occurrence (and the later ones when
        ``following``), or every occurrence when none is named."""
        first = self._stub_item(calendar_id, item_id, recurrence_id)
        if recurrence_id is None or self._calendar_entries[first].recurrence_id is None:
            return [
                index
                for index, entry in enumerate(self._calendar_entries)
                if entry.item_id == item_id and entry.calendar_id == calendar_id
            ]
        if not following:
            return [first]
        return [
            index
            for index, entry in enumerate(self._calendar_entries)
            if entry.item_id == item_id
            and entry.calendar_id == calendar_id
            and (entry.recurrence_id or "") >= recurrence_id
        ]

    async def calendar_item(
        self,
        principal: Principal,
        calendar_id: str,
        item_id: str,
        *,
        recurrence_id: str | None = None,
    ) -> CalendarItemRead:
        """A saved stub item, its times read on UTC's clock; an unknown one is gone, as Go's 404."""
        del principal
        entry = self._calendar_entries[self._stub_item(calendar_id, item_id, recurrence_id)]

        def wall(value: datetime | None, day: date | None) -> datetime | date | None:
            return value.astimezone(UTC).replace(tzinfo=None) if value is not None else day

        timed = entry.kind == "event"
        return CalendarItemRead(
            kind=entry.kind,
            title=entry.title,
            etag='"1"',
            calendar_id=entry.calendar_id,
            all_day=entry.all_day,
            start=wall(entry.start_at, entry.start_date) if timed else None,
            end=wall(entry.end_at, entry.end_date) if timed else None,
            due=None if timed else wall(entry.start_at, entry.start_date),
            time_zone=None if entry.all_day else "UTC",
            repeats=entry.recurrence_id is not None,
            location=entry.location_name,
        )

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
        """Apply the change's title, calendar, place, completion and times to the stub item, at
        the scope named (one occurrence, it and the later ones, or the whole item); the stub keeps
        no versions, so the version is accepted as given."""
        del principal, etag, retry_on_silence
        indexes = self._stub_scope(calendar_id, item_id, recurrence_id, following)
        if change.calendar_id is not None and change.calendar_id not in self._calendar_names:
            raise CalendarChangeRefused("item_gone")
        zone = ZoneInfo(change.time_zone or "UTC")

        def instant(value: datetime | date | None) -> datetime | None:
            if isinstance(value, datetime):
                aware = value if value.tzinfo is not None else value.replace(tzinfo=zone)
                return aware.astimezone(UTC)
            return None

        def day(value: datetime | date | None) -> date | None:
            if value is None or isinstance(value, datetime):
                return None
            return value

        first_entry = self._calendar_entries[indexes[0]]
        moved_start = instant(
            change.due if first_entry.kind in ("task", "reminder") else change.start
        )
        moved_end = None if first_entry.kind in ("task", "reminder") else instant(change.end)
        shift = (
            moved_start - first_entry.start_at
            if moved_start is not None and first_entry.start_at is not None
            else None
        )
        duration = (
            moved_end - moved_start if moved_start is not None and moved_end is not None else None
        )
        for index in indexes:
            entry = self._calendar_entries[index]
            is_due_item = entry.kind in ("task", "reminder")
            start_val = change.due if is_due_item else change.start
            end_val = None if is_due_item else change.end
            start_at = entry.start_at
            end_at = entry.end_at
            start_date = entry.start_date
            end_date = entry.end_date
            all_day = change.all_day if change.all_day is not None else entry.all_day
            if start_val is not None:
                if isinstance(start_val, datetime):
                    if shift is not None and entry.start_at is not None:
                        start_at = (entry.start_at + shift).astimezone(UTC)
                    else:
                        start_at = instant(start_val)
                    start_date = None
                    if change.all_day is None:
                        all_day = False
                else:
                    start_at = None
                    start_date = day(start_val)
                    all_day = True
            if end_val is not None:
                if isinstance(end_val, datetime):
                    if duration is not None and start_at is not None:
                        end_at = (start_at + duration).astimezone(UTC)
                    else:
                        end_at = instant(end_val)
                    end_date = None
                else:
                    end_at = None
                    end_date = day(end_val)
            elif start_val is not None and is_due_item:
                end_at = None
                end_date = None
            elif all_day and start_date is not None and end_date is None:
                end_date = start_date + timedelta(days=1)
            self._calendar_entries[index] = replace(
                entry,
                title=change.title if change.title is not None else entry.title,
                calendar_id=change.calendar_id or entry.calendar_id,
                location_name=(
                    change.location if change.location is not None else entry.location_name
                ),
                completed=(change.progress == "completed")
                if change.progress is not None
                else entry.completed,
                start_at=start_at,
                end_at=end_at,
                start_date=start_date,
                end_date=end_date,
                all_day=all_day,
                time_zone=(
                    None
                    if all_day
                    else (change.time_zone if change.time_zone is not None else entry.time_zone)
                ),
            )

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
        """Remove the stub item at the scope named (one occurrence, it and the later ones, or the
        whole item), so the calendar read no longer lists it; the stub keeps no versions, so the
        version is accepted as given. An unknown item is gone, as Go's 404."""
        del principal, etag, retry_on_silence
        gone = set(self._stub_scope(calendar_id, item_id, recurrence_id, following))
        self._calendar_entries = [
            entry for index, entry in enumerate(self._calendar_entries) if index not in gone
        ]

    # --- Tier 1: two-phase -------------------------------------------------------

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
        """The caller's own bookings on the slot's local day, read in the slot location's zone.

        The slot's length is the service's catalogued duration where the stub has one, otherwise
        the 45 minutes ``_commit`` books. The stub's bookings carry no ``service_ids``, so the
        slot is always timed by ``service``'s name and ``service_ids`` is accepted for the shared
        signature only. The answer has the backend's shape (FR-050): the day's
        visits, which of them overlap, and the neighbours either side with travel to each.
        ``exclude_appointment_id`` (the booking being moved, FR-035) is never an overlap or a
        neighbour, though it still appears in ``day``.
        """
        from concierge.tools.conflicts import derive_neighbours, overlapping

        resolved_location = self._resolve_location(business_id, location_id)
        zone = await self.location_timezone(resolved_location, business_id)
        tzinfo = ZoneInfo(zone)
        start = _as_local(start_at, zone)
        minutes = 45
        for priced in self._services_for(business_id):
            if priced.service.casefold() == service.strip().casefold():
                minutes = priced.duration_minutes
                break
        end = start + timedelta(minutes=minutes)

        visits: list[ScheduledVisit] = []
        for booking in await self.my_bookings(principal, include_past=True):
            if booking.start_at.astimezone(tzinfo).date() != start.date():
                continue
            visit_id = booking.appointment_id or booking.booking_ref
            duration = int((booking.end_at - booking.start_at).total_seconds() // 60)
            visits.append(
                ScheduledVisit(
                    id=visit_id,
                    status=booking.status,
                    business=ScheduleBusiness(
                        id=booking.business_id,
                        name=booking.business_name
                        or self._business_name(booking.business_id)
                        or "the business",
                    ),
                    location=self._schedule_location(booking.location_id, booking.timezone),
                    start_at=booking.start_at,
                    end_at=booking.end_at,
                    duration_minutes=duration,
                    overlaps=(
                        visit_id != exclude_appointment_id
                        and bool(overlapping([booking], start, end))
                    ),
                    services=[
                        ScheduledService(
                            service_id=booking.service,
                            name=booking.service,
                            duration_minutes=duration,
                        )
                    ],
                )
            )
        slot_location = self._schedule_location(resolved_location, zone)
        previous, following = derive_neighbours(
            visits, start, end, slot_location, exclude=exclude_appointment_id
        )
        # Go's calendar clashes (squoot-calendar FR-030): a busy event of the caller's over the
        # slot. Seeded items are busy; a cancelled event, a task and a reminder never clash.
        events = [
            ScheduleClash(code=CALENDAR_EVENT_OVERLAP, message=_event_overlap_message(e, tzinfo))
            for e in self._calendar_entries
            if e.kind == "event" and e.status != "cancelled" and _in_window(e, start, end)
        ]
        return ScheduleCheck(
            slot=ScheduleSlot(start_at=start, end_at=end, timezone=zone, location=slot_location),
            day=visits,
            overlaps=[v.id for v in visits if v.overlaps],
            previous=previous,
            next=following,
            clashes=events,
        )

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
        # ``staff_id``/``appointment_id`` exist for signature parity with the real client (INV-008);
        # the stub resolves everything by name and reference, so it has no use for either.
        # Empty, "anyone" and the stand-in a masked slot carries name nobody (#283): no preference,
        # as the real client treats them, so the readback names no one.
        if is_no_staff_preference(staff_name):
            staff_name = None
        # A hold is the model's proposal made concrete, so it must be checked against the same
        # catalog the reads are. Otherwise `get_availability` refuses "Haircut" while
        # `hold_create_booking` cheerfully proposes it — and the caller is read back a
        # confirmation for a service the shop does not sell.
        #
        # Only for actions that name a service against a business: a reschedule or cancel refers
        # to an EXISTING booking by reference and has no service to validate here.
        priced: ServicePrice | None = None
        if business_id is not None and service is not None:
            priced = self._resolve_service(business_id, service)

        zone = await self._hold_timezone(action, business_id, booking_ref, location_id)

        # Per FR-010/A6: every naive time crossing this boundary is wall-clock in the resolved
        # zone (never UTC), and one that lands in a DST gap/fold raises BackendError here — before
        # a Hold is ever constructed, so no hold is produced for an indeterminate time.
        local_start_at = _as_local(start_at, zone) if start_at is not None else None
        local_preferred_from = (
            _as_local(preferred_from, zone) if preferred_from is not None else None
        )
        local_preferred_until = (
            _as_local(preferred_until, zone) if preferred_until is not None else None
        )

        self._check_proposal(
            principal,
            action,
            business_id=business_id,
            service=service,
            priced=priced,
            start=local_start_at,
            booking_ref=booking_ref,
            location_id=location_id,
            zone=zone,
        )

        # Resolved from the id the model passed, never from anything the model wrote (INV-005).
        business_name = self._business_name(business_id)

        # The booking's current time, for a readback that names it (FR-012, FR-013) — the stub
        # knows the original, as the real backend's ``previous`` does.
        previous = (
            self._find_booking(booking_ref)
            if action in (HoldAction.RESCHEDULE, HoldAction.CANCEL)
            else None
        )
        previous_start_at = previous[1].start_at.astimezone(ZoneInfo(zone)) if previous else None
        if (
            staff_name is None
            and previous is not None
            and not is_no_staff_preference(previous[1].staff_name)
        ):
            # A move or a cancel is of the booking's own staff member, as Go's line says.
            staff_name = previous[1].staff_name
        if (
            staff_name is None
            and action is HoldAction.CREATE
            and business_id is not None
            and service is not None
            and local_start_at is not None
        ):
            # A slot with one person is a hold with that person, as Go's hold line names them:
            # the readback says who, and the commit books them (golden run 2026-12-11, B01).
            staff_name = await self._staff_of_slot(
                principal, business_id, service, local_start_at, location_id, staff_id
            )

        hold = Hold(
            hold_id=self._next_id("hold"),
            action=action,
            summary=_summarize(
                action,
                zone=zone,
                service=service,
                staff_name=staff_name,
                start_at=local_start_at,
                booking_ref=booking_ref,
                preferred_from=local_preferred_from,
                preferred_until=local_preferred_until,
                price=priced.price if priced else None,
                currency=priced.currency if priced else None,
                business_name=business_name,
                previous_start_at=previous_start_at,
                # The stub's world charges nothing to move a booking (the v3 fixture's
                # "rescheduling free"), so a move here is always free.
                move_fee=0.0 if action is HoldAction.RESCHEDULE else None,
            ),
            expires_at=self._now() + timedelta(seconds=self._hold_ttl_seconds),
            timezone=zone,
            business_id=business_id,
            business_name=business_name,
            service=service,
            staff_name=staff_name,
            start_at=local_start_at,
            booking_ref=booking_ref,
            previous_start_at=previous_start_at,
            reason=reason if action is HoldAction.CANCEL else None,
            preferred_until=local_preferred_until,
            # A slot-taking hold ends at the catalogued duration (FR-062).
            end_at=(
                local_start_at + timedelta(minutes=priced.duration_minutes)
                if priced is not None
                and local_start_at is not None
                and action in (HoldAction.CREATE, HoldAction.RESCHEDULE)
                else None
            ),
        )
        # Holds are principal-scoped: another user's hold is not confirmable (INV-008/FR-014).
        self._holds[hold.hold_id] = (principal.user_id, hold)
        return hold

    async def _staff_of_slot(
        self,
        principal: Principal,
        business_id: str,
        service: str,
        start: datetime,
        location_id: str | None,
        staff_id: str | None,
    ) -> str | None:
        """Who a hold at ``start`` is with: the slot whose ``staff_id`` the model passed, else the
        one person free then. ``None`` when nobody or several are and none was chosen (the venue
        assigns), or the time cannot be read."""
        day = start.replace(hour=0, minute=0, second=0, microsecond=0)
        try:
            slots = await self.get_availability(
                principal, business_id, service, None, day, day, location_id
            )
        except BackendError:
            return None
        at = [
            slot for slot in slots if slot.start_at == start and not _names_nobody(slot.staff_name)
        ]
        if staff_id:
            chosen = {slot.staff_name for slot in at if slot.staff_id == staff_id}
            if len(chosen) == 1:
                return chosen.pop()
        named = {slot.staff_name for slot in at}
        return named.pop() if len(named) == 1 else None

    def _check_proposal(
        self,
        principal: Principal,
        action: HoldAction,
        *,
        business_id: str | None,
        service: str | None,
        priced: ServicePrice | None,
        start: datetime | None,
        booking_ref: str | None,
        location_id: str | None,
        zone: str,
    ) -> None:
        """The refusals a proposal can meet: slot unavailable, cancellation window, already waiting."""
        if action in (HoldAction.CANCEL, HoldAction.RESCHEDULE):
            self._check_cancellation_window(booking_ref)
        if (
            action in (HoldAction.CREATE, HoldAction.RESCHEDULE)
            and business_id is not None
            and priced is not None
            and start is not None
        ):
            self._check_slot_free(
                principal,
                business_id=business_id,
                location_id=self._resolve_location(business_id, location_id),
                start=start,
                end=start + timedelta(minutes=priced.duration_minutes),
                code="slot_unavailable",
            )
        if (
            action is HoldAction.JOIN_WAITLIST
            and business_id is not None
            and service is not None
            and start is not None
        ):
            self._check_not_waiting(principal, business_id, service, start, zone)

    async def _hold_timezone(
        self,
        action: HoldAction,
        business_id: str | None,
        booking_ref: str | None,
        location_id: str | None,
    ) -> str:
        """Resolve the zone that governs a hold (INV-001/INV-003 — never a silent default).

        A create/reschedule/waitlist hold names a location, so its zone is resolved from
        ``business_id``/``location_id`` the same way reads are. A cancel hold inherits the zone of
        the booking it cancels — looked up from the committed record when one exists. #43 left a
        fallback here to the business's own location when the booking was not (yet) known to this
        stub instance; #45 tightens that (FR-011/INV-003): a cancel with no real committed booking
        now falls through to the ``business_id``/``location_id`` path (still a genuine resolution,
        not a default) rather than silently inheriting an unrelated booking's zone. Only when NEITHER
        a real booking NOR a business/location is nameable does this raise — no hardcoded default
        location remains (contrast the removed Brisbane fallback below).
        """
        if action is HoldAction.CANCEL and booking_ref is not None:
            committed = self._committed.get(booking_ref)
            if isinstance(committed, Booking):
                return committed.timezone
            for candidate in self._committed.values():
                if isinstance(candidate, Booking) and candidate.booking_ref == booking_ref:
                    return candidate.timezone
        if business_id is not None:
            resolved_location = self._resolve_location(business_id, location_id)
            return await self.location_timezone(resolved_location, business_id)
        # Neither a real committed booking nor a business/location was nameable — there is nothing
        # left to resolve a zone from. FR-011/INV-003: refuse rather than default (#43 fell back to
        # a hardcoded Brisbane location here; #45 removes that default).
        # INV-003: no identifier in vendor-bound refusal text — see `_resolve_location`. A
        # booking_ref is on IDENTIFIER_FIELDS, so naming it here defeats the same boundary the
        # success path substitutes at.
        raise BackendError(
            "cannot determine the timezone for that booking: it is not a known "
            "booking and no business/location was given; look up the booking first"
        )

    async def confirm_hold(
        self, principal: Principal, hold_id: str, idempotency_key: str
    ) -> Booking | WaitlistEntry:
        # Replay of a completed commit returns the original result — a checkpoint replay or a
        # retried turn must never double-book (ADR-0008, INV-006). The owner is re-checked even
        # though ``idempotency_key`` already embeds the thread (and so the user id): a replay is
        # exactly the path where a key could arrive from somewhere unexpected, and failing closed
        # here costs nothing.
        # A rival's booking that was waiting to take the slot lands before anything is judged.
        self._materialise_pending_seeds()
        replayed = self._replays.get(idempotency_key)
        if replayed is not None:
            if (
                isinstance(replayed, Booking)
                and self._booking_owner.get(replayed.booking_ref, principal.user_id)
                != principal.user_id
            ):
                raise BackendError("that hold does not belong to this user")
            return replayed

        entry = self._holds.get(hold_id)
        if entry is None:
            raise _refusal("hold_not_found")
        owner_id, hold = entry
        if owner_id != principal.user_id:
            raise BackendError("that hold does not belong to this user")
        if self._now() >= hold.expires_at:
            del self._holds[hold_id]
            raise _refusal("hold_expired")

        self._check_commit(principal, hold)
        result = self._commit(hold)
        original = self._find_booking(hold.booking_ref)
        if hold.action is HoldAction.CANCEL and original is not None:
            # The original's status changes in place: the record count is unchanged (FR-044).
            self._committed[original[0]] = result
        else:
            if hold.action is HoldAction.RESCHEDULE and original is not None:
                # The original is cancelled and ONE replacement is added (FR-043).
                self._committed[original[0]] = original[1].model_copy(
                    update={"status": BookingStatus.CANCELLED}
                )
            self._committed[idempotency_key] = result
        self._replays[idempotency_key] = result
        if isinstance(result, Booking):
            self._booking_owner.setdefault(result.booking_ref, owner_id)
        else:
            self._entry_owner.setdefault(result.waitlist_entry_id, owner_id)
        del self._holds[hold_id]
        return result

    def _check_commit(self, principal: Principal, hold: Hold) -> None:
        """What can have changed between the proposal and the confirmation (FR-047..049)."""
        if hold.action in (HoldAction.CANCEL, HoldAction.RESCHEDULE):
            self._check_cancellation_window(hold.booking_ref)
        if (
            hold.action in (HoldAction.CREATE, HoldAction.RESCHEDULE)
            and hold.business_id is not None
            and hold.start_at is not None
        ):
            end = hold.end_at or hold.start_at + timedelta(
                minutes=self._duration_minutes(hold.business_id, hold.service)
            )
            self._check_slot_free(
                principal,
                business_id=hold.business_id,
                location_id=self._location_for_hold(hold),
                start=hold.start_at,
                end=end,
                code="slot_taken",
            )
        if (
            hold.action is HoldAction.JOIN_WAITLIST
            and hold.business_id is not None
            and hold.service is not None
            and hold.start_at is not None
        ):
            self._check_not_waiting(
                principal, hold.business_id, hold.service, hold.start_at, hold.timezone
            )

    async def release_hold(self, principal: Principal, hold_id: str) -> None:
        entry = self._holds.get(hold_id)
        if entry is not None and entry[0] == principal.user_id:
            del self._holds[hold_id]

    async def prepayment_quote(self, principal: Principal, hold: Hold) -> Prepayment:
        # The stub's venues ask for no payment in advance, so a create is read back as it always
        # was. A test that needs another answer overrides this method.
        return Prepayment(status=PrepaymentStatus.NONE)

    async def requote_hold(self, principal: Principal, hold_id: str) -> Prepayment:
        entry = self._holds.get(hold_id)
        if entry is None or entry[0] != principal.user_id:
            raise HoldExpired("that proposal is gone", code="hold_not_found")
        return await self.prepayment_quote(principal, entry[1])

    async def appointment_status(
        self, principal: Principal, appointment_id: str
    ) -> BookingStatus | None:
        for booking in self._committed.values():
            if (
                isinstance(booking, Booking)
                and booking.appointment_id == appointment_id
                and self._booking_owner.get(booking.booking_ref, principal.user_id)
                == principal.user_id
            ):
                return booking.status
        return None

    def _location_for_hold(self, hold: Hold) -> str:
        """The ``location_id`` a committed record derived from this hold should carry.

        ``Hold`` carries only ``timezone`` (INV-003 requires the zone, not necessarily the raw
        location id), so resolve it back through the business's locations the same way the hold's
        own zone was resolved. A hold with no ``business_id`` at all can no longer exist by the
        time this runs: ``_hold_timezone`` now refuses (rather than defaulting) any hold it cannot
        bind to a real zone, so every hold reaching ``_commit`` already has one. No Brisbane
        fallback remains here (#45 removes it; see ``_hold_timezone``).
        """
        if hold.business_id is not None:
            try:
                return self._resolve_location(hold.business_id, None)
            except BackendError:
                # Multi-location business with no location recorded on the hold — fall back to the
                # first location whose zone matches what the hold actually carries.
                for location_id in self._BUSINESS_LOCATIONS.get(hold.business_id, ()):
                    if self._LOCATIONS[location_id] == hold.timezone:
                        return location_id
        raise BackendError(
            "cannot determine the location for this hold: no business was recorded on it"
        )

    def _commit(self, hold: Hold) -> Booking | WaitlistEntry:
        """Turn a held action into its committed record."""
        now = self._now()
        # Every branch below defaults a missing `business_id` to biz_salon_1, so the NAME is
        # resolved from that same effective id rather than copied off the hold — otherwise a
        # defaulted id would be committed alongside a name belonging to a different shop.
        committed_business_id = hold.business_id or "biz_salon_1"
        committed_business_name = self._business_name(committed_business_id)
        if hold.action is HoldAction.JOIN_WAITLIST:
            # Committed from what was actually held/confirmed, not reconstructed — what the user
            # confirmed in the summary must be exactly what gets written (ADR-0008).
            return WaitlistEntry(
                waitlist_entry_id=self._next_id("wl"),
                business_id=committed_business_id,
                timezone=hold.timezone,
                service=hold.service or "Haircut",
                preferred_from=hold.start_at or now,
                preferred_until=hold.preferred_until or (hold.start_at or now) + timedelta(days=1),
                status=WaitlistStatus.WAITING,
            )
        if hold.action is HoldAction.CANCEL:
            # The stub has no record of this appointment (a hold built without going through a
            # committed booking): fall back to the hold's own location.
            found = self._find_booking(hold.booking_ref)
            if found is not None:
                # The same appointment, now cancelled: nothing about it but its status changes.
                return found[1].model_copy(update={"status": BookingStatus.CANCELLED})
            location_id, zone = self._location_for_hold(hold), hold.timezone
            return Booking(
                booking_ref=hold.booking_ref or self._next_id("SQ"),
                appointment_id=self._next_appointment_id(),
                business_id=committed_business_id,
                business_name=committed_business_name,
                location_id=location_id,
                timezone=zone,
                service=hold.service or "Haircut",
                staff_name=hold.staff_name or "Marcus",
                start_at=now,
                end_at=now,
                status=BookingStatus.CANCELLED,
            )

        start = hold.start_at or now
        location_id = self._location_for_hold(hold)
        return Booking(
            booking_ref=self._next_id("SQ"),
            appointment_id=self._next_appointment_id(),
            business_id=committed_business_id,
            business_name=committed_business_name,
            location_id=location_id,
            location_name=self._LOCATION_NAMES.get(location_id),
            timezone=hold.timezone,
            service=hold.service or "Haircut",
            staff_name=hold.staff_name or "Marcus",
            start_at=start,
            end_at=hold.end_at
            or start + timedelta(minutes=self._duration_minutes(hold.business_id, hold.service)),
            status=BookingStatus.CONFIRMED,
            rescheduled_from_ref=(
                hold.booking_ref if hold.action is HoldAction.RESCHEDULE else None
            ),
        )


_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")

_ORDINALS = {
    1: "first",
    2: "second",
    3: "third",
    5: "fifth",
    8: "eighth",
    9: "ninth",
    12: "twelfth",
    20: "twentieth",
    30: "thirtieth",
}


def _spoken_number(value: int) -> str:
    """A cardinal under 100 in words: 65 -> "sixty-five"."""
    if value < 20:
        return _ONES[value]
    tens, ones = divmod(value, 10)
    return _TENS[tens] if ones == 0 else f"{_TENS[tens]}-{_ONES[ones]}"


def _spoken_ordinal(day: int) -> str:
    """A day-of-month in words: 28 -> "twenty-eighth", 3 -> "third"."""
    if day in _ORDINALS:
        return _ORDINALS[day]
    if day < 20:
        return f"{_ONES[day]}th"
    tens, ones = divmod(day, 10)
    if ones == 0:
        return _ORDINALS[day]
    return f"{_TENS[tens]}-{_ORDINALS.get(ones, _ONES[ones] + 'th')}"


def _spoken_day(moment: datetime) -> str:
    """The weekday and ordinal date: "Friday the twenty-eighth"."""
    return f"{moment:%A} the {_spoken_ordinal(moment.day)}"


def _spoken_year(year: int) -> str:
    """A year as a person says it: 2027 -> "twenty twenty-seven", 2105 -> "two thousand one
    hundred and five"."""
    century, rest = divmod(year, 100)
    if rest >= 10:
        return f"{_spoken_number(century)} {_spoken_number(rest)}"
    thousands, hundreds = divmod(century, 10)
    spoken = f"{_ONES[thousands]} thousand" + (f" {_ONES[hundreds]} hundred" if hundreds else "")
    return f"{spoken} and {_ONES[rest]}" if rest else spoken


def _spoken_date(moment: datetime, *, now: datetime) -> str:
    """:func:`_spoken_day` plus the month, and the year only when it is not the current one:
    "Monday the twentieth of October", "Monday the fourth of January twenty twenty-seven".

    "This year" is read on ``moment``'s own clock, so on New Year's Eve a Brisbane booking in
    January already needs no year while a London one still does.
    """
    spoken = f"{_spoken_day(moment)} of {moment:%B}"
    if moment.year == now.astimezone(moment.tzinfo).year:
        return spoken
    return f"{spoken} {_spoken_year(moment.year)}"


def _spoken_time(moment: datetime) -> str:
    """A wall-clock time as a person says it: "four in the afternoon", "half past nine".

    Never "4:00 PM" (FR-019 / the voice register in ``brain/prompts.py``): this string is SPOKEN
    to the caller by the voice stage, and a digit-and-meridiem clock reads as a button label.
    """
    hour24, minute = moment.hour, moment.minute
    # "twelve in the afternoon" is not how anyone says midday, and "twelve in the morning" for
    # 00:00 is actively misleading — a caller hearing it would picture the wrong end of the day.
    if minute == 0 and hour24 in (0, 12):
        return "midday" if hour24 == 12 else "midnight"
    hour12 = hour24 % 12 or 12
    part = (
        "in the morning" if hour24 < 12 else "in the afternoon" if hour24 < 18 else "in the evening"
    )
    if minute == 0:
        return f"{_ONES[hour12]} {part}"
    if minute == 15:
        return f"quarter past {_ONES[hour12]} {part}"
    if minute == 30:
        return f"half past {_ONES[hour12]} {part}"
    if minute == 45:
        next12 = (hour12 % 12) + 1
        return f"quarter to {_ONES[next12]} {part}"
    return f"{_ONES[hour12]} {_spoken_number(minute)} {part}"


# `_BUSINESS_HOURS = range(9, 18)` is defined above `StubBackend` so stub opening hours and
# readbacks share one source of truth.
_PARTS_OF_THE_DAY = (" in the morning", " in the afternoon", " in the evening")


def _readback_time(moment: datetime) -> str:
    """:func:`_spoken_time` with the part of the day left out inside business hours: "three",
    "half past twelve", "quarter to twelve"; "seven in the morning" and "six in the evening" keep
    it. For the sentences a caller says yes to, which must fit 30 words (golden run 2026-12-11,
    CR-03: a reschedule naming its staff was 31)."""
    said = _spoken_time(moment)
    if moment.hour not in _BUSINESS_HOURS:
        return said
    for part in _PARTS_OF_THE_DAY:
        said = said.removesuffix(part)
    return said


def _readback_datetime(moment: datetime) -> str:
    """ "Monday the twentieth at three": :func:`_spoken_datetime` with :func:`_readback_time`."""
    return f"{_spoken_day(moment)} at {_readback_time(moment)}"


def _spoken_datetime(moment: datetime) -> str:
    """ "Friday the twenty-eighth at four in the afternoon"."""
    return f"{_spoken_day(moment)} at {_spoken_time(moment)}"


def _spoken_price(price: float, currency: str | None) -> str:
    """ "sixty-five Australian dollars" — the currency named, never a bare number or a symbol.

    Only the currencies the marketplace actually has are named; anything else falls back to the
    code itself rather than inventing a name for a currency we were not told about. GBP was missing
    until a London booking (2026-10-09) read its price out as "forty-five GBP".
    """
    unit = _CURRENCY_NAMES.get((currency or "").upper(), currency or "")
    whole = int(price)
    amount = _spoken_number(whole) if whole == price and whole < 100 else f"{price:g}"
    return f"{amount} {unit}".strip()


_CURRENCY_NAMES = {
    "AUD": "Australian dollars",
    "USD": "US dollars",
    "NZD": "New Zealand dollars",
    "GBP": "pounds",
    "EUR": "euros",
    "CAD": "Canadian dollars",
    "SGD": "Singapore dollars",
}


def _spoken_amount(value: float, currency: str | None) -> str:
    """The backend's own figure, said without changing it (INV-007).

    ``_spoken_price`` renders through ``:g``, which keeps six significant digits and so would turn
    12345.67 into "12345.7". An amount somebody is asked to pay is never shortened: a whole amount
    under a hundred is said in words, any other whole amount in digits, and a fractional one in
    digits with at least two decimals ("17.35", "0.50") and every further digit the backend sent.
    """
    exact = Decimal(str(value))
    if exact == exact.to_integral_value():
        whole = int(exact)
        amount = _spoken_number(whole) if whole < 100 else str(whole)
    else:
        places = max(2, -exact.as_tuple().exponent)  # type: ignore[operator]
        amount = format(exact, f".{places}f")
    unit = _CURRENCY_NAMES.get((currency or "").upper(), currency or "")
    return f"{amount} {unit}".strip()


def with_prepayment(summary: str, prepayment: Prepayment | None) -> str:
    """A create readback with what the quote said it will ask to be paid now, said before its "?".

    Only a ``DUE`` quote adds words. A partial prepayment (``due`` under the booking's price) says
    the rest is paid at the venue; a full one (``due`` equal to it) says it is paid in full. When
    the price is not a fixed one neither is claimed and only the amount is said. ``NONE`` and
    ``UNKNOWN`` leave the summary exactly as the backend's own words made it: nothing is due is
    never said, and no amount is stated, without a quote that said so. The amount and currency are
    the quote's, verbatim (INV-007). The fragment is fixed text built here, never the model's.
    """
    if (
        prepayment is None
        or prepayment.status is not PrepaymentStatus.DUE
        or prepayment.due is None
        or not prepayment.currency
    ):
        return summary
    amount = _spoken_amount(prepayment.due, prepayment.currency)
    due = Decimal(str(prepayment.due))
    total = Decimal(str(prepayment.total)) if prepayment.total is not None else None
    if total is not None and due < total:
        clause = f", with a deposit of {amount} to pay now and the rest at the venue"
    elif total is not None and due == total:
        clause = f", with {amount} to pay now, paid in full"
    else:
        clause = f", with {amount} to pay now"
    return f"{summary.rstrip().removesuffix('?')}{clause}?"


def _with_staff(staff_name: str | None) -> str:
    """ " with Marcus", or nothing for a staff name that names nobody."""
    return "" if _names_nobody(staff_name) else f" with {(staff_name or '').strip()}"


def _names_nobody(staff_name: str | None) -> bool:
    """A slot's staff name that is nobody to read back: empty, a no-preference word, the
    stand-in, or the stub's "Any stylist"."""
    name = (staff_name or "").strip().casefold()
    return is_no_staff_preference(staff_name) or name.startswith("any ")


def _waitlist_window(first: datetime, last: datetime) -> str:
    """A waitlist window as a person says it (golden WL-01, WL-02, WL-07): "on Saturday the
    eighteenth, any time" for a whole day, "after two" for one that runs to the end of the day,
    "before midday" for one from its start, else "between ten and two". A window ending at the
    next midnight ends that day; one over several days names its first and last."""
    if last.time() == time(0, 0) and last.date() == first.date() + timedelta(days=1):
        last = last - timedelta(minutes=1)
    if first.date() != last.date():
        return f"between {_spoken_day(first)} and {_spoken_day(last)}"
    day = f"on {_spoken_day(first)}"
    from_start = first.time() == time(0, 0)
    to_end = last.time() >= time(23, 59)
    if from_start and to_end:
        return f"{day}, any time"
    if to_end:
        return f"{day} after {_readback_time(first)}"
    if from_start:
        return f"{day} before {_readback_time(last)}"
    return f"{day} between {_readback_time(first)} and {_readback_time(last)}"


NO_FEE = ", no fee"
"""How a free move says so, at the end of its readback (golden CR-03)."""
_READBACK_WORD_LIMIT = 30
"""The owner's longest spoken sentence."""


def _move_fee_clause(fee: float | None, currency: str | None) -> str:
    """ ", no fee" for a free move, ", with a late fee of twenty Australian dollars" for one
    that costs, nothing when the fee is not known."""
    if fee is None:
        return ""
    if fee <= 0:
        return NO_FEE
    return f", with a late fee of {_spoken_price(fee, currency)}"


def _summarize(
    action: HoldAction,
    *,
    zone: str,
    service: str | None,
    staff_name: str | None,
    start_at: datetime | None,
    booking_ref: str | None,
    preferred_from: datetime | None,
    preferred_until: datetime | None,
    price: float | None = None,
    currency: str | None = None,
    business_name: str | None = None,
    price_kind: Literal["fixed", "from", "free"] = "fixed",
    previous_start_at: datetime | None = None,
    move_fee: float | None = None,
    fee_currency: str | None = None,
) -> str:
    """The exact wording the user confirms — authored here, not by the model (INV-005).

    ``move_fee`` is what a reschedule costs if confirmed, as the backend's hold says it: ``0``
    is a free move, said as ", no fee" (golden CR-03, C01: "says moving is free when it is"); an
    amount is said as the late fee it is, in ``fee_currency`` (else ``currency``); ``None`` is not
    known, and nothing is said. Only a reschedule says it.

    ``previous_start_at`` is the existing booking's current start. A reschedule that knows it names
    both times ("from ... to ...", FR-012) and a cancel that knows it names the booking's time
    (FR-013); the stub and the real backend's readback share this one template. Without it the
    older wording stands (no time is invented).

    ``price_kind`` is how the backend marks the price: ``fixed`` is stated exactly, ``from`` is a
    starting price and is said as one ("from sixty-five Australian dollars" — an exact figure
    would commit the caller to a number nobody promised), ``free`` states no price at all.

    The real backend owns this string too: what is restated must be what is committed. Per
    ADR-0008/SC-003, the wall-clock spoken here MUST be the location's own — every aware instant is
    converted into ``zone`` before formatting, never rendered in whatever zone it happened to
    arrive in.

    ``business_name`` is resolved by the caller from the hold's ``business_id`` — never supplied by
    the model. Heard on a live call 2026-08-26: the caller consented to "a Men's Haircut with
    Marcus on Saturday the twenty-ninth", with no shop named, and had to ask afterwards which shop
    it was. WHERE is the most identifying detail of a booking, so it belongs in the sentence the
    caller says yes to. It renders mid-sentence rather than appended, so the summary still ends in
    the question mark that makes it a question rather than a card caption.
    """
    tzinfo = ZoneInfo(zone)
    when = _readback_datetime(start_at.astimezone(tzinfo)) if start_at else "the requested time"
    match action:
        case HoldAction.CREATE:
            with_whom = f" with {staff_name}" if staff_name else ""
            where = f" at {business_name}" if business_name else ""
            if price_kind == "free":
                cost = ", at no charge"
            elif price is None:
                cost = ""
            elif price_kind == "from":
                cost = f", from {_spoken_price(price, currency)}"
            else:
                cost = f", {_spoken_price(price, currency)}"
            # "Shall I book a", not "Shall I book you in for a": with Go's overlap sentence ahead
            # of it the readback must still fit 30 words (golden CL-05, 2026-12-11).
            what = service or "appointment"
            article = "an" if what[:1].casefold() in "aeiou" else "a"
            return f"Shall I book {article} {what}{with_whom}{where} on {when}{cost}?"
        case HoldAction.RESCHEDULE:
            # Who the booking is with, when the hold says (golden run 2026-12-11, B01).
            where = f"{_with_staff(staff_name)}{f' at {business_name}' if business_name else ''}"
            fee = _move_fee_clause(move_fee, fee_currency or currency)
            if fee == NO_FEE and (
                len(
                    _summarize(
                        action,
                        zone=zone,
                        service=service,
                        staff_name=staff_name,
                        start_at=start_at,
                        booking_ref=booking_ref,
                        preferred_from=preferred_from,
                        preferred_until=preferred_until,
                        business_name=business_name,
                        previous_start_at=previous_start_at,
                    ).split()
                )
                + len(NO_FEE.split())
                > _READBACK_WORD_LIMIT
            ):
                # Within 30 words, a free move gives up saying so first: a late fee, when there
                # is one, is always said (golden CR-03; the longest v3 names and days).
                fee = ""
            if previous_start_at is None:
                return f"Shall I move your {service or 'booking'}{where} to {when}{fee}?"
            before = previous_start_at.astimezone(tzinfo)
            if start_at is not None and before.date() == start_at.astimezone(tzinfo).date():
                # The same day said once: "on Monday the twentieth from half past two to three",
                # not the day twice (golden run 2026-12-11).
                after = start_at.astimezone(tzinfo)
                was_time, new_time = _readback_time(before), _readback_time(after)
                for part in _PARTS_OF_THE_DAY:
                    if was_time.endswith(part) and new_time.endswith(part):
                        was_time = was_time.removesuffix(part)
                return (
                    f"Shall I move your {service or 'booking'}{where} on {_spoken_day(after)} "
                    f"from {was_time} to {new_time}{fee}?"
                )
            was = _readback_datetime(before)
            return f"Shall I move your {service or 'booking'}{where} from {was} to {when}{fee}?"
        case HoldAction.CANCEL:
            # The reference stays out of speech entirely (nobody can act on "SQ_0001" aloud) while
            # the text card still shows it. The booking's own time says which one it is.
            where = f"{_with_staff(staff_name)}{f' at {business_name}' if business_name else ''}"
            if previous_start_at is None:
                return f"Shall I cancel your {service or 'booking'}{where}?"
            was = _readback_datetime(previous_start_at.astimezone(tzinfo))
            return f"Shall I cancel your {service or 'booking'}{where} on {was}?"
        case HoldAction.JOIN_WAITLIST:
            where = f" at {business_name}" if business_name else ""
            if preferred_from and preferred_until:
                window = _waitlist_window(
                    preferred_from.astimezone(tzinfo), preferred_until.astimezone(tzinfo)
                )
            else:
                window = "for the requested window"
            return (
                f"Shall I put you on the waitlist for a {service or 'appointment'}{where} {window}?"
            )


# P2: class McpBackend implementing BookingBackend over langchain-mcp-adapters goes here.
