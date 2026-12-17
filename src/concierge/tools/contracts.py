"""Domain contracts for the concierge tools.

Shapes are modeled on the backend's designed data model (``squoot_be/schema.dbml``) so the stub →
real-MCP swap (P2) is a wrapper change, not a signature change. See ``docs/TOOL-CONTRACTS.md``.

**Timezone correctness (INV-001/002/003).** The governing clock for any slot, booking, hold or
waitlist entry is the timezone of the *business location* it concerns — never the caller's device,
never a silent default. Every time-bearing field on these models is therefore tz-aware
(``AwareDatetime``: a naive datetime raises a validation error), and every model that carries a time
also carries the IANA zone (``IanaTimezone``: a non-``zoneinfo`` string raises) that governs it. An
absent or indeterminate timezone is an error state at this boundary, not something to default.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from enum import IntEnum, StrEnum
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    Field,
    field_serializer,
    model_validator,
)


def _validate_iana_timezone(value: str) -> str:
    """Reject anything that is not a real ``zoneinfo`` key ("UTC+10", "", non-IANA junk).

    ``zoneinfo`` stdlib only (no pytz/tzlocal) — IANA identifiers are the interchange form
    throughout (A4), and this is the one place that enforces it for every model below.
    """
    try:
        ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"{value!r} is not a valid IANA timezone identifier") from exc
    return value


# Machine-readable IANA zone, e.g. "Australia/Brisbane" — distinct from any human-readable area
# text. Reused everywhere a model needs to name the zone that governs its time fields (INV-003).
IanaTimezone = Annotated[str, AfterValidator(_validate_iana_timezone)]


UNSELECTED_STAFF_NAME = "a stylist"
"""The words a staff member stands under when they are not to be named (FR-021d) or have no name
on file. Every slot the model sees for someone the caller never selected carries this as its
``staff_name``, so the model may pass it back to a hold: it is nobody to look up (#283)."""

NO_STAFF_PREFERENCE = frozenset(
    {"any", "anyone", "anybody", "no preference", "whoever", "whoever's free"}
    | {UNSELECTED_STAFF_NAME}
)
"""Staff names that mean "no preference" on a proposal, case-folded: none is a person to look up."""


def is_no_staff_preference(staff_name: str | None) -> bool:
    """Whether a proposal's ``staff_name`` names nobody: empty, "anyone", or the stand-in."""
    name = (staff_name or "").strip().casefold()
    return not name or name in NO_STAFF_PREFERENCE


class BookingStatus(IntEnum):
    """Mirrors ``appointments.status`` (schema.dbml; Go's ``booking.AppointmentStatus``)."""

    # Not Go's: Go counts from 1. A row whose status this client cannot read (newer than this
    # list, or missing) is kept as UNKNOWN rather than dropped, and counts as active (conflicts.py).
    UNKNOWN = 0
    PENDING = 1
    CONFIRMED = 2
    IN_PROGRESS = 3
    COMPLETED = 4
    CANCELLED = 5
    NO_SHOW = 6
    # A completed booking whose money went back, all of it or part. Terminal, never active, and
    # the visit still happened: Go counts it as delivered, as it does COMPLETED.
    REFUNDED = 7
    PARTIALLY_REFUNDED = 8
    # Still paying its prepayment (Go's AppointmentStatusPaymentPending, service-prepayment
    # FR-024): it holds its slot until the payment window ends, so it is active (conflicts.py).
    PAYMENT_PENDING = 9


class HoldAction(StrEnum):
    """What a two-phase hold will do when confirmed (ADR-0008).

    Every Tier-1 write follows the same propose→commit shape, so the action rides on the hold
    rather than being encoded in a separate tool per verb.
    """

    CREATE = "create"
    RESCHEDULE = "reschedule"
    CANCEL = "cancel"
    JOIN_WAITLIST = "join_waitlist"


class WaitlistStatus(IntEnum):
    """Mirrors Go's ``WaitlistStatus`` (``squoot_be/internal/booking/waitlist.go``, ``iota + 1``)
    and the OpenAPI ``WaitlistEntry.status``: 1=waiting, 2=expired, 3=left, 4=booked.

    The comment on ``waitlist_entries.status`` in Go's ``schema.dbml`` (1=waiting, 2=notified,
    3=booked, 4=expired, 5=cancelled) is stale and is NOT the contract: the code and the wire
    carry these four.
    """

    WAITING = 1
    EXPIRED = 2
    LEFT = 3
    BOOKED = 4


PriceType = Literal["fixed", "from", "free"]


class ServicePrice(BaseModel):
    service: str
    duration_minutes: int
    price: float
    currency: str
    # How ``price`` is to be said: ``fixed`` is "$X", ``from`` is "from $X" (the price varies with
    # the variant, stylist or length — quoting the base as exact promises a bill the shop did not),
    # ``free`` is "free". The backend's own ``price_type``; the default only covers a fixture that
    # predates it.
    price_type: PriceType = "fixed"


class Provider(BaseModel):
    business_id: str
    name: str
    # The specific location being offered (FR-003) — a business may span locations at different
    # zones (A1), so the location, not the business, is the granularity that governs the clock.
    location_id: str
    # Machine-readable IANA zone of ``location_id`` — governs every time this provider's slots,
    # holds and bookings are expressed in. Distinct from ``area`` below, which is prose.
    timezone: IanaTimezone
    category: str | None = None
    rating: float | None = None
    distance_km: float | None = None
    # The human-readable area ("Fortitude Valley, Brisbane") — what a concierge actually says out
    # loud. Distinct from ``distance_km``, which is a number to sort by and awkward to speak.
    # Optional because the real backend may not return one for every provider.
    area: str | None = None
    # Names (never ids) of up to three of this venue's services that matched the search, as the
    # search route reports them. Speakable, so it can reach the model; lets the shortlist say
    # "does skin fades" before any pricing call.
    matching_services: list[str] = []
    # Prices of ``matching_services`` when the backend's search answer already carries them (golden
    # round 5, FX-19 (4), SD-11). Empty when the backend returned no prices — omitted from the tool
    # payload so a search without prices says nothing about price.
    matching_service_prices: list[ServicePrice] = []
    # The venue's logo, an ``https`` URL off the search row (a thumbnail when it has one), for the
    # cards only. It carries the business id in its path, so it reaches the model as a handle
    # (``handles.DISPLAY_FIELDS``) and is resolved back for the card alone (INV-003).
    logo_url: str | None = None


class CategoryEntry(BaseModel):
    """One business category off the preset taxonomy, with its parent's name when it has one.

    ``id`` is a backend identifier and exists so the process can turn the NAME the model picked
    back into the filter the search route takes. It never crosses the vendor boundary: the
    ``list_categories`` tool returns names only, so there is nothing for the model to hand back
    but a name (INV-003).
    """

    id: str
    name: str
    parent_name: str | None = None


class TreatmentEntry(BaseModel):
    """One treatment type (Haircut, Barbering, ...). ``id`` stays in-process like the above."""

    id: str
    name: str


class Taxonomy(BaseModel):
    """The preset vocabulary a search can be narrowed by: business categories and treatments.

    The model cannot invent a category the booking system does not have, so it picks from this and
    nothing else — see ``resolve_taxonomy_name`` in ``tools/backend.py``.
    """

    categories: list[CategoryEntry] = []
    treatments: list[TreatmentEntry] = []


class CoverageCountry(BaseModel):
    """One country where Squoot has bookable venues, as the backend's coverage route reports it.

    ``code`` is the ISO 3166 alpha-2 code the search routes take ("GB", never "UK"). The model maps
    the caller's own word for a country onto one of these rows itself — there is deliberately no
    alias table on this side, so the list the backend publishes is the only vocabulary there is.
    """

    code: str
    name: str
    venue_count: int


class CoverageCity(BaseModel):
    """One city with bookable venues inside a covered country.

    ``place_id`` is the backend's own place identifier (``geonames:…``) and exists so a search can
    be sent straight to that place with no suggest lookup. Like a category id it never crosses the
    vendor boundary: ``list_areas`` returns names only (INV-003).
    """

    place_id: str
    name: str
    region: str | None = None
    venue_count: int


@dataclass(frozen=True)
class CallerPlace:
    """Where the caller is, as a search hint: the covered ``city`` their position is in and the
    ISO ``country`` code, each ``None`` when it cannot be told. Never an authorization input."""

    city: str | None = None
    country: str | None = None


class SearchResults(list[Provider]):
    """The providers one search returned, plus what the SERVER says it actually searched.

    A ``list[Provider]`` so every caller that treats a search as a list of providers — the stub, the
    tests, anything that only wants the rows — keeps working unchanged. The attributes are what a
    caller must be told back so a search can never be misreported: how many venues matched in total
    (only a few are enriched and listed), the radius that was applied, and the place it was drawn
    around. Every one of them is the backend's own answer, never what was sent: a caller who asked
    for "Newstead" and was searched around Newstead, *Tasmania* must hear Tasmania.

    ``None`` means the backend did not say — the say-back then states nothing about it rather than
    guessing. The place is carried as its speakable name and region ONLY: the backend's place
    identifier (``geonames:…``) is dropped where the response is parsed, so it cannot reach a model
    vendor from here (INV-003).
    """

    def __init__(
        self,
        providers: Iterable[Provider] = (),
        *,
        total: int | None = None,
        radius_km: float | None = None,
        place_name: str | None = None,
        place_region: str | None = None,
        first_free: dict[str, date] | None = None,
        place_country: str | None = None,
    ) -> None:
        super().__init__(providers)
        self.total = total
        self.radius_km = radius_km
        self.place_name = place_name
        self.place_region = place_region
        self.place_country = place_country
        """The ISO code of the country the searched place is in, as the backend reported it: what
        an area with no venues is answered against (golden round 5, FX-19 (2))."""
        self.first_free = first_free
        """For a search over a range of days (:attr:`SearchWindow.last_day`): each listed
        business's earliest day in it with someone free, by ``business_id``. ``None`` otherwise."""


@dataclass(frozen=True)
class SearchWindow:
    """WHEN a search must find someone free: one local calendar day, or a few days in a row,
    optionally narrowed to the same ``[from_time, to_time)`` stretch of each.

    Read in EACH VENUE'S own local time by the backend, never the caller's or UTC — "Friday 12:00"
    means noon wherever the salon is. ``from_time``/``to_time`` are both set or both ``None``
    (the whole day). Built only by the tool, which has already checked the shape the route enforces
    (``squoot_be internal/search/service.go::parseWhenWindow``), so an instance is always sendable.

    ``last_day`` makes it a range, ``day`` to ``last_day`` inclusive ("next week"); ``None`` is the
    one day. The route takes one day, so a range is searched one day at a time (:meth:`each_day`).
    """

    day: date
    from_time: time | None = None
    to_time: time | None = None
    last_day: date | None = None

    @property
    def is_range(self) -> bool:
        return self.last_day is not None and self.last_day != self.day

    def each_day(self) -> list[SearchWindow]:
        """One single-day window per day of this one, in order, each with the same times."""
        last = self.last_day if self.last_day is not None else self.day
        return [
            SearchWindow(
                day=self.day + timedelta(days=n), from_time=self.from_time, to_time=self.to_time
            )
            for n in range((last - self.day).days + 1)
        ]


class Slot(BaseModel):
    # start_at/end_at (FR-001): the business location's local wall-clock instant, expressed in
    # ``timezone`` below — the governing clock is always the location, never UTC or the caller's
    # device (INV-001/002).
    start_at: AwareDatetime
    end_at: AwareDatetime
    location_id: str
    timezone: IanaTimezone
    staff_id: str
    staff_name: str


class Booking(BaseModel):
    booking_ref: str
    business_id: str
    # Denormalised from the business at commit time so the confirmation can name WHERE the booking
    # is without a second lookup, and so a booking read back later still names its shop. Optional
    # for backward compatibility with records and fixtures written before it existed.
    business_name: str | None = None
    location_id: str
    # The location's own label as a person says it ("Fortitude Valley"), when the backend sends one
    # (Go's appointment ``location.name``). Read only by the caller memory card
    # (brain/caller_memory.py), so a card can say WHICH location of a multi-location business they
    # use. Not an identifier; kept out of every serialization all the same, so the booking reads'
    # results are byte-for-byte what they were before it existed.
    location_name: str | None = Field(default=None, exclude=True)
    # Governs start_at/end_at (FR-002) — the business location's zone, per INV-001.
    timezone: IanaTimezone
    service: str
    staff_name: str
    start_at: AwareDatetime
    end_at: AwareDatetime
    status: BookingStatus
    rescheduled_from_ref: str | None = None
    # The appointment's own identity (the backend's row ``id``), the key a reschedule/cancel is
    # addressed by and a schedule check excludes. INV-003: it is an identifier, so it is excluded
    # from every serialization and the repr — the model, SSE cards and logs never see it.
    appointment_id: str | None = Field(None, exclude=True, repr=False)
    # Each service line's own id, in the backend's order (empty where the backend sent none, and
    # always in the stub). A reschedule's schedule check sends these rather than resolving
    # ``service`` by name again: that is every line's name joined with " + ", and a name can change
    # after the booking was made. Identifiers, so excluded exactly as ``appointment_id`` is.
    service_ids: list[str] = Field(default_factory=list, exclude=True, repr=False)

    @field_serializer("status", when_used="json")
    def _status_by_name(self, status: BookingStatus) -> str:
        """Semantic response at the JSON boundary, not the wire IntEnum (ADR-0008 tool-contract
        style: "names/labels, not UUIDs or raw IntEnums — translate at the boundary"). The model
        and the SSE action-card client both consume this JSON form; the backend/DB convention the
        IntEnum mirrors is an internal wire detail, not something either of them should parse.
        """
        return status.name.lower()


class WaitlistEntry(BaseModel):
    waitlist_entry_id: str
    business_id: str
    # Governs preferred_from/preferred_until (FR-002), per INV-001.
    timezone: IanaTimezone
    service: str
    preferred_from: AwareDatetime
    preferred_until: AwareDatetime
    status: WaitlistStatus

    @field_serializer("status", when_used="json")
    def _status_by_name(self, status: WaitlistStatus) -> str:
        """See ``Booking._status_by_name`` — same semantic-response rule."""
        return status.name.lower()


class PrepaymentStatus(StrEnum):
    """What the backend's prepayment quote said about a create hold (concierge-prepaid-checkout).

    ``DUE`` is the one "known prepaid" outcome: the booking asks for money now. ``NONE`` is a quote
    that was read and asked for nothing (no requirement, or a location that cannot take cards).
    ``UNKNOWN`` is a quote that could not be read: it is NOT "nothing is due", and nothing may say
    either way until a later answer settles it.
    """

    DUE = "due"
    NONE = "none"
    UNKNOWN = "unknown"


class Prepayment(BaseModel):
    """The outcome of the quote asked for a create hold, recorded on the hold and carried on the
    pending confirmation as a plain JSON object (``model_dump(mode="json")``).

    ``due`` and ``currency`` are the backend's own figures, verbatim (INV-007): never computed,
    never rounded here. ``total`` is the booking's price as the hold itself carried it, kept only to
    tell a partial prepayment (``due < total``) from a full one (``due == total``); ``None`` when
    that price is not a fixed one, in which case neither is claimed. Present only with ``DUE``.
    """

    status: PrepaymentStatus
    due: float | None = None
    currency: str | None = None
    total: float | None = None

    @model_validator(mode="after")
    def _only_a_due_outcome_carries_money(self) -> Prepayment:
        if self.status is PrepaymentStatus.DUE:
            if self.due is None or self.due <= 0 or not self.currency:
                raise ValueError("a due prepayment names a positive amount and its currency")
        elif self.due is not None or self.currency is not None or self.total is not None:
            raise ValueError("only a due prepayment carries an amount")
        return self


class QuoteBasis(BaseModel):
    """What the real client needs to ask a quote for a create hold: the request body, built from
    the hold the backend itself returned (its business, location, lines, bundle, note and
    reminders), and the hold's own price for the partial-or-full comparison. Identifiers: it lives
    on :class:`Hold` excluded from every dump, so it never reaches the model, the gate or a log."""

    body: dict[str, Any]
    total: float | None = None


class ClashKind(StrEnum):
    """What a schedule clash is with (owner decision 2026-12-12, golden CL-05)."""

    CALENDAR_EVENT = "calendar_event"
    """A busy event in the caller's own calendar over the slot: a warning, never a refusal."""
    BOOKING = "booking"
    """One of the caller's own bookings over the slot: refused in code (FR-032)."""
    TRAVEL_GAP = "travel_gap"
    """The booking next to the slot, too far to drive to in the gap between them (FR-038)."""


class ClashNote(BaseModel):
    """One clash a proposal met, as the readback says it and the clash card shows it.

    A clash is shown to the caller as a card and SPOKEN once per call (owner decision 2026-12-12,
    golden CL-05): the gate leaves ``sentence`` out of a later readback once ``key`` was said, and
    sends the card once. ``key`` names the clash by what it is and when (kind, title and its time),
    never by an id: the same standup at the same time is the same clash in every hold of the call.

    ``title`` is the event's own title (calendar data, so a note exists only while the calendar
    consent is granted, INV-009), or the neighbouring booking's service and venue. The times are
    the clashing item's, in ``timezone``, the slot's zone; ``slot_*`` is the proposed slot. No id
    of any kind is carried (INV-003). ``sentence`` is empty for a booking clash: the refusal is the
    model's to say.
    """

    kind: ClashKind
    title: str = ""
    start_at: AwareDatetime | None = None
    end_at: AwareDatetime | None = None
    all_day: bool = False
    timezone: IanaTimezone
    slot_start_at: AwareDatetime
    slot_end_at: AwareDatetime
    sentence: str = ""
    key: str


class Hold(BaseModel):
    """Phase one of a two-phase write (ADR-0008): a soft hold. The request is validated and its details are
    bound to the caller, nothing is committed and the time is not held against other callers.

    ``summary`` is the human-readable restatement the gate shows/speaks to the user — it is written
    by the backend (the authority on what is actually held), not composed by the model, so what the
    user confirms is what will be committed. The hold expires at ``expires_at`` (~5 min TTL).
    """

    hold_id: str
    action: HoldAction
    summary: str
    expires_at: AwareDatetime
    # The zone that governs this hold's start_at/preferred_until (INV-001). NOT optional: a
    # create/reschedule/waitlist hold names a location and always has one; a cancel hold inherits
    # the zone of the booking it cancels. Never a silent default (INV-003).
    timezone: IanaTimezone
    # Present for slot-taking actions (create/reschedule); absent for cancel/waitlist.
    business_id: str | None = None
    # The caller-facing name of ``business_id``, resolved by the BACKEND from the id — never
    # supplied by the model (INV-005). Carried on the hold so the readback can say WHERE without
    # re-looking it up, and so what the caller consented to is stored with the thing they
    # consented to. Optional: a cancel/reschedule hold names no business, and an unrecognised id
    # degrades to the older nameless wording rather than failing the booking.
    business_name: str | None = None
    service: str | None = None
    staff_name: str | None = None
    start_at: AwareDatetime | None = None
    # Set only for JOIN_WAITLIST — the confirmed window end. Stored (not reconstructed at commit
    # time) so what the user confirmed is exactly what gets committed (ADR-0008).
    preferred_until: AwareDatetime | None = None
    # Set when the hold targets an existing booking (reschedule/cancel).
    booking_ref: str | None = None
    # When the proposal ends, for create/reschedule. The backend ends it at the assigned staff
    # member's effective duration, which can outlast the slot that was checked (FR-062).
    end_at: AwareDatetime | None = None
    # Set on reschedule/cancel: the booking's CURRENT start, before the change. The readback names
    # it (a reschedule says both times, a cancel says which booking), so it is stored with the hold.
    previous_start_at: AwareDatetime | None = None
    # The reason the caller gave for a cancel, echoed by the backend; None when none was given.
    reason: str | None = None
    # A create hold only: what the backend's prepayment quote said, set once by the capability
    # before the readback is composed. ``None`` on every other action, and on a create that has not
    # been quoted yet. Read by what follows the caller's yes (#265, #266).
    prepayment: Prepayment | None = None
    # A create hold only, real client only: the quote's request, never serialised (see QuoteBasis).
    quote_basis: QuoteBasis | None = Field(default=None, exclude=True, repr=False)
    # Create and reschedule only: the clashes the readback warns about (a calendar event, a tight
    # drive), each said once at the head of ``summary``. The gate reads them to say a clash once
    # per call and to send its card (owner decision 2026-12-12, golden CL-05).
    clashes: list[ClashNote] = []
    # Create and reschedule only, with a calendar event among ``clashes``: the nearest free starts
    # that day at the same venue for the same service that clash with nothing (at most two,
    # nearest first). The gate offers them when the clash has not been said yet (golden round 5,
    # FX-06, CL-01). Times only: never an id (INV-003).
    free_instead: list[AwareDatetime] = []


# --- Schedule check (FR-032..FR-040) -----------------------------------------------------------
# Mirrors Go's shipped ``ScheduleCheck`` (``POST /me/appointments/schedule-check``): the caller's own
# day around a proposed slot, and how the slot sits against it. ``id`` values here are backend
# identifiers: they stay inside this process and never reach the model (INV-003).


class ScheduleBusiness(BaseModel):
    id: str
    name: str


class ScheduleLocation(BaseModel):
    id: str
    name: str
    address: str | None = None
    timezone: IanaTimezone
    latitude: float | None = None
    longitude: float | None = None


class ScheduleSlot(BaseModel):
    """The slot that was checked. ``end_at`` uses the service's CATALOGUED duration."""

    start_at: AwareDatetime
    end_at: AwareDatetime
    timezone: IanaTimezone
    location: ScheduleLocation | None = None


class ScheduledService(BaseModel):
    service_id: str
    name: str
    duration_minutes: int


class ScheduledVisit(BaseModel):
    """One of the caller's own bookings on the checked local day."""

    id: str
    status: BookingStatus
    business: ScheduleBusiness
    location: ScheduleLocation
    start_at: AwareDatetime
    end_at: AwareDatetime
    duration_minutes: int
    overlaps: bool = False
    services: list[ScheduledService] = []


class TravelEstimate(BaseModel):
    """Travel to or from a neighbour. ``None`` means unknown (no coordinates), never zero."""

    travel_minutes: int | None = None
    shortfall_minutes: int | None = None


# Go's neighbour codes for a drive that does not fit the gap (squoot ``schedulecheck_messages.go``,
# #1531): the same cases this side warned about before Go took over the arithmetic. ``ok``,
# ``car_only`` (fits by car) and ``travel_unknown`` (no coordinates) are not worth a sentence.
TRAVEL_WARNING_CODES = frozenset({"tight", "too_far"})


class ScheduleNeighbour(BaseModel):
    """The booking immediately before or after the slot, and whether travel fits between them.

    Since #1531 (2026-10-19) Go answers with ``code`` and ``message`` and no longer sends
    ``gap_minutes``, ``walking`` or ``driving``; those stay for the neighbours this side derives
    itself (a reschedule's excluded booking, the stub backend). Until 2026-11-27 ``gap_minutes``
    was required, so every Go check with a neighbour was unreadable and the booking refused.
    """

    appointment_id: str
    gap_minutes: int | None = None
    same_location: bool = False
    walking: TravelEstimate | None = None
    driving: TravelEstimate | None = None
    distance_km: float | None = None
    code: str = ""
    message: str = ""


# Go's clash code for a busy event of the caller's own that overlaps the slot (squoot-calendar
# FR-030; `ScheduleCheckCode` in openapi.yaml as of #1691). Advisory: it never blocks a booking.
CALENDAR_EVENT_OVERLAP = "calendar_event_overlap"


class ScheduleClash(BaseModel):
    """One of Go's ``clashes[]`` (``ScheduleClash``): a booking clash carries ``appointment_id``;
    a ``calendar_event_overlap`` carries ``calendar_item_id`` and ``recurrence_id`` instead, and a
    ``message`` naming the event. The ids stay in this process (INV-003)."""

    code: str
    message: str = ""
    appointment_id: str | None = None
    calendar_item_id: str | None = None
    recurrence_id: str | None = None


class ScheduleCheck(BaseModel):
    slot: ScheduleSlot
    travel_margin_minutes: int = 15
    day: list[ScheduledVisit] = []
    overlaps: list[str] = []
    previous: ScheduleNeighbour | None = None
    next: ScheduleNeighbour | None = None
    # Booking clashes are judged from `day` here; only the calendar's are read off this list.
    clashes: list[ScheduleClash] = []


# --- The caller's calendar (squoot-calendar FR-039, FR-040, INV-009; Orkateq/squoot#1704) ------


class DataConsentKind(IntEnum):
    """Mirrors ``client_data_consent_changes.kind`` (squoot_be migration ``000165``; Go's
    ``auth.DataConsentKind``): 1=calendar, 2=previous bookings, 3=home address.

    The wire names them (``GET /me/data-consents`` answers ``"kind": "calendar"``), so each kind
    carries its :attr:`wire_name` beside the stored number.
    """

    CALENDAR = 1
    PREVIOUS_BOOKINGS = 2
    HOME_ADDRESS = 3

    @property
    def wire_name(self) -> str:
        return _CONSENT_WIRE_NAMES[self]


_CONSENT_WIRE_NAMES = {
    DataConsentKind.CALENDAR: "calendar",
    DataConsentKind.PREVIOUS_BOOKINGS: "bookings",
    DataConsentKind.HOME_ADDRESS: "address",
}


@dataclass(frozen=True)
class CalendarEntry:
    """One item or occurrence of the caller's window read (``GET /me/calendar-items``), or one of
    the booking items the Bookings calendar shows beside them (``kind == "booking"``).

    ``start_at``/``end_at`` are UTC instants (``None`` when the row carried none). An all-day item
    is a DATE, not an instant (the spec's AC-020.3): ``start_date``/``end_date`` hold it, the end
    exclusive.

    ``item_id`` and ``recurrence_id`` (the occurrence's own id, set only on an occurrence of a
    repeating item) are kept so a calendar write can act on what the match search found
    (concierge-calendar-write FR-039). ``my_calendar`` never reads them, and they reach the model
    only as handles, through ``find_calendar_items`` (INV-002). A booking item carries neither.
    """

    kind: str
    title: str
    calendar_id: str | None = None
    start_at: datetime | None = None
    end_at: datetime | None = None
    all_day: bool = False
    start_date: date | None = None
    end_date: date | None = None
    status: str = "confirmed"
    completed: bool = False
    location_name: str | None = None
    item_id: str | None = None
    recurrence_id: str | None = None
    # The item's own zone (Go's ``time_zone``): the clock its times were set on. Lets a timed item
    # set in another zone be said on the caller's clock AND its own ("6 pm London time"). ``None``
    # for an all-day item and whenever the row carried none.
    time_zone: str | None = None

    @property
    def is_booking(self) -> bool:
        return self.kind == "booking"


@dataclass(frozen=True)
class CalendarWindow:
    """The caller's window as read: its entries in start order, and their calendars' names by id
    (empty when the calendar list could not be read). ``pages`` is how many pages the window has
    (Go's ``pgs``; ``0`` for an empty one) when this is one page of it."""

    entries: tuple[CalendarEntry, ...] = ()
    calendar_names: dict[str, str] = field(default_factory=dict)
    pages: int = 1


# --- Writing the caller's own calendar items (concierge-calendar-write, Orkateq/squoot_AI#233) ---

# The three kinds of item a caller owns. A booking shows on the calendar but is never one of these.
CALENDAR_ITEM_KINDS = ("event", "task", "reminder")


@dataclass(frozen=True)
class CalendarList:
    """The caller's own calendars off ``GET /me/calendars``: names by id, the ones that cannot be
    written (the Bookings calendar), and the caller's default calendar, when the backend names one.
    """

    names: dict[str, str] = field(default_factory=dict)
    default_id: str | None = None
    read_only: frozenset[str] = frozenset()

    def writable(self) -> dict[str, str]:
        """The names of the calendars an item may be written to, by id."""
        return {cid: name for cid, name in self.names.items() if cid not in self.read_only}


@dataclass(frozen=True)
class CalendarItemDraft:
    """A new item as the caller stated it, on their own wall clock (Go's create ``ItemBody``).

    ``start``/``end``/``due`` are LOCAL wall times in ``time_zone`` (naive ``datetime``), or a
    ``date`` for an all-day item. A field left ``None`` was not stated and is not sent: the backend
    and the defaults decide what an unstated field means, never a guess here. ``alerts`` are minutes
    before the item's time. ``uid`` makes a retried create land once (Go dedupes on it per calendar).
    """

    kind: str
    title: str
    time_zone: str
    all_day: bool = False
    start: datetime | date | None = None
    end: datetime | date | None = None
    due: datetime | date | None = None
    notes: str | None = None
    location: str | None = None
    alerts: tuple[int, ...] | None = None
    repeat: str | None = None
    uid: str | None = None


@dataclass(frozen=True)
class CalendarItemRead:
    """One item as ``GET /me/calendars/{id}/items/{item_id}`` answered it (one occurrence when a
    ``recurrence_id`` was asked for), with the version it was served at.

    ``start``/``end``/``due`` are the item's LOCAL wall times in ``time_zone`` (naive), or dates
    for an all-day item. ``etag`` is the version a change must name (FR-046); ``None`` when the
    backend sent none. ``repeats`` is whether the item is a series. Nothing here reaches the model.
    """

    kind: str
    title: str
    etag: str | None = None
    calendar_id: str | None = None
    all_day: bool = False
    start: datetime | date | None = None
    end: datetime | date | None = None
    due: datetime | date | None = None
    time_zone: str | None = None
    repeats: bool = False
    location: str | None = None


@dataclass(frozen=True)
class CalendarItemChange:
    """What one change to an item sets (Go's patch ``ItemBody``): only the fields that are not
    ``None`` are sent, so an unstated one is left as it is.

    ``start``/``end``/``due`` are LOCAL wall times (naive), or dates for an all-day item;
    ``time_zone`` and ``all_day`` are set only when the change turns an item from one to the
    other. ``alerts`` are minutes before. ``priority`` is Go's iCalendar value (1 high, 5 medium,
    9 low, 0 none). ``calendar_id`` moves the item to that calendar. ``repeat`` is an RRULE.
    ``progress`` is a task's or reminder's state (``needs-action`` | ``completed``).
    """

    title: str | None = None
    notes: str | None = None
    location: str | None = None
    alerts: tuple[int, ...] | None = None
    priority: int | None = None
    calendar_id: str | None = None
    start: datetime | date | None = None
    end: datetime | date | None = None
    due: datetime | date | None = None
    time_zone: str | None = None
    all_day: bool | None = None
    repeat: str | None = None
    progress: str | None = None

    def is_empty(self) -> bool:
        return all(getattr(self, name) is None for name in self.__dataclass_fields__)


@dataclass(frozen=True)
class CalendarItemSaved:
    """What a create answered: the new item's id and the calendar it is in. Neither reaches the
    model raw (INV-002)."""

    item_id: str
    calendar_id: str


# --- Learned preferences (concierge-agent-parity Phase 1b, D12, D14) ---------------------------


class PreferenceKind(IntEnum):
    """What a stated preference is about. Mirrors Go's ``client_concierge_preferences.kind``
    smallint (``iota+1``); the wire names it (``"kind": "time_of_day"``), like data consents."""

    TIME_OF_DAY = 1
    STAFF = 2
    LOCATION = 3
    SERVICE = 4
    PAYMENT = 5
    NOTE = 6

    @property
    def wire_name(self) -> str:
        return self.name.lower()

    @classmethod
    def parse(cls, raw: object) -> PreferenceKind | None:
        """The kind for a wire name or its number, ``None`` for anything else (never a guess)."""
        if isinstance(raw, bool):
            return None
        if isinstance(raw, int):
            try:
                return cls(raw)
            except ValueError:
                return None
        if isinstance(raw, str):
            name = raw.strip().upper()
            return cls[name] if name in cls.__members__ else None
        return None


#: At most this many stated preferences per caller (FR-043); Go enforces the same.
MAX_PREFERENCES = 20

#: The longest value a stated preference may hold, in characters (FR-043).
MAX_PREFERENCE_CHARS = 80


@dataclass(frozen=True)
class LearnedPreference:
    """One preference the caller stated (FR-040), as Go stores it.

    ``id`` and ``source_session`` stay in this layer: no tool result and no card line carries
    them (INV-009). ``stated_at`` is a UTC instant.
    """

    id: str
    kind: PreferenceKind
    value: str
    stated_at: datetime
    source_session: str | None = None


# --- Opening hours and closed days (2026-12-12) -----------------------------------------------
# Mirrors Go's `business.Weekday`, `hoursIntervalResponse`, and `holidayClosureResponse`
# (`squoot_be/internal/business/hours.go`, `holidayhours.go`, `internal/search/opening.go`).

_HHMM_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")


def _validate_hhmm(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not _HHMM_RE.match(value):
        raise ValueError(f"{field_name} must be 24-hour HH:MM (00:00..23:59), got {value!r}")
    return value


def _windows_overlap(windows: list[tuple[str, str]]) -> bool:
    """Whether any two ``[opens_at, closes_at)`` HH:MM intervals overlap (Go ``hours.go:201``)."""
    for i, a in enumerate(windows):
        for b in windows[i + 1 :]:
            if a[0] < b[1] and b[0] < a[1]:
                return True
    return False


class Weekday(IntEnum):
    """Mirrors ``business_hours_intervals.weekday`` (Go's ``business.Weekday``, ``iota + 1``):
    1=Sunday .. 7=Saturday. Translated to weekday names at the JSON/model boundary (ADR-0008).
    """

    SUNDAY = 1
    MONDAY = 2
    TUESDAY = 3
    WEDNESDAY = 4
    THURSDAY = 5
    FRIDAY = 6
    SATURDAY = 7

    @property
    def label(self) -> str:
        return self.name.capitalize()

    @classmethod
    def from_date(cls, day: date) -> Weekday:
        """Convert Python's ``date.weekday()`` (Mon=0..Sun=6) to Go's ``Weekday`` (Sun=1..Sat=7)."""
        return cls(((day.weekday() + 1) % 7) + 1)


#: Human-friendly order for reporting a venue's weekly hours (Monday through Sunday).
WEEKDAY_DISPLAY_ORDER: tuple[Weekday, ...] = (
    Weekday.MONDAY,
    Weekday.TUESDAY,
    Weekday.WEDNESDAY,
    Weekday.THURSDAY,
    Weekday.FRIDAY,
    Weekday.SATURDAY,
    Weekday.SUNDAY,
)


class OpeningInterval(BaseModel):
    """One weekly opening window on a venue location's own local wall clock (Go's
    ``hoursIntervalResponse``).

    Multiple intervals on one weekday represent split hours (e.g. a lunch break). A weekday with
    no interval is closed ONLY when the venue lists hours at all (``OpeningHoursStatus.KNOWN``).
    """

    weekday: Weekday
    opens_at: str
    closes_at: str

    @model_validator(mode="after")
    def _valid_window(self) -> OpeningInterval:
        _validate_hhmm(self.opens_at, "opens_at")
        _validate_hhmm(self.closes_at, "closes_at")
        if self.opens_at >= self.closes_at:
            raise ValueError("opens_at must be before closes_at")
        return self

    @field_serializer("weekday", when_used="json")
    def _weekday_by_name(self, weekday: Weekday) -> str:
        return weekday.label


class HolidayClosure(BaseModel):
    """A whole-day closure overriding the regular weekly schedule (Go's
    ``holidayClosureResponse``). ``recurs_annually`` repeats on the same month and day every year
    (matching Go's ``internal/search/opening.go::closedOn``).
    """

    closure_date: date
    reason: str | None = None
    recurs_annually: bool = False

    def applies_on(self, day: date) -> bool:
        """Whether this closure closes ``day``."""
        return (
            self.closure_date.month == day.month
            and self.closure_date.day == day.day
            and (self.recurs_annually or self.closure_date.year == day.year)
        )


class SpecialHours(BaseModel):
    """Shortened or extended hours overriding the regular weekly schedule on one specific local
    date (e.g. Christmas Eve 10:00–14:00). Whole-day closures use :class:`HolidayClosure`.

    Go currently models whole-day closures only (H2 in ``companions/go-squoot-be.md``), so
    ``HttpBackend`` leaves this empty until Go adds dated special hours.
    """

    on_date: date
    opens_at: str
    closes_at: str
    reason: str | None = None

    @model_validator(mode="after")
    def _valid_window(self) -> SpecialHours:
        _validate_hhmm(self.opens_at, "opens_at")
        _validate_hhmm(self.closes_at, "closes_at")
        if self.opens_at >= self.closes_at:
            raise ValueError("opens_at must be before closes_at")
        return self


class OpeningHoursStatus(StrEnum):
    """Whether a venue location's opening hours were read and listed.

    - ``KNOWN``: at least one weekly interval is listed; any weekday without one is genuinely
      closed, and any matching ``closures`` date is closed all day.
    - ``NOT_LISTED``: the venue profile was read, but it has no weekly hours stored (Go's
      ``OpeningState.Known == false``, EC-001: unknown, NEVER closed).
    - ``UNAVAILABLE``: opening hours cannot be read for this location (e.g. a non-primary branch
      while Go's marketplace profile only serves primary-location hours, H1). Never guess.
    """

    KNOWN = "known"
    NOT_LISTED = "not_listed"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class DayHours:
    """One concrete local calendar day evaluated against :class:`OpeningHours`."""

    day: date
    weekday: Weekday
    known: bool
    closed: bool
    windows: tuple[tuple[str, str], ...] = ()
    holiday_closure: bool = False
    special_hours: bool = False
    reason: str | None = None


class OpeningHours(BaseModel):
    """A venue location's weekly opening hours, holiday closures, and special hours on its own
    local clock.

    ``timezone`` is the location's IANA timezone (``IanaTimezone``, INV-001/003) — required for
    ``KNOWN`` and ``NOT_LISTED``; optional only for ``UNAVAILABLE`` (which carries no times).
    """

    business_id: str
    location_id: str
    timezone: IanaTimezone | None = None
    status: OpeningHoursStatus = OpeningHoursStatus.KNOWN
    intervals: list[OpeningInterval] = []
    closures: list[HolidayClosure] = []
    special_hours: list[SpecialHours] = []
    unavailable_reason: str | None = None

    @model_validator(mode="after")
    def _consistent_status(self) -> OpeningHours:
        if self.status is OpeningHoursStatus.KNOWN:
            if self.timezone is None:
                raise ValueError("known opening hours require a venue timezone")
            if not self.intervals:
                raise ValueError("known opening hours require at least one weekly interval")
        elif self.status is OpeningHoursStatus.NOT_LISTED:
            if self.timezone is None:
                raise ValueError("not_listed opening hours require a venue timezone")
            if self.intervals:
                raise ValueError("not_listed opening hours must carry no weekly intervals")
        else:
            if self.intervals or self.closures or self.special_hours:
                raise ValueError("unavailable opening hours must carry no hours or closures")

        by_day: dict[Weekday, list[tuple[str, str]]] = {}
        for iv in self.intervals:
            by_day.setdefault(iv.weekday, []).append((iv.opens_at, iv.closes_at))
        for day_windows in by_day.values():
            if _windows_overlap(day_windows):
                raise ValueError("opening-hours intervals on the same weekday must not overlap")

        by_date: dict[date, list[tuple[str, str]]] = {}
        for sh in self.special_hours:
            by_date.setdefault(sh.on_date, []).append((sh.opens_at, sh.closes_at))
        for date_windows in by_date.values():
            if _windows_overlap(date_windows):
                raise ValueError("special-hours intervals on the same date must not overlap")
        return self

    def intervals_for_weekday(self, weekday: Weekday) -> list[OpeningInterval]:
        """Intervals for ``weekday`` sorted by ``opens_at`` (empty when closed or unknown)."""
        if self.status is not OpeningHoursStatus.KNOWN:
            return []
        return sorted(
            (iv for iv in self.intervals if iv.weekday is weekday),
            key=lambda iv: iv.opens_at,
        )

    def closed_weekdays(self) -> list[Weekday]:
        """Weekdays the venue is closed, in Monday..Sunday order (empty when hours are unknown)."""
        if self.status is not OpeningHoursStatus.KNOWN:
            return []
        return [d for d in WEEKDAY_DISPLAY_ORDER if not self.intervals_for_weekday(d)]

    def closures_in_range(
        self, date_from: date, date_to: date
    ) -> list[tuple[date, HolidayClosure]]:
        """Concrete ``(day, closure)`` pairs applying inside ``[date_from, date_to]`` inclusive."""
        if date_to < date_from or not self.closures:
            return []
        hits: list[tuple[date, HolidayClosure]] = []
        span = (date_to - date_from).days + 1
        for offset in range(span):
            day = date_from + timedelta(days=offset)
            for closure in self.closures:
                if closure.applies_on(day):
                    hits.append((day, closure))
        return hits

    def special_hours_in_range(self, date_from: date, date_to: date) -> list[SpecialHours]:
        """Special-hours rows inside ``[date_from, date_to]`` inclusive, in date/time order."""
        if date_to < date_from or not self.special_hours:
            return []
        return sorted(
            (sh for sh in self.special_hours if date_from <= sh.on_date <= date_to),
            key=lambda sh: (sh.on_date, sh.opens_at),
        )

    def day_schedule(self, day: date) -> DayHours:
        """Evaluate one local calendar date against closures, special hours, and weekly hours."""
        weekday = Weekday.from_date(day)
        if self.status is not OpeningHoursStatus.KNOWN:
            return DayHours(day=day, weekday=weekday, known=False, closed=False)

        for closure in self.closures:
            if closure.applies_on(day):
                return DayHours(
                    day=day,
                    weekday=weekday,
                    known=True,
                    closed=True,
                    holiday_closure=True,
                    reason=closure.reason,
                )

        specials = sorted(
            (sh for sh in self.special_hours if sh.on_date == day),
            key=lambda sh: sh.opens_at,
        )
        if specials:
            reasons = [sh.reason for sh in specials if sh.reason]
            return DayHours(
                day=day,
                weekday=weekday,
                known=True,
                closed=False,
                windows=tuple((sh.opens_at, sh.closes_at) for sh in specials),
                special_hours=True,
                reason=reasons[0] if reasons else None,
            )

        day_intervals = self.intervals_for_weekday(weekday)
        if not day_intervals:
            return DayHours(day=day, weekday=weekday, known=True, closed=True)
        return DayHours(
            day=day,
            weekday=weekday,
            known=True,
            closed=False,
            windows=tuple((iv.opens_at, iv.closes_at) for iv in day_intervals),
        )

    def contains_slot(self, start_local: datetime, end_local: datetime) -> bool:
        """Whether ``[start_local, end_local]`` falls wholly inside open hours on the venue's own
        clock (including overnight ``23:59`` → ``00:00`` continuity, Go EC-003).

        Returns ``True`` when hours are not ``KNOWN`` (unknown hours never claim a day is closed).
        """
        if self.status is not OpeningHoursStatus.KNOWN or self.timezone is None:
            return True
        if end_local <= start_local:
            return False
        tz = ZoneInfo(self.timezone)
        start = start_local.astimezone(tz)
        end = end_local.astimezone(tz)
        spans: list[tuple[datetime, datetime]] = []
        first_day = start.date() - timedelta(days=1)
        last_day = end.date() + timedelta(days=1)
        for offset in range((last_day - first_day).days + 1):
            day = first_day + timedelta(days=offset)
            sched = self.day_schedule(day)
            if sched.closed:
                continue
            for opens_at, closes_at in sched.windows:
                oh, om = int(opens_at[:2]), int(opens_at[3:])
                ch, cm = int(closes_at[:2]), int(closes_at[3:])
                win_start = datetime(day.year, day.month, day.day, oh, om, tzinfo=tz)
                if (ch, cm) == (23, 59):
                    next_day = day + timedelta(days=1)
                    win_end = datetime(next_day.year, next_day.month, next_day.day, 0, 0, tzinfo=tz)
                else:
                    win_end = datetime(day.year, day.month, day.day, ch, cm, tzinfo=tz)
                spans.append((win_start, win_end))
        spans.sort(key=lambda pair: pair[0])
        merged: list[tuple[datetime, datetime]] = []
        for ws, we in spans:
            if merged and ws <= merged[-1][1]:
                if we > merged[-1][1]:
                    merged[-1] = (merged[-1][0], we)
            else:
                merged.append((ws, we))
        return any(ws <= start and end <= we for ws, we in merged)
