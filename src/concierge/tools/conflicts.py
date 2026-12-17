"""Schedule clashes: does a proposed time overlap something the caller already has (FR-032..036).

Pure logic plus the refusal that reports one. Intervals are half-open ``[start, end)`` and compared
as instants (UTC), so a booking that ends at 10:00 does not clash with one that starts at 10:00
(EC-001) and two zones never compare wall-clock readings (EC-002). Only active bookings count:
pending, confirmed and in progress (FR-036, EC-003).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from concierge.tools.backend import (
    BackendError,
    _readback_time,
    _spoken_date,
    _spoken_number,
    _spoken_time,
)
from concierge.tools.contracts import (
    TRAVEL_WARNING_CODES,
    BookingStatus,
    ClashKind,
    ClashNote,
    ScheduleCheck,
    ScheduleClash,
    ScheduledVisit,
    ScheduleLocation,
    ScheduleNeighbour,
    TravelEstimate,
)

# UNKNOWN fails safe: a booking whose state cannot be read may well be live, so it is never the
# reason a double booking goes unmentioned.
ACTIVE_STATUSES = frozenset(
    {
        BookingStatus.UNKNOWN,
        BookingStatus.PENDING,
        BookingStatus.CONFIRMED,
        BookingStatus.IN_PROGRESS,
        BookingStatus.PAYMENT_PENDING,
    }
)


class ScheduleConflict(BackendError):
    """A proposed time overlaps an active booking the caller already has.

    The message is written for the model and carries no identifier (INV-003): it names the clashing
    booking's service, business and spoken time, and offers the three ways out. ``clash`` is the
    same booking as its card shows it (:func:`booking_note`), when the proposal path built one.
    """

    def __init__(self, *args: object, clash: ClashNote | None = None, code: str | None = None):
        super().__init__(*args, code=code)
        self.clash = clash


class ScheduleCheckFailed(BackendError):
    """The caller's schedule could not be READ (timeout, unreachable, a 5xx or 4xx status, a bad
    body).

    Distinct from any other ``BackendError`` raised by ``check_schedule``: those refuse the
    REQUEST itself (an unknown service, an ambiguous location, a service gone from that location)
    or THIS CALLER (a 401/403 with a code the contract names, such as an Incomplete account's
    ``profile_incomplete``, FR-031), and the model must hear them by name (FR-006). This one means nothing was learned about the caller's day, so the capability
    says only that it could not be checked and proposes nothing (FR-037).
    """


class _Timed(Protocol):
    """What a clash needs of an item: a visit from the schedule check, or one of the caller's
    bookings."""

    @property
    def start_at(self) -> datetime: ...
    @property
    def end_at(self) -> datetime: ...
    @property
    def status(self) -> BookingStatus: ...


def _identity(item: Any) -> str:
    """The key an item is deduplicated by: a visit's ``id`` or a booking's ``booking_ref``."""
    value = getattr(item, "id", None) or getattr(item, "booking_ref", None)
    return str(value) if value is not None else str(id(item))


def _overlaps(a_start: datetime, a_end: datetime, b_start: datetime, b_end: datetime) -> bool:
    a_start, a_end = a_start.astimezone(UTC), a_end.astimezone(UTC)
    b_start, b_end = b_start.astimezone(UTC), b_end.astimezone(UTC)
    return a_start < b_end and b_start < a_end


def overlapping[T: _Timed](
    items: Iterable[T], start: datetime, end: datetime, exclude: str | None = None
) -> list[T]:
    """The active items overlapping ``[start, end)``, skipping ``exclude`` and any repeat of one."""
    seen: set[str] = set()
    found: list[T] = []
    for item in items:
        key = _identity(item)
        if key == exclude or key in seen:
            continue
        if item.status not in ACTIVE_STATUSES:
            continue
        if _overlaps(start, end, item.start_at, item.end_at):
            seen.add(key)
            found.append(item)
    return found


def overlapping_pairs[T: _Timed](items: Sequence[T]) -> list[tuple[T, T]]:
    """Every pair of active items that overlap each other, each pair once, in input order."""
    active: list[T] = []
    seen: set[str] = set()
    for item in items:
        key = _identity(item)
        if key in seen or item.status not in ACTIVE_STATUSES:
            continue
        seen.add(key)
        active.append(item)
    pairs: list[tuple[T, T]] = []
    for i, first in enumerate(active):
        for second in active[i + 1 :]:
            if _overlaps(
                first.start_at,
                first.end_at,
                second.start_at,
                second.end_at,
            ):
                pairs.append((first, second))
    return pairs


def clash_message(visit: ScheduledVisit, *, now: datetime) -> str:
    """The refusal text for a clash with ``visit``, spoken in that booking's own location zone:
    its date as :func:`spoken_span` says it (the month, and the year only when it is not ``now``'s
    there), then the start time."""
    start = visit.start_at.astimezone(ZoneInfo(visit.location.timezone))
    when = f"{_spoken_date(start, now=now)} at {_spoken_time(start)}"
    service = visit.services[0].name if visit.services else "appointment"
    return (
        f"Nothing was proposed: that time clashes with a booking the caller already has, "
        f"a {service} at {visit.business.name} on {when}. "
        "Tell them, and offer the three ways forward: choose another time for this booking, "
        "move the existing booking, or cancel the existing booking."
    )


def zone_place(zone: str) -> str:
    """A zone as a person names it: its last segment ("Australia/Brisbane" -> "Brisbane")."""
    return zone.rsplit("/", 1)[-1].replace("_", " ")


def usable_zone(zone: str | None) -> str | None:
    """``zone`` when it is a real IANA name, else ``None``."""
    if not zone or not zone.strip():
        return None
    try:
        ZoneInfo(zone.strip())
    except (ZoneInfoNotFoundError, ValueError):
        return None
    return zone.strip()


def same_clock(moments: Iterable[datetime], one: ZoneInfo, other: ZoneInfo) -> bool:
    """Whether every one of ``moments`` reads the same wall-clock time on both zones."""
    return all(
        m.astimezone(one).replace(tzinfo=None) == m.astimezone(other).replace(tzinfo=None)
        for m in moments
    )


def spoken_span(
    start: datetime, end: datetime, zone: str, *, now: datetime, caller_zone: str | None = None
) -> str:
    """A booking's time as a person says it. Words, never a digit clock or a zone id; the year is
    said only when it is not ``now``'s year on that same clock (:func:`_spoken_date`); ``now``
    comes from the capability, as this module reads no clock.

    With no ``caller_zone`` (or one reading the same clock as the booking's), it is said on the
    booking's own location clock, naming it: "Monday the twentieth of July, from quarter to twelve
    in the morning until half past twelve in the afternoon, Brisbane time".

    With a ``caller_zone`` on a different clock, it is said on the CALLER's clock first and then
    on the location's (docs/timezone-system-proposal.md, rule 6): "Tuesday the seventeenth of
    November, from four in the morning until five in the morning your time, which is Monday the
    sixteenth of November, from six in the evening until seven in the evening London time". The
    location's date is repeated only when it is a different day there.

    The month was missing until 2026-10-09: "Monday the twentieth" names no particular day once
    the clash is weeks away.
    """
    tz = ZoneInfo(zone)
    there_start, there_end = start.astimezone(tz), end.astimezone(tz)
    there_day = _spoken_date(there_start, now=now)
    there = f"from {_spoken_time(there_start)} until {_spoken_time(there_end)}"
    place = zone_place(zone)
    here_zone = usable_zone(caller_zone)
    if here_zone is None or same_clock((start, end), tz, ZoneInfo(here_zone)):
        return f"{there_day}, {there}, {place} time"
    here_tz = ZoneInfo(here_zone)
    here_start, here_end = start.astimezone(here_tz), end.astimezone(here_tz)
    here_day = _spoken_date(here_start, now=now)
    here = f"from {_spoken_time(here_start)} until {_spoken_time(here_end)}"
    if there_start.date() != here_start.date():
        there = f"{there_day}, {there}"
    return f"{here_day}, {here} your time, which is {there} {place} time"


# --- Travel between neighbours (FR-038, FR-039, FR-050) ----------------------------------------
# One pure derivation shared by the stub's schedule check and, later, the HTTP client (which must
# recompute neighbours after excluding a moved appointment, as Go's request has no exclude field).
# It mirrors Go's ``schedulecheck.go``: straight line x 1.3, walking 5 km/h, driving 30 km/h, each
# rounded UP to whole minutes, and a 15 minute margin on top of the travel.

_EARTH_RADIUS_KM = 6371.0
_ROUTE_FACTOR = 1.3
_WALKING_KMH = 5.0
_DRIVING_KMH = 30.0
DEFAULT_TRAVEL_MARGIN_MINUTES = 15


def _straight_line_km(a: ScheduleLocation, b: ScheduleLocation) -> float | None:
    if a.latitude is None or a.longitude is None or b.latitude is None or b.longitude is None:
        return None
    lat_a, lat_b = math.radians(a.latitude), math.radians(b.latitude)
    d_lat = lat_b - lat_a
    d_lon = math.radians(b.longitude - a.longitude)
    h = math.sin(d_lat / 2) ** 2 + math.cos(lat_a) * math.cos(lat_b) * math.sin(d_lon / 2) ** 2
    return 2 * _EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(h)))


def travel_estimate(a: ScheduleLocation, b: ScheduleLocation) -> tuple[int | None, int | None]:
    """Whole minutes ``(walking, driving)`` between two places, or ``(None, None)`` if unknown.

    Unknown means a place lacks coordinates; it is never reported as zero.
    """
    straight = _straight_line_km(a, b)
    if straight is None:
        return None, None
    route_km = straight * _ROUTE_FACTOR
    # Rounded before the ceiling so float noise on an exact value cannot add a minute.
    return (
        math.ceil(round(route_km / _WALKING_KMH * 60, 9)),
        math.ceil(round(route_km / _DRIVING_KMH * 60, 9)),
    )


def _leg(travel: int | None, gap: int, margin: int) -> TravelEstimate:
    if travel is None:
        return TravelEstimate(travel_minutes=None, shortfall_minutes=None)
    return TravelEstimate(travel_minutes=travel, shortfall_minutes=max(0, travel + margin - gap))


def _neighbour(
    visit: ScheduledVisit, gap: int, slot_location: ScheduleLocation | None, margin: int
) -> ScheduleNeighbour:
    if slot_location is not None and visit.location.id == slot_location.id:
        # Same place: nothing to travel and no margin to leave.
        return ScheduleNeighbour(
            appointment_id=visit.id,
            gap_minutes=gap,
            same_location=True,
            walking=TravelEstimate(travel_minutes=0, shortfall_minutes=0),
            driving=TravelEstimate(travel_minutes=0, shortfall_minutes=0),
        )
    walking: int | None = None
    driving: int | None = None
    if slot_location is not None:
        walking, driving = travel_estimate(visit.location, slot_location)
    return ScheduleNeighbour(
        appointment_id=visit.id,
        gap_minutes=gap,
        same_location=False,
        walking=_leg(walking, gap, margin),
        driving=_leg(driving, gap, margin),
    )


def derive_neighbours(
    day: Iterable[ScheduledVisit],
    slot_start: datetime,
    slot_end: datetime,
    slot_location: ScheduleLocation | None,
    *,
    margin: int = DEFAULT_TRAVEL_MARGIN_MINUTES,
    exclude: str | None = None,
) -> tuple[ScheduleNeighbour | None, ScheduleNeighbour | None]:
    """The active visits immediately before and after a slot, with travel fit to each.

    Previous is the nearest active visit ending at or before ``slot_start``; next is the nearest
    starting at or after ``slot_end``. A visit overlapping the slot is a clash, not a neighbour, and
    ``exclude`` (the appointment being moved) is never either.
    """
    start, end = slot_start.astimezone(UTC), slot_end.astimezone(UTC)
    previous: ScheduledVisit | None = None
    following: ScheduledVisit | None = None
    for visit in day:
        if visit.id == exclude or visit.status not in ACTIVE_STATUSES:
            continue
        if visit.end_at.astimezone(UTC) <= start:
            if previous is None or visit.end_at > previous.end_at:
                previous = visit
        elif visit.start_at.astimezone(UTC) >= end and (
            following is None or visit.start_at < following.start_at
        ):
            following = visit
    before = (
        _neighbour(
            previous,
            int((start - previous.end_at.astimezone(UTC)).total_seconds() // 60),
            slot_location,
            margin,
        )
        if previous is not None
        else None
    )
    after = (
        _neighbour(
            following,
            int((following.start_at.astimezone(UTC) - end).total_seconds() // 60),
            slot_location,
            margin,
        )
        if following is not None
        else None
    )
    return before, after


_IMPLAUSIBLE_DRIVE_MINUTES = 120
"""A drive estimate above this is never mentioned: that neighbour earns no warning at all.

A cap on the figure itself, rather than a different-country or different-zone test, because the
figure is what would be wrong to say. The estimate is a city rule of thumb (straight line x 1.3 at
30 km/h, mirroring Go), so past two hours it describes a 60 km+ trip it does not model, and on
2026-10-09 it put Brisbane to London at "about 42969 minutes". A zone test would also hide a true,
short drive across a zone or border line, and a schedule location carries no country to test.
Silence rather than "too far away to get there in time": two bookings that far apart are the
caller's own plan, and the caller asked about this booking, not that one (user decision,
2026-10-09)."""


def _spoken_duration(minutes: int, *, about: bool = False) -> str:
    """A span as a person says it: "forty minutes", "an hour and a half", "about eight and a half
    hours" — in words, like every other spoken figure here (``backend._spoken_number``).

    Exact under an hour; to five minutes up to three hours, naming quarter hours; to the half hour
    beyond, and then always "about": nobody says "eight hours and thirty-two minutes". ``about``
    also leads anything else rounded, and anything the caller marks as an estimate.
    """
    if minutes <= 0:
        return "no time"
    if minutes >= 24 * 60:
        return "more than a day"
    if minutes < 60:
        spoken = f"{_spoken_number(minutes)} minute{'' if minutes == 1 else 's'}"
        return f"about {spoken}" if about else spoken
    if minutes >= 180:
        hours, rest = divmod((minutes + 15) // 30 * 30, 60)
        return f"about {_spoken_number(hours)}{' and a half' if rest else ''} hours"
    rounded = (minutes + 2) // 5 * 5
    hours, rest = divmod(rounded, 60)
    if hours == 1:
        whole = "an hour"
        fractions = {15: "an hour and a quarter", 30: "an hour and a half"}
        fractions[45] = "an hour and three quarters"
    else:
        whole = f"{_spoken_number(hours)} hours"
        fractions = {
            15: f"{_spoken_number(hours)} and a quarter hours",
            30: f"{_spoken_number(hours)} and a half hours",
            45: f"{_spoken_number(hours)} and three-quarter hours",
        }
    spoken = (
        whole if rest == 0 else fractions.get(rest, f"{whole} and {_spoken_number(rest)} minutes")
    )
    return f"about {spoken}" if about or rounded != minutes else spoken


def _go_travel_warning(check: ScheduleCheck) -> tuple[str, ScheduleNeighbour] | None:
    """Go's own sentence for the worse neighbour whose drive does not fit, or ``None``.

    Since #1531 Go sends a ``code`` and ``message`` per neighbour instead of the minutes this side
    used to work from, so without this a tight or too-far trip was never mentioned.
    """
    rank = {"tight": 1, "too_far": 2}
    worst: tuple[int, str, ScheduleNeighbour] | None = None
    for neighbour in (check.previous, check.next):
        if neighbour is None or neighbour.code not in TRAVEL_WARNING_CODES:
            continue
        message = neighbour.message.strip()
        if message and (worst is None or rank[neighbour.code] > worst[0]):
            worst = (rank[neighbour.code], message, neighbour)
    if worst is None:
        return None
    return f"Heads up: {worst[1][0].lower()}{worst[1][1:]}", worst[2]


def travel_warning(check: ScheduleCheck) -> str | None:
    """One sentence for a driving shortfall to an adjacent booking, or ``None`` (FR-038, FR-039).
    See :func:`_travel`."""
    found = _travel(check)
    return found[0] if found is not None else None


def _travel(check: ScheduleCheck) -> tuple[str, ScheduleNeighbour] | None:
    """The travel sentence and the neighbour it is about, or ``None`` (FR-038, FR-039).

    Silent when the drive is unknown (no coordinates), fits, or is past
    :data:`_IMPLAUSIBLE_DRIVE_MINUTES`. Names the adjacent booking by its business, never by id
    (INV-003), and the gap and the drive in spoken words: "Heads up: ten minutes after Valley
    Dental, about eleven minutes away." With a shortfall on both sides, the worse one is spoken; an
    implausible side is skipped, so it never hides a plausible one.

    Until 2026-10-09 the figures were raw minutes ("510 minutes ... about 42969 minutes"), spoken
    ahead of the booking question on a live call.
    """
    said = _go_travel_warning(check)
    if said is not None:
        return said
    found = _shortfall(check)
    if found is None:
        return None
    side, neighbour, drive, visit = found
    # "after": this slot follows the other booking, so the caller drives from it; "before": to it.
    # At most 12 words for a two-word venue: with the readback it was 51 (golden CL-06, 2026-12-11).
    gap = neighbour.gap_minutes or 0
    when = f"{'right' if gap <= 0 else _spoken_duration(gap)} {side}"
    return (
        f"Heads up: {when} {visit.business.name}, {_spoken_duration(drive, about=True)} away.",
        neighbour,
    )


def _shortfall(
    check: ScheduleCheck,
) -> tuple[str, ScheduleNeighbour, int, ScheduledVisit] | None:
    """The neighbour whose drive does not fit, worse side first, from this side's own figures:
    ("after" or "before", the neighbour, the drive in minutes, its booking), or ``None``."""
    worst: tuple[int, str, ScheduleNeighbour, int] | None = None
    for side, neighbour in (("after", check.previous), ("before", check.next)):
        if neighbour is None or neighbour.driving is None or neighbour.gap_minutes is None:
            continue
        drive = neighbour.driving.travel_minutes
        shortfall = neighbour.driving.shortfall_minutes
        if drive is None or shortfall is None or shortfall <= 0:
            continue
        if drive > _IMPLAUSIBLE_DRIVE_MINUTES:
            continue
        if worst is None or shortfall > worst[0]:
            worst = (shortfall, side, neighbour, drive)
    if worst is None:
        return None
    _, side, neighbour, drive = worst
    visit = next((v for v in check.day if v.id == neighbour.appointment_id), None)
    if visit is None:
        return None
    return side, neighbour, drive, visit


def _clock_said(moment: datetime) -> str:
    """ "2:45 pm", "3 pm": a clock the model can repeat as it is, or say in words."""
    hour = moment.hour % 12 or 12
    meridiem = "am" if moment.hour < 12 else "pm"
    return f"{hour} {meridiem}" if moment.minute == 0 else f"{hour}:{moment.minute:02d} {meridiem}"


def schedule_note(check: ScheduleCheck) -> str | None:
    """``check_schedule_conflicts``' note on a time that clashes with nothing: the drive to or
    from the booking next to it that does not fit, or ``None`` (FR-038, FR-039).

    Unlike the readback's sentence (:func:`travel_warning`, kept to 12 words), it says the time
    the other booking ends (or starts) in the slot's own zone (golden CL-06, round 4: told only
    "fifteen minutes after Valley Dental", the agent said "your dental ends at 2:45", a time no
    tool result held): "Heads up: Valley Dental ends at 2:45 pm, about twenty minutes away;
    fifteen minutes to get there." Go's own sentence, when it sends one, is said as it is."""
    said = _go_travel_warning(check)
    if said is not None:
        return said[0]
    found = _shortfall(check)
    if found is None:
        return None
    side, neighbour, drive, visit = found
    zone = usable_zone(check.slot.timezone)
    local = ZoneInfo(zone) if zone else UTC
    gap = neighbour.gap_minutes or 0
    room = "no time" if gap <= 0 else _spoken_duration(gap)
    if side == "after":
        edge = f"ends at {_clock_said(visit.end_at.astimezone(local))}"
    else:
        edge = f"starts at {_clock_said(visit.start_at.astimezone(local))}"
    return (
        f"Heads up: {visit.business.name} {edge}, {_spoken_duration(drive, about=True)} away; "
        f"{room} to get there."
    )


# --- Clash notes: what a readback says of a clash, and what its card shows ----------------------
# Owner decision 2026-12-12 (golden CL-05): a clash is shown as a card and spoken once per call.
# Each note is built here from the check already read (no second request) and carries its own
# spoken sentence, so the gate can leave a clash already said out of a later readback.

# Go's ``eventOverlapMessage``: 'This time overlaps your event "Dinner", 19:00–21:00.', or
# '... your all-day event "Dinner".'. An older form named the event bare, with "to" between the
# times. The times are on the slot's clock.
_EVENT_SENTENCE = re.compile(
    r"^This time overlaps (?:your )?(?P<all_day>all-day )?(?:event )?(?P<title>.+?)"
    r"(?:, (?P<start>\d{1,2}:\d{2})\s*(?:–|-|to)\s*(?P<end>\d{1,2}:\d{2}))?\.$"
)
# A 24-hour clock in Go's free text ("which ends at 14:45"); never a time with seconds.
_CLOCK = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b(?!:\d)")


def _title(text: str) -> str:
    return " ".join(text.split()).strip().strip('"').strip()


def _on_day(day: datetime, clock: str) -> datetime:
    hour, minute = clock.split(":")
    return day.replace(hour=int(hour), minute=int(minute), second=0, microsecond=0)


def spoken_clocks(text: str, day: datetime) -> str:
    """``text`` with every 24-hour clock in it said in words, on ``day`` (a local datetime)."""
    return _CLOCK.sub(lambda m: _readback_time(_on_day(day, m.group(0))), text)


def _key(kind: ClashKind, title: str, *parts: object) -> str:
    return "|".join([kind.value, title.casefold(), *(str(p) for p in parts)])


def event_note(
    clash: ScheduleClash, zone: str, slot_start: datetime, slot_end: datetime, *, unnamed: str
) -> ClashNote:
    """A busy calendar event over the slot (``calendar_event_overlap``) as a :class:`ClashNote`.

    Go's sentence is read for the event's title and its times on the slot's clock, and said again
    compactly, its start in words: 'Overlaps "Team standup" at three.' (five words for a two-word
    title: a full range, "three to quarter past three", took the CL-05 and CL-08 readbacks to 34
    words, over Q01's 30). The card carries the start and the end. An all-day event is 'Overlaps
    "Holiday", all day.'. A sentence that is not Go's form is passed on with any clock in it said in
    words; one with no words at all is ``unnamed``. The item's id never leaves here (INV-003): the
    key is the title and the time.
    """
    tz = ZoneInfo(zone)
    start, end = slot_start.astimezone(tz), slot_end.astimezone(tz)
    message = clash.message.strip()
    match = _EVENT_SENTENCE.match(message) if message else None

    def note(sentence: str, key: str, **facts: Any) -> ClashNote:
        return ClashNote(
            kind=ClashKind.CALENDAR_EVENT,
            timezone=zone,
            slot_start_at=slot_start,
            slot_end_at=slot_end,
            sentence=sentence,
            key=key,
            **facts,
        )

    if match is None or not _title(match["title"]):
        sentence = spoken_clocks(message, start) if message else unnamed
        anonymous = hashlib.sha256((clash.calendar_item_id or "").encode()).hexdigest()[:12]
        return note(sentence, _key(ClashKind.CALENDAR_EVENT, "", anonymous, sentence.casefold()))
    title = _title(match["title"])
    if match["all_day"] or not match["start"]:
        return note(
            f'Overlaps "{title}", all day.',
            _key(ClashKind.CALENDAR_EVENT, title, "all-day", start.date().isoformat()),
            title=title,
            all_day=True,
        )
    event_start, event_end = _on_day(start, match["start"]), _on_day(start, match["end"])
    if event_end <= event_start:  # it runs over midnight
        if event_start >= end:
            event_start -= timedelta(days=1)  # from the evening before into the slot's day
        else:
            event_end += timedelta(days=1)
    return note(
        f'Overlaps "{title}" at {_readback_time(event_start)}.',
        _key(
            ClashKind.CALENDAR_EVENT,
            title,
            f"{event_start:%Y-%m-%dT%H:%M}",
            f"{event_end:%Y-%m-%dT%H:%M}",
        ),
        title=title,
        start_at=event_start,
        end_at=event_end,
    )


def _visit_title(visit: ScheduledVisit) -> str:
    service = visit.services[0].name if visit.services else "appointment"
    return f"{service} at {visit.business.name}"


def booking_note(
    visit: ScheduledVisit, zone: str, slot_start: datetime, slot_end: datetime
) -> ClashNote:
    """One of the caller's own bookings over the slot (refused in code, FR-032), for its card.
    No sentence: the refusal is the model's to say."""
    title = _visit_title(visit)
    return ClashNote(
        kind=ClashKind.BOOKING,
        title=title,
        start_at=visit.start_at,
        end_at=visit.end_at,
        timezone=zone,
        slot_start_at=slot_start,
        slot_end_at=slot_end,
        key=_key(ClashKind.BOOKING, title, visit.start_at.astimezone(UTC).isoformat()),
    )


def travel_note(check: ScheduleCheck, slot_start: datetime, slot_end: datetime) -> ClashNote | None:
    """The drive to or from the booking next to the slot that does not fit (FR-038, FR-039), as
    a :class:`ClashNote`, or ``None``. Its sentence is :func:`travel_warning`'s, with any clock in
    Go's text said in words ("which ends at quarter to three"). The neighbour is named by its
    service and venue, never its id."""
    found = _travel(check)
    if found is None:
        return None
    zone = check.slot.timezone
    sentence, neighbour = found
    sentence = spoken_clocks(sentence, slot_start.astimezone(ZoneInfo(zone)))
    visit = next((v for v in check.day if v.id == neighbour.appointment_id), None)
    if visit is None:
        return ClashNote(
            kind=ClashKind.TRAVEL_GAP,
            timezone=zone,
            slot_start_at=slot_start,
            slot_end_at=slot_end,
            sentence=sentence,
            key=_key(ClashKind.TRAVEL_GAP, "", sentence.casefold()),
        )
    title = _visit_title(visit)
    return ClashNote(
        kind=ClashKind.TRAVEL_GAP,
        title=title,
        start_at=visit.start_at,
        end_at=visit.end_at,
        timezone=zone,
        slot_start_at=slot_start,
        slot_end_at=slot_end,
        sentence=sentence,
        key=_key(ClashKind.TRAVEL_GAP, title, visit.start_at.astimezone(UTC).isoformat()),
    )
