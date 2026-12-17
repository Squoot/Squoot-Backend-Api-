"""Real free times for the caller's service, near where they asked (`concierge-ask-first-booking`
FR-003, FR-004, FR-005, FR-011).

The search route's When filter keeps a venue when ANYONE there is free in the window, whatever
they do: a search hit is not a bookable time. Dev call 2026-12-01 (``9364835e``) named a venue as
"open tomorrow" on that evidence, then checked its services one by one and found nothing free.

:func:`find_openings` is the one bounded step that answers "who can do a haircut tomorrow around
midday near me": it searches the place, matches the caller's service on each venue's own menu,
and checks real availability for at most :data:`MAX_VENUES` venues and
:data:`MAX_SERVICES_PER_VENUE` services each, all at once. A venue is an opening only when a slot
for that service falls inside the asked window. With none, the nearest free times outside it (the
same day and the next) are the alternatives. The model cannot loop service by service: it gets
the whole answer from one call.

Built only on the ``BookingBackend`` protocol (search, pricing, availability), so the stub and the
real ``HttpBackend`` both serve it unchanged. Intent only: the caller's position arrives from the
tool wrapper, never from the model (Constitution P4).
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from datetime import time as wall_time
from zoneinfo import ZoneInfo

from concierge.tools.backend import BackendError, BookingBackend, _spoken_price, _spoken_time
from concierge.tools.contracts import Provider, SearchWindow, ServicePrice, Slot
from concierge.tools.principal import Principal

__all__ = [
    "AROUND_MINUTES",
    "MAX_SERVICES_PER_VENUE",
    "MAX_TIMES",
    "MAX_VENUES",
    "Alternative",
    "Openings",
    "ServiceOpening",
    "VenueOpening",
    "find_openings",
    "matching_services",
]

logger = logging.getLogger(__name__)

MAX_VENUES = 3
"""How many venues one call checks (A4): the search's first few, never more."""

MAX_SERVICES_PER_VENUE = 3
"""How many matching services one venue is checked for when the caller named a type (A4)."""

MAX_TIMES = 5
"""How many free times one venue's service offers: the ones nearest the asked time (FR-008)."""

AROUND_MINUTES = 60
"""A rough time is a window this many minutes either side of it (A2: "around midday" = ±1h)."""

MAX_ALTERNATIVES = 2
"""The nearest free times offered when the window has none (FR-011): one per day at most."""


@dataclass(frozen=True)
class ServiceOpening:
    """One service of one venue, with its real free times inside the window."""

    service: ServicePrice
    slots: list[Slot]
    standard: bool = False
    """Chosen for the caller as the standard (cheapest matching) service, because they delegated."""


@dataclass(frozen=True)
class VenueOpening:
    provider: Provider
    services: list[ServiceOpening]


@dataclass(frozen=True)
class Alternative:
    """A free time outside the window, nearest the asked time."""

    provider: Provider
    service: ServicePrice
    slot: Slot


@dataclass
class Openings:
    window: SearchWindow
    openings: list[VenueOpening] = field(default_factory=list)
    nearest: list[Alternative] = field(default_factory=list)
    checked: int = 0
    """How many venues were checked."""
    unmatched: int = 0
    """How many of them sell nothing matching the caller's service."""
    searched: list[Provider] | None = None
    """The last search as the backend answered it (a ``SearchResults`` when it reports what it
    searched): an empty one is read against coverage (golden round 5, FX-19 (2))."""


_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset({"a", "an", "the", "and", "for", "with", "of", "s", "service", "services"})


def _words(text: str) -> set[str]:
    folded = text.casefold().replace("'", "").replace("’", "")
    out = set()
    for token in _TOKEN.findall(folded):
        if token in _STOP:
            continue
        out.add(token[:-1] if len(token) > 3 and token.endswith("s") else token)
    return out


_CHILD = frozenset({"kid", "child", "children", "junior", "boy", "girl"})
"""A service for a child (as :func:`_words` folds it: "Kids", "Children's", "Boys"). Dev call
2026-12-02 (#287): "a haircut" was offered as Latrobe's Kids Cut, its cheapest cut."""


def matching_services(
    menu: list[ServicePrice],
    provider: Provider,
    what: str,
    service: str | None,
    said: str = "",
) -> list[ServicePrice]:
    """The venue's services that fit the caller's ask: the ones whose name shares most words with
    the ask first, then the ones for the caller's age group, then cheapest.

    A specific ``service`` the caller named wins: the menu entries whose name carries its words.
    Otherwise the search route's own match for this venue (``matching_services``), then the menu
    entries whose name carries a word of ``what``. A venue with nothing that fits gives nothing.
    A child's service ("Kids Cut") fits only when the caller's words (``said``, ``what`` and
    ``service``) ask for a child (#287).
    """
    by_name = {entry.service.casefold(): entry for entry in menu}
    if service and service.strip():
        wanted = _words(service)
        found = [e for e in menu if wanted and wanted <= _words(e.service)]
        if not found:
            found = [e for e in menu if wanted & _words(e.service)]
    else:
        found = [
            by_name[name.casefold()]
            for name in provider.matching_services
            if name.casefold() in by_name
        ]
        if not found:
            wanted = _words(what)
            found = [e for e in menu if wanted & _words(e.service)]
    asked = _words(" ".join((said, what, service or "")))
    for_child = bool(asked & _CHILD)

    def is_child(entry: ServicePrice) -> bool:
        return bool(_words(entry.service) & _CHILD)

    unique = [e for e in {e.service: e for e in found}.values() if for_child or not is_child(e)]
    return sorted(
        unique,
        key=lambda e: (
            -len(asked & _words(e.service)),
            is_child(e) != for_child,
            e.price_type != "free",
            e.price,
            e.service,
        ),
    )


def _center(window: SearchWindow) -> wall_time | None:
    if window.from_time is None or window.to_time is None:
        return None
    start = window.from_time.hour * 60 + window.from_time.minute
    end = window.to_time.hour * 60 + window.to_time.minute
    middle = (start + end) // 2
    return wall_time(middle // 60, middle % 60)


def _local(slot: Slot) -> datetime:
    return slot.start_at.astimezone(ZoneInfo(slot.timezone))


def _in_window(at: datetime, window: SearchWindow) -> bool:
    if at.date() != window.day:
        return False
    if window.from_time is None or window.to_time is None:
        return True
    return window.from_time <= at.time() <= window.to_time


def _gap(at: datetime, day: date, center: wall_time | None) -> float:
    """Minutes between ``at`` and the asked time on ``day`` (the day's start when none)."""
    anchor = datetime.combine(day, center or wall_time(0, 0), tzinfo=at.tzinfo)
    return abs((at - anchor).total_seconds()) / 60


def _nearest_times(slots: list[Slot], window: SearchWindow) -> list[Slot]:
    """At most :data:`MAX_TIMES` distinct start times, nearest the asked time, in time order."""
    center = _center(window)
    by_start: dict[datetime, Slot] = {}
    for slot in sorted(slots, key=lambda s: s.start_at):
        by_start.setdefault(slot.start_at, slot)
    nearest = sorted(by_start.values(), key=lambda s: _gap(_local(s), window.day, center))
    return sorted(nearest[:MAX_TIMES], key=lambda s: s.start_at)


async def _venue(
    principal: Principal,
    backend: BookingBackend,
    provider: Provider,
    window: SearchWindow,
    what: str,
    service: str | None,
    any_service: bool,
    said: str,
) -> tuple[list[ServiceOpening], list[Alternative], bool]:
    """One venue: its matching services' free times in the window, and its nearest outside it.
    The bool is whether anything on its menu matched. A venue that cannot be read is skipped."""
    try:
        menu = await backend.get_service_pricing(principal, provider.business_id)
    except BackendError as exc:
        logger.info("find_openings: a venue's menu was not read (%s)", type(exc).__name__)
        return [], [], False
    fits = matching_services(list(menu), provider, what, service, said)
    if not fits:
        return [], [], False
    chosen = fits[:1] if any_service or len(fits) == 1 else fits[:MAX_SERVICES_PER_VENUE]
    zone = ZoneInfo(provider.timezone)
    start = datetime.combine(window.day, wall_time(0, 0), tzinfo=zone)
    # The asked day and the next: the next is where "or 12:00 the day after" comes from (FR-011).
    end = datetime.combine(window.day + timedelta(days=1), wall_time(23, 59), tzinfo=zone)

    async def slots_for(entry: ServicePrice) -> list[Slot]:
        try:
            return list(
                await backend.get_availability(
                    principal,
                    provider.business_id,
                    entry.service,
                    None,
                    start,
                    end,
                    location_id=provider.location_id,
                )
            )
        except BackendError as exc:
            logger.info("find_openings: a service's times were not read (%s)", type(exc).__name__)
            return []

    answers = await asyncio.gather(*(slots_for(entry) for entry in chosen))
    services: list[ServiceOpening] = []
    outside: list[Alternative] = []
    for entry, slots in zip(chosen, answers, strict=True):
        inside = [slot for slot in slots if _in_window(_local(slot), window)]
        if inside:
            services.append(
                ServiceOpening(
                    service=entry,
                    slots=_nearest_times(inside, window),
                    standard=any_service,
                )
            )
        outside.extend(
            Alternative(provider, entry, slot)
            for slot in slots
            if not _in_window(_local(slot), window)
        )
    return services, outside, True


def _alternatives(outside: list[Alternative], window: SearchWindow) -> list[Alternative]:
    """The nearest free time on the asked day, then the nearest on the next (FR-011)."""
    center = _center(window)
    picks: list[Alternative] = []
    for day in (window.day, window.day + timedelta(days=1)):
        on_day = [a for a in outside if _local(a.slot).date() == day]
        if on_day:
            picks.append(
                min(on_day, key=lambda a: (_gap(_local(a.slot), day, center), a.slot.start_at))
            )
    return picks[:MAX_ALTERNATIVES]


async def find_openings(
    principal: Principal,
    backend: BookingBackend,
    *,
    what: str,
    window: SearchWindow,
    service: str | None = None,
    any_service: bool = False,
    near: tuple[float, float] | None = None,
    area: str | None = None,
    accuracy_m: float | None = None,
    caller_position: tuple[float, float] | None = None,
    country: str | None = None,
    said: str = "",
) -> Openings:
    """The real free times for ``what`` (and ``service``, when the caller named one) inside
    ``window``, at the first :data:`MAX_VENUES` venues a search of the place returns.

    The search is first asked with the window, so venues with someone free then come first. When
    it finds none, it is asked again without one: nobody is free in the window, and the same
    venues' nearest times are the alternatives. At most two searches, ``MAX_VENUES`` menu reads
    and ``MAX_VENUES * MAX_SERVICES_PER_VENUE`` availability reads, the reads all concurrent.

    ``any_service`` is the caller delegating the choice ("any haircut"): each venue is checked for
    its standard service only, the cheapest that matches (A1), never a menu. ``said`` is the
    caller's own words: a child's service is offered only when they ask for one (#287).
    """

    async def search(when: SearchWindow | None) -> list[Provider]:
        return await backend.search_providers(
            principal,
            "",
            what,
            near,
            None,
            area=area,
            accuracy_m=accuracy_m,
            caller_position=caller_position,
            window=when,
            country=country,
        )

    providers = await search(window)
    if not providers:
        providers = await search(None)
    venues = list(providers)[:MAX_VENUES]
    results = await asyncio.gather(
        *(_venue(principal, backend, p, window, what, service, any_service, said) for p in venues)
    )
    found = Openings(window=window, checked=len(venues), searched=providers)
    outside: list[Alternative] = []
    for provider, (services, alternatives, matched) in zip(venues, results, strict=True):
        if not matched:
            found.unmatched += 1
        if services:
            found.openings.append(VenueOpening(provider, services))
        outside.extend(alternatives)
    if not found.openings:
        found.nearest = _alternatives(outside, window)
    return found


# --- what the model reads -------------------------------------------------------------------

OFFER_ONE_TIME = "one_time"
OFFER_TIMES = "times"
OFFER_VENUES = "venues"
OFFER_SERVICES = "services"
OFFER_NONE = "none"


def offer_kind(found: Openings) -> str:
    """Which choice the openings put to the caller (FR-007..FR-011), and so which card, if any."""
    if not found.openings:
        return OFFER_NONE
    if len(found.openings) >= 2:
        return OFFER_VENUES
    [venue] = found.openings
    if len(venue.services) >= 2:
        return OFFER_SERVICES
    return OFFER_TIMES if len(venue.services[0].slots) >= 2 else OFFER_ONE_TIME


def spoken_price(entry: ServicePrice) -> str:
    """A service's price as it is to be said: "forty-five Australian dollars", "from …", "free"."""
    if entry.price_type == "free":
        return "free"
    said = _spoken_price(entry.price, entry.currency)
    return f"from {said}" if entry.price_type == "from" else said


def _for_price(entry: ServicePrice) -> str:
    """The price joined to a time with no comma: "for forty-five Australian dollars", "for free",
    "from forty-five Australian dollars"."""
    said = spoken_price(entry)
    return said if entry.price_type == "from" else f"for {said}"


def _when(slot: Slot) -> str:
    return _spoken_time(_local(slot))


def _list(items: list[str], last: str = "or") -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + f" {last} " + items[-1]


def _asked(window: SearchWindow, around: wall_time | None) -> str:
    """The asked window as said back: "around midday on Wednesday", "on Wednesday"."""
    day = window.day.strftime("%A")
    if around is not None:
        return f"around {_spoken_time(datetime.combine(window.day, around))} on {day}"
    if window.from_time is not None and window.to_time is not None:
        start = _spoken_time(datetime.combine(window.day, window.from_time))
        end = _spoken_time(datetime.combine(window.day, window.to_time))
        return f"between {start} and {end} on {day}"
    return f"on {day}"


def say_line(found: Openings, around: wall_time | None = None) -> str:
    """The one line the reply says (FR-007..FR-011): the options briefly, ending in one question.
    The card, when there is one, carries the same options."""
    kind = offer_kind(found)
    if kind == OFFER_NONE:
        asked = _asked(found.window, around)
        if not found.nearest:
            return f"Nothing is free for that {asked} or the day after. Another day, or somewhere else?"
        picks = []
        for alt in found.nearest:
            day = "" if _local(alt.slot).date() == found.window.day else " the day after"
            picks.append(f"{alt.provider.name} at {_when(alt.slot)}{day}")
        ask = "Either?" if len(picks) > 1 else "Would that suit?"
        return f"Nothing free {asked}. Closest is {', or '.join(picks)}. {ask}"
    # Each choice is "<name> at <time> for <price>", no comma inside it (golden BK-03, Q04): with
    # "<time>, <price>" three choices made one sentence of five commas, and a reply that kept that
    # shape but said a price as a bare number ("at 11am, 65,") read as a list.
    if kind == OFFER_VENUES:
        rows = []
        for venue in found.openings[:MAX_VENUES]:
            first = venue.services[0]
            rows.append(
                f"{venue.provider.name} at {_when(first.slots[0])} {_for_price(first.service)}"
            )
        return f"{_list(rows)}. Which one?"
    [venue] = found.openings
    if kind == OFFER_SERVICES:
        rows = [
            f"{s.service.service} at {_when(s.slots[0])} {_for_price(s.service)}"
            for s in venue.services
        ]
        return f"{venue.provider.name} has {_list(rows)}. Which one?"
    [only] = venue.services
    if kind == OFFER_TIMES:
        center = _center(found.window)
        nearest = sorted(only.slots, key=lambda s: _gap(_local(s), found.window.day, center))[:3]
        times = [_when(s) for s in sorted(nearest, key=lambda s: s.start_at)]
        return (
            f"{venue.provider.name} has {only.service.service} at {_list(times)}, "
            f"{spoken_price(only.service)}. Which time?"
        )
    return (
        f"{venue.provider.name}, {only.service.service} at {_when(only.slots[0])}, "
        f"{spoken_price(only.service)}. Book it?"
    )


def _slot_record(slot: Slot) -> dict:
    """One slot as the hold takes it: ``start_at``, ``staff_id`` and ``staff_name`` pass to
    ``hold_create_booking`` unchanged (#283). The real ``staff_name`` is here; the tool masks it
    before the model sees it (FR-021d), as every unselected name is."""
    return {
        "start_at": slot.start_at.isoformat(),
        "when": _when(slot),
        "staff_id": slot.staff_id,
        "staff_name": slot.staff_name,
    }


def as_records(found: Openings, around: wall_time | None = None) -> dict:
    """The result as plain records with the backend's real ids; the tool substitutes handles."""
    openings = []
    for venue in found.openings:
        p = venue.provider
        openings.append(
            {
                "business_id": p.business_id,
                "location_id": p.location_id,
                "name": p.name,
                "area": p.area,
                "distance_km": p.distance_km,
                "rating": p.rating,
                "timezone": p.timezone,
                **({"logo_url": p.logo_url} if p.logo_url else {}),
                "services": [
                    {
                        "service": s.service.service,
                        "duration_minutes": s.service.duration_minutes,
                        "price": s.service.price,
                        "currency": s.service.currency,
                        "price_type": s.service.price_type,
                        "standard_for_caller": s.standard,
                        "slots": [_slot_record(slot) for slot in s.slots],
                    }
                    for s in venue.services
                ],
            }
        )
    nearest = [
        {
            "business_id": alt.provider.business_id,
            "location_id": alt.provider.location_id,
            "name": alt.provider.name,
            "timezone": alt.provider.timezone,
            "service": alt.service.service,
            "duration_minutes": alt.service.duration_minutes,
            "price": alt.service.price,
            "currency": alt.service.currency,
            "price_type": alt.service.price_type,
            "standard_for_caller": False,
            **_slot_record(alt.slot),
        }
        for alt in found.nearest
    ]
    return {
        "offer": offer_kind(found),
        "say": say_line(found, around),
        "asked": _asked(found.window, around),
        "venues_checked": found.checked,
        "openings": openings,
        "nearest": nearest,
    }
