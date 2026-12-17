"""The four Squoot cards as A2UI 1.0 messages for ``squoot.concierge.v1`` (FR-010–FR-013).

Pure builders: each takes what a tool result or the gate already holds and returns the messages
of one card (a ``createSurface`` with its components inline, so the card is complete the moment it
lands, iOS FR-002). They never check the catalog themselves; the caller passes their output through
:func:`concierge.agent_ui.catalog.checked` before it leaves (FR-002).

What the cards carry, and what they never carry:

- **VenueList** rows carry the venue's own business id (a UUID), resolved from the conversation's
  handle by the caller, so the app can open its profile (FR-010). A row whose id is not a UUID is
  sent without one (the row draws, untappable) rather than with a handle the app cannot open.
- **SlotPicker** carries the professional, the venue, the service (when known) and the free times
  as the model read them. A time's id and the Hold action's context are the conversation's
  handles, never real ids: a tap comes back to the model as words (FR-022), and handles are what
  the model's hold tools take. The Hold context names the service and the venue's handle, so the
  tap is a whole choice.
- **ConfirmBooking** and **BookingSummary** carry the hold id only (INV-002): the app reads the
  venue, service, time and price from the backend, never from words the model wrote.
- **The clash card** (owner decision 2026-12-12, golden CL-05) is a schedule clash a proposal met,
  built from the catalog's building blocks (the catalog has no clash component): what it is with,
  the clashing item's title and time, and the proposed slot, as text, and the same facts as data
  (``updateDataModel``, ``/clash``) for an app that draws its own. Built in code from the schedule
  check, never from the model's words; it carries no id.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from collections.abc import Mapping
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from concierge.agent_ui import (
    APPROVAL_COMPONENT_ID,
    CATALOG_ID,
    CONFIRM_COMPONENT_ID,
    PAYMENT_METHOD_APP_CHOOSES,
    PROTOCOL_VERSION,
    approval_surface_id,
    booking_surface_id,
    confirm_surface_id,
)

__all__ = [
    "HOLD_ACTIONS",
    "HOLD_SLOT_ACTION_NAME",
    "MAX_ROWS",
    "MAX_SERVICE_CHOICES",
    "MAX_SLOT_PICKERS",
    "PICK_SERVICE_ACTION_NAME",
    "approval_request",
    "booking_summary",
    "clash_card",
    "clash_surface_id",
    "confirm_card",
    "new_surface_id",
    "opening_cards",
    "providers_of",
    "service_menu",
    "slot_pickers",
    "venue_list",
]

MAX_ROWS = 20
"""The catalog's ``maxItems`` for venues and for slots."""

MAX_SLOT_PICKERS = 3
"""SlotPicker cards for one availability result: one per professional, the first three."""

HOLD_SLOT_ACTION_NAME = "hold_slot"
"""SlotPicker's Hold: an ordinary action (FR-011), never the gate."""

PICK_SERVICE_ACTION_NAME = "pick_service"
"""A service menu's button: an ordinary action (FR-030), never the gate. Its context carries the
venue's handle (``business_id``) and the service's name as the model read it, so the tap comes
back as the caller's pick (FR-032)."""

MAX_SERVICE_CHOICES = 8
"""Buttons on one service menu. A longer menu is cut: the card is a choice, not the whole list."""

HOLD_ACTIONS = frozenset({"create", "reschedule", "cancel", "join_waitlist"})
"""ConfirmBooking's ``holdAction`` values (the catalog's enum, = ``HoldAction``)."""


def new_surface_id(kind: str) -> str:
    """A surface id never used before in the conversation, for a card not tied to a hold
    (FR-015)."""
    return f"{kind}-{uuid.uuid4().hex[:16]}"


def _surface(surface_id: str, components: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "version": PROTOCOL_VERSION,
            "createSurface": {
                "surfaceId": surface_id,
                "catalogId": CATALOG_ID,
                "components": components,
            },
        }
    ]


def confirm_card(hold_id: str, hold_action: str) -> list[dict[str, Any]]:
    """The armed hold's confirm card (FR-012): ``holdId`` and ``holdAction`` only, on the hold's own
    surface, as the surface's root, so the Book tap names both (FR-020, A1)."""
    return _surface(
        confirm_surface_id(hold_id),
        [
            {
                "id": CONFIRM_COMPONENT_ID,
                "component": "ConfirmBooking",
                "holdId": hold_id,
                "holdAction": hold_action,
            }
        ],
    )


def approval_request(facts: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The approval request for a held booking (voice-gateway-relay-only FR-033, FR-035).

    ``facts`` is :func:`concierge.tools.prepaid.approval_facts`: the hold, what it does, the
    service, the time, the venue and what is due, as the hold itself carried them. The card is
    self-contained, because the gateway relays it unchanged and the app raises the approval on
    arrival, with no tap (FR-036). It names the hold the report will name, and carries NO card
    number, PIN, token or biometric field, and no field for one (INV-004).

    A booking that is paid in the app brings the payment card with it (FR-035): the amount due
    when the backend's quote gave one, and the method as ``app_chooses``, because the brain never
    knows which one the app has selected (the app shows it, FR-037).
    """
    hold_id = str(facts["hold_id"])
    component: dict[str, Any] = {
        "id": APPROVAL_COMPONENT_ID,
        "component": "ApprovalRequest",
        "holdId": hold_id,
        "holdAction": str(facts["action"]),
        "payment": str(facts["payment"]),
    }
    for field, key in (
        ("service", "service"),
        ("venueName", "venue"),
        ("startAt", "start_at"),
        ("timeZone", "time_zone"),
    ):
        if _text(facts.get(key)):
            component[field] = facts[key]
    amount = facts.get("amount_due")
    if isinstance(amount, Mapping):
        component["amountDue"] = dict(amount)
    if facts["payment"] == "due":
        card: dict[str, Any] = {"method": PAYMENT_METHOD_APP_CHOOSES}
        if isinstance(amount, Mapping):
            card["amountDue"] = dict(amount)
        component["paymentCard"] = card
    return _surface(approval_surface_id(hold_id), [component])


def booking_summary(hold_id: str) -> list[dict[str, Any]]:
    """The booking a commit made (FR-013): the committed hold's id only."""
    return _surface(
        booking_surface_id(hold_id),
        [{"id": "root", "component": "BookingSummary", "holdId": hold_id}],
    )


_CLASH_SURFACE_PREFIX = "clash-"

_CLASH_CAPTIONS = {
    "calendar_event": "Overlaps your calendar",
    "booking": "Overlaps one of your bookings",
    "travel_gap": "Tight to get there",
}


def clash_surface_id(key: str) -> str:
    """The clash card's surface id: the same for the same clash all call, so a card sent again
    stands where the first one did (iOS FR-013), and never an id of the item (it is a hash of the
    clash's kind, title and time)."""
    return f"{_CLASH_SURFACE_PREFIX}{hashlib.sha256(key.encode()).hexdigest()[:16]}"


def clash_card(note: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    """The card for one schedule clash (``ClashNote`` in its JSON form), or ``None`` when the note
    is not one: a caption saying what it is with, the item's title, its time, and the proposed
    slot, as Text in a Card; the same facts as data under ``/clash``.

    ``/clash``: ``kind`` (``calendar_event`` | ``booking`` | ``travel_gap``), ``title``,
    ``startAt``/``endAt`` (RFC 3339, absent when unknown or all day), ``allDay``, ``timeZone`` (the
    slot's), and ``slot`` ``{startAt, endAt}``.
    """
    kind = _text(note.get("kind"))
    zone = _text(note.get("timezone"))
    key = _text(note.get("key"))
    slot_start, slot_end = _instant(note.get("slot_start_at")), _instant(note.get("slot_end_at"))
    if kind not in _CLASH_CAPTIONS or not key or not _zone(zone) or not slot_start or not slot_end:
        return None
    tz = ZoneInfo(zone)
    start, end = _instant(note.get("start_at")), _instant(note.get("end_at"))
    all_day = note.get("all_day") is True
    title = _text(note.get("title")) or "Something in your calendar"
    if all_day:
        when = f"{_day(slot_start.astimezone(tz))}, all day"
    elif start and end:
        when = _span(start.astimezone(tz), end.astimezone(tz))
    else:
        when = ""
    lines = [
        {"id": "caption", "component": "Text", "variant": "caption", "text": _CLASH_CAPTIONS[kind]},
        {"id": "title", "component": "Text", "variant": "title", "text": title},
    ]
    if when:
        lines.append({"id": "when", "component": "Text", "text": when})
    lines.append(
        {
            "id": "slot",
            "component": "Text",
            "variant": "caption",
            "text": f"Proposed: {_span(slot_start.astimezone(tz), slot_end.astimezone(tz))}",
        }
    )
    data: dict[str, Any] = {"kind": kind, "title": _text(note.get("title"))}
    if start and end and not all_day:
        data["startAt"], data["endAt"] = start.isoformat(), end.isoformat()
    data.update(
        {
            "allDay": all_day,
            "timeZone": zone,
            "slot": {"startAt": slot_start.isoformat(), "endAt": slot_end.isoformat()},
        }
    )
    surface = clash_surface_id(key)
    return [
        *_surface(
            surface,
            [
                {"id": "root", "component": "Card", "child": "body"},
                {"id": "body", "component": "Column", "children": [c["id"] for c in lines]},
                *lines,
            ],
        ),
        {
            "version": PROTOCOL_VERSION,
            "updateDataModel": {"surfaceId": surface, "path": "/", "value": {"clash": data}},
        },
    ]


def _instant(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else None


def _zone(value: str) -> bool:
    try:
        ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError):
        return False
    return bool(value)


def _day(moment: datetime) -> str:
    return f"{moment:%A} {moment.day} {moment:%B}"


def _clock(moment: datetime) -> str:
    return f"{moment.hour % 12 or 12}:{moment:%M} {'am' if moment.hour < 12 else 'pm'}"


def _span(start: datetime, end: datetime) -> str:
    """ "Monday 20 July, 3:00 pm – 3:15 pm" (the end's day too when it is another)."""
    last = _clock(end) if end.date() == start.date() else f"{_day(end)}, {_clock(end)}"
    return f"{_day(start)}, {_clock(start)} \u2013 {last}"


def providers_of(result: Any) -> list[dict[str, Any]]:
    """The provider rows of a ``search_providers`` result: the bare list, or the ``providers`` of a
    result that also says what was searched."""
    rows = result.get("providers") if isinstance(result, dict) else result
    if not isinstance(rows, list):
        return []
    return [row for row in rows if isinstance(row, dict) and _text(row.get("name"))]


def venue_list(
    surface_id: str,
    providers: list[dict[str, Any]],
    business_ids: Mapping[str, str],
    location_ids: Mapping[str, str],
    logo_urls: Mapping[str, str] | None = None,
) -> list[dict[str, Any]] | None:
    """One VenueList card for a search's providers (FR-010), or ``None`` when there are none.

    ``business_ids``/``location_ids`` map each row's handle to the real id; a row whose handle does
    not resolve to a UUID goes without it. ``logo_urls`` maps a row's ``logo_url`` handle to the
    URL; only an ``https`` one is drawn (`concierge-ask-first-booking` FR-013).
    """
    venues = []
    for row in providers[:MAX_ROWS]:
        venue: dict[str, Any] = {"name": _text(row.get("name"))}
        business = _uuid(business_ids.get(str(row.get("business_id"))))
        if business:
            venue["businessId"] = business
        location = _uuid(location_ids.get(str(row.get("location_id"))))
        if location:
            venue["locationId"] = location
        logo = _https((logo_urls or {}).get(str(row.get("logo_url"))))
        if logo:
            venue["logoUrl"] = logo
        if _text(row.get("timezone")):
            venue["timeZone"] = row["timezone"]
        distance = _number(row.get("distance_km"))
        if distance is not None and distance >= 0:
            venue["distanceKm"] = distance
        rating = _number(row.get("rating"))
        if rating is not None and 0 <= rating <= 5:
            venue["rating"] = rating
        venues.append(venue)
    if not venues:
        return None
    return _surface(surface_id, [{"id": "root", "component": "VenueList", "venues": venues}])


def slot_pickers(
    result: Any,
    venue_name: str | None,
    *,
    new_id: Any = new_surface_id,
    service: str | None = None,
    business_id: str | None = None,
) -> list[list[dict[str, Any]]]:
    """SlotPicker cards for an availability result (FR-011): one per professional in it, in the
    order they first appear, at most :data:`MAX_SLOT_PICKERS`. None without a venue name (the
    catalog requires one) or a time zone.

    ``result`` is the result as the model read it: ``{timezone?, location_id?, days: [{day,
    slots: [...]}]}``, with ``timezone``/``location_id`` hoisted when every slot shares them.

    ``service`` and ``business_id`` are what the availability call asked about (the service the
    times were read for, the venue's handle). The Hold tap carries both, so the tap is the
    caller's pick of that service at that venue as well as of the time (dev chat 66016a6d,
    2026-12-02: a Hold with neither was refused for "no service" four times); the card shows the
    service as ``serviceName``.
    """
    if not isinstance(result, dict) or not _text(venue_name):
        return []
    hoisted_zone = result.get("timezone")
    hoisted_location = result.get("location_id")
    by_staff: dict[str, dict[str, Any]] = {}
    for day in result.get("days") or []:
        if not isinstance(day, dict):
            continue
        for slot in day.get("slots") or []:
            if not isinstance(slot, dict):
                continue
            staff = _text(slot.get("staff_id"))
            start = _text(slot.get("start_at"))
            if not staff or not start:
                continue
            zone = _text(slot.get("timezone")) or _text(hoisted_zone)
            location = _text(slot.get("location_id")) or _text(hoisted_location)
            if not zone:
                continue
            group = by_staff.setdefault(
                staff,
                {
                    "name": _text(slot.get("staff_name")) or "Any professional",
                    "zone": zone,
                    "location": location,
                    "slots": [],
                },
            )
            if group["zone"] != zone or len(group["slots"]) >= MAX_ROWS:
                continue
            group["slots"].append({"id": f"{staff}@{start}", "startAt": start, "note": ""})
    cards = []
    service_name = _text(service)
    business = _text(business_id)
    for staff, group in list(by_staff.items())[:MAX_SLOT_PICKERS]:
        context: dict[str, Any] = {"staff_id": staff, "venue": venue_name}
        if group["location"]:
            context["location_id"] = group["location"]
        if business:
            context["business_id"] = business
        if service_name:
            context["service"] = service_name
        picker: dict[str, Any] = {
            "id": "root",
            "component": "SlotPicker",
            "professional": {"name": group["name"]},
            "venueName": venue_name,
            "timeZone": group["zone"],
            "slots": group["slots"],
            "holdAction": {"event": {"name": HOLD_SLOT_ACTION_NAME, "context": context}},
        }
        if service_name:
            picker["serviceName"] = service_name
        cards.append(_surface(new_id("slots"), [picker]))
    return cards


def service_menu(
    services: Any,
    venue_name: str | None,
    business_handle: str,
    *,
    new_id: Any = new_surface_id,
    logo_url: str | None = None,
) -> list[dict[str, Any]] | None:
    """A card of buttons, one per service a venue offers, for a booking ask that names none
    (FR-030, the caller picks). ``None`` unless there are at least two: with one there is nothing
    to choose between, and the model says it in words.

    ``services`` is the ``get_service_pricing`` result as the model read it (rows of ``service``,
    ``duration_minutes``, ``price``, ``currency``, ``price_type``); anything else (a refusal's
    prose) is no menu. The catalog has no service picker, so the card is built from its own
    blocks: a Card around a Column of a title and a Button per service, each Button's ``event``
    naming the service. Prices read as the model would say them: ``from`` and ``free`` kept.
    """
    if not isinstance(services, list):
        return None
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in services:
        name = _text(row.get("service")) if isinstance(row, dict) else ""
        if name and name not in seen:
            seen.add(name)
            rows.append(row)
    if len(rows) < 2:
        return None
    rows = rows[:MAX_SERVICE_CHOICES]
    components: list[dict[str, Any]] = [
        {"id": "root", "component": "Card", "child": "menu"},
        {
            "id": "menu",
            "component": "Column",
            "children": ["heading", *[f"choice_{i}" for i in range(len(rows))]],
        },
        {
            "id": "heading",
            "component": "Text",
            "variant": "title",
            "text": f"{_text(venue_name)}: pick a service"
            if _text(venue_name)
            else "Pick a service",
        },
    ]
    logo = _https(logo_url)
    if logo:
        # The venue's logo beside the title, with the catalog's own Image (FR-013).
        components[1]["children"] = ["header", *components[1]["children"][1:]]
        components.extend(
            [
                {"id": "header", "component": "Row", "children": ["logo", "heading"]},
                {"id": "logo", "component": "Image", "url": logo, "variant": "avatar"},
            ]
        )
    for i, row in enumerate(rows):
        name = _text(row.get("service"))
        components.append(
            {
                "id": f"choice_{i}",
                "component": "Button",
                "child": f"choice_{i}_label",
                "action": {
                    "event": {
                        "name": PICK_SERVICE_ACTION_NAME,
                        "context": {"business_id": business_handle, "service": name},
                    }
                },
            }
        )
        components.append(
            {"id": f"choice_{i}_label", "component": "Text", "text": _service_line(name, row)}
        )
    return _surface(new_id("services"), components)


def _service_line(name: str, row: Mapping[str, Any]) -> str:
    """One button's label: the service, its length and its price as it is to be said."""
    parts = [name]
    minutes = row.get("duration_minutes")
    if isinstance(minutes, int) and not isinstance(minutes, bool) and minutes > 0:
        parts.append(f"{minutes} min")
    price = _number(row.get("price"))
    kind = _text(row.get("price_type"))
    if kind == "free":
        parts.append("free")
    elif price is not None and price >= 0:
        shown = f"{price:g}"
        currency = _text(row.get("currency"))
        amount = f"{shown} {currency}".strip()
        parts.append(f"from {amount}" if kind == "from" else amount)
    return " \u00b7 ".join(parts)


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) and value.strip() else ""


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _https(value: object) -> str | None:
    """An ``https`` URL, or ``None``: the catalog's image fields take https only."""
    text = _text(value)
    return text if text.startswith("https://") and len(text) > len("https://") else None


def _uuid(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        return str(uuid.UUID(value))
    except ValueError:
        return None


def opening_cards(
    result: Any,
    real_ids: Mapping[str, str],
    *,
    new_id: Any = new_surface_id,
) -> list[dict[str, Any]] | None:
    """The ONE card a ``find_openings`` result is shown as (`concierge-ask-first-booking` FR-007..
    FR-011), or ``None`` when its offer has no card: one free time is said, not drawn, and nothing
    free is said once with the nearest alternatives.

    - several venues → a VenueList whose rows carry each venue's nearest free time and its price;
    - one venue, several services free then → service buttons for those services only;
    - one venue, one service, several times → one SlotPicker of those times (at most five).

    ``real_ids`` maps the result's handles to the real ids, for the VenueList rows only.
    """
    if not isinstance(result, dict):
        return None
    offer = result.get("offer")
    venues = [
        v for v in result.get("openings") or [] if isinstance(v, dict) and _text(v.get("name"))
    ]
    if not venues:
        return None
    if offer == "venues":
        rows = [_opening_row(venue, real_ids) for venue in venues[:MAX_ROWS]]
        return _surface(
            new_id("venues"), [{"id": "root", "component": "VenueList", "venues": rows}]
        )
    [venue] = venues[:1]
    business = _text(venue.get("business_id"))
    services = [s for s in venue.get("services") or [] if isinstance(s, dict)]
    if offer == "services" and business:
        return service_menu(
            [{**s, "slots": None} for s in services],
            _text(venue.get("name")),
            business,
            new_id=new_id,
            logo_url=real_ids.get(str(venue.get("logo_url"))),
        )
    if offer == "times" and len(services) == 1:
        slots = [s for s in services[0].get("slots") or [] if isinstance(s, dict)]
        zone = _text(venue.get("timezone"))
        if not zone or len(slots) < 2:
            return None
        service_name = _text(services[0].get("service"))
        context: dict[str, Any] = {"venue": _text(venue.get("name")), "service": service_name}
        if business:
            context["business_id"] = business
        if _text(venue.get("location_id")):
            context["location_id"] = venue["location_id"]
        picker: dict[str, Any] = {
            "id": "root",
            "component": "SlotPicker",
            "professional": {"name": "Any professional"},
            "venueName": _text(venue.get("name")),
            "timeZone": zone,
            "slots": [
                {
                    "id": f"{_text(s.get('staff_id')) or 'any'}@{_text(s.get('start_at'))}",
                    "startAt": _text(s.get("start_at")),
                    "note": _text(s.get("when")),
                }
                for s in slots[:5]
                if _text(s.get("start_at"))
            ],
            "holdAction": {"event": {"name": HOLD_SLOT_ACTION_NAME, "context": context}},
        }
        if service_name:
            picker["serviceName"] = service_name
        return _surface(new_id("slots"), [picker])
    return None


def _opening_row(venue: Mapping[str, Any], real_ids: Mapping[str, str]) -> dict[str, Any]:
    """One VenueList row for a venue with openings: its nearest free time, the service's length
    and price, and the service as the row's reason (FR-009)."""
    row: dict[str, Any] = {"name": _text(venue.get("name"))}
    for field, key in (("business_id", "businessId"), ("location_id", "locationId")):
        real = _uuid(real_ids.get(str(venue.get(field))))
        if real:
            row[key] = real
    logo = _https(real_ids.get(str(venue.get("logo_url"))))
    if logo:
        row["logoUrl"] = logo
    zone = _text(venue.get("timezone"))
    if zone:
        row["timeZone"] = zone
    distance = _number(venue.get("distance_km"))
    if distance is not None and distance >= 0:
        row["distanceKm"] = distance
    rating = _number(venue.get("rating"))
    if rating is not None and 0 <= rating <= 5:
        row["rating"] = rating
    services = [s for s in venue.get("services") or [] if isinstance(s, dict)]
    if not services:
        return row
    first = services[0]
    slots = [s for s in first.get("slots") or [] if isinstance(s, dict)]
    if slots and _text(slots[0].get("start_at")) and zone:
        row["startAt"] = _text(slots[0].get("start_at"))
    minutes = first.get("duration_minutes")
    if isinstance(minutes, int) and not isinstance(minutes, bool) and minutes > 0:
        row["durationMinutes"] = minutes
    price = _number(first.get("price"))
    if price is not None and price >= 0:
        money: dict[str, Any] = {"amount": price}
        currency = _text(first.get("currency"))
        if re.fullmatch(r"[A-Z]{3}", currency):
            money["currency"] = currency
        row["price"] = money
    if _text(first.get("service")):
        row["reason"] = {"text": _text(first.get("service")), "tone": "positive"}
    return row
