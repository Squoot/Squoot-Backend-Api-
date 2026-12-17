"""Proactive cards for ``squoot.concierge.v1``, behind a seam (AUI-3 scope; BACKLOG.md).

Builders only: each returns the A2UI messages of one card from what its trigger will hold. Nothing
calls them yet. The triggers (a reminder schedule, a venue moving a booking, the leave-in time, the
"I am running late" route) need server data and a push path the brain does not have
(Orkateq/squoot#2050). When one lands, it builds its card here and passes it through
:func:`concierge.agent_ui.catalog.checked` like every other card (FR-002).

What they carry follows INV-002: booking cards name the booking by id and the app loads the rest;
the only words are short notes a trigger supplies. A tap on any of their actions reaches the brain
as an ordinary action (FR-022), never as the confirm gate.
"""

from __future__ import annotations

from typing import Any

from concierge.agent_ui.cards import _surface, new_surface_id

__all__ = [
    "ACCEPT_TIME_ACTION_NAME",
    "CANCEL_BOOKING_ACTION_NAME",
    "OTHER_TIMES_ACTION_NAME",
    "RUNNING_LATE_ACTION_NAME",
    "leave_in_badge",
    "reminder",
    "reschedule_proposal",
    "route_map",
]

ACCEPT_TIME_ACTION_NAME = "accept_new_time"
OTHER_TIMES_ACTION_NAME = "other_times"
CANCEL_BOOKING_ACTION_NAME = "cancel_booking"
RUNNING_LATE_ACTION_NAME = "running_late"


def _event(name: str, **context: Any) -> dict[str, Any]:
    return {"event": {"name": name, "context": context}}


def reminder(
    booking_id: str, *, caption: str = "Reminder", policy_note: str | None = None
) -> list[dict[str, Any]]:
    """A reminder about one booking: a caption over a ReminderCard (iOS FR-060, FR-062)."""
    card: dict[str, Any] = {"id": "card", "component": "ReminderCard", "bookingId": booking_id}
    if policy_note:
        card["policyNote"] = policy_note
    return _surface(
        new_surface_id("reminder"),
        [
            {"id": "root", "component": "Column", "children": ["caption", "card"]},
            {"id": "caption", "component": "CaptionText", "text": caption},
            card,
        ],
    )


def reschedule_proposal(
    booking_id: str,
    *,
    venue_name: str,
    time_zone: str,
    was: str,
    now: str,
    note: str | None = None,
) -> list[dict[str, Any]]:
    """A venue's new time for a booking with its three answers (iOS FR-061). ``was``/``now`` are
    RFC 3339 date-times."""
    card: dict[str, Any] = {
        "id": "root",
        "component": "RescheduleProposal",
        "bookingId": booking_id,
        "venueName": venue_name,
        "timeZone": time_zone,
        "was": was,
        "now": now,
        "acceptAction": _event(ACCEPT_TIME_ACTION_NAME, booking_id=booking_id, start_at=now),
        "otherTimesAction": _event(OTHER_TIMES_ACTION_NAME, booking_id=booking_id),
        "cancelAction": _event(CANCEL_BOOKING_ACTION_NAME, booking_id=booking_id),
    }
    if note:
        card["note"] = note
    return _surface(new_surface_id("reschedule"), [card])


def leave_in_badge(leave_at: str, *, logo_url: str | None = None) -> list[dict[str, Any]]:
    """When to leave (iOS FR-065). ``logo_url`` must be ``https``."""
    badge: dict[str, Any] = {"id": "root", "component": "LeaveInBadge", "leaveAt": leave_at}
    if logo_url:
        badge["logoUrl"] = logo_url
    return _surface(new_surface_id("leave"), [badge])


def route_map(
    *,
    booking_id: str,
    latitude: float,
    longitude: float,
    venue_name: str,
    start_at: str,
    note: str | None = None,
) -> list[dict[str, Any]]:
    """A map to the venue with "I am running late" (iOS FR-066 to FR-071); the app works out the
    route and adds ``startAt`` to the tap's context."""
    card: dict[str, Any] = {
        "id": "root",
        "component": "RouteMap",
        "latitude": latitude,
        "longitude": longitude,
        "venueName": venue_name,
        "startAt": start_at,
        "runningLateAction": _event(RUNNING_LATE_ACTION_NAME, booking_id=booking_id),
    }
    if note:
        card["note"] = note
    return _surface(new_surface_id("route"), [card])
