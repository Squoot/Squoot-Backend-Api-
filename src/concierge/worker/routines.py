"""The two first-release routines (concierge-agent-parity FR-027, A3, A4, F10; plan T2.6).

Each routine has a cheap, deterministic part that runs on the user's own booking history before
any model call, and a short instruction for the brain when that part says there is something to
look for:

- **rebook_check** — due when now ≥ the last completed visit at the user's usual venue and
  service plus their interval. The interval is the median gap between their completed visits
  there when they have at least 3, else 5 weeks (A3). Not due, or already rebooked there, is no
  suggestion and no model call; the plan also names the next wake-up (FR-028).
- **slot_opened** — a freed slot, for the job's user only. It fits when the user is a regular
  there: at least 2 completed visits at that venue (and service, when the backend gives service
  ids), A13; or when they have an upcoming booking there later than the freed time. With such a later booking the suggestion is to move that
  booking earlier (D10: ``SlotFit.reschedule_of``), never a second booking. A slot Go holds for
  the first waitlist entry (F10) is not offered: ``SlotHeldPredicate``, injected, with a stub
  that says not held.

Everything here is a pure function of bookings the runner read under this run's consent
(INV-003). Instructions are data: short, fixed, and filled only with this run's handles, names and
times, never a raw identifier (the model sees what a tool result would show it).
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from concierge.tools.contracts import Booking, BookingStatus
from concierge.worker.jobs import JobFacts, Routine

# A3: below this many completed visits at the venue and service, the user's own rhythm is too thin
# to read and the default interval applies.
MIN_VISITS_FOR_OWN_INTERVAL = 3
DEFAULT_REBOOK_INTERVAL = timedelta(weeks=5)
# A13 / FR-027: "a venue and service a user books regularly" is at least this many completed visits
# there (for that service, when the backend gives service ids).
MIN_VISITS_FOR_SLOT = 2

# A4: how long a suggestion stays bookable from the moment it is made.
SUGGESTION_EXPIRY: dict[Routine, timedelta] = {
    Routine.SLOT_OPENED: timedelta(hours=2),
    Routine.REBOOK_CHECK: timedelta(hours=24),
}

# How far ahead a rebook check looks for a free time.
REBOOK_SEARCH_DAYS = 7

# The push message limit Go enforces (companions/contracts.md §3, §6).
MAX_MESSAGE_CHARS = 160

# Visits that happened, and bookings still to come (as ``brain/caller_memory.py`` reads them).
VISITED = frozenset(
    {BookingStatus.COMPLETED, BookingStatus.REFUNDED, BookingStatus.PARTIALLY_REFUNDED}
)
ACTIVE = frozenset(
    {
        BookingStatus.UNKNOWN,
        BookingStatus.PENDING,
        BookingStatus.CONFIRMED,
        BookingStatus.IN_PROGRESS,
        BookingStatus.PAYMENT_PENDING,
    }
)

# ``True`` while Go holds the freed slot for the first waitlist entry (F10): not offered to others.
SlotHeldPredicate = Callable[[JobFacts], Awaitable[bool]]


async def never_held(facts: JobFacts) -> bool:
    """The stub ``SlotHeldPredicate``: no slot is held for a waitlist. Until Go exposes the read."""
    return False


def suggestion_expiry(routine: Routine, now: datetime, slot_start: datetime) -> datetime:
    """When a suggestion made ``now`` expires (A4), never later than its slot starts."""
    return min(now + SUGGESTION_EXPIRY[routine], slot_start)


# --- rebook check ----------------------------------------------------------------------------


@dataclass(frozen=True)
class RebookPlan:
    """The user's usual venue and service, and when they are due there again."""

    business_id: str
    location_id: str
    business_name: str | None
    service: str
    staff_name: str | None
    last_visit: datetime
    interval: timedelta
    visits: int
    # An active booking there still to come: they have rebooked already.
    upcoming: datetime | None = None

    @property
    def due_at(self) -> datetime:
        return self.last_visit + self.interval

    def due(self, now: datetime) -> bool:
        return self.upcoming is None and now >= self.due_at

    def next_wakeup(self, now: datetime) -> datetime:
        """When to look again (FR-028): the due date while it is ahead; one interval after an
        upcoming booking there; else one interval from now, after this run looked."""
        if self.upcoming is not None:
            return self.upcoming + self.interval
        if now < self.due_at:
            return self.due_at
        return now + self.interval


def rebook_interval(visit_starts: Sequence[datetime]) -> timedelta:
    """A3: the median gap between visits when there are at least 3, else 5 weeks."""
    if len(visit_starts) < MIN_VISITS_FOR_OWN_INTERVAL:
        return DEFAULT_REBOOK_INTERVAL
    ordered = sorted(visit_starts)
    gaps = [(b - a).total_seconds() for a, b in zip(ordered, ordered[1:], strict=False)]
    return timedelta(seconds=statistics.median(gaps))


def rebook_plan(bookings: Sequence[Booking], facts: JobFacts, now: datetime) -> RebookPlan | None:
    """The plan for a rebook check, or ``None`` when the user has no completed visit to go by.

    The usual pair is the most visited (venue, service), the most recent winning a tie. A venue the
    trigger names (``facts.business_id``) narrows the choice to it when the user has been there:
    a hint about which of the user's own visits to look at, never whose data to read.
    """
    visited = [b for b in bookings if b.status in VISITED and b.start_at <= now]
    if not visited:
        return None
    pool = visited
    if facts.business_id:
        named = [
            b
            for b in visited
            if b.business_id == facts.business_id
            and (facts.location_id is None or b.location_id == facts.location_id)
        ]
        pool = named or visited
    counts = Counter((b.business_id, b.service) for b in pool)
    latest = {
        pair: max(b.start_at for b in pool if (b.business_id, b.service) == pair) for pair in counts
    }
    pair = max(counts, key=lambda p: (counts[p], latest[p]))
    there = sorted(
        (b for b in visited if (b.business_id, b.service) == pair), key=lambda b: b.start_at
    )
    last = there[-1]
    staff = Counter(b.staff_name for b in there if b.staff_name).most_common(1)
    upcoming = sorted(
        b.start_at
        for b in bookings
        if b.status in ACTIVE and b.start_at > now and (b.business_id, b.service) == pair
    )
    return RebookPlan(
        business_id=last.business_id,
        location_id=last.location_id,
        business_name=next((b.business_name for b in reversed(there) if b.business_name), None),
        service=last.service,
        staff_name=staff[0][0] if staff else None,
        last_visit=last.start_at,
        interval=rebook_interval([b.start_at for b in there]),
        visits=len(there),
        upcoming=upcoming[0] if upcoming else None,
    )


def already_rebooked(bookings: Sequence[Booking], facts: JobFacts, now: datetime) -> bool:
    """A5: the user already has an active booking still to come at the venue the trigger names
    (its location and service too, when the trigger and the bookings carry them): a rebook
    check's trigger no longer applies. A trigger that names no venue is never stale here; the
    plan then finds the usual venue and its upcoming booking itself."""
    if not facts.business_id:
        return False
    return any(
        b.status in ACTIVE
        and b.start_at > now
        and b.business_id == facts.business_id
        and (facts.location_id is None or b.location_id == facts.location_id)
        and (not facts.service_id or not b.service_ids or facts.service_id in b.service_ids)
        for b in bookings
    )


# --- slot opened -----------------------------------------------------------------------------


@dataclass(frozen=True)
class SlotFit:
    """A freed slot that suits this user, and what they book at that venue."""

    business_id: str
    location_id: str | None
    business_name: str | None
    service: str
    start_at: datetime
    staff_id: str | None
    # The user's upcoming booking there that the freed time is earlier than, when there is one.
    earlier_than: datetime | None = None
    # That booking's ref (D10): with one, the suggestion is to move it earlier, not book again.
    reschedule_of: str | None = None


def slot_fit(bookings: Sequence[Booking], facts: JobFacts, now: datetime) -> SlotFit | None:
    """Whether the freed slot in ``facts`` suits the user whose ``bookings`` these are."""
    if not facts.business_id or facts.start_at is None or facts.start_at <= now:
        return None
    at_venue = [
        b
        for b in bookings
        if b.business_id == facts.business_id
        and (facts.location_id is None or b.location_id == facts.location_id)
    ]
    if facts.service_id and any(b.service_ids for b in at_venue):
        at_venue = [b for b in at_venue if facts.service_id in b.service_ids]
    visited = [b for b in at_venue if b.status in VISITED and b.start_at <= now]
    later = sorted(
        (b for b in at_venue if b.status in ACTIVE and b.start_at > facts.start_at),
        key=lambda b: b.start_at,
    )
    # A13: a regular visitor there, or a booking there later than the freed time (D10). One past
    # visit is not a habit.
    if len(visited) < MIN_VISITS_FOR_SLOT and not later:
        return None
    relevant = visited + later
    service = Counter(b.service for b in relevant).most_common(1)[0][0]
    return SlotFit(
        business_id=facts.business_id,
        location_id=facts.location_id or relevant[0].location_id,
        business_name=next((b.business_name for b in relevant if b.business_name), None),
        service=service,
        start_at=facts.start_at,
        staff_id=facts.staff_id,
        earlier_than=later[0].start_at if later else None,
        reschedule_of=later[0].booking_ref if later else None,
    )


# --- instructions ----------------------------------------------------------------------------

ROUTINE_PREAMBLE = (
    "Background check: no person is reading this, and nothing can be booked here. Use the read "
    "tools to check, then draft at most one suggestion for this user."
)

REBOOK_TASK = (
    "They are due again for {service} at {venue} (business_id={business_id}, "
    "location_id={location_id}); they usually come back every {weeks} weeks. Look with "
    "get_availability for a free time there for that service between {date_from} and {date_to}, "
    "preferring the days and times they usually book."
)

SLOT_TASK = (
    "A time just opened at {venue} (business_id={business_id}, location_id={location_id}) for "
    "{service}, starting at {start_at}{staff}.{earlier} Check with get_availability for that day "
    "that it is still listed before suggesting it."
)

ANSWER_FORMAT = (
    'Answer with ONE JSON object and nothing else. When nothing fits: {{"suggestion": null}}. '
    'Otherwise: {{"suggestion": {{"message": "...", "business_id": "...", '
    '"location_id": "...", "service": "...", "start_at": "...", '
    '"staff_id": null, "price": null}}}}. start_at is a slot\'s start_at exactly as '
    "get_availability gave it, and staff_id that slot's staff_id or null. price is a price "
    "get_service_pricing gave for that service, else null. message is at most {limit} "
    "characters on one line, to the user: the service, the venue and the time as the slot's "
    "'when' says it, ending with a short question. Say only times and prices a tool returned."
)


def rebook_task(plan: RebookPlan, ids: dict[str, str], now: datetime) -> str:
    start = now.date()
    return REBOOK_TASK.format(
        service=plan.service,
        venue=plan.business_name or "their usual venue",
        business_id=ids["business_id"],
        location_id=ids["location_id"],
        weeks=max(1, round(plan.interval / timedelta(weeks=1))),
        date_from=start.isoformat(),
        date_to=(start + timedelta(days=REBOOK_SEARCH_DAYS)).isoformat(),
    )


def slot_task(fit: SlotFit, ids: dict[str, str | None]) -> str:
    staff = f", with staff_id={ids['staff_id']}" if ids.get("staff_id") else ""
    earlier = (
        f" They already have a booking there on {fit.earlier_than.isoformat()}, later than this "
        "time: the suggestion is to MOVE that booking earlier to this time, never a second "
        "booking, and the message must say it moves their booking."
        if fit.earlier_than
        else ""
    )
    return SLOT_TASK.format(
        venue=fit.business_name or "a venue they book at",
        business_id=ids["business_id"],
        location_id=ids["location_id"],
        service=fit.service,
        start_at=fit.start_at.isoformat(),
        staff=staff,
        earlier=earlier,
    )


def routine_input(task: str, *, trigger: str, now: datetime, card: str | None) -> str:
    """The run's one input message: the fixed preamble, the task, the trigger, the memory card and
    the answer format. Built from this run's own reads; no job text is copied into it."""
    parts = [
        ROUTINE_PREAMBLE,
        task,
        f"Trigger: {trigger}. Now: {now.isoformat()}.",
        card or "No booking history card for this user.",
        ANSWER_FORMAT.format(limit=MAX_MESSAGE_CHARS),
    ]
    return "\n\n".join(parts)
