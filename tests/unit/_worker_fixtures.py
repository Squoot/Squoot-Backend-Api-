"""Shared fixtures for the routine runner tests: a per-user history backend over the stub, a
scripted routine brain that reads the run's own instruction and tool results, and deps built the
way a worker instance builds them (one routine graph, shared stores)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from concierge.brain.graph import build_graph
from concierge.config import Initiator
from concierge.suggestions import InMemorySuggestionStore
from concierge.tools.backend import StubBackend
from concierge.tools.contracts import Booking, BookingStatus, DataConsentKind, Slot
from concierge.tools.principal import Principal
from concierge.worker.checks import (
    InMemoryClaimStore,
    InMemoryCounterStore,
    PreChecks,
    QuietHours,
    StubPreferences,
    StubTimezones,
    always_valid,
)
from concierge.worker.jobs import Job, JobFacts, Routine, Trigger
from concierge.worker.push import StubSuggestionPusher
from concierge.worker.routines import SlotHeldPredicate, never_held
from concierge.worker.runner import RunnerDeps, StubAudienceReader, StubRoutineTokenSource
from concierge.worker.wakeup import InMemoryWakeupScheduler

# Friday 11 Dec 2026, 10:00 in Brisbane: outside quiet hours.
NOW = datetime(2026, 12, 11, 0, 0, tzinfo=UTC)
BNE = ZoneInfo("Australia/Brisbane")
SHARP = ("biz_salon_1", "loc_bne_valley", "Sharp and Co. Barbers")
QUICK = ("biz_salon_2", "loc_bne_westend", "QuickClips")
CUT = "Men's Haircut"
# Sharp & Co. opens on the stub's grid from Monday 14 Dec.
SHARP_SLOT = datetime(2026, 12, 14, 9, 0, tzinfo=BNE)


def visit(
    days_ago: float,
    venue: tuple[str, str, str] = SHARP,
    *,
    status: BookingStatus = BookingStatus.COMPLETED,
    service: str = CUT,
    ref: str | None = None,
) -> Booking:
    start = (NOW - timedelta(days=days_ago)).astimezone(BNE)
    return Booking(
        booking_ref=ref or f"b-{venue[0]}-{days_ago}",
        business_id=venue[0],
        business_name=venue[2],
        location_id=venue[1],
        timezone="Australia/Brisbane",
        service=service,
        staff_name="Marcus",
        start_at=start,
        end_at=start + timedelta(minutes=45),
        status=status,
    )


def regular(venue: tuple[str, str, str] = SHARP, *, last_days_ago: int = 28) -> list[Booking]:
    """Four completed visits four weeks apart, the last ``last_days_ago`` days ago."""
    return [visit(last_days_ago + 28 * k, venue) for k in range(4)]


class HistoryBackend(StubBackend):
    """The stub, with each user's own bookings and consent, and a count of every history read."""

    def __init__(self, history: dict[str, list[Booking]], *, no_slots: bool = False) -> None:
        super().__init__(now=NOW)
        self.history = history
        self.consent: dict[str, bool] = dict.fromkeys(history, True)
        self.history_reads: list[str] = []
        self.no_slots = no_slots

    async def my_bookings(
        self, principal: Principal, include_past: bool = False, *, caller_timezone: Any = None
    ) -> list[Booking]:
        self.history_reads.append(principal.user_id)
        return list(self.history.get(principal.user_id, []))

    async def data_consent(self, principal: Principal, kind: DataConsentKind) -> bool:
        return kind is DataConsentKind.PREVIOUS_BOOKINGS and self.consent.get(
            principal.user_id, False
        )

    async def get_availability(self, *args: Any, **kwargs: Any) -> list[Slot]:
        if self.no_slots:
            return []
        return await super().get_availability(*args, **kwargs)


@dataclass
class Context:
    """What the brain read in its run: the handles it was given and the tool answers."""

    business_id: str
    location_id: str
    slots: list[dict[str, Any]]
    prices: list[dict[str, Any]]


def _json(message: ToolMessage) -> Any:
    try:
        return json.loads(message.content) if isinstance(message.content, str) else message.content
    except ValueError:
        return None


def first_slot_answer(ctx: Context) -> str:
    """The well-behaved answer: the first listed slot, its price, its spoken time."""
    if not ctx.slots:
        return json.dumps({"suggestion": None})
    slot = ctx.slots[0]
    price = next((p["price"] for p in ctx.prices if p.get("service") == CUT), None)
    said = f" for ${price:g}" if price is not None else ""
    return json.dumps(
        {
            "suggestion": {
                "message": f"Your usual {CUT} is free {slot['when']}{said}. Want it?",
                "business_id": ctx.business_id,
                "location_id": ctx.location_id,
                "service": CUT,
                "start_at": slot["start_at"],
                "staff_id": slot.get("staff_id"),
                "price": price,
            }
        }
    )


@dataclass
class RoutineBrain:
    """A scripted model for routine runs. First pass: reads the handles and dates out of its own
    instruction and asks for availability and pricing. Second pass: ``answer(ctx)``."""

    answer: Callable[[Context], str] = first_slot_answer
    service: str = CUT
    calls: int = 0
    seen: list[list[Any]] = field(default_factory=list)
    configs: list[Any] = field(default_factory=list)
    catalogs: list[list[str]] = field(default_factory=list)
    fail: bool = False

    def factory(self, tier: Any, tools: list[Any]) -> RoutineBrain:
        self.catalogs.append([t.name for t in tools])
        return self

    async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
        self.calls += 1
        self.seen.append(list(messages))
        self.configs.append(config)
        if self.fail:
            raise RuntimeError("model down")
        text = str(next(m for m in messages if isinstance(m, HumanMessage)).content)
        business = re.search(r"business_id=(h_[0-9a-f]+)", text)
        location = re.search(r"location_id=(h_[0-9a-f]+)", text)
        assert business and location, text
        answers = [m for m in messages if isinstance(m, ToolMessage)]
        if not answers:
            between = re.search(r"between (\d{4}-\d\d-\d\d) and (\d{4}-\d\d-\d\d)", text)
            if between:
                date_from, date_to = between.group(1), between.group(2)
            else:
                at = re.search(r"starting at (\d{4}-\d\d-\d\dT[\d:]+[+-]\d\d:\d\d)", text)
                assert at, text
                date_from = date_to = at.group(1)[:10]
            calls = [
                {
                    "name": "get_availability",
                    "args": {
                        "business_id": business.group(1),
                        "location_id": location.group(1),
                        "service": self.service,
                        "date_from": f"{date_from}T00:00:00",
                        "date_to": f"{date_to}T23:59:00",
                    },
                    "id": f"avail-{self.calls}",
                    "type": "tool_call",
                },
                {
                    "name": "get_service_pricing",
                    "args": {"business_id": business.group(1)},
                    "id": f"price-{self.calls}",
                    "type": "tool_call",
                },
            ]
            return AIMessage(content="", tool_calls=calls)
        slots: list[dict[str, Any]] = []
        prices: list[dict[str, Any]] = []
        for message in answers:
            parsed = _json(message)
            if isinstance(parsed, dict):
                for day in parsed.get("days", []):
                    slots.extend(day.get("slots", []))
            elif isinstance(parsed, list):
                prices.extend(p for p in parsed if isinstance(p, dict) and "price" in p)
        ctx = Context(business.group(1), location.group(1), slots, prices)
        return AIMessage(content=self.answer(ctx))


def prechecks(
    *,
    users: set[str],
    daily_cap: int = 1,
    weekly_cap: int = 3,
    zone: str | None = "Australia/Brisbane",
    claims: InMemoryClaimStore | None = None,
    counters: InMemoryCounterStore | None = None,
) -> PreChecks:
    return PreChecks(
        worker_enabled=lambda: True,
        claims=claims or InMemoryClaimStore(),
        preferences=StubPreferences(users),
        timezones=StubTimezones(default=zone),
        counters=counters or InMemoryCounterStore(),
        trigger_valid=always_valid,
        quiet_hours=QuietHours.parse("21:00", "09:00"),
        daily_cap=daily_cap,
        weekly_cap=weekly_cap,
        clock=lambda: NOW,
    )


def deps(
    backend: StubBackend,
    brain: RoutineBrain,
    *,
    users: set[str],
    slot_held: SlotHeldPredicate = never_held,
    audience: StubAudienceReader | None = None,
    **checks: Any,
) -> RunnerDeps:
    return RunnerDeps(
        prechecks=prechecks(users=users, **checks),
        graph=build_graph(backend, None, brain.factory, initiator=Initiator.ROUTINE),
        backend=backend,
        tokens=StubRoutineTokenSource(),
        suggestions=InMemorySuggestionStore(),
        pusher=StubSuggestionPusher(),
        scheduler=InMemoryWakeupScheduler(),
        audience=audience or StubAudienceReader(),
        slot_held=slot_held,
        callbacks=lambda: [],
    )


def job(
    user: str = "user-a",
    *,
    job_id: str = "job-1",
    routine: Routine = Routine.REBOOK_CHECK,
    trigger: Trigger = Trigger.SCHEDULED,
    facts: JobFacts | None = None,
) -> Job:
    return Job(
        v=1,
        job_id=job_id,
        user_id=user,
        routine=routine,
        trigger=trigger,
        facts=facts or JobFacts(),
        emitted_at=NOW,
    )
