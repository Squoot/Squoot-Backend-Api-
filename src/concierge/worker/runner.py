"""The routine runner: one job in, one ``Outcome`` out (concierge-agent-parity FR-024..FR-029,
FR-034, FR-035; plan T2.5, T2.14, T2.16; references.md "How one job runs" steps 4-11).

``process(job, deps)``, in order:

1. **Pre-checks** (``PreChecks.run``): a ``Skip`` is ``SKIPPED`` with its reason, no model call.
2. Under the job's claim (``PreChecks.claimed``: done on return, released on an error):
   a. **Identity** — a routine ``Principal`` for ``job.user_id`` from the injected
      ``RoutineTokenSource`` (Go's read-only, one-user, short-lived token; stub until Go T5.2).
      Never from model output or job facts (INV-002);
   b. **Consent** — the user's previous-bookings consent, read in this run. Without it: no
      history is read and there is no suggestion (INV-003);
   c. **History and routine** — the user's own bookings, then the routine's deterministic part
      (``routines.py``): not due / no fit / held for the waitlist ends here with no model call;
   d. **Brain** — the routine graph (read tools only, INV-001) on a fresh throwaway thread, with
      one input message: the routine instruction, the trigger, the memory card and a fixed answer
      format, a single JSON object. Traced like a live turn and tagged ``background`` (FR-035);
   e. **Structured result** — parsed strictly: anything that is not that JSON object is
      ``NO_SUGGESTION``, never a guess. The option's time, staff, service and price must come from
      this run's own tool results (its slot from a ``get_availability``/``find_openings`` answer,
      its price from ``get_service_pricing``); its ids are this run's handles, resolved back.
      Anything else is ``DROPPED_UNVERIFIED``;
   f. **Verify** (FR-026) — ``ungrounded_claims`` on the message against this run's tool results
      only. Any remaining claim, or a message over the length limit: ``DROPPED_UNVERIFIED``;
   g. **Cap** (T2.16) — one place reserved against the user's day and week caps, atomically
      (``reserve_suggestion``), once per suggestion id. Two jobs racing for the last place: one
      wins, the other is ``SKIPPED`` ``frequency_cap`` and sends nothing;
   h. **Store and push** — the ``Suggestion`` (owner = ``job.user_id``, expiry per A4), then
      Go's push. Accepted: ``PUSHED``. A push that does not go out gives its place back.
   A **retry** (A2) with a stable suggestion id (``suggestion_id_key``) whose suggestion is
   already stored re-sends THAT suggestion at step d instead of running the brain: same id, same
   message, same option, so Go dedupes the push and the user is never sent a second draft. Its cap
   place is not counted again when an earlier attempt's push went out.
3. Any exception: the claim is released (so SQS retries) and the outcome is ``FAILED``.
4. **Next wake-up** (FR-028, A3) — after a rebook check, whatever it came to, the user's one
   pending wake-up is set (``_keep_chain``), so a due user is never lost to a skip: quiet hours
   wake them when the window ends, a cap the next local morning, an opt-out, a missing consent or
   a refused token in 30 days (a cheap check with no model call, so turning suggestions back on
   resumes the chain without waiting for a visit), a stale trigger one default interval on. A
   user who is gone, a duplicate delivery and a job the kill switch stopped set none (the job is
   kept on the queue, ``handler.py``). A failed run sets its plan's wake-up as a fallback, should
   every retry fail too. No wake-up is set inside quiet hours: it moves to their end.

Nothing about a user is kept between jobs (INV-004): ``RunnerDeps`` holds shared clients only,
every run uses a new thread id whose handles are dropped when the run ends (``forget``), and the
graph is built without a checkpointer. Nothing here logs
or records a raw user id: records carry ``user_ref``.

``expand(event, deps)`` maps a domain event to per-user jobs (T2.14): a ``slot_freed`` reads its
audience through the injected ``AudienceReader``, after the slot is checked not held for the
waitlist (F10). Re-enqueueing those jobs is the handler's job.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import re
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Protocol
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import AwareDatetime, BaseModel, ConfigDict, ValidationError

from concierge.brain.caller_memory import memory_card
from concierge.brain.grounding import unbound_claims, ungrounded_claims
from concierge.config import (
    DEFAULT_ROUTINE_BRAIN_TIMEOUT_SECONDS,
    INITIATOR_CONFIG_KEY,
    Initiator,
)
from concierge.suggestions import (
    Suggestion,
    SuggestionOption,
    SuggestionStore,
    new_suggestion_id,
)
from concierge.tools import ROUTINE_TOOLS, TOOL_SCOPES, capabilities
from concierge.tools.contracts import NO_STAFF_PREFERENCE, Booking, DataConsentKind
from concierge.tools.handles import (
    HandleStore,
    get_handle_store,
    looks_like_a_handle,
    resolve_strict,
)
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal, PrincipalMode
from concierge.worker.checks import (
    Go,
    PreChecks,
    QuietHours,
    Skip,
    SkipReason,
    TriggerPredicate,
    release_suggestion,
    reserve_suggestion,
)
from concierge.worker.jobs import (
    AudienceNeeded,
    AudienceReader,
    DomainEvent,
    Job,
    JobFacts,
    Routine,
    jobs_for_event,
    resolve_audience,
)
from concierge.worker.outcome import Outcome, Result, user_ref
from concierge.worker.push import PushStatus, StubSuggestionPusher, SuggestionPusher
from concierge.worker.routines import (
    DEFAULT_REBOOK_INTERVAL,
    MAX_MESSAGE_CHARS,
    SlotHeldPredicate,
    already_rebooked,
    never_held,
    rebook_plan,
    rebook_task,
    routine_input,
    slot_fit,
    slot_task,
    suggestion_expiry,
)
from concierge.worker.wakeup import InMemoryWakeupScheduler, WakeupScheduler

if TYPE_CHECKING:
    from concierge.brain.graph import ModelFactory
    from concierge.config import Settings
    from concierge.tools.backend import BookingBackend

logger = logging.getLogger(__name__)

# One routine run's model bound: well under the 60 s Lambda function timeout, so a slow model fails
# the run (released claim, SQS retry) instead of Lambda killing it with the claim held.
# ``Settings.routine_brain_timeout_seconds`` overrides it.
BRAIN_TIMEOUT_SECONDS = DEFAULT_ROUTINE_BRAIN_TIMEOUT_SECONDS
# Agent ↔ tool passes one run may take: a few reads, then the answer.
RECURSION_LIMIT = 16
BACKGROUND_TAG = "background"

# The tools whose answers are free slots a suggestion may name.
_SLOT_TOOLS = frozenset({"get_availability", "find_openings"})
_PRICING_TOOL = "get_service_pricing"

# A3: when to look again at a user out of reach for now (opted out, no consent, token refused).
RECHECK_LATER = timedelta(days=30)
# A3: when to look again at a user whose zone is unknown (read as quiet hours at any time).
RECHECK_NO_ZONE = timedelta(days=1)
# How far past a freed slot's start the stale check reads availability (as the tap's re-check).
_SLOT_RECHECK_WINDOW = timedelta(hours=1)
# Marks a suggestion whose cap place is counted, so a retry never counts it again (A2).
_RESERVED_TTL_SECONDS = 2 * 24 * 3600


# --- identity ------------------------------------------------------------------------------


class RoutineTokenRefused(Exception):  # noqa: N818 — a refusal, recorded as a skip, not a fault
    """Go would not mint a routine token: ``reason`` is ``user_gone`` or ``token_refused``
    (contracts.md §7). The job is skipped with that reason, not retried."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class RoutineTokenSource(Protocol):
    """The routine ``Principal`` for one user: Go's ``POST /v1/concierge/routine-token`` (read-only,
    one user, 15 minutes), turned into a Principal the model never sees (INV-002)."""

    async def principal_for(self, user_id: str, routine: Routine, job_id: str) -> Principal: ...


# Read scopes only: what a routine token grants (A7).
ROUTINE_SCOPES = frozenset(TOOL_SCOPES[name] for name in ROUTINE_TOOLS)


class StubRoutineTokenSource:
    """A read-only client-mode Principal for exactly the user asked for, with no token (stub
    backend only, until Go ships the route)."""

    async def principal_for(self, user_id: str, routine: Routine, job_id: str) -> Principal:
        return Principal(user_id=user_id, mode=PrincipalMode.CLIENT, scopes=ROUTINE_SCOPES)


# --- audience ------------------------------------------------------------------------------


class StubAudienceReader:
    """The users a freed slot is offered to, fixed. The real read is Go's slot-audience route."""

    def __init__(self, users: Sequence[str] = ()) -> None:
        self._users = tuple(users)

    async def users_for_slot(self, facts: JobFacts, limit: int) -> Sequence[str]:
        return self._users[:limit]


# --- deps ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class RunnerDeps:
    """Shared clients for every job, built once per instance (INV-004: nothing per user here).

    ``graph`` must be a routine graph (``build_graph(..., initiator=Initiator.ROUTINE)``), built
    without a checkpointer so no run's thread outlives it. The frequency cap is reserved in the
    pre-checks' own counters, so a reservation is what the next job's cap check reads.
    """

    prechecks: PreChecks
    graph: Any
    backend: BookingBackend
    tokens: RoutineTokenSource
    suggestions: SuggestionStore
    pusher: SuggestionPusher
    scheduler: WakeupScheduler
    audience: AudienceReader
    slot_held: SlotHeldPredicate = never_held
    # When set, a suggestion's id is derived from the job (contracts.md §1 step 4), so a retry
    # after a push rebuilds the same id and Go dedupes it. Empty: a fresh random id.
    suggestion_id_key: bytes = b""
    callbacks: Callable[[], list[Any]] = field(default=lambda: _tracing_callbacks())
    brain_timeout_seconds: float = BRAIN_TIMEOUT_SECONDS

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        prechecks: PreChecks,
        backend: BookingBackend,
        model_factory: ModelFactory | None = None,
        tokens: RoutineTokenSource | None = None,
        suggestions: SuggestionStore | None = None,
        pusher: SuggestionPusher | None = None,
        scheduler: WakeupScheduler | None = None,
        audience: AudienceReader | None = None,
        slot_held: SlotHeldPredicate = never_held,
        suggestion_id_key: bytes = b"",
    ) -> RunnerDeps:
        """The deps for ``settings``: the routine graph over ``backend``, the suggestion store,
        and Go's push client when the backend is real.

        On the stub backend (``use_stub_tools``) every seam not given is its stub. On a real
        backend a seam with no real implementation yet (routine token, audience, wake-up) must
        be given: failing here beats a worker that silently reads with no token or drops every
        wake-up.
        """
        from concierge.brain.graph import build_graph
        from concierge.suggestions import get_suggestion_store
        from concierge.worker.push import HttpSuggestionPusher

        stub = settings.use_stub_tools
        if not stub:
            missing = [
                name
                for name, seam in (
                    ("tokens", tokens),
                    ("scheduler", scheduler),
                    ("audience", audience),
                )
                if seam is None
            ]
            if missing:
                raise ValueError(f"a real backend needs these worker seams: {', '.join(missing)}")
        return cls(
            prechecks=prechecks,
            graph=build_graph(backend, None, model_factory, initiator=Initiator.ROUTINE),
            backend=backend,
            tokens=tokens or StubRoutineTokenSource(),
            suggestions=suggestions or get_suggestion_store(),
            pusher=pusher
            or (StubSuggestionPusher() if stub else HttpSuggestionPusher.from_settings(settings)),
            scheduler=scheduler or InMemoryWakeupScheduler(),
            audience=audience or StubAudienceReader(),
            slot_held=slot_held,
            suggestion_id_key=suggestion_id_key,
            brain_timeout_seconds=settings.routine_brain_timeout_seconds,
        )


def _tracing_callbacks() -> list[Any]:
    from concierge.observability import callbacks

    return callbacks()


# --- the run -------------------------------------------------------------------------------


@dataclass
class _Record:
    """What one run has decided so far; becomes the ``Outcome``."""

    result: Result = Result.NO_SUGGESTION
    skip_reason: str | None = None
    suggestion_id: str | None = None
    notes: list[str] = field(default_factory=list)
    # A rebook plan's next wake-up and the facts it carries, once the plan is known (FR-028).
    wake_at: datetime | None = None
    wake_facts: JobFacts | None = None

    def end(self, result: Result, *notes: str, skip: str | None = None) -> _Record:
        self.result = result
        self.skip_reason = skip
        self.notes.extend(notes)
        return self


async def process(job: Job, deps: RunnerDeps) -> Outcome:
    """Run one job to its ``Outcome``. Never raises (except cancellation): a failure is
    ``FAILED``, whose ``retry`` tells the handler to report it to SQS."""
    started = time.monotonic()
    record = _Record()
    now = deps.prechecks.clock()
    try:
        checked = await deps.prechecks.run(job)
        if isinstance(checked, Skip):
            record.end(Result.SKIPPED, skip=checked.reason.value)
        else:
            async with deps.prechecks.claimed(checked):
                await _run(job, deps, checked, record, now)
    except Exception as exc:  # noqa: BLE001 — every fault is a recorded, retried FAILED
        record = _Record(wake_at=record.wake_at, wake_facts=record.wake_facts).end(
            Result.FAILED, type(exc).__name__
        )
    if job.routine is Routine.REBOOK_CHECK:
        await _keep_chain(job, deps, record, now)
    outcome = Outcome(
        job_id=job.job_id,
        routine=job.routine.value,
        trigger=job.trigger.value,
        user_ref=user_ref(job.user_id),
        result=record.result,
        skip_reason=record.skip_reason,
        suggestion_id=record.suggestion_id,
        duration_ms=int((time.monotonic() - started) * 1000),
        notes=tuple(record.notes),
    )
    log = logger.warning if outcome.result is Result.FAILED else logger.info
    log(
        "worker: job ended result=%s skip=%s routine=%s trigger=%s user=%s job_id=%s "
        "suggestion=%s pushed=%s duration_ms=%d notes=%s",
        outcome.result.value,
        outcome.skip_reason or "-",
        outcome.routine,
        outcome.trigger,
        outcome.user_ref,
        outcome.job_id,
        outcome.suggestion_id or "-",
        outcome.pushed,
        outcome.duration_ms,
        ",".join(outcome.notes) or "-",
    )
    return outcome


async def _run(job: Job, deps: RunnerDeps, go: Go, record: _Record, now: datetime) -> None:
    del go  # the claim is held by the caller's ``claimed`` block
    try:
        principal = await deps.tokens.principal_for(job.user_id, job.routine, job.job_id)
    except RoutineTokenRefused as refused:
        record.end(Result.SKIPPED, skip=refused.reason)
        return
    if principal.user_id != job.user_id:
        # The token source answered for someone else: never run as them (INV-002).
        raise RuntimeError("routine token names another user")

    # INV-003: consent first, in this run; without it no history is read at all.
    if not await deps.backend.data_consent(principal, DataConsentKind.PREVIOUS_BOOKINGS):
        record.end(Result.NO_SUGGESTION, "no_consent")
        return
    bookings = await capabilities.my_bookings(
        principal, deps.backend, include_past=True, consented=True
    )

    # The tools' own handle store: what the run's tools resolve, its ids must be issued in. The
    # thread is this run's alone, so its handles go when the run ends, whatever the outcome:
    # an in-process store keeps entries forever and a warm instance would grow with every job.
    handles = get_handle_store()
    thread_id = f"routine-{uuid.uuid4().hex}"
    try:
        await _plan_and_suggest(job, deps, principal, bookings, handles, thread_id, now, record)
    finally:
        await handles.forget(thread_id)


async def _plan_and_suggest(
    job: Job,
    deps: RunnerDeps,
    principal: Principal,
    bookings: Sequence[Booking],
    handles: HandleStore,
    thread_id: str,
    now: datetime,
    record: _Record,
) -> None:
    if job.routine is Routine.REBOOK_CHECK:
        plan = rebook_plan(bookings, job.facts, now)
        if plan is None:
            record.end(Result.NO_SUGGESTION, "no_history")
            return
        # The wake-up is set after the run, whatever it comes to (``_keep_chain``).
        record.wake_at = plan.next_wakeup(now)
        record.wake_facts = JobFacts(business_id=plan.business_id, location_id=plan.location_id)
        if not plan.due(now):
            record.end(Result.NO_SUGGESTION, "already_booked" if plan.upcoming else "not_due")
            return
        ids = await handles.substitute(
            thread_id, {"business_id": plan.business_id, "location_id": plan.location_id}
        )
        task = rebook_task(plan, ids, now)
        await _suggest(job, deps, principal, thread_id, task, bookings, now, record)
        return

    if await deps.slot_held(job.facts):
        record.end(Result.SKIPPED, "waitlist_hold", skip=SkipReason.TRIGGER_STALE.value)
        return
    fit = slot_fit(bookings, job.facts, now)
    if fit is None:
        record.end(Result.NO_SUGGESTION, "no_fit")
        return
    ids = await handles.substitute(
        thread_id,
        {"business_id": fit.business_id, "location_id": fit.location_id, "staff_id": fit.staff_id},
    )
    await _suggest(
        job,
        deps,
        principal,
        thread_id,
        slot_task(fit, ids),
        bookings,
        now,
        record,
        reschedule_of=fit.reschedule_of,
    )


# Skips after which the chain is left alone: a duplicate (the delivery that owns the job sets it),
# the kill switch (the handler keeps the job on the queue) and a user who is gone.
_NO_CHAIN = frozenset(
    {
        SkipReason.IN_PROGRESS.value,
        SkipReason.ALREADY_DONE.value,
        SkipReason.WORKER_DISABLED.value,
        "user_gone",
    }
)
# Out of reach for now, back within a month: opted out, a token Go refused (with ``no_consent``).
_LATER = frozenset({SkipReason.NOT_OPTED_IN.value, "token_refused"})


async def _keep_chain(job: Job, deps: RunnerDeps, record: _Record, now: datetime) -> None:
    """A3: set a rebook user's next wake-up after any run but the ones in ``_NO_CHAIN`` (module
    docstring, step 4). Never raises: a wake-up that cannot be set is noted on the record."""
    skip = record.skip_reason if record.result is Result.SKIPPED else None
    if skip in _NO_CHAIN:
        return
    try:
        zone = _zone(await deps.prechecks.timezones.timezone_of(job.user_id))
    except Exception as exc:  # noqa: BLE001 — as a scheduler failure: noted, never fatal
        logger.warning("worker: wake-up not set job_id=%s error=%s", job.job_id, type(exc).__name__)
        record.notes.append("schedule_failed")
        return
    quiet = deps.prechecks.quiet_hours
    at: datetime
    if skip == SkipReason.QUIET_HOURS.value:
        at = quiet.end_after(now.astimezone(zone)) if zone else now + RECHECK_NO_ZONE
    elif skip == SkipReason.FREQUENCY_CAP.value:
        at = _next_morning(quiet, now.astimezone(zone)) if zone else now + RECHECK_NO_ZONE
    elif skip in _LATER or "no_consent" in record.notes:
        at = now + RECHECK_LATER
    elif record.wake_at is not None:
        at = record.wake_at
    elif skip == SkipReason.TRIGGER_STALE.value:
        # Already rebooked there (the pre-check): look again one default interval on. The visit
        # they booked starts its own chain when it is completed.
        at = now + DEFAULT_REBOOK_INTERVAL
    else:
        return  # no completed visit to go by: their first visit starts the chain
    if zone is not None:
        at = quiet.end_after(at.astimezone(zone))
    await _schedule(deps, job, at, record.wake_facts or job.facts, record)


def _next_morning(quiet: QuietHours, local: datetime) -> datetime:
    """The end of quiet hours on the user's next local day: when their day cap has reset."""
    return datetime.combine(local.date() + timedelta(days=1), quiet.end, tzinfo=local.tzinfo)


async def _schedule(
    deps: RunnerDeps, job: Job, at: datetime, facts: JobFacts, record: _Record
) -> None:
    """Set the next wake-up. A failure is noted, never fatal: the suggestion stands and the next
    event re-plans (contracts.md §7)."""
    try:
        await deps.scheduler.upsert(job.user_id, job.routine, at, facts)
    except Exception as exc:  # noqa: BLE001
        logger.warning("worker: wake-up not set job_id=%s error=%s", job.job_id, type(exc).__name__)
        record.notes.append("schedule_failed")


async def _suggest(
    job: Job,
    deps: RunnerDeps,
    principal: Principal,
    thread_id: str,
    task: str,
    bookings: Sequence[Booking],
    now: datetime,
    record: _Record,
    *,
    reschedule_of: str | None = None,
) -> None:
    if deps.suggestion_id_key:
        # A2: a retry whose earlier attempt stored this job's suggestion re-sends it as it is.
        stored = await deps.suggestions.get(_suggestion_id(deps.suggestion_id_key, job))
        if stored is not None and stored.owner_user_id == job.user_id:
            if stored.expired(now):
                record.end(Result.NO_SUGGESTION, "expired")
                return
            record.notes.append("resent")
            await _deliver(job, deps, stored, now, record)
            return
    card = memory_card(bookings, now)
    text = routine_input(task, trigger=job.trigger.value, now=now, card=card)
    config = background_config(job, principal, thread_id, deps.callbacks())
    result = await asyncio.wait_for(
        deps.graph.ainvoke(
            {"messages": [HumanMessage(content=text)], "pending_confirmation": None}, config
        ),
        timeout=deps.brain_timeout_seconds,
    )
    messages: list[Any] = list(result.get("messages") or [])
    draft = parse_answer(messages[-1] if messages else None)
    if draft is None:
        record.end(Result.NO_SUGGESTION, "unparseable")
        return
    if draft is _NONE:
        record.end(Result.NO_SUGGESTION)
        return
    assert isinstance(draft, Draft)
    handles = get_handle_store()
    option = await option_from_run(
        draft, messages, bookings, thread_id, handles, service_id=job.facts.service_id or ""
    )
    if isinstance(option, _Rejected):
        record.end(Result.DROPPED_UNVERIFIED, *option.fields)
        return
    message = draft.message.strip()
    if not message or len(message) > MAX_MESSAGE_CHARS or "\n" in message:
        record.end(Result.DROPPED_UNVERIFIED, "message_length")
        return
    # FR-026: against this run's tool results only, stricter than a live turn's check.
    tool_results = [m for m in messages if isinstance(m, ToolMessage)]
    left = ungrounded_claims(message, tool_results)
    if left:
        record.end(Result.DROPPED_UNVERIFIED, *sorted({c.kind for c in left}))
        return
    # Grounded is not enough: every time and price the message states must be ITS option's, not
    # another slot or service this run happened to read.
    prices = [float(option.price)] if option.price is not None else []
    if unbound_claims(message, instants=_readings(option, bookings), prices=prices):
        record.end(Result.DROPPED_UNVERIFIED, "mismatch")
        return
    if reschedule_of is not None:
        # D10: the slot fits because it is earlier than this booking of theirs, so the
        # suggestion moves it. Kept server-side with the suggestion; never in the push.
        option = option.model_copy(update={"reschedule_of": reschedule_of})

    expires_at = suggestion_expiry(job.routine, now, option.start_at)
    if expires_at <= now:
        record.end(Result.NO_SUGGESTION, "expired")
        return
    suggestion = Suggestion(
        suggestion_id=_suggestion_id(deps.suggestion_id_key, job),
        owner_user_id=job.user_id,
        routine=job.routine.value,
        message=message,
        option=option,
        created_at=now,
        expires_at=expires_at,
    )
    await _deliver(job, deps, suggestion, now, record)


async def _deliver(
    job: Job, deps: RunnerDeps, suggestion: Suggestion, now: datetime, record: _Record
) -> None:
    """Reserve a place under the caps, store, push. A push that does not go out gives its place
    back; one that raises does too when this attempt took it, and the job fails.

    The place is reserved once per suggestion id (A2): an earlier attempt whose push went out
    before the run failed left its reservation marked, so the retry's re-send is not counted
    again."""
    checks = deps.prechecks
    zone = _zone(await checks.timezones.timezone_of(job.user_id))
    if zone is None:
        record.end(Result.SKIPPED, skip=SkipReason.QUIET_HOURS.value)  # A12
        return
    local = now.astimezone(zone)
    marker = f"concierge:sugg:reserved:{suggestion.suggestion_id}"
    reserved_here = await checks.claims.claim(marker, "1", _RESERVED_TTL_SECONDS) is None
    if reserved_here and not await reserve_suggestion(
        checks.counters, job.user_id, local, checks.daily_cap, checks.weekly_cap
    ):
        await checks.claims.delete_if(marker, "1")
        record.end(Result.SKIPPED, skip=SkipReason.FREQUENCY_CAP.value)
        return

    async def give_back() -> None:
        await release_suggestion(checks.counters, job.user_id, local)
        await checks.claims.delete_if(marker, "1")

    try:
        await deps.suggestions.put(suggestion)
        record.suggestion_id = suggestion.suggestion_id
        answer = await deps.pusher.push(job.user_id, suggestion)
    except BaseException:
        if reserved_here:
            await give_back()
        raise
    if answer.sent:
        record.end(Result.PUSHED)
        return
    await give_back()  # Go said it did not go out: nothing to count, whoever reserved it
    if answer.status is PushStatus.SKIPPED:
        record.end(Result.SKIPPED, skip=f"push_{answer.reason or 'skipped'}")
    elif answer.status is PushStatus.USER_GONE:
        record.end(Result.SKIPPED, skip="user_gone")
    else:
        record.end(Result.SKIPPED, skip="push_rejected")


def _readings(option: SuggestionOption, bookings: Sequence[Booking]) -> list[datetime]:
    """The option's start as the message may say it: as the slot gave it, and in the venue's own
    zone (from the user's bookings there), whichever offset the model's ``start_at`` was in."""
    out = [option.start_at]
    for zone_name in {b.timezone for b in bookings if b.business_id == option.business_id}:
        zone = _zone(zone_name)
        if zone is not None:
            out.append(option.start_at.astimezone(zone))
    return out


def _zone(name: str | None) -> ZoneInfo | None:
    if not name:
        return None
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return None


def _suggestion_id(key: bytes, job: Job) -> str:
    """``sg_`` + 22 url-safe characters of an HMAC over the job and user (contracts.md §1), or a
    fresh random id when no key is configured."""
    if not key:
        return new_suggestion_id()
    mac = hmac.new(key, f"{job.job_id}\x1f{job.user_id}".encode(), hashlib.sha256).digest()
    return "sg_" + base64.urlsafe_b64encode(mac).decode().rstrip("=")[:22]


def background_config(
    job: Job, principal: Principal, thread_id: str, callbacks: list[Any]
) -> dict[str, Any]:
    """The run's config: the principal out-of-band, a routine initiator, a throwaway thread, and
    trace attributes that tag it ``background`` (FR-035). Traces go through the same tracing
    client as live turns, so the same masking applies; the user is named by ``user_ref``."""
    from concierge.observability import tracing_enabled

    tags = [BACKGROUND_TAG, f"routine:{job.routine.value}", f"trigger:{job.trigger.value}"]
    metadata: dict[str, Any] = {
        "background": True,
        "routine": job.routine.value,
        "trigger": job.trigger.value,
        "job_id": job.job_id,
        "user_ref": user_ref(job.user_id),
    }
    if tracing_enabled():
        metadata |= {
            "langfuse_user_id": user_ref(job.user_id),
            "langfuse_session_id": thread_id,
            "langfuse_tags": tags,
        }
    return {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: principal,
            "thread_id": thread_id,
            INITIATOR_CONFIG_KEY: Initiator.ROUTINE,
        },
        "tags": tags,
        "metadata": metadata,
        "callbacks": callbacks,
        "run_name": "concierge_routine",
        "recursion_limit": RECURSION_LIMIT,
    }


# --- the structured answer -----------------------------------------------------------------


class Draft(BaseModel):
    """The suggestion the model drafted. Its ids are this run's handles."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    message: str
    business_id: str
    location_id: str | None = None
    service: str
    start_at: AwareDatetime
    staff_id: str | None = None
    price: float | None = None


class _Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    suggestion: Draft | None


_NONE = object()  # the model said there is nothing to suggest
_FENCE = re.compile(r"\A```(?:json)?\s*(?P<body>.*?)\s*```\Z", re.S)


def parse_answer(message: Any) -> Draft | object | None:
    """The model's final answer: a ``Draft``, ``_NONE`` for an explicit nothing, or ``None`` when
    it is not exactly the JSON object asked for (one code fence around it is tolerated)."""
    if not isinstance(message, AIMessage) or message.tool_calls:
        return None
    content = message.content
    text = (
        content
        if isinstance(content, str)
        else "".join(str(b.get("text", "")) if isinstance(b, dict) else str(b) for b in content)
    ).strip()
    fenced = _FENCE.match(text)
    if fenced:
        text = fenced.group("body")
    try:
        answer = _Answer.model_validate_json(text)
    except ValidationError:
        return None
    return _NONE if answer.suggestion is None else answer.suggestion


@dataclass(frozen=True)
class _Rejected:
    fields: tuple[str, ...]


def _calls_by_id(messages: Sequence[Any]) -> dict[str, Mapping[str, Any]]:
    out: dict[str, Mapping[str, Any]] = {}
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                if call.get("id"):
                    out[str(call["id"])] = call
    return out


def _parsed(message: ToolMessage) -> Any:
    content = message.content
    if isinstance(content, str):
        try:
            return json.loads(content)
        except ValueError:
            return None
    return content


def _tool_answers(messages: Sequence[Any]) -> Iterator[tuple[str, Mapping[str, Any], Any]]:
    """``(tool name, call args, parsed answer)`` for every tool answer in the run."""
    calls = _calls_by_id(messages)
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        call = calls.get(message.tool_call_id) or {}
        name = message.name or str(call.get("name") or "")
        args = call.get("args") or {}
        yield name, args if isinstance(args, Mapping) else {}, _parsed(message)


def _slots(
    node: Any, context: dict[str, Any]
) -> Iterator[tuple[Mapping[str, Any], dict[str, Any]]]:
    """Every dict with a ``start_at`` under ``node``, with the ``business_id``/``location_id``
    its enclosing records (or the call) gave it."""
    if isinstance(node, Mapping):
        here = dict(context)
        for key in ("business_id", "location_id"):
            if isinstance(node.get(key), str):
                here[key] = node[key]
        if "start_at" in node:
            yield node, here
        for value in node.values():
            yield from _slots(value, here)
    elif isinstance(node, list):
        for item in node:
            yield from _slots(item, context)


def _instant(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def _same(a: Any, b: Any) -> bool:
    return (
        isinstance(a, str) and isinstance(b, str) and a.strip().casefold() == b.strip().casefold()
    )


async def option_from_run(
    draft: Draft,
    messages: Sequence[Any],
    bookings: Sequence[Booking],
    thread_id: str,
    handles: HandleStore,
    *,
    service_id: str = "",
) -> SuggestionOption | _Rejected:
    """The option behind ``draft``, every field from this run's own reads, or the names of the
    fields that are not (FR-025, FR-026). Never trusts a value only the model gave."""
    # The slot: a free time this run's slot tools listed, at the drafted venue, for the drafted
    # service (the call's own ``service``), with the drafted staff when one is named.
    match: tuple[Mapping[str, Any], dict[str, Any], Mapping[str, Any]] | None = None
    for name, args, answer in _tool_answers(messages):
        if name not in _SLOT_TOOLS:
            continue
        seed = {k: args[k] for k in ("business_id", "location_id") if isinstance(args.get(k), str)}
        for slot, context in _slots(answer, seed):
            if _instant(slot.get("start_at")) != draft.start_at:
                continue
            if context.get("business_id") != draft.business_id:
                continue
            if draft.location_id and context.get("location_id") not in (None, draft.location_id):
                continue
            if draft.staff_id and slot.get("staff_id") != draft.staff_id:
                continue
            match = (slot, context, args)
            break
        if match:
            break
    if match is None:
        return _Rejected(("start_at",))
    slot, context, args = match
    service = args.get("service") or slot.get("service")
    if not _same(service, draft.service):
        return _Rejected(("service",))
    assert isinstance(service, str)

    price: Decimal | None = None
    currency: str | None = None
    if draft.price is not None:
        for name, call_args, answer in _tool_answers(messages):
            if name != _PRICING_TOOL or call_args.get("business_id") != draft.business_id:
                continue
            for row in answer if isinstance(answer, list) else []:
                if (
                    isinstance(row, Mapping)
                    and _same(row.get("service"), service)
                    and isinstance(row.get("price"), int | float)
                    and abs(float(row["price"]) - draft.price) < 0.005
                ):
                    price = Decimal(str(row["price"]))
                    currency = row.get("currency") if isinstance(row.get("currency"), str) else None
                    break
            if price is not None:
                break
        if price is None:
            return _Rejected(("price",))

    location = draft.location_id or context.get("location_id")
    staff_handle = draft.staff_id if draft.staff_id else None
    raw: dict[str, str | None] = {}
    for key, value in (
        ("business_id", draft.business_id),
        ("location_id", location),
        ("staff_id", staff_handle),
    ):
        if value is None:
            raw[key] = None
            continue
        resolved = (
            await resolve_strict(handles, thread_id, value, field=key)
            if looks_like_a_handle(value)
            else None
        )
        if resolved is None:
            return _Rejected(("ids",))
        raw[key] = resolved
    if raw["location_id"] is None:
        return _Rejected(("ids",))

    business_name = _business_name(raw["business_id"], draft.business_id, messages, bookings)
    if business_name is None:
        return _Rejected(("business_name",))
    # A name the slot tool masked ("a stylist") is no person: the staff id alone says who.
    staff_name = slot.get("staff_name") if staff_handle else None
    if isinstance(staff_name, str) and staff_name.strip().casefold() in NO_STAFF_PREFERENCE:
        staff_name = None
    return SuggestionOption(
        service=service,
        business_name=business_name,
        staff_name=staff_name if isinstance(staff_name, str) and staff_name else None,
        start_at=draft.start_at,
        price=price,
        currency=currency,
        location_id=str(raw["location_id"]),
        business_id=str(raw["business_id"]),
        service_id=service_id,
        staff_id=raw["staff_id"],
    )


def _business_name(
    raw_id: str | None, handle: str, messages: Sequence[Any], bookings: Sequence[Booking]
) -> str | None:
    """The venue's name from the user's own bookings, else from a tool record of this run that
    carries the drafted venue's handle. Never the model's own wording."""
    for booking in sorted(bookings, key=lambda b: b.start_at, reverse=True):
        if booking.business_id == raw_id and booking.business_name:
            return booking.business_name
    for _, _, answer in _tool_answers(messages):
        for record in _records(answer):
            if record.get("business_id") == handle:
                for key in ("name", "business_name"):
                    if isinstance(record.get(key), str) and record[key]:
                        return str(record[key])
    return None


def _records(node: Any) -> Iterator[Mapping[str, Any]]:
    if isinstance(node, Mapping):
        yield node
        for value in node.values():
            yield from _records(value)
    elif isinstance(node, list):
        for item in node:
            yield from _records(item)


# --- the stale trigger (FR-021, A5) --------------------------------------------------------


def trigger_check(
    tokens: RoutineTokenSource, backend: BookingBackend, clock: Callable[[], datetime]
) -> TriggerPredicate:
    """The pre-checks' "trigger stale" predicate (``PreChecks.trigger_valid``), from the runner's
    own reads and before any model call. ``False`` (stale) when:

    - a rebook check's user already has an active booking still to come at the venue (and service)
      the trigger names (``already_rebooked``);
    - a freed slot that fits the user is no longer listed by a live availability read.

    It reads as the run does: the routine token for exactly the job's user, then the
    previous-bookings consent, and the history only under it (INV-003). Whatever it cannot judge
    (no consent, a refused token, another user's token, a slot that does not fit) reads as still
    valid: the run then records its own outcome for it, with no model call either. A read that
    fails raises, so the pre-checks release the claim and SQS retries the job.
    """

    async def still_applies(job: Job) -> bool:
        if not job.facts.business_id or (
            job.routine is Routine.SLOT_OPENED and job.facts.start_at is None
        ):
            return True  # names no venue (or no slot): nothing here to find stale, nothing read
        try:
            principal = await tokens.principal_for(job.user_id, job.routine, job.job_id)
        except RoutineTokenRefused:
            return True
        if principal.user_id != job.user_id:
            return True
        if not await backend.data_consent(principal, DataConsentKind.PREVIOUS_BOOKINGS):
            return True
        bookings = await capabilities.my_bookings(
            principal, backend, include_past=True, consented=True
        )
        now = clock()
        if job.routine is Routine.REBOOK_CHECK:
            return not already_rebooked(bookings, job.facts, now)
        fit = slot_fit(bookings, job.facts, now)
        if fit is None:
            return True
        start = fit.start_at
        slots = await capabilities.get_availability(
            principal,
            backend,
            fit.business_id,
            fit.service,
            start,
            start + _SLOT_RECHECK_WINDOW,
            None,
            location_id=fit.location_id,
        )
        return any(
            slot.start_at == start and (fit.staff_id is None or slot.staff_id == fit.staff_id)
            for slot in slots
        )

    return still_applies


# --- events to jobs ------------------------------------------------------------------------


async def expand(event: DomainEvent, deps: RunnerDeps) -> tuple[Job, ...]:
    """The per-user jobs one domain event gives (T2.14). A per-user event gives that user's job;
    a ``slot_freed`` gives one ``slot_opened`` job per audience user (≤ 50), or none when Go holds
    the slot for the waitlist (F10)."""
    derived = jobs_for_event(event)
    if not isinstance(derived, AudienceNeeded):
        return derived
    if await deps.slot_held(derived.facts):
        logger.info("worker: freed slot held for the waitlist event_id=%s", event.event_id)
        return ()
    return await resolve_audience(derived, deps.audience)


__all__ = [
    "BACKGROUND_TAG",
    "Draft",
    "RoutineTokenRefused",
    "RoutineTokenSource",
    "RunnerDeps",
    "StubAudienceReader",
    "StubRoutineTokenSource",
    "background_config",
    "expand",
    "option_from_run",
    "parse_answer",
    "process",
    "trigger_check",
]
