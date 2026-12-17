"""AWS Lambda entry point for the proactive worker (concierge-agent-parity T2.8, ADR-0015).

The Dockerfile ``worker-lambda`` target runs ``python -m awslambdaric
concierge.worker.lambda_entry.handler``. ``python -m concierge.worker`` (the ECS ``svc_workers``
placeholder) is a different entry point and is unchanged.

**Instance lifecycle.** A Lambda instance is one process, reused warm for later invocations,
possibly for other users. So:

- **Cold start, once per instance, lazily on the first invocation** (import stays cheap and
  side-effect free, so tests can import and inject): the agents-config secret is exported into the
  environment (``config/secrets.py``, F15) BEFORE ``get_settings()`` is first built; then, only if
  the worker is enabled, ``build_deps`` builds the shared clients. A cold start that raises leaves
  nothing cached, so the next invocation tries again; the failed batch is redelivered by SQS.
- **Only shared clients live at module level** (``_instance``): the event loop and ``WorkerDeps``.
  Nothing per user (INV-004); every per-job value is a local inside ``handler.handle_batch``.

**Event loop: one per instance, reused.** Not ``asyncio.run`` per invocation: that creates and
closes a fresh loop every time, and the shared clients built on the first invocation (aiohttp
sessions, ``redis.asyncio`` pools, LangGraph's async checkpointer) bind to the loop they were made
on, so the second warm invocation would fail with "attached to a different loop" or "Event loop is
closed". The loop is created on first use and driven with ``run_until_complete``; Lambda freezes it
between invocations. If it is ever found closed, a new one is made and the deps are rebuilt with
it, never reused across loops. ``build_deps`` runs inside the loop, so a factory may create
loop-bound clients directly.

**Kill switch (FR-033).** ``worker_enabled`` is re-read on every invocation (settings cache
cleared first), and when off nothing is built and every record is recorded as ``skipped`` /
``worker_disabled``: acknowledged, except a ``rebook_check`` job, which is reported failed so SQS
keeps it (redelivered, then the DLQ after ``maxReceiveCount``, redrivable) and the user's wake-up
chain survives (``handler.py``, A3). Note that changing a Lambda's environment already rolls new
instances, so re-reading is belt and braces: **disabling the event source mapping is the faster
switch** (seconds, no instance churn, messages wait on the queue instead of being handled unrun).

**What ``build_deps`` builds** (once per instance): the pre-checks over Redis stores when
``redis_url`` is set (else in-process), with the runner's own "trigger stale" predicate
(``runner.trigger_check``: already rebooked there, or the freed slot no longer free, A5), the
routine runner (``RunnerDeps.from_settings``) and the SQS enqueuer; ``process`` and ``expand`` are
the runner's, bound to those deps.

- **Stub backend** (``use_stub_tools``, the default): every seam is its stub. The stub serves one
  fixture caller under any user id, so every user reads as opted in, in Brisbane time (the stub's
  venues); its previous-bookings consent starts off, so a job ends ``no_suggestion`` before the
  model unless a test grants it. Pushes are recorded, wake-ups kept in process.
- **Real backend**: refused at cold start (``WorkerNotConfigured``, naming every gap) unless all
  of these exist: a backend URL, Redis (claims and caps must hold across instances), the routine
  service secret (Go's routine token, ``HttpRoutineTokenSource``; the push uses it too), the
  suggestion id key (a retried push keeps its id, so Go dedupes it), the scheduler target and
  role ARNs and its group (``EventBridgeWakeupScheduler``; never the AWS "default" group, which
  the worker role may not write), and the seams no real client exists for yet, which
  must be injected: the suggestions opt-in, the user's time zone, the freed-slot audience (Go's
  ``POST /v1/concierge/slot-audience`` is not shipped, F4) and whether Go holds a freed slot for
  the waitlist (F10). The default
  factory injects none of them, so a real-backend worker does not start: the batch fails and SQS
  redelivers it. That is the intent until Go's routes exist.

**Local smoke test.** ``python -m concierge.worker.lambda_entry --event event.json`` runs one
SQS-shaped event through the real handler with a stub processor (no backend, no model, no AWS).
Set ``CONCIERGE_WORKER_ENABLED=true`` or every record is skipped by the kill switch.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import json
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from concierge.config import Settings, get_settings
from concierge.config.secrets import load_secrets_into_env
from concierge.worker import runner
from concierge.worker.checks import (
    ClaimStore,
    CounterStore,
    InMemoryClaimStore,
    InMemoryCounterStore,
    PreChecks,
    PreferencesReader,
    StubTimezones,
    TimezoneSource,
    redis_stores,
)
from concierge.worker.enqueue import SqsEnqueuer
from concierge.worker.handler import BatchResponse, WorkerDeps, handle_batch
from concierge.worker.jobs import AudienceNeeded, AudienceReader, DomainEvent, Job, jobs_for_event
from concierge.worker.outcome import Outcome, Result, user_ref
from concierge.worker.routine_token import HttpRoutineTokenSource
from concierge.worker.routines import SlotHeldPredicate, never_held
from concierge.worker.wakeup import EventBridgeWakeupScheduler

if TYPE_CHECKING:
    from concierge.brain.graph import ModelFactory
    from concierge.tools.backend import BookingBackend

logger = logging.getLogger(__name__)

# Settings -> the instance's shared deps. Called once per instance, inside its event loop.
DepsFactory = Callable[[Settings], WorkerDeps]

# The stub backend's venues are in Brisbane; its one fixture caller is read as living there.
STUB_TIMEZONE = "Australia/Brisbane"


class WorkerNotConfigured(RuntimeError):
    """A worker on the real backend lacks a seam it cannot run without. Raised at cold start,
    naming every gap, so the batch fails (SQS redelivers it) instead of running half-wired."""


class _StubOptedIn:
    """Stub backend only: the stub serves one fixture caller under any user id, so every user is
    that caller, and opted in. Never used on a real backend (``build_deps`` refuses there)."""

    async def suggestions_opted_in(self, user_id: str) -> bool:
        return True


def build_deps(
    settings: Settings,
    *,
    model_factory: ModelFactory | None = None,
    backend: BookingBackend | None = None,
    preferences: PreferencesReader | None = None,
    timezones: TimezoneSource | None = None,
    audience: AudienceReader | None = None,
    slot_held: SlotHeldPredicate | None = None,
    clock: Callable[[], datetime] | None = None,
) -> WorkerDeps:
    """The production deps: the ONE place the routine runner is wired (module docstring).

    Every keyword is an injection seam (``functools.partial(build_deps, ...)`` into
    ``configure``): a scripted model, a backend, the readers no real client exists for yet, a
    clock. Left out, each is the stub on the stub backend; on a real backend the readers must be
    given, and the rest come from ``settings``.
    """
    stub = settings.use_stub_tools
    if not stub:
        gaps = _real_backend_gaps(settings, preferences, timezones, audience, slot_held)
        if gaps:
            raise WorkerNotConfigured(
                "the worker on the real backend (CONCIERGE_USE_STUB_TOOLS=false) cannot start: "
                + "; ".join(gaps)
            )
    backend = backend or _backend(settings)
    tokens: runner.RoutineTokenSource = (
        runner.StubRoutineTokenSource() if stub else HttpRoutineTokenSource.from_settings(settings)
    )
    now = clock or (lambda: datetime.now(UTC))
    claims: ClaimStore
    counters: CounterStore
    if settings.redis_url:
        claims, counters = redis_stores(settings.redis_url)
    else:
        claims, counters = InMemoryClaimStore(), InMemoryCounterStore()
    prechecks = PreChecks.from_settings(
        settings,
        claims=claims,
        counters=counters,
        preferences=preferences or _StubOptedIn(),
        timezones=timezones or StubTimezones(default=STUB_TIMEZONE),
        trigger_valid=runner.trigger_check(tokens, backend, now),
        clock=now,
    )
    runner_deps = runner.RunnerDeps.from_settings(
        settings,
        prechecks=prechecks,
        backend=backend,
        model_factory=model_factory,
        tokens=tokens,
        scheduler=None if stub else _scheduler(settings),
        audience=audience,
        slot_held=slot_held or never_held,
        suggestion_id_key=settings.routine_suggestion_id_key.encode(),
    )
    return WorkerDeps(
        process=functools.partial(runner.process, deps=runner_deps),
        expand=functools.partial(runner.expand, deps=runner_deps),
        enqueue=SqsEnqueuer(settings.worker_queue_url),
    )


def _real_backend_gaps(
    settings: Settings,
    preferences: PreferencesReader | None,
    timezones: TimezoneSource | None,
    audience: AudienceReader | None,
    slot_held: SlotHeldPredicate | None,
) -> list[str]:
    """What a real-backend worker is missing, by the setting or seam that would supply it."""
    return [
        message
        for missing, message in (
            (not settings.backend_base_url, "CONCIERGE_BACKEND_BASE_URL is not set"),
            (
                not settings.redis_url,
                "CONCIERGE_REDIS_URL is not set (job claims and caps must hold across instances)",
            ),
            (
                not settings.routine_service_secret,
                "CONCIERGE_ROUTINE_SERVICE_SECRET is not set (routine token and push)",
            ),
            (
                not (settings.routine_scheduler_target_arn and settings.routine_scheduler_role_arn),
                "no wake-up scheduler (CONCIERGE_ROUTINE_SCHEDULER_TARGET_ARN and "
                "CONCIERGE_ROUTINE_SCHEDULER_ROLE_ARN)",
            ),
            (
                not settings.routine_scheduler_group,
                "CONCIERGE_ROUTINE_SCHEDULER_GROUP is not set (wake-ups go in the IaC "
                "concierge-routines group, never the AWS default one)",
            ),
            (
                not settings.routine_suggestion_id_key,
                "CONCIERGE_ROUTINE_SUGGESTION_ID_KEY is not set (a retried push must keep its "
                "suggestion id so Go dedupes it)",
            ),
            (preferences is None, "no suggestions opt-in reader injected (Go route not wired)"),
            (timezones is None, "no user time zone reader injected (Go route not wired)"),
            (
                audience is None,
                "no freed-slot audience reader injected (POST /v1/concierge/slot-audience is "
                "not shipped)",
            ),
            (
                slot_held is None,
                "no waitlist-held slot predicate injected (F10: a slot Go holds for the waitlist "
                "must not be offered)",
            ),
        )
        if missing
    ]


def _scheduler(settings: Settings) -> EventBridgeWakeupScheduler:
    return EventBridgeWakeupScheduler(
        target_arn=settings.routine_scheduler_target_arn,
        role_arn=settings.routine_scheduler_role_arn,
        group_name=settings.routine_scheduler_group,
        region=settings.aws_region,
    )


def _backend(settings: Settings) -> BookingBackend:
    """The stub, or the real HTTP client built as the text API builds it (``api._build_backend``,
    not imported: it would load the whole web app into the Lambda)."""
    if settings.use_stub_tools:
        from concierge.tools.backend import StubBackend

        return StubBackend()
    from concierge.tools.backend_http import HttpBackend

    return HttpBackend(
        base_url=settings.backend_base_url,
        timeout=settings.backend_timeout_seconds,
        write_timeout=settings.backend_write_timeout_seconds,
        default_search_radius_km=settings.search_default_radius_km,
        taxonomy_ttl_seconds=settings.taxonomy_cache_ttl_seconds,
        coverage_ttl_seconds=settings.coverage_cache_ttl_seconds,
        keepalive_seconds=settings.outbound_keepalive_seconds,
    )


@dataclass
class _Instance:
    """Per-instance (never per-user) state: the event loop and the shared clients built on it."""

    loop: asyncio.AbstractEventLoop | None = None
    deps: WorkerDeps | None = None
    secrets_loaded: bool = False


_instance = _Instance()
_deps_factory: DepsFactory = build_deps


def configure(deps_factory: DepsFactory) -> None:
    """Use ``deps_factory`` for this instance (tests, the local smoke run). Drops built deps."""
    global _deps_factory
    _deps_factory = deps_factory
    _instance.deps = None


def reset() -> None:
    """Back to a cold instance with the production factory (tests)."""
    global _deps_factory
    if _instance.loop is not None and not _instance.loop.is_closed():
        _instance.loop.close()
        asyncio.set_event_loop(None)
    _instance.loop = None
    _instance.deps = None
    _instance.secrets_loaded = False
    _deps_factory = build_deps


def handler(event: Mapping[str, Any], context: Any) -> BatchResponse:
    """The Lambda handler: one SQS batch in, the partial-batch failure response out."""
    if not _instance.secrets_loaded:
        load_secrets_into_env()
        _instance.secrets_loaded = True
    get_settings.cache_clear()
    settings = get_settings()
    return _loop().run_until_complete(_run(event, settings))


def _loop() -> asyncio.AbstractEventLoop:
    loop = _instance.loop
    if loop is None or loop.is_closed():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        _instance.loop = loop
        _instance.deps = None  # clients bound to a previous loop are never reused
    return loop


async def _run(event: Mapping[str, Any], settings: Settings) -> BatchResponse:
    if not settings.worker_enabled:
        return await handle_batch(event, None, enabled=False)
    if _instance.deps is None:
        _instance.deps = _deps_factory(settings)
    return await handle_batch(event, _instance.deps, enabled=True)


# --- local smoke run --------------------------------------------------------------------------


def stub_deps(settings: Settings) -> WorkerDeps:
    """Deps that touch nothing: a job comes back ``no_suggestion``; an event derives its jobs
    purely (a freed slot's audience read is skipped) and they are logged, not sent."""

    async def process(job: Job) -> Outcome:
        return Outcome(
            job_id=job.job_id,
            routine=job.routine.value,
            trigger=job.trigger.value,
            user_ref=user_ref(job.user_id),
            result=Result.NO_SUGGESTION,
        )

    async def expand(event: DomainEvent) -> tuple[Job, ...]:
        jobs = jobs_for_event(event)
        return () if isinstance(jobs, AudienceNeeded) else jobs

    async def enqueue(jobs: Sequence[Job]) -> None:
        logger.info("stub enqueue: %d job(s) not sent", len(jobs))

    return WorkerDeps(process=process, expand=expand, enqueue=enqueue)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m concierge.worker.lambda_entry",
        description="Run one SQS-shaped event through the Lambda handler with stub deps.",
    )
    parser.add_argument("--event", required=True, help="path to an SQS event JSON file, or -")
    args = parser.parse_args(argv)
    logging.basicConfig(level="INFO")
    if args.event == "-":
        event = json.load(sys.stdin)
    else:
        with open(args.event, encoding="utf-8") as handle:
            event = json.load(handle)
    configure(stub_deps)
    response = handler(event, None)
    print(json.dumps(response))
    if not get_settings().worker_enabled:
        print(
            "note: CONCIERGE_WORKER_ENABLED is off, so every record was skipped",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
