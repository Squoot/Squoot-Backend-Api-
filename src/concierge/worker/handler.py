"""The SQS batch handler behind the Lambda worker (concierge-agent-parity T2.8, ADR-0015).

``handle_batch`` takes one SQS event-source batch (batch size 1 in the event source mapping, but
any N is handled) and returns the partial-batch response
``{"batchItemFailures": [{"itemIdentifier": <messageId>}, ...]}``: SQS deletes every record not
listed and redelivers the listed ones, up to ``maxReceiveCount``, then the DLQ (FR-023).

Per record:

1. **Body.** Raw SNS delivery makes the body the message JSON. A wrapped SNS envelope
   (``{"Type": "Notification", "Message": "<json>"}``) is unwrapped too, with one warning per
   instance, so a subscription missing raw delivery is visible rather than a silent loss
   (``companions/contracts.md`` § 2).
2. **Parse** with ``parse_message``. A ``JobRejection`` is recorded and acknowledged: a retry
   cannot fix a malformed message, so a poison message must not cycle to the DLQ.
3. **Kill switch** (FR-033). Disabled: nothing runs and nothing is built; every record leaves a
   ``skipped`` / ``worker_disabled`` record. Each is acknowledged except a ``rebook_check`` job,
   which is reported failed so SQS keeps it: it is the link that sets the user's next wake-up
   (FR-028), and acknowledging it unrun would end their chain for good. SQS redelivers it and,
   after ``maxReceiveCount``, sets it aside in the DLQ (alarmed, redrivable once the worker is
   back on). Writing a wake-up instead would mean building clients and calling AWS while the
   switch says stop. A ``slot_opened`` job is good for two hours at most and is dropped.
4. **Domain event** → ``expand`` → ``enqueue`` the per-user jobs. Either failing fails the record.
5. **Job** → ``process`` → ``Outcome``. ``Outcome.retry`` (``FAILED``) fails the record. A
   processor that raises is recorded as ``FAILED`` and fails the record. So does a ``SKIPPED``
   ``in_progress``: another delivery holds the job's claim, or a run died holding it, and the job
   is not done, so SQS must show it again (by then the claim has lapsed or the job is done,
   FR-023). A ``rebook_check`` the runner skips as ``worker_disabled`` is kept as in step 3.

Every job leaves exactly one structured JSON log line (FR-034) with the ``Outcome`` fields. The
user appears only as ``Outcome.user_ref`` (opaque, non-reversible); no raw user id, message body,
fact or exception message is ever logged, only exception type names.

The three seams are plain async callables so the real runner (``worker/runner.py``:
``process(job, deps)`` / ``expand(event, deps)``) is wired in one factory
(``lambda_entry.build_deps``), and tests inject fakes. Nothing here keeps state about a user
between records (INV-004): every per-record value is a local.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from concierge.worker.checks import SkipReason
from concierge.worker.jobs import DomainEvent, Job, JobRejection, Routine, parse_message
from concierge.worker.outcome import Outcome, Result, user_ref

logger = logging.getLogger(__name__)

JobProcessor = Callable[[Job], Awaitable[Outcome]]
EventExpander = Callable[[DomainEvent], Awaitable[tuple[Job, ...]]]
JobEnqueuer = Callable[[Sequence[Job]], Awaitable[None]]

BatchResponse = dict[str, list[dict[str, str]]]

# Once per instance: an SNS envelope means a subscription is missing raw delivery. Not user state.
_envelope_warned = False


@dataclass(frozen=True)
class WorkerDeps:
    """What a warm instance runs records with. Shared clients only; nothing per user."""

    process: JobProcessor
    expand: EventExpander
    enqueue: JobEnqueuer


async def handle_batch(
    event: Mapping[str, Any], deps: WorkerDeps | None, *, enabled: bool
) -> BatchResponse:
    """Run one SQS batch. ``deps`` may be ``None`` only when ``enabled`` is false."""
    records = event.get("Records")
    if not isinstance(records, list):
        raise ValueError("not an SQS event: no Records list")
    if enabled and deps is None:
        raise ValueError("worker enabled but no deps to run jobs with")
    failures: list[dict[str, str]] = []
    for record in records:
        message_id = ""
        if isinstance(record, Mapping):
            message_id = str(record.get("messageId") or "")
        try:
            ok = await _handle_record(record, deps, enabled=enabled, message_id=message_id)
        except Exception as exc:  # a bug here must fail one record, not the batch
            _log(logging.ERROR, "worker_record_error", message_id=message_id, error=_name(exc))
            ok = False
        if not ok:
            failures.append({"itemIdentifier": message_id})
    return {"batchItemFailures": failures}


def unwrap_sns(body: str) -> str:
    """The inner message of an SNS ``Notification`` envelope, else ``body`` unchanged."""
    global _envelope_warned
    try:
        data = json.loads(body)
    except ValueError:
        return body
    if (
        isinstance(data, dict)
        and data.get("Type") == "Notification"
        and isinstance(data.get("Message"), str)
    ):
        if not _envelope_warned:
            _envelope_warned = True
            logger.warning(
                "worker: SNS envelope on agent-jobs; the subscription is missing raw message "
                "delivery (contracts.md § 2). Unwrapped and processed."
            )
        message: str = data["Message"]
        return message
    return body


async def _handle_record(
    record: Any, deps: WorkerDeps | None, *, enabled: bool, message_id: str
) -> bool:
    """Run one record. True acknowledges it; False reports it failed so SQS redelivers it."""
    body = record.get("body") if isinstance(record, Mapping) else None
    parsed = parse_message(unwrap_sns(body) if isinstance(body, str) else "")
    if isinstance(parsed, JobRejection):
        _log(
            logging.WARNING,
            "worker_rejected",
            message_id=message_id,
            reason=parsed.reason.value,
            fields=list(parsed.fields),
            id=parsed.message_id,
        )
        return True
    if not enabled:
        if isinstance(parsed, Job):
            outcome = _skipped(parsed)
            redeliver = _redeliver(parsed, outcome)
            _log_outcome(outcome, message_id, redeliver=redeliver)
            return not redeliver
        _log_event(parsed, message_id, result="skipped", skip_reason="worker_disabled")
        return True
    assert deps is not None
    if isinstance(parsed, DomainEvent):
        return await _run_event(parsed, deps, message_id)
    return await _run_job(parsed, deps, message_id)


async def _run_job(job: Job, deps: WorkerDeps, message_id: str) -> bool:
    started = time.monotonic()
    error: str | None = None
    try:
        outcome = await deps.process(job)
    except Exception as exc:
        error = _name(exc)
        outcome = Outcome(
            job_id=job.job_id,
            routine=job.routine.value,
            trigger=job.trigger.value,
            user_ref=user_ref(job.user_id),
            result=Result.FAILED,
            duration_ms=_ms_since(started),
        )
    if job.user_id in outcome.user_ref:
        # The record is the one place a user could leak into logs: never let a raw id through.
        outcome = dataclasses.replace(outcome, user_ref=user_ref(job.user_id))
    redeliver = _redeliver(job, outcome)
    _log_outcome(outcome, message_id, error=error, redeliver=redeliver)
    return not redeliver


def _redeliver(job: Job, outcome: Outcome) -> bool:
    """Whether the record is reported failed, so SQS shows it again: a ``FAILED`` job, a job
    another delivery is still running (or died running), and a rebook check the kill switch
    stopped (module docstring, steps 3 and 5)."""
    if outcome.retry:
        return True
    if outcome.result is not Result.SKIPPED:
        return False
    if outcome.skip_reason == SkipReason.IN_PROGRESS.value:
        return True
    return (
        outcome.skip_reason == SkipReason.WORKER_DISABLED.value
        and job.routine is Routine.REBOOK_CHECK
    )


async def _run_event(event: DomainEvent, deps: WorkerDeps, message_id: str) -> bool:
    started = time.monotonic()
    try:
        jobs = await deps.expand(event)
        if jobs:
            await deps.enqueue(jobs)
    except Exception as exc:
        _log_event(
            event, message_id, result="failed", error=_name(exc), duration_ms=_ms_since(started)
        )
        return False
    _log_event(event, message_id, result="expanded", jobs=len(jobs), duration_ms=_ms_since(started))
    return True


def _skipped(job: Job) -> Outcome:
    return Outcome(
        job_id=job.job_id,
        routine=job.routine.value,
        trigger=job.trigger.value,
        user_ref=user_ref(job.user_id),
        result=Result.SKIPPED,
        skip_reason=SkipReason.WORKER_DISABLED.value,
    )


def _log_outcome(
    outcome: Outcome, message_id: str, *, error: str | None = None, redeliver: bool | None = None
) -> None:
    """FR-034: one JSON line per job, every ``Outcome`` field plus ``pushed`` and ``retry``
    (whether SQS is asked to deliver the record again)."""
    fields: dict[str, Any] = dataclasses.asdict(outcome)
    fields["result"] = outcome.result.value
    fields["notes"] = list(outcome.notes)
    fields["pushed"] = outcome.pushed
    fields["retry"] = outcome.retry if redeliver is None else redeliver
    if error is not None:
        fields["error"] = error
    level = logging.WARNING if outcome.retry else logging.INFO
    _log(level, "worker_outcome", message_id=message_id, **fields)


def _log_event(
    event: DomainEvent,
    message_id: str,
    *,
    result: str,
    jobs: int = 0,
    skip_reason: str | None = None,
    error: str | None = None,
    duration_ms: int = 0,
) -> None:
    _log(
        logging.WARNING if result == "failed" else logging.INFO,
        "worker_event",
        message_id=message_id,
        event_id=event.event_id,
        type=event.type.value,
        user_ref=user_ref(event.user_id) if event.user_id else None,
        result=result,
        jobs=jobs,
        skip_reason=skip_reason,
        error=error,
        duration_ms=duration_ms,
    )


def _log(level: int, record: str, **fields: Any) -> None:
    logger.log(level, "%s", json.dumps({"record": record, **fields}, sort_keys=True))


def _name(exc: BaseException) -> str:
    return type(exc).__name__


def _ms_since(started: float) -> int:
    return int((time.monotonic() - started) * 1000)
