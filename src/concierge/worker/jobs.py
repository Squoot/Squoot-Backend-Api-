"""The two messages a background worker takes (concierge-agent-parity FR-020).

**(a) Job v1** — one user, one routine: the one input a routine run takes. EventBridge schedules
publish it directly, and ``jobs_for_event`` derives it from a domain event (references.md § "Job
message")::

    {"v": 1, "job_id": "…", "user_id": "…",
     "routine": "rebook_check | slot_opened",
     "trigger": "visit_completed | booking_cancelled | slot_freed | scheduled",
     "facts": {"appointment_id": "…", "business_id": "…", "location_id": "…",
               "service_id": "…", "staff_id": "…", "start_at": "RFC3339"},
     "emitted_at": "RFC3339"}

**(b) Domain event v1** — what Go publishes to SNS: a booking fact, not a job. A freed slot
belongs to no single user, so ``user_id`` is required for ``visit_completed`` and
``booking_cancelled`` and must be absent for ``slot_freed``::

    {"v": 1, "event_id": "…", "type": "visit_completed | booking_cancelled | slot_freed",
     "user_id": "…"?, "facts": {…as above…}, "emitted_at": "RFC3339"}

``jobs_for_event`` maps an event to jobs, purely: ``visit_completed`` and ``booking_cancelled``
give that user's ``rebook_check``; ``slot_freed`` gives ``AudienceNeeded``, which
``resolve_audience`` turns into at most ``MAX_AUDIENCE_PER_SLOT`` ``slot_opened`` jobs through an
injected ``AudienceReader``. A derived job id is a hash of event id + user id + routine, so a
redelivered event derives the same job ids and the job claim (``worker/checks.py``) stops the
duplicate.

``parse_job``, ``parse_event`` and ``parse_message`` (either kind) return the parsed message or a
``JobRejection`` with a reason, and never raise.

Identity (INV-002, INV-006): ``Job.user_id`` is the only identity input to a run, and it comes
from the job, the event's ``user_id``, or the audience read, never from facts. Every field is closed:
an unknown key anywhere (a second user, a principal, a token, a caller location, a free-text note)
rejects the whole message, so nothing in a job can name or change the user. Facts are opaque ids
and one time, each matched against a narrow id pattern, so no fact carries prose either. A fact is
a hint about what happened, never a key to whose data is read: the runner resolves the principal
from ``user_id`` alone, server-side.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal, Protocol

from pydantic import AwareDatetime, BaseModel, ConfigDict, StringConstraints, ValidationError

logger = logging.getLogger(__name__)

JOB_MESSAGE_VERSION = 1

# A job is a few hundred bytes. Anything far larger is not a job message.
MAX_JOB_BYTES = 16 * 1024

# The most users one freed slot is offered to (references.md § "slot_freed fan-out").
MAX_AUDIENCE_PER_SLOT = 50

# An opaque id: a uuid, a Go event id, a stub id like ``biz_salon_1``. No spaces, so no prose.
_OPAQUE_ID_PATTERN = r"^[A-Za-z0-9_.:-]{1,128}$"
_OPAQUE_ID = re.compile(_OPAQUE_ID_PATTERN)
OpaqueId = Annotated[str, StringConstraints(strict=True, pattern=_OPAQUE_ID_PATTERN)]


class Routine(StrEnum):
    """The routines of the first release (FR-027)."""

    REBOOK_CHECK = "rebook_check"
    SLOT_OPENED = "slot_opened"


class Trigger(StrEnum):
    """What started the job (FR-020): a booking event, or a schedule set for the user."""

    VISIT_COMPLETED = "visit_completed"
    BOOKING_CANCELLED = "booking_cancelled"
    SLOT_FREED = "slot_freed"
    SCHEDULED = "scheduled"


class JobFacts(BaseModel):
    """What the trigger was about. Every field is optional: a schedule may carry fewer facts than
    a booking event. None of them is identity."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    appointment_id: OpaqueId | None = None
    business_id: OpaqueId | None = None
    location_id: OpaqueId | None = None
    service_id: OpaqueId | None = None
    staff_id: OpaqueId | None = None
    start_at: AwareDatetime | None = None


class Job(BaseModel):
    """One parsed job: one user, one routine, one trigger. Frozen."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    v: Literal[1]
    job_id: OpaqueId
    user_id: OpaqueId
    routine: Routine
    trigger: Trigger
    facts: JobFacts
    emitted_at: AwareDatetime


class EventType(StrEnum):
    """The booking events Go publishes (FR-020 (a))."""

    VISIT_COMPLETED = "visit_completed"
    BOOKING_CANCELLED = "booking_cancelled"
    SLOT_FREED = "slot_freed"


# The events that are about one user; every other event must not name one.
_PER_USER_EVENTS = frozenset({EventType.VISIT_COMPLETED, EventType.BOOKING_CANCELLED})


class DomainEvent(BaseModel):
    """One parsed domain event. ``user_id`` is set exactly for the per-user event types."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    v: Literal[1]
    event_id: OpaqueId
    type: EventType
    user_id: OpaqueId | None = None
    facts: JobFacts
    emitted_at: AwareDatetime


class RejectReason(StrEnum):
    """Why a message is not a job or event. Recorded; the message is not retried."""

    TOO_LARGE = "too_large"
    NOT_JSON = "not_json"
    NOT_AN_OBJECT = "not_an_object"
    UNSUPPORTED_VERSION = "unsupported_version"
    UNKNOWN_KIND = "unknown_kind"
    INVALID_FIELDS = "invalid_fields"


@dataclass(frozen=True)
class JobRejection:
    """A message that is not a job v1 or event v1. ``fields`` names the offending fields, never
    their values (a body may hold a user id or free text, which never reaches a log).
    ``message_id`` is the job or event id, when well formed."""

    reason: RejectReason
    fields: tuple[str, ...] = ()
    message_id: str | None = None


def parse_job(body: str | bytes | Mapping[str, object]) -> Job | JobRejection:
    """Parse one job message v1, strictly. Never raises.

    A str/bytes body is read as JSON; a mapping (an already-decoded body) is re-encoded first so
    both paths go through the same strict JSON validation. The rejection is logged with its reason
    and field names only.
    """
    checked = _reject_reason(body)
    if isinstance(checked, JobRejection):
        return _record(checked)
    return _validate(Job, *checked)


def parse_event(body: str | bytes | Mapping[str, object]) -> DomainEvent | JobRejection:
    """Parse one domain event v1, strictly, including who it may name. Never raises."""
    checked = _reject_reason(body)
    if isinstance(checked, JobRejection):
        return _record(checked)
    return _validate_event(*checked)


def parse_message(
    body: str | bytes | Mapping[str, object],
) -> Job | DomainEvent | JobRejection:
    """Parse either kind, told apart by its keys: a job has ``routine``, an event ``type``. A body
    with both or neither is ``UNKNOWN_KIND``. Never raises."""
    checked = _reject_reason(body)
    if isinstance(checked, JobRejection):
        return _record(checked)
    text, data = checked
    is_job, is_event = "routine" in data, "type" in data
    if is_job and not is_event:
        return _validate(Job, text, data)
    if is_event and not is_job:
        return _validate_event(text, data)
    return _record(JobRejection(RejectReason.UNKNOWN_KIND, (), _safe_id(data)))


# --- events to jobs ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AudienceNeeded:
    """A freed slot: who it is offered to is a Go read (``AudienceReader``), then
    ``jobs_for_audience``. Carries the facts and nothing about any user."""

    event_id: str
    facts: JobFacts
    emitted_at: datetime
    routine: Routine = Routine.SLOT_OPENED
    trigger: Trigger = Trigger.SLOT_FREED


class AudienceReader(Protocol):
    """The users a freed slot may suit (regular bookings at that venue and service, or a later
    booking there), from Go. The real read comes with the Go companion work."""

    async def users_for_slot(self, facts: JobFacts, limit: int) -> Sequence[str]: ...


def derived_job_id(event_id: str, user_id: str, routine: Routine) -> str:
    """The id of the job an event derives for one user and routine: the same inputs, the same id,
    so a redelivered event cannot derive a second job (FR-022)."""
    digest = hashlib.sha256(f"{event_id}\x1f{user_id}\x1f{routine.value}".encode()).hexdigest()
    return f"job-{digest[:40]}"


def jobs_for_event(event: DomainEvent) -> tuple[Job, ...] | AudienceNeeded:
    """The per-user jobs one event gives, purely.

    ``visit_completed`` and ``booking_cancelled`` give that user's ``rebook_check`` (a cancelled
    visit means they are still due; the slot it frees comes as its own ``slot_freed``).
    ``slot_freed`` needs an audience read. An event whose ``user_id`` breaks the rule for its type
    (only constructible by hand: ``parse_event`` rejects it) gives no job.
    """
    if event.type is EventType.SLOT_FREED:
        if event.user_id is not None:
            return ()
        return AudienceNeeded(event.event_id, event.facts, event.emitted_at)
    if event.user_id is None:
        return ()
    return (_job(event.event_id, event.user_id, Routine.REBOOK_CHECK, Trigger(event.type), event),)


def jobs_for_audience(request: AudienceNeeded, user_ids: Iterable[str]) -> tuple[Job, ...]:
    """One ``slot_opened`` job per user, in the order given, each user once, at most
    ``MAX_AUDIENCE_PER_SLOT``. An id that is not a well-formed opaque id is dropped."""
    jobs: list[Job] = []
    seen: set[str] = set()
    for user_id in user_ids:
        if len(jobs) >= MAX_AUDIENCE_PER_SLOT:
            break
        if not isinstance(user_id, str) or not _OPAQUE_ID.fullmatch(user_id) or user_id in seen:
            continue
        seen.add(user_id)
        jobs.append(_job(request.event_id, user_id, request.routine, request.trigger, request))
    return tuple(jobs)


async def resolve_audience(request: AudienceNeeded, reader: AudienceReader) -> tuple[Job, ...]:
    """Read a freed slot's audience and derive its jobs, capped at ``MAX_AUDIENCE_PER_SLOT``."""
    users = await reader.users_for_slot(request.facts, MAX_AUDIENCE_PER_SLOT)
    return jobs_for_audience(request, users)


def _job(
    event_id: str,
    user_id: str,
    routine: Routine,
    trigger: Trigger,
    source: DomainEvent | AudienceNeeded,
) -> Job:
    return Job(
        v=1,
        job_id=derived_job_id(event_id, user_id, routine),
        user_id=user_id,
        routine=routine,
        trigger=trigger,
        facts=source.facts,
        emitted_at=source.emitted_at,
    )


# --- parsing internals ------------------------------------------------------------------------


def _validate[M: (Job, DomainEvent)](
    model: type[M], text: str, data: Mapping[str, object]
) -> M | JobRejection:
    try:
        return model.model_validate_json(text)
    except ValidationError as exc:
        fields = tuple(
            sorted(
                {
                    ".".join(str(part) for part in err["loc"]) or "body"
                    for err in exc.errors(include_url=False, include_input=False)
                }
            )
        )
        return _record(JobRejection(RejectReason.INVALID_FIELDS, fields, _safe_id(data)))


def _validate_event(text: str, data: Mapping[str, object]) -> DomainEvent | JobRejection:
    event = _validate(DomainEvent, text, data)
    if isinstance(event, JobRejection):
        return event
    if (event.type in _PER_USER_EVENTS) != (event.user_id is not None):
        # A per-user event names its user; a freed slot names none (INV-002).
        return _record(JobRejection(RejectReason.INVALID_FIELDS, ("user_id",), event.event_id))
    return event


def _reject_reason(
    body: str | bytes | Mapping[str, object],
) -> JobRejection | tuple[str, Mapping[str, object]]:
    """The cheap checks before field validation: size, JSON, object, version."""
    if isinstance(body, Mapping):
        try:
            text = json.dumps(body)
        except (TypeError, ValueError):
            return JobRejection(RejectReason.NOT_JSON)
    elif isinstance(body, bytes | str):
        try:
            text = body.decode("utf-8") if isinstance(body, bytes) else body
        except UnicodeDecodeError:
            return JobRejection(RejectReason.NOT_JSON)
    else:
        return JobRejection(RejectReason.NOT_JSON)
    if len(text.encode("utf-8", errors="replace")) > MAX_JOB_BYTES:
        return JobRejection(RejectReason.TOO_LARGE)
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return JobRejection(RejectReason.NOT_JSON)
    if not isinstance(data, dict):
        return JobRejection(RejectReason.NOT_AN_OBJECT)
    version = data.get("v")
    # ``True == 1`` in Python; a boolean is not a version.
    if isinstance(version, bool) or version != JOB_MESSAGE_VERSION:
        return JobRejection(RejectReason.UNSUPPORTED_VERSION, ("v",), _safe_id(data))
    return text, data


def _safe_id(data: Mapping[str, object]) -> str | None:
    """The message's job or event id when it is a well-formed opaque id, so a record can name it."""
    for key in ("job_id", "event_id"):
        value = data.get(key)
        if isinstance(value, str) and _OPAQUE_ID.fullmatch(value):
            return value
    return None


def _record(rejection: JobRejection) -> JobRejection:
    logger.warning(
        "worker: message rejected reason=%s fields=%s id=%s",
        rejection.reason.value,
        ",".join(rejection.fields) or "-",
        rejection.message_id or "-",
    )
    return rejection
