"""A user's next routine wake-up (concierge-agent-parity FR-028; plan T2.7; references.md "How
one job runs" step 10).

``WakeupScheduler.upsert(user_id, routine, at)`` keeps **at most one** pending wake-up per user and
routine: a second upsert replaces the first, never adds a second.

- ``InMemoryWakeupScheduler`` is the fake for tests and local runs;
- ``EventBridgeWakeupScheduler`` writes a one-time EventBridge Scheduler schedule whose target is
  the ``agent-jobs`` queue and whose input is a job v1 (``worker/jobs.py``) with trigger
  ``scheduled``. Update first, create when absent, so the schedule name is the one-per-user key.
  Flexible window 15 minutes; deleted after it fires.

Neither a schedule name nor a job id carries the raw user id: the name uses ``user_ref`` and the
job id is a hash, so neither names the user in a schedule list, a log line or a job record
(FR-034). The schedule's target Input is the job itself, and its ``user_id`` field does carry the
raw id, as the job contract requires (INV-002): anyone who may read a schedule's details in the
AWS console or API (``scheduler:GetSchedule``) sees it there.

The group is the IaC ``<prefix>-concierge-routines`` group and must be named: there is no fall
back to the AWS ``default`` group, which the worker role may not write (A8).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import UTC, datetime
from typing import Any, Protocol

from concierge.worker.jobs import JobFacts, Routine, Trigger
from concierge.worker.outcome import user_ref

FLEX_WINDOW_MINUTES = 15


class WakeupScheduler(Protocol):
    async def upsert(
        self, user_id: str, routine: Routine, at: datetime, facts: JobFacts | None = None
    ) -> None:
        """Set ``user_id``'s one pending ``routine`` wake-up to ``at``, replacing any other."""
        ...


def schedule_name(user_id: str, routine: Routine) -> str:
    """The one schedule per user and routine, named without the raw id (≤ 64 chars)."""
    return f"concierge-{routine.value}-{user_ref(user_id)}"


def scheduled_job(
    user_id: str, routine: Routine, at: datetime, facts: JobFacts | None, now: datetime
) -> dict[str, Any]:
    """The job v1 the schedule delivers at ``at``. Its id is a hash of user, routine and time, so
    a schedule that fires twice derives one job (FR-022)."""
    when = at.astimezone(UTC).isoformat()
    digest = hashlib.sha256(f"{user_id}\x1f{routine.value}\x1f{when}".encode()).hexdigest()
    return {
        "v": 1,
        "job_id": f"sched-{digest[:40]}",
        "user_id": user_id,
        "routine": routine.value,
        "trigger": Trigger.SCHEDULED.value,
        "facts": (facts or JobFacts()).model_dump(mode="json", exclude_none=True),
        "emitted_at": now.astimezone(UTC).isoformat(),
    }


class InMemoryWakeupScheduler:
    """One pending wake-up per (user, routine), in process. ``pending`` is the whole table."""

    def __init__(self) -> None:
        self.pending: dict[tuple[str, Routine], tuple[datetime, JobFacts | None]] = {}

    async def upsert(
        self, user_id: str, routine: Routine, at: datetime, facts: JobFacts | None = None
    ) -> None:
        self.pending[(user_id, routine)] = (at, facts)


class EventBridgeWakeupScheduler:
    """One-time schedules in EventBridge Scheduler (boto3 ``scheduler`` client), targeting the
    ``agent-jobs`` queue. The client is built on first use and reused; a test passes its own."""

    def __init__(
        self,
        *,
        target_arn: str,
        role_arn: str,
        group_name: str,
        region: str | None = None,
        client: Any = None,
    ) -> None:
        if not group_name:
            raise ValueError("a wake-up scheduler needs its schedule group (no 'default')")
        self._target_arn = target_arn
        self._role_arn = role_arn
        self._group = group_name
        self._region = region
        self._client = client

    def _scheduler(self) -> Any:
        if self._client is None:
            import boto3  # type: ignore[import-untyped]

            self._client = boto3.client("scheduler", region_name=self._region)
        return self._client

    async def upsert(
        self, user_id: str, routine: Routine, at: datetime, facts: JobFacts | None = None
    ) -> None:
        now = datetime.now(UTC)
        request = {
            "Name": schedule_name(user_id, routine),
            "GroupName": self._group,
            "ScheduleExpression": f"at({at.astimezone(UTC):%Y-%m-%dT%H:%M:%S})",
            "ScheduleExpressionTimezone": "UTC",
            "FlexibleTimeWindow": {
                "Mode": "FLEXIBLE",
                "MaximumWindowInMinutes": FLEX_WINDOW_MINUTES,
            },
            "ActionAfterCompletion": "DELETE",
            "Target": {
                "Arn": self._target_arn,
                "RoleArn": self._role_arn,
                "Input": json.dumps(
                    scheduled_job(user_id, routine, at, facts, now), separators=(",", ":")
                ),
            },
        }
        await asyncio.to_thread(self._put, request)

    def _put(self, request: dict[str, Any]) -> None:
        client = self._scheduler()
        try:
            client.update_schedule(**request)
        except client.exceptions.ResourceNotFoundException:
            client.create_schedule(**request)
