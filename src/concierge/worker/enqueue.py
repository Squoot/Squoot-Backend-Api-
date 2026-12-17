"""Put per-user jobs back on the ``agent-jobs`` queue (concierge-agent-parity FR-020, ADR-0015).

A domain event is a booking fact, not a job; the Lambda handler expands it into per-user jobs and
sends each one back to the same queue, so every job gets its own delivery, its own retries and its
own DLQ entry. The body is the job message v1 itself (``Job.model_dump_json``), which
``parse_message`` reads back unchanged.

One ``SqsEnqueuer`` per instance: the boto3 client is built lazily on first send and reused warm.
boto3 is synchronous, so each batch call runs in a worker thread and never blocks the event loop.
Any entry SQS refuses raises, so the handler reports the event's record failed and SQS redelivers
it; a derived job id is a hash of event id + user id + routine, so the jobs re-sent on that retry
carry the same ids and the job claim (``worker/checks.py``) stops a duplicate run (FR-022).
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from concierge.worker.jobs import Job

# SQS SendMessageBatch takes at most 10 entries per call.
SQS_BATCH_LIMIT = 10


class EnqueueError(RuntimeError):
    """SQS refused one or more jobs, or no queue is configured."""


def job_body(job: Job) -> str:
    """The SQS body for one job: job message v1, absent facts left out."""
    return job.model_dump_json(exclude_none=True)


class SqsEnqueuer:
    """Send jobs to one SQS queue. ``client`` is injectable for tests; the default is boto3's."""

    def __init__(self, queue_url: str, client: Any | None = None) -> None:
        self._queue_url = queue_url
        self._client = client

    def _sqs(self) -> Any:
        if self._client is None:
            import boto3  # type: ignore[import-untyped]

            self._client = boto3.client("sqs")
        return self._client

    async def __call__(self, jobs: Sequence[Job]) -> None:
        if not jobs:
            return
        if not self._queue_url:
            raise EnqueueError("no worker queue configured (CONCIERGE_WORKER_QUEUE_URL)")
        for start in range(0, len(jobs), SQS_BATCH_LIMIT):
            await asyncio.to_thread(self._send, jobs[start : start + SQS_BATCH_LIMIT])

    def _send(self, chunk: Sequence[Job]) -> None:
        # Batch entry ids must be unique within the call and alphanumeric; a job id may hold '.'
        # or ':', so the position is the id.
        entries = [
            {"Id": str(index), "MessageBody": job_body(job)} for index, job in enumerate(chunk)
        ]
        response = self._sqs().send_message_batch(QueueUrl=self._queue_url, Entries=entries)
        failed = response.get("Failed") or []
        if failed:
            codes = sorted({str(item.get("Code", "?")) for item in failed})
            raise EnqueueError(
                f"SQS refused {len(failed)} of {len(entries)} jobs ({','.join(codes)})"
            )
