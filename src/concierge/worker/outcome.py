"""What one background job came to (concierge-agent-parity FR-034).

Shared by the routine runner (``worker/runner.py``, which produces it) and the Lambda handler
(``worker/handler.py``, which records it and turns a failure into an SQS retry). Carries no
identity in the clear: ``user_ref`` is an opaque, non-reversible reference, so a record can be
grouped per user without naming one (INV-007 spirit, ``concierge-pii-egress-controls``).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import StrEnum


class Result(StrEnum):
    SKIPPED = "skipped"  # a pre-check said no; ``skip_reason`` names which (FR-021)
    NO_SUGGESTION = "no_suggestion"  # the brain looked and found nothing worth suggesting
    DROPPED_UNVERIFIED = "dropped_unverified"  # the draft failed the verifier (FR-026)
    PUSHED = "pushed"  # a suggestion was stored and its push accepted (FR-029)
    FAILED = "failed"  # an error; the handler reports it so SQS retries (FR-023)


def user_ref(user_id: str) -> str:
    """An opaque per-user reference for records: stable, short, not the id."""
    return "u-" + hashlib.sha256(f"concierge-worker:{user_id}".encode()).hexdigest()[:16]


@dataclass(frozen=True)
class Outcome:
    job_id: str
    routine: str
    trigger: str
    user_ref: str
    result: Result
    skip_reason: str | None = None
    suggestion_id: str | None = None
    duration_ms: int = 0
    # Field names only (never values) for anything worth an operator's look, e.g. the claims a
    # dropped draft carried ("time", "price").
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def pushed(self) -> bool:
        return self.result is Result.PUSHED

    @property
    def retry(self) -> bool:
        """Whether the handler must report this job failed so SQS redelivers it."""
        return self.result is Result.FAILED
