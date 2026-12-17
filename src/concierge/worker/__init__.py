"""The proactive background runtime (ARCHITECTURE.md §6c, AI-D6c, ADR-0015).

This is the asynchronous, *non-conversational* side of the concierge: work that happens when the
user is NOT in a chat. The flagship case is the waitlist watcher — a backend "slot freed / waitlist
match" event arrives off a queue, and the concierge decides whether to reach out and offer a rebook.

Design invariants (identical to the interactive path — the brain is shared, not forked):

- **Runs the SAME LangGraph brain, headlessly** (no live socket). Reasoning + tools live in one
  place; this runtime just drives the graph from an event instead of an HTTP turn.
- **Acts per ``user_id`` — identity is loaded server-side, out-of-band.** The affected user's
  ``Principal`` is resolved from the event's user id (never from anything an LLM said), exactly as
  the API path resolves it from the session. See ``tools/principal.py``.
- **Never books unattended.** Confirm-before-act (D1.8) still holds: the worker produces a *push
  offer*; the actual create/reschedule happens when the user taps back into a normal ``/v1/chat``
  turn (durable session, §6d).
- **Separate runtime** from ``api/`` — its own scaling and failure domain. Per ADR-0015 that runtime
  is AWS Lambda, triggered by the SQS ``agent-jobs`` queue; the idle ECS ``svc_workers`` service is
  the fallback.

What exists (concierge-agent-parity Phase 2, `docs/adr/0015-proactive-worker-on-lambda.md`):

- ``lambda_entry.handler`` — the Lambda entry (``worker-lambda`` image): one SQS batch in,
  partial-batch failures out; ``build_deps`` wires the routine runner, refusing a real-backend
  worker at cold start until Go's routes and readers exist;
- ``handler`` / ``jobs`` / ``enqueue`` — job and domain-event messages, and per-user jobs a
  ``slot_freed`` fans out to, put back on the queue;
- ``checks`` — the cheap pre-checks (kill switch, claim, opt-in, quiet hours, caps);
- ``runner`` / ``routines`` — one job to one ``Outcome``: rebook check and slot opened on the
  routine graph (read tools only), a verified suggestion or none;
- ``push`` / ``routine_token`` / ``wakeup`` — Go's suggestion push and routine token, and
  EventBridge Scheduler wake-ups, each with a stub.

Everything is off by default (``worker_enabled``) and runs on the stub backend until Go publishes
booking events and ships the routine-token, suggestion-push and slot-audience routes
(``_spec/features/concierge-agent-parity/companions/``). ``python -m concierge.worker`` (the ECS
``svc_workers`` fallback) is still a placeholder that logs and exits 0. ``ProactiveWorker`` below
is the original seam, kept for its shape; the runner is what runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from concierge.tools.backend import BookingBackend
    from concierge.tools.principal import Principal


@dataclass(frozen=True)
class ProactiveEvent:
    """A backend-originated trigger for proactive outreach (e.g. a freed waitlisted slot).

    Carries the ``user_id`` to act on behalf of — the worker resolves the verified ``Principal``
    from it server-side; the event payload is NOT trusted as identity.
    """

    kind: str  # e.g. "waitlist_slot_freed"
    user_id: str
    business_id: str
    service: str
    payload: dict


class ProactiveWorker:
    """Drives the shared brain from a background event. Seam — ``handle`` is implemented fast-follow.

    Wiring at build time: an event consumer (Redis stream / SQS) → ``resolve_principal(user_id)`` →
    run the compiled graph headlessly over a synthetic "a slot you wanted just opened" turn →
    emit a push offer. Handing back to the interactive path to confirm+book is deliberate (D1.8).
    """

    def __init__(self, backend: BookingBackend) -> None:
        self._backend = backend

    async def resolve_principal(self, user_id: str) -> Principal:
        """Load the verified ``Principal`` for ``user_id`` from the session/token store (server-side)."""
        raise NotImplementedError("principal resolution — built with the API auth layer (P1/P2)")

    async def handle(self, event: ProactiveEvent) -> None:
        """Run the brain headlessly for ``event`` and push a rebook offer. Built fast-follow (§6c)."""
        raise NotImplementedError(
            "proactive worker — built fast-follow (needs backend events + push)"
        )
