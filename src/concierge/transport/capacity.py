"""Report a voice session's end to the backend so its fleet-wide capacity is released
(voice-concurrency-control #24: FR-012, FR-014, INV-005).

Admission is fleet-wide in `squoot_be` (FR-002/FR-007) — this Python instance never enforces the
maximum itself, it only ever PUBLISHES the local count (`session.py`). That means a session that
ends without `squoot_be` being told holds capacity that no longer exists anywhere: the fleet
counter never comes back down for it. Every ending path this process has — hangup, error, the
duration cap, and the shutdown drain — must report the end.

**Idempotence (FR-014) is the reason this module exists, not `session.py`.** `VoiceSessionRegistry.
end_session` is already idempotent LOCALLY (#18: a second call for an already-ended session id is a
safe no-op, first reason wins) — but that only protects this process's own bookkeeping. Two
INDEPENDENT call sites can still race to report the SAME session end to `squoot_be` over the
network: the per-session `finally` in `runner.py::_run_voice_session` and a shutdown drain forcing
the same session's end concurrently, or a report that appears to fail (timeout) but actually landed,
retried by a caller that doesn't know that. If both reports reach `squoot_be` and each is treated as
"release one unit", the fleet counter drifts BELOW true — capacity silently vanishes forever, worse
than never releasing at all (INV-001's "at capacity" state permanently loses a slot). So idempotence
has to be enforced at THIS layer, keyed by session id, independent of whatever `session.py` already
does — this module never assumes its caller only calls it once.

**Bounded, not unbounded (the #18 trap, avoided deliberately).** #18 made `end_session` idempotent
by remembering ended sessions forever at first — an unbounded leak that passed its whole gate
because the leak test only checked the ACTIVE count, not the retention structure. This module
reuses the SAME bounded-FIFO shape `session.py` already established (`_ENDED_HISTORY_LIMIT`) for
its own "already reported" set, sized identically and for the identical reason: the only race this
guards is a handful of ending paths converging on one session within moments of each other, not a
permanent history of every session this process has ever run.

**The lease is also RENEWED from here (2026-10-02).** `squoot_be` grants each session a lease with
a TTL (960s in dev) when it mints the permission artifact. A session the app holds open for as long
as it is foregrounded outlives that TTL, so ``runner.py`` heartbeats every live session through
:meth:`CapacityReporter.report_heartbeat`. The answer is a :class:`HeartbeatOutcome`, never an
exception: ``LEASE_LOST`` (404 — the lease lapsed, was released, or never existed; the slot may
already be someone else's, so the session must end) is the one outcome the caller acts on, and
every other failure is ``FAILED`` — transient, retried on the next tick.

**Fail closed on the network call, but never crash session teardown.** A report is a best-effort
notification over the network to a backend that does not exist yet (`squoot_be`'s `internal/voice`
module is unbuilt — cross-repo blocker, unchanged). If it fails, this process must not raise out of
teardown (FR-013's counterpart: `squoot_be` reclaims via expiry when a report never arrives, so a
failed report degrades gracefully to that path rather than corrupting local session bookkeeping or
leaving a session "stuck" tracked). Every failure is recorded via the injected
:class:`ReportFailureLog`, never silently swallowed.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import OrderedDict
from collections.abc import AsyncIterator
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from concierge.transport.session import TerminationReason

__all__ = [
    "CapacityReporter",
    "HeartbeatOutcome",
    "HttpCapacityReporter",
    "InMemoryReportFailureLog",
    "NullCapacityReporter",
    "ReportFailureLog",
    "SessionEndReport",
    "idempotency_key_for",
]

logger = logging.getLogger(__name__)

_REPORTED_HISTORY_LIMIT = 1024
"""How many recently-reported session ids this reporter remembers to suppress a duplicate release
call (FR-014). Mirrors ``session.py``'s ``_ENDED_HISTORY_LIMIT`` exactly — same size, same
justification: comfortably above the per-instance session ceiling (~90-100 under push-to-talk,
A2), so every genuine race resolves well inside the window, and far below anything that costs
meaningful memory over a long-lived process's lifetime. This is a race-suppression window, not a
session history."""


@dataclass(slots=True, frozen=True)
class SessionEndReport:
    """One outbound release call's payload — the API contract recorded in
    ``_spec/features/voice-concurrency-control/references.md`` § API contract.
    """

    session_id: str
    """The idempotency key (FR-014): `squoot_be`'s release endpoint MUST treat two reports with
    the same ``session_id`` as one logical release, no matter how many times or how close together
    this process sends them."""
    reason: TerminationReason
    subject: str | None = None
    """The verified identity the ended session's permission artifact carried (INV-002), when the
    caller has it at hand — lets `squoot_be` attribute the release to the same per-caller limit
    (FR-011) the grant counted against, and cross-check against its own grant record. ``None`` for
    a caller that only holds the bare session id (e.g. the shutdown drain force-ending whatever
    ``active_session_ids()`` still reports live, ``runner.py::_drain_sessions``) — the session id
    alone is still sufficient for `squoot_be` to release the right slot; the subject is enrichment,
    not a requirement of the release call itself."""


class HeartbeatOutcome(StrEnum):
    """What one lease heartbeat established — the three cases a caller must tell apart."""

    RENEWED = "renewed"
    """The lease was extended (2xx), or there is no backend to hold one (:class:`NullCapacityReporter`)
    — either way the session keeps running."""

    LEASE_LOST = "lease_lost"
    """``squoot_be`` answered 404: the lease lapsed, was released, or never existed. It is never
    re-created (its slot may already be granted to someone else), so the session must end."""

    FAILED = "failed"
    """Anything else — a 5xx, a timeout, a refused connection. Says nothing about the lease, so the
    session keeps running and the next heartbeat retries."""


class CapacityReporter(Protocol):
    """Where a voice session's end is reported so its fleet-wide capacity slot is released.

    A narrow protocol, not a concrete HTTP client — mirrors ``session.py``'s ``MetricsSink`` and
    ``permission.py``'s ``PermissionVerifier`` split: production wiring plugs in
    :class:`HttpCapacityReporter`; tests inject a recording fake; a deployment that has not
    configured a backend URL yet gets :class:`NullCapacityReporter`, a safe no-op rather than a
    crash (`squoot_be`'s `internal/voice` module does not exist yet — cross-repo blocker).

    Implementations MUST NOT raise: every ending path in ``runner.py`` calls this unconditionally,
    including inside a ``finally``, and a raising reporter would turn "capacity release failed" into
    "session teardown crashed" — strictly worse. A failing implementation records the failure via an
    injected :class:`ReportFailureLog` and returns normally either way.

    ``report_heartbeat`` renews the lease of a session that is still live. It must not raise
    either: every failure is folded into the returned :class:`HeartbeatOutcome`.
    """

    async def report_ended(self, report: SessionEndReport) -> None: ...

    async def report_heartbeat(self, session_id: str) -> HeartbeatOutcome: ...


class NullCapacityReporter:
    """Default when no backend release endpoint is configured — reports nothing, raises nothing.

    Safe wherever `squoot_be`'s release endpoint is not reachable. Capacity still reclaims
    eventually via `squoot_be`'s own expiry-based reclamation (FR-013) — this reporter just means
    every session in this deployment takes that slower path, not that anything crashes.

    That slower path is NOT harmless in a deployed environment: with ``VOICE_MAX_PER_CALLER=1`` a
    caller whose slot is only reclaimed on expiry is refused every retry until the lease lapses,
    which iOS surfaces as "Voice is busy right now". This fallback is for local/dev runs with no
    backend, not for an environment where voice is expected to work.
    """

    async def report_ended(self, report: SessionEndReport) -> None:
        return None

    async def report_heartbeat(self, session_id: str) -> HeartbeatOutcome:
        # No backend, so no lease that could be lost: the session runs on.
        return HeartbeatOutcome.RENEWED


class ReportFailureLog(Protocol):
    """Where a failed capacity-release report is recorded (this sub-issue's DoD: "a reporting
    failure is RECORDED, not silent"). A narrow protocol so a real implementation (structured
    logging today, per Assumption A11 — same choice ``telemetry.py``'s ``LogMetricsSink`` made) can
    be swapped without touching the reporter that calls it.
    """

    def record_failure(self, session_id: str, error: BaseException) -> None: ...


class InMemoryReportFailureLog:
    """Queryable in-process :class:`ReportFailureLog` — for tests and for wiring before a durable
    sink is needed. Bounded the same way as everything else this module tracks: mirrors
    ``_REPORTED_HISTORY_LIMIT`` so a pathological run of nothing-but-failures cannot grow this
    without bound either.
    """

    def __init__(self) -> None:
        self._failures: OrderedDict[str, BaseException] = OrderedDict()

    def record_failure(self, session_id: str, error: BaseException) -> None:
        self._failures[session_id] = error
        while len(self._failures) > _REPORTED_HISTORY_LIMIT:
            self._failures.popitem(last=False)

    @property
    def failed_session_ids(self) -> list[str]:
        return list(self._failures.keys())

    def error_for(self, session_id: str) -> BaseException | None:
        return self._failures.get(session_id)


def idempotency_key_for(session_id: str) -> str:
    """The idempotency key `squoot_be`'s release endpoint keys on (API contract, FR-014).

    A trivial pass-through today (the session id itself, which is already globally unique — it is
    the WebRTC peer-connection id, ``runner.py``'s own doc note) — a named function rather than
    inlining ``session_id`` at every call site so the contract has exactly one place to change if
    `squoot_be` ever wants a derived/prefixed key instead of the bare session id.
    """
    return session_id


class HttpCapacityReporter:
    """Production :class:`CapacityReporter` — ``POST`` the release call to `squoot_be` (API
    contract, ``references.md``).

    Idempotent at THIS layer (FR-014), independent of whatever the HTTP endpoint itself does:
    tracks recently-reported session ids in a bounded FIFO (:data:`_REPORTED_HISTORY_LIMIT`,
    mirroring ``session.py::VoiceSessionRegistry``'s ``_ended`` shape) and skips the network call
    entirely for a session already reported — so even if `squoot_be`'s own idempotency key handling
    has a bug, THIS process never sends a second release for the same session, and a session
    reported twice from two racing call sites in this process only ever costs one HTTP call.

    Never raises (see :class:`CapacityReporter`'s docstring): any exception from the HTTP call
    (timeout, connection refused — expected until `squoot_be`'s `internal/voice` module exists) is
    caught, handed to ``failure_log``, and swallowed. Degrading gracefully to `squoot_be`'s own
    expiry-based reclamation (FR-013) is the intended behavior, not a bug to fix here.
    """

    def __init__(
        self,
        base_url: str,
        *,
        client: object | None = None,
        failure_log: ReportFailureLog | None = None,
        timeout_seconds: float = 5.0,
        service_secret: str = "",
    ) -> None:
        import httpx

        self._base_url = base_url.rstrip("/")
        self._service_secret = service_secret
        """Presented as ``X-Voice-Service-Secret`` on every release call. squoot_be's
        ``ServiceAuth.Require`` gates ``/end`` on it and answers 401 to a request without it, so an
        empty secret here means every release is REFUSED and the slot is only reclaimed when the
        lease lapses — the exact leak this reporter exists to prevent."""
        self._client: httpx.AsyncClient = client or httpx.AsyncClient(  # type: ignore[assignment]
            timeout=httpx.Timeout(timeout_seconds)
        )
        self._failure_log = failure_log or InMemoryReportFailureLog()
        self._reported: OrderedDict[str, None] = OrderedDict()
        """Bounded FIFO of session ids already reported (FR-014) — see module docstring for why
        this is sized/shaped identically to ``session.py``'s ``_ended``."""
        self._lock_waiters: dict[str, int] = {}
        """How many reports are currently using each ``_locks`` entry — see :meth:`_in_flight`."""
        self._locks: dict[str, asyncio.Lock] = {}
        """One in-flight lock per session id, held across the release call so the "already
        reported?" test and the insert that answers it cannot be split by another report for the
        same session (see :meth:`report_ended`).

        Keyed per session rather than one lock for the whole reporter: releases for DIFFERENT
        sessions are genuinely independent and must still go out concurrently — a single shared
        lock would serialize the entire drain behind one slow backend call, turning the bounded
        shutdown wait (FR-026) into a queue as long as the session count.

        Entries are removed in :meth:`report_ended`'s ``finally`` as soon as the last waiter for
        that session is done, so this dict tracks only genuinely in-flight reports (at most the
        active session count) and never accumulates — the unbounded-retention trap #18 hit.
        """

    @contextlib.asynccontextmanager
    async def _in_flight(self, key: str) -> AsyncIterator[None]:
        """Serialize reports for ONE session id, and drop the lock once nobody is using it.

        The waiter count is what makes removal safe. Deleting the lock in a plain ``finally`` the
        moment this holder is done would hand a still-queued waiter a lock object that is no
        longer the one in ``self._locks`` — the next report for the same session would create a
        fresh lock, acquire it uncontended, and race the waiter that is about to wake: exactly the
        duplicate release this whole mechanism exists to prevent. Removing only when the last
        waiter leaves keeps every concurrent report for a session on the same lock object, while
        still leaving nothing behind once that session's reports are finished.
        """
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        self._lock_waiters[key] = self._lock_waiters.get(key, 0) + 1
        try:
            async with lock:
                yield
        finally:
            remaining = self._lock_waiters[key] - 1
            if remaining:
                self._lock_waiters[key] = remaining
            else:
                del self._lock_waiters[key]
                self._locks.pop(key, None)

    async def report_ended(self, report: SessionEndReport) -> None:
        key = idempotency_key_for(report.session_id)
        # Hold the per-session lock ACROSS the await below, not just around the set membership
        # test. Checking `self._reported` and inserting into it on either side of a network call
        # is a check-then-act race: two concurrent reports for the same session both observe an
        # empty set (neither has inserted yet, because neither POST has returned) and both send a
        # release. That is not a theoretical interleaving — it is precisely the drain-vs-teardown
        # race `runner.py` documents at both of its call sites and relies on this class to absorb.
        async with self._in_flight(key):
            if key in self._reported:
                logger.debug(
                    "voice session %r already reported ended — skipping duplicate release call",
                    report.session_id,
                )
                return

            try:
                headers = {"Idempotency-Key": key, **self._service_headers()}
                response = await self._client.post(
                    f"{self._base_url}/v1/voice/sessions/{report.session_id}/end",
                    json={
                        "session_id": report.session_id,
                        "reason": report.reason.value,
                        "subject": report.subject,
                        "idempotency_key": key,
                    },  # subject may be None — see SessionEndReport docstring
                    headers=headers,
                )
                response.raise_for_status()
            except Exception as exc:  # noqa: BLE001 - must never raise out of teardown (see docstring)
                logger.warning(
                    "failed to report voice session %r ended (reason=%s): %s — capacity will "
                    "reclaim via squoot_be's expiry-based reclamation instead (FR-013)",
                    report.session_id,
                    report.reason.value,
                    exc,
                )
                self._failure_log.record_failure(report.session_id, exc)
                return

            self._reported[key] = None
            while len(self._reported) > _REPORTED_HISTORY_LIMIT:
                self._reported.popitem(last=False)
            logger.info(
                "reported voice session %r ended: reason=%s", report.session_id, report.reason.value
            )

    async def report_heartbeat(self, session_id: str) -> HeartbeatOutcome:
        """Renew ``session_id``'s lease — ``POST /v1/voice/sessions/{id}/heartbeat``, no body.

        Same service authentication as the release call. No idempotency key and no dedup: renewing
        twice is harmless, and each tick must reach the backend to count. Never raises; see
        :class:`HeartbeatOutcome` for how each answer is folded.
        """
        try:
            response = await self._client.post(
                f"{self._base_url}/v1/voice/sessions/{session_id}/heartbeat",
                headers=self._service_headers(),
            )
        except Exception as exc:  # noqa: BLE001 - a heartbeat failure must never end a live call
            logger.warning(
                "voice session %r lease heartbeat failed: %s — retrying on the next tick",
                session_id,
                exc,
            )
            return HeartbeatOutcome.FAILED
        if response.status_code == 404:
            return HeartbeatOutcome.LEASE_LOST
        if response.is_success:
            logger.debug("voice session %r lease renewed", session_id)
            return HeartbeatOutcome.RENEWED
        logger.warning(
            "voice session %r lease heartbeat answered %d — retrying on the next tick",
            session_id,
            response.status_code,
        )
        return HeartbeatOutcome.FAILED

    def _service_headers(self) -> dict[str, str]:
        """``X-Voice-Service-Secret``, when one is configured — every call to squoot_be's voice
        session routes authenticates as this service, never as a user."""
        if not self._service_secret:
            return {}
        return {"X-Voice-Service-Secret": self._service_secret}

    async def aclose(self) -> None:
        """Release the owned ``httpx.AsyncClient`` — mirrors ``BrainBridge.aclose()`` exactly
        (FR-028's process-scoped-resource convention: built once, closed once, at process
        shutdown)."""
        await self._client.aclose()
