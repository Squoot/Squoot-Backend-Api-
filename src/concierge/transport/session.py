"""Voice session lifecycle — duration cap, kill switch, active-session metric (#11).

Bounds what a single voice session can cost and makes voice independently switchable off, without
touching the brain, tools, or identity — this module only tracks session bookkeeping and decides
when a session must end.

INV-001: this is transport-only. No reasoning, no tool access, no identity/permission logic, and no
confirm/decline classification (FR-008) anywhere in this file. It never imports the brain
(``from concierge.brain...`` does not appear here, and never should).

Config seam: like every other ``transport/`` module (``pipeline.py``, ``delegation.py``), this
module never imports ``concierge.config`` itself — ``voice_enabled`` and ``voice_max_session_seconds``
are passed in as plain constructor arguments by whatever wires the entrypoint (#13), read there from
``Settings``.

Scope, mapped to the sub-issue:

- **Duration cap (FR-014/FR-015):** :meth:`VoiceSession.expired` compares an injected clock against
  ``max_session_seconds`` — no wall-clock sleeps, so tests are fast and deterministic. Reaching the
  cap ends the session with :attr:`TerminationReason.DURATION_CAP`, distinct from
  :attr:`TerminationReason.ERROR` (SC-007, FR-021), recorded regardless of whether the session was
  otherwise idle or mid-turn (FR-014 says "regardless of ongoing activity" — this module does not
  condition the cap check on activity state at all). ``None`` means no cap (the default since
  2026-10-02): the app holds one session open for as long as it is foregrounded, so a cap would
  only force a re-dial; the backend lease is kept alive by heartbeat instead (``runner.py``).
- **Kill switch (FR-023/INV-005):** :func:`refuse_new_voice_session` / :meth:`VoiceSessionRegistry.
  start_session` raise :class:`VoiceDisabledError` when ``voice_enabled`` is false. This module has
  no notion of the text path at all — it cannot affect it, which is how INV-005 stays true structurally
  rather than by convention; the isolation is proven in tests by exercising the text API alongside a
  disabled registry (see the test file, not this module).
- **Active-session metric (FR-024/A6):** :class:`VoiceSessionRegistry` reports the live count via
  :meth:`active_session_count` and pushes it to an injected :class:`MetricsSink` on every start/end,
  so a real sink (CloudWatch EMF, OTel, ...) can be wired in later (#12/IaC) without touching this
  module. :class:`NullMetricsSink` is the default — emitting nothing is a valid, safe no-op.
- **Capacity signal (FR-021/FR-022, #19):** :meth:`VoiceSessionRegistry.publish_now` and
  :meth:`~VoiceSessionRegistry.record_refusal` extend the above into the full published signal set
  SC-013 needs: active count, the configured (published, not enforced) maximum, a monotonic
  per-instance refused-session counter, and the kill-switch state — all published together via
  :meth:`MetricsSink.report_capacity` on every transition AND on a periodic tick the entrypoint
  drives, so a steady plateau of sessions keeps publishing instead of going silent.
- **Vendor usage (FR-022):** :class:`VendorUsage` accumulates STT/TTS seconds and unit counts per
  session for later cost attribution. Deliberately no dollar figure is computed anywhere here.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

__all__ = [
    "MetricsSink",
    "NullMetricsSink",
    "TerminationReason",
    "VendorUsage",
    "VoiceAtCapacityError",
    "VoiceDisabledError",
    "VoiceDrainingError",
    "VoiceSession",
    "VoiceSessionRegistry",
]

logger = logging.getLogger(__name__)

_ENDED_HISTORY_LIMIT = 1024
"""How many recently-ended sessions :class:`VoiceSessionRegistry` remembers for idempotent
:meth:`~VoiceSessionRegistry.end_session` calls (INV-005).

Sized far above the number of sessions a single instance holds at once (the per-instance ceiling is
~90-100 under push-to-talk, and every one of them would have to end and be re-ended within the same
window to exhaust this), and far below anything that costs meaningful memory. The point is only to
outlive the brief race between a session's several ending paths, not to be a session history.
"""

ClockFn = Callable[[], float]
"""Returns monotonic seconds. Tests inject a fake clock; production wires ``time.monotonic``
(#13's entrypoint) — this module never calls ``time.monotonic`` itself, so a duration-cap test never
needs a real sleep.
"""


class TerminationReason(StrEnum):
    """Why a voice session ended — kept distinct so a cap ending is never confused with an error
    (SC-007, FR-021). ``str``-valued so it serializes directly wherever a termination is recorded
    (logs, traces, metrics) without a translation step.
    """

    DURATION_CAP = "duration_cap"
    """FR-014: the session hit ``max_session_seconds``. Not an error — the session behaved exactly
    as configured."""

    CLIENT_CLOSED = "client_closed"
    """The client ended the call normally (hangup, navigated away, ...)."""

    ERROR = "error"
    """Any failure path — vendor outage, unhandled exception, etc. Never used for a cap ending."""

    SHUTDOWN = "shutdown"
    """voice-concurrency-control FR-027/TC-031: the instance was draining for shutdown and this
    session was still live when the drain bound elapsed. A configured ending like DURATION_CAP —
    never confused with a caller hangup (CLIENT_CLOSED) or a failure (ERROR). A session that ends
    on its own DURING a drain keeps its own real reason; this is only used for sessions the drain
    itself had to force-end once its bound ran out (see ``runner.py::_drain_sessions``, which calls
    ``end_session`` with this reason for whatever ``active_session_ids()`` still reports live)."""

    REFUSED = "refused"
    """The offer or connection was refused before a session ever started (kill switch, drain, at
    capacity, no SDP answer). Never recorded by the registry — nothing was tracked — but reported
    to ``squoot_be`` so the lease it granted for this caller is released, not held to expiry."""

    LEASE_LOST = "lease_lost"
    """``squoot_be`` answered a lease heartbeat with 404: the lease this session runs on lapsed,
    was released, or never existed, so the session no longer holds a fleet slot and must end
    (``runner.py::_keep_lease_alive``). A server-side ending like DURATION_CAP, not a failure of
    the session itself — and not a hangup either."""

    REPLACED = "replaced"
    """The same caller opened a newer session on this task. ``squoot_be`` admits the newest line
    and evicts the caller's older lease, so the older session ends at once rather than at its next
    heartbeat (``runner.py::_end_replaced_sessions``). A server-side ending like LEASE_LOST — the
    caller did not hang up this line, and nothing failed."""

    GRACE_EXPIRED = "grace_expired"
    """T-4 (FR-013): the call's media path went down and was not restored within its grace window
    (``runner.py::_end_at_grace_expiry``). Recorded first, like LEASE_LOST, so the one report names
    it -- never CLIENT_CLOSED: the caller did not hang up, the path just did not come back."""

    CREDENTIAL_EXPIRED = "credential_expired"
    """T-11 (EC-016): the call was inside its grace window (media path down, nobody listening) and
    its brain credential reached expiry (``runner.py::_end_at_credential_expiry``). Recorded first,
    like GRACE_EXPIRED. Not CLIENT_CLOSED: the caller did not hang up."""

    RESTART_CAP = "restart_cap"
    """T-9 (FR-047/FR-078): the call had already accepted its 20 restart offers and a 21st valid
    one arrived ("restart limit reached"). Recorded first, like GRACE_EXPIRED, so the one report
    names it -- never CLIENT_CLOSED: the caller did not hang up, and not ERROR: nothing failed."""

    CONNECT_TIMEOUT = "connect_timeout"
    """T-6 (FR-059/FR-060): no media path connected ``voice_connect_timeout_seconds`` after the
    call's FIRST offer, whatever restart offers came in between (``runner.py::
    _end_for_connect_timeout``). Recorded first, like GRACE_EXPIRED -- never ERROR (nothing failed)
    and never CLIENT_CLOSED (the caller did not hang up)."""

    MEDIA_LOST = "media_lost"
    """T-6 (FR-061): the media path of a call whose permission named no session id went down
    (declared dead, or closed with no hang-up). Such a call cannot be restarted, so it has no grace
    window and ends at that moment (``runner.py::_end_at_grace_expiry``). Recorded first -- never
    CLIENT_CLOSED: the caller did not hang up, the path was lost."""

    RESUMED_ELSEWHERE = "resumed_elsewhere"
    """T-13 (FR-038, FR-068): a first offer whose VERIFIED subject owns this call named it as the
    lost call it continues (``X-Voice-Resume-From``), so this call ended in favour of that newer
    one (``runner.py::_end_resumed_elsewhere``). Recorded first, like REPLACED -- ``end_session``
    keeps the first reason, so a later REPLACED or LEASE_LOST cannot overwrite it. Not
    CLIENT_CLOSED: the caller did not hang up, they went on in another call."""

    @property
    def is_error(self) -> bool:
        """SC-007: the one predicate a caller needs to tell a cap ending apart from an error one."""
        return self is TerminationReason.ERROR


class VoiceDisabledError(RuntimeError):
    """Raised when a new voice session is attempted while the kill switch is off (FR-023/INV-005).

    A distinct exception type (not a bare ``RuntimeError``) so a caller can catch specifically "voice
    is off" without accidentally swallowing an unrelated failure.
    """

    def __init__(self) -> None:
        super().__init__("voice is disabled (CONCIERGE_VOICE_ENABLED=false)")


class VoiceDrainingError(RuntimeError):
    """Raised when a new voice session is attempted while the instance is draining for shutdown
    (FR-025/TC-027).

    Deliberately a SEPARATE type from :class:`VoiceDisabledError`, not a shared "voice unavailable"
    exception with a reason field: DoD item 2 requires the two refusal conditions be distinguishable
    by the client (kill switch = voice off entirely vs. drain = this instance only, temporarily,
    retry elsewhere/shortly), and the call sites in ``runner.py`` need to attach a different HTTP
    detail/refusal reason to each without inspecting an attribute.
    """

    def __init__(self) -> None:
        super().__init__("voice is draining for shutdown — refusing new sessions")


class VoiceAtCapacityError(RuntimeError):
    """Raised when this process already hosts its maximum concurrent voice sessions (F1).

    Distinct from :class:`VoiceDisabledError`: voice is working, this task is simply full. The
    caller should shed the request (503) so a load balancer can try another task and autoscaling
    can react, rather than accepting a session it cannot service.

    Identity-free on purpose. Admission control here bounds *this process's* resources — peer
    connections, per-session VAD/turn models, metered vendor streams — and the transport is
    forbidden from deciding anything on the basis of who is calling (INV-001/INV-014). Per-user
    fairness needs authoritative identity and belongs at squoot_be (ADR-0013).
    """

    def __init__(self, limit: int) -> None:
        super().__init__(f"voice is at capacity ({limit} concurrent sessions)")
        self.limit = limit


@dataclass(slots=True)
class VendorUsage:
    """Per-session STT/TTS vendor usage, accumulated for later cost attribution (FR-022).

    Holds durations and unit counts only — deliberately no dollar figure. Pricing varies by vendor,
    tier, and contract terms that this transport-only module has no business knowing; whatever
    consumes this later (a billing/reporting component) multiplies by a rate table itself.
    """

    stt_seconds: float = 0.0
    tts_seconds: float = 0.0
    stt_units: int = 0
    """Vendor-billed unit count where duration alone isn't the billing basis (e.g. STT requests)."""
    tts_characters: int = 0
    """TTS is commonly billed per character; tracked alongside ``tts_seconds`` so either basis is
    available to whatever attributes cost later."""

    def add_stt(self, *, seconds: float = 0.0, units: int = 0) -> None:
        if seconds < 0 or units < 0:
            raise ValueError("usage cannot be negative")
        self.stt_seconds += seconds
        self.stt_units += units

    def add_tts(self, *, seconds: float = 0.0, characters: int = 0) -> None:
        if seconds < 0 or characters < 0:
            raise ValueError("usage cannot be negative")
        self.tts_seconds += seconds
        self.tts_characters += characters


class MetricsSink(Protocol):
    """Where :class:`VoiceSessionRegistry` reports capacity signals (FR-021/FR-022, #19).

    A narrow protocol rather than a concrete client so this module has no hard dependency on any
    particular metrics backend; the real sink (:class:`~concierge.transport.telemetry.
    LogMetricsSink`) is wired at the entrypoint (``runner.py::create_app``). Consuming the metric
    for autoscaling is squoot_IaC's job — out of surface for this sub-issue, which only emits it.

    ``set_active_voice_sessions`` is the original single-figure call (kept for backward
    compatibility with any caller that only wants the count). ``report_capacity`` is the fuller
    snapshot added for #19 (FR-021/FR-022/SC-013): active count, the configured maximum, the
    running refused-session counter, and the kill-switch state, published TOGETHER on every
    transition and on the periodic tick — so a dashboard never sees the active figure without also
    seeing the maximum and refusal count needed to interpret it (SC-013's three operator states).
    """

    def set_active_voice_sessions(self, count: int) -> None: ...

    def report_capacity(
        self, *, active: int, maximum: int, refused_total: int, voice_enabled: bool
    ) -> None: ...


class NullMetricsSink:
    """Default :class:`MetricsSink` — emits nothing. Safe wherever no real sink is wired yet."""

    def set_active_voice_sessions(self, count: int) -> None:
        return None

    def report_capacity(
        self, *, active: int, maximum: int, refused_total: int, voice_enabled: bool
    ) -> None:
        return None


@dataclass(slots=True)
class VoiceSession:
    """One tracked voice session's lifecycle state.

    Constructed by :meth:`VoiceSessionRegistry.start_session`; callers should not construct this
    directly outside tests, since the registry is what enforces the kill switch and drives the
    active-session metric.
    """

    session_id: str
    max_session_seconds: float | None
    """``None`` means the session has no duration cap and never expires."""
    _clock: ClockFn
    subject: str | None = None
    """The caller ``squoot_be`` admitted this session for, opaque — only ever compared, to find the
    caller's older session when a newer one starts. Never logged (INV-003)."""
    started_at: float = field(init=False)
    usage: VendorUsage = field(default_factory=VendorUsage)
    termination_reason: TerminationReason | None = field(default=None, init=False)
    teardown: Callable[[], Awaitable[None]] | None = field(default=None, init=False)
    """Tears the session's pipeline down. Set by the entrypoint once the pipeline exists; ``None``
    while the session is still being set up."""
    tell_client: Callable[[str], None] | None = field(default=None, init=False)
    """Tells the call's client why this side is ending it (T-25, FR-041): called with the reason
    name (``duration_cap``, ``replaced``, ``drain``) just before the ending path closes the call.
    Set with ``teardown``; ``None`` while the session is still being set up. It sends only while
    the call's media path is up and only once, and never raises."""

    def __post_init__(self) -> None:
        self.started_at = self._clock()

    @property
    def elapsed_seconds(self) -> float:
        return self._clock() - self.started_at

    @property
    def ended(self) -> bool:
        return self.termination_reason is not None

    def expired(self) -> bool:
        """FR-014: true once elapsed time reaches the configured cap, independent of any activity
        state — the caller (pipeline/entrypoint wiring, #13) is expected to poll this (or react to
        :meth:`VoiceSessionRegistry.check_expiry`) and end the session with notice when it flips.
        Always false for an uncapped session.
        """
        if self.max_session_seconds is None:
            return False
        return self.elapsed_seconds >= self.max_session_seconds


class VoiceSessionRegistry:
    """Tracks live voice sessions: enforces the kill switch, the duration cap, and reports the
    active-session count (FR-014, FR-023, FR-024, INV-005).

    One instance per process, shared across every voice session the process hosts — mirrors
    ``BrainBridge``'s "build one, reuse it" convention (``bridge.py``). Holds no reference to the
    brain, any tool, or any identity it acts on: only ``session_id`` strings, the bookkeeping
    above, and each session's opaque ``subject``, which it compares and never interprets.
    """

    def __init__(
        self,
        *,
        voice_enabled: bool,
        max_session_seconds: float | None,
        clock: ClockFn,
        max_concurrent_sessions: int = 90,
        metrics: MetricsSink | None = None,
    ) -> None:
        """``voice_enabled``/``max_session_seconds`` mirror ``Settings.voice_enabled``/
        ``voice_max_session_seconds`` (``config/__init__.py``) but are taken as plain values, not
        read from ``Settings`` here — this module stays import-free of ``concierge.config``, per the
        rest of ``transport/``. ``max_session_seconds=None`` leaves every session uncapped.
        ``clock`` must be injected (never ``time.monotonic`` called directly)
        so duration-cap tests never need a real sleep. ``metrics`` defaults to a no-op sink.

        ``max_concurrent_sessions`` (#19, FR-022) mirrors ``Settings.voice_max_concurrent_sessions``
        the same way — it is PUBLISHED for dashboards/scaling, never enforced here: fleet-wide
        admission is `squoot_be`'s job (spec's "Admission moves to the platform's Go backend"). This
        registry never refuses a session for exceeding it; it only reports the configured figure
        alongside the true active count so a human/dashboard can tell "busy" from "saturated"
        (SC-013). Defaults to 90 — the mid-point of Assumption A2's measured push-to-talk estimate
        (90-100/instance); real deploys should always pass ``Settings.voice_max_concurrent_sessions``
        explicitly rather than relying on this default.
        It is ALSO this process's admission-control bound (F1): ``has_capacity``/``start_session``
        refuse a session once the live count reaches it, so one task never hosts more
        per-session VAD/turn models and metered vendor streams than it was sized for. ``0`` means
        unlimited.
        """
        self._voice_enabled = voice_enabled
        self._max_session_seconds = max_session_seconds
        self._max_concurrent_sessions = max_concurrent_sessions
        self._clock = clock
        self._metrics = metrics or NullMetricsSink()
        self._draining = False
        """FR-025/TC-027: set once by :meth:`begin_drain` when the instance is signalled to shut
        down. A plain ``bool`` — bounded by construction, never a container. Checked by
        :meth:`start_session` so a session cannot slip through by racing the shutdown signal
        between the offer endpoint's own check and the connection landing (the same structural
        pattern the kill switch already uses for ``voice_enabled``)."""
        self._refused_total = 0
        """Monotonic per-process counter of sessions THIS INSTANCE refused (#19, FR-022).

        Scoped precisely: fleet-wide admission lives in `squoot_be` and is out of this surface, so
        this counts only refusals this Python process itself observes and executes — the kill
        switch refusing a WebRTC offer or a racing connection (``VoiceDisabledError``). It is NOT
        the fleet-wide "refused for lack of capacity" figure FR-022 describes at the fleet level;
        callers reading this signal must not mistake a healthy, mostly-idle fleet's occasional
        kill-switch refusal for fleet saturation. A plain ``int`` — bounded by construction, no
        container that can grow (Definition of Done's leak-safety requirement)."""
        self._sessions: dict[str, VoiceSession] = {}
        self._ended: OrderedDict[str, VoiceSession] = OrderedDict()
        """Recently-ended sessions, kept so a double :meth:`end_session` call (INV-005) is a safe,
        idempotent no-op instead of a ``KeyError`` — see that method's docstring for the rule and
        why it is applied uniformly across every ending path (voice-concurrency-control #18).

        **Bounded** (:data:`_ENDED_HISTORY_LIMIT`, FIFO): this registry lives for the whole process
        while sessions churn through it continuously, so retaining every session ever ended would
        be an unbounded leak in the one feature whose entire point is sustained capacity — and one
        the active-count leak test (TC-034) cannot see, since that count correctly returns to zero
        while this dict grows. The races this guards (the duration-cap watcher, the peer-connection
        ``closed`` handler, setup-failure cleanup, and the shutdown drain) all resolve within
        moments of a session ending, so a bounded window of recent endings is sufficient; evicting
        the oldest first means the only ids ever dropped are long past any live race."""

    @property
    def voice_enabled(self) -> bool:
        return self._voice_enabled

    @property
    def draining(self) -> bool:
        """FR-025: true once :meth:`begin_drain` has been called. Read by the entrypoint's
        ``/webrtc/offer`` handler so an offer is refused before any per-session resource is touched
        (mirrors how ``voice_enabled`` is read there for the kill switch)."""
        return self._draining

    def begin_drain(self) -> None:
        """FR-025/TC-027: stop admitting new sessions for the remainder of shutdown.

        Deliberately does nothing to sessions already tracked (TC-028) — draining only flips the
        admission gate that :meth:`start_session` checks; it never iterates, cancels, or ends
        anything in ``_sessions``. Idempotent: calling this more than once (e.g. a caller that
        re-enters shutdown handling) is a harmless no-op.
        """
        self._draining = True

    def active_session_count(self) -> int:
        """FR-024: current count of live (not-yet-ended) voice sessions."""
        return len(self._sessions)

    def active_session_ids(self) -> list[str]:
        """A SNAPSHOT (plain ``list``, not a live view) of currently-active session ids.

        Used by the shutdown drain (FR-026/TC-030) to force-end whatever is still live once the
        drain bound elapses. A snapshot, not ``iter_active_sessions``, because that caller ends
        each session as it goes — iterating ``dict.values()`` directly while ``end_session`` pops
        from the same dict would raise ``RuntimeError: dictionary changed size during iteration``.
        """
        return list(self._sessions.keys())

    def has_capacity(self) -> bool:
        """Whether this process could admit another session right now (F1).

        Read at the offer, before the SDP exchange, so a caller that cannot be served is told so
        while it is still cheap — the same shape as the kill-switch check, which is likewise
        verified at the offer and again on connect. It is advisory by nature: the authoritative
        check is in :meth:`start_session`, since sessions can land between the two.
        """
        return self._max_concurrent_sessions <= 0 or (
            len(self._sessions) < self._max_concurrent_sessions
        )

    def other_live_sessions(self, subject: str, *, excluding: str) -> list[VoiceSession]:
        """A SNAPSHOT of the live sessions for ``subject`` other than ``excluding`` — the older
        lines a caller's newer session replaces. A snapshot for the same reason as
        :meth:`active_session_ids`: its caller ends each one as it goes.
        """
        return [
            session
            for session in self._sessions.values()
            if session.subject == subject and session.session_id != excluding
        ]

    def start_session(self, session_id: str, *, subject: str | None = None) -> VoiceSession:
        """Begin tracking a new voice session.

        Raises :class:`VoiceDisabledError` when the kill switch is off (FR-023/INV-005), or
        :class:`VoiceDrainingError` when the instance is draining for shutdown (FR-025/TC-027) —
        the caller (the voice entrypoint) must refuse to start the pipeline in either case, and
        must treat the two as distinct refusal reasons (DoD item 2). This method has no way to
        touch the text path at all, by construction: it only ever mutates this registry's own
        session table.
        """
        if not self._voice_enabled:
            raise VoiceDisabledError()
        if self._draining:
            raise VoiceDrainingError()
        if session_id in self._sessions:
            raise ValueError(f"session_id already active: {session_id!r}")
        # Checked here and not only at the offer: this is the point where the session actually
        # starts consuming resources, and connections can land between the two checks.
        if not self.has_capacity():
            raise VoiceAtCapacityError(self._max_concurrent_sessions)

        session = VoiceSession(
            session_id=session_id,
            max_session_seconds=self._max_session_seconds,
            _clock=self._clock,
            subject=subject,
        )
        self._sessions[session_id] = session
        self._report_active_count()
        logger.info("voice session started: session_id=%r", session_id)
        return session

    def check_expiry(self, session_id: str) -> bool:
        """FR-014: true once ``session_id`` has reached its duration cap.

        Does not end the session itself — ending (with the spoken/visible notice, FR-014) is a
        pipeline-level action (#13's entrypoint tears down the pipeline and speaks the notice); this
        registry only tells the caller *that* the cap was reached. Calling code is expected to follow
        a ``True`` result with :meth:`end_session` using :attr:`TerminationReason.DURATION_CAP`.
        """
        session = self._sessions[session_id]
        return session.expired()

    def end_session(self, session_id: str, reason: TerminationReason) -> VoiceSession:
        """Stop tracking ``session_id`` and record why it ended (SC-007, FR-021).

        **Idempotent by design (INV-005, voice-concurrency-control FR-030/TC-041):** a session
        already ended is a safe no-op that returns the original record with its ORIGINAL
        termination reason, unchanged by the second call's ``reason`` argument. Under concurrency
        several independent paths can legitimately race to end the same session — the duration-cap
        watcher, the peer-connection ``closed`` handler, a setup-failure cleanup, and process
        shutdown's drain all hold only a ``session_id``, not a lock on each other. Raising on the
        second caller (the previous behaviour) forced every one of those call sites to remember its
        own ``try/except KeyError`` or ``contextlib.suppress`` guard — and one of them (the
        unshielded ``finally`` in ``runner.py``) didn't, which is exactly the defect this fixes.
        Making the registry itself idempotent means every ending path can call this the same way,
        with no guard needed anywhere, and "recorded as ended with exactly one termination reason"
        (INV-005) holds by construction: the reason recorded is always the FIRST one, never
        overwritten by a later, redundant call.

        Only a session that was never tracked at all (never started, or an unrecognised id) still
        raises ``KeyError`` — that remains a genuine caller bug, not a benign race.
        """
        already_ended = self._ended.get(session_id)
        if already_ended is not None:
            logger.debug(
                "voice session end_session called again: session_id=%r (already ended as %s; "
                "ignoring reason=%s)",
                session_id,
                already_ended.termination_reason.value if already_ended.termination_reason else "?",
                reason.value,
            )
            return already_ended

        session = self._sessions.pop(session_id)
        session.termination_reason = reason
        self._ended[session_id] = session
        while len(self._ended) > _ENDED_HISTORY_LIMIT:
            self._ended.popitem(last=False)
        self._report_active_count()
        logger.info(
            "voice session ended: session_id=%r reason=%s elapsed=%.1fs",
            session_id,
            reason.value,
            session.elapsed_seconds,
        )
        return session

    def get_session(self, session_id: str) -> VoiceSession:
        return self._sessions[session_id]

    def record_refusal(self, *, reason: str) -> None:
        """Record a session THIS INSTANCE refused (#19, FR-022) — e.g. the kill switch rejecting a
        WebRTC offer, or a connection racing a config flip (``VoiceDisabledError``).

        Increments the monotonic, per-process, plain-``int`` counter (never resets, never a
        container) and republishes the full capacity snapshot immediately, so a refusal is visible
        to a dashboard the moment it happens — not only on the next periodic tick.

        ``reason`` is accepted for logging/future-attribution but deliberately not stored per-reason
        here: a reason-keyed structure is exactly the kind of unbounded-by-cardinality-growth this
        sub-issue's Definition of Done calls out avoiding. The single scalar total is what's
        published; ``reason`` only appears in the log line.
        """
        self._refused_total += 1
        logger.info("voice session refused: reason=%s total=%d", reason, self._refused_total)
        self._publish()

    def publish_now(self) -> None:
        """Force one capacity snapshot to the metrics sink without a start/end/refusal transition.

        Backs the periodic emitter (#19, TC-023): a steady plateau of sessions produces no
        transitions at all, so something outside this registry (``runner.py``'s ``lifespan``, on an
        injected interval) must call this on a timer, or a scaling system cannot distinguish "busy
        and stable" from "emitter dead". This registry has no timer of its own — INV-009 keeps it
        transport bookkeeping only, not a background-task owner.
        """
        self._publish()

    def _report_active_count(self) -> None:
        self._publish()

    def _publish(self) -> None:
        self._metrics.set_active_voice_sessions(self.active_session_count())
        self._metrics.report_capacity(
            active=self.active_session_count(),
            maximum=self._max_concurrent_sessions,
            refused_total=self._refused_total,
            voice_enabled=self._voice_enabled,
        )


def refuse_new_voice_session(*, voice_enabled: bool) -> None:
    """Free-function form of the kill-switch check (FR-023/INV-005) for a caller that wants the
    check without standing up a full :class:`VoiceSessionRegistry` (e.g. a connection-accept
    handler deciding whether to even open the WebRTC connection). Raises :class:`VoiceDisabledError`
    when ``voice_enabled`` is false; returns ``None`` otherwise.
    """
    if not voice_enabled:
        raise VoiceDisabledError()


def iter_active_sessions(registry: VoiceSessionRegistry) -> Iterator[VoiceSession]:
    """Read-only view over the registry's live sessions — e.g. for a periodic expiry sweep in the
    entrypoint's event loop (#13). Never mutates the registry.
    """
    yield from registry._sessions.values()  # noqa: SLF001 — same-module-family read-only iteration
