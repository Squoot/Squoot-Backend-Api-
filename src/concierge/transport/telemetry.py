"""Voice observability — per-turn latency and termination reason (#12).

Makes voice diagnosable without reproducing the fault (US6): each turn's time-to-first-audio and
why a session ended are both queryable after the fact.

Scope, mapped to the sub-issue:

- **Capacity signal sink (FR-021/FR-022, #19):** :class:`LogMetricsSink` is the real
  :class:`~concierge.transport.session.MetricsSink` implementation — structured logging, per
  Assumption A11 ("whatever metrics mechanism each service already uses"). See its own docstring.
- **Turn latency (FR-020, `realtime-voice-front` FR-010):** :class:`FastLaneTurnLatency` holds
  one turn's time-to-first-audio, recorded through :class:`TurnLatencyLog`. (The cascade's
  four-segment ``TurnLatency`` — STT, brain TTFT, TTS, playout — went with the cascade on
  2026-10-12: nothing produced one any more.)
- **Termination attribution (FR-021):** :func:`record_termination` wraps
  ``session.py``'s own :class:`~concierge.transport.session.TerminationReason` — no parallel enum —
  and :class:`TerminationRecord` serializes it so a cap ending is never confused with an error one,
  even after going through a trace/log (SC-007).
- **No raw audio persisted (FR-019/INV-004):** this module never accepts, references, or writes an
  audio payload anywhere in its public surface — only durations (``float``), ids (``str``), and
  enums cross its API. The transcript remains the durable record; this module adds numbers about
  the turn, never the turn's audio itself.

INV-001: this is transport-only. No reasoning, no tool access, no identity/permission logic, and no
confirm/decline classification (FR-008) anywhere in this file. It never imports the brain
(``from concierge.brain...`` does not appear here, and never should).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from concierge.transport.session import TerminationReason

__all__ = [
    "FastLaneTurnLatency",
    "InMemoryTurnLatencyLog",
    "LogMetricsSink",
    "TerminationRecord",
    "TurnLatencyLog",
    "record_termination",
    "route_type",
]

logger = logging.getLogger(__name__)

_ROUTE_TYPES = frozenset({"host", "srflx", "prflx", "relay"})


def route_type(pc: Any) -> str:
    """The type of the media path's selected ICE pair's CALLER-side (remote) candidate: ``host``,
    ``srflx``, ``prflx`` or ``relay``; ``unknown`` with no selected pair or on any read failure (T-21,
    FR-029).

    Reads aiortc's private ICE transports and aioice's ``_nominated`` pairs -- vendor internals, so
    every step is defensive and the answer degrades to ``unknown``, never raises. Returns the TYPE
    token only: the candidate's address and port are never read out, so nothing here can reach a log
    line (FR-064, FR-080).
    """
    try:
        for transport in getattr(pc, "_RTCPeerConnection__iceTransports", None) or ():
            nominated = getattr(getattr(transport, "_connection", None), "_nominated", None)
            if not isinstance(nominated, dict):
                continue
            for pair in nominated.values():
                kind = getattr(getattr(pair, "remote_candidate", None), "type", None)
                if isinstance(kind, str) and kind in _ROUTE_TYPES:
                    return kind
    except Exception:  # a vendor-internal read must never break the call it reports on
        return "unknown"
    return "unknown"


ClockFn = Callable[[], float]
"""Returns monotonic seconds. Mirrors ``session.py``'s ``ClockFn`` exactly — a caller
timing a turn injects this rather than calling ``time.monotonic`` itself, so timing tests never
need a real sleep. This module does not call a clock itself; durations are computed by whoever
observes the pipeline events (``pipeline.py``'s ``FastLaneLatencyProcessor``) and handed to
:class:`FastLaneTurnLatency` already as durations.
"""


class LogMetricsSink:
    """Real :class:`~concierge.transport.session.MetricsSink` implementation (#19, FR-021/FR-022).

    Per Assumption A11 ("published signals use whatever metrics mechanism each service already
    uses, rather than introducing a new one"): this service's only existing observability seam is
    structured application logging (there is no metrics registry, no ``/metrics`` endpoint, no OTel
    metrics exporter anywhere in ``concierge/``) plus Langfuse tracing for LLM turns, which is the
    wrong shape for a scaling gauge. Rather than bolt on a new dependency, this emits one structured
    log line per publish, at INFO, carrying the figures both in the human-readable message AND as
    ``extra`` fields (an EMF-style shape: fixed, flat, numeric/boolean keys) so a CloudWatch Logs
    metric filter — or any log-based metrics pipeline — can extract ``voice_active_sessions``,
    ``voice_max_sessions``, ``voice_refused_sessions_total``, and ``voice_enabled`` without parsing
    prose. Wired into :class:`~concierge.transport.session.VoiceSessionRegistry` by
    ``runner.py::create_app`` (previously the registry was built with no ``metrics=`` argument at
    all and silently fell back to ``NullMetricsSink``, so the count went nowhere).

    Deliberately stateless and side-effect-free beyond logging: it never raises (a metrics sink
    crashing the session it's reporting about would be strictly worse than not reporting), never
    accumulates anything itself (INV-009 territory — any accumulation belongs to the registry, not
    the sink), and never imports ``concierge.brain`` or anything identity-related.
    """

    def set_active_voice_sessions(self, count: int) -> None:
        logger.info("voice active session count: %d", count, extra={"voice_active_sessions": count})

    def report_capacity(
        self, *, active: int, maximum: int, refused_total: int, voice_enabled: bool
    ) -> None:
        """The full SC-013 signal set in one line: active/maximum/refused/enabled together, so a
        dashboard reading this log never sees one figure without the others needed to interpret it.
        """
        logger.info(
            "voice capacity: active=%d maximum=%d refused_total=%d voice_enabled=%s",
            active,
            maximum,
            refused_total,
            voice_enabled,
            extra={
                "voice_active_sessions": active,
                "voice_max_sessions": maximum,
                "voice_refused_sessions_total": refused_total,
                "voice_enabled": voice_enabled,
            },
        )


@dataclass(slots=True, frozen=True)
class FastLaneTurnLatency:
    """`realtime-voice-front` #97, FR-010/T-015: fast-lane time-to-first-audio.

    The one duration always measurable in the realtime path: the caller's turn ending (push-to-talk
    release / ``UserStoppedSpeakingFrame``) to the first audio frame the agent produces
    (``TTSAudioRawFrame``) — NFR-001's exact definition. A turn the fast agent answers alone has no
    brain call to time a TTFT for, so this is the whole of it.
    """

    session_id: str
    turn_id: str
    time_to_first_audio_seconds: float
    """Caller's turn ending → the first audio frame the agent produced. NFR-001: p95 ≤ 1.0s."""


class TurnLatencyLog(Protocol):
    """Where completed-turn latency is recorded for later query (FR-020, FR-010).

    A narrow protocol, not a concrete store — mirrors ``session.py``'s ``MetricsSink``/
    ``NullMetricsSink`` split: a real backend (Langfuse itself, or a durable log) plugs in without
    this module depending on it.
    """

    def record_fast_lane_turn(self, latency: FastLaneTurnLatency) -> None: ...


class InMemoryTurnLatencyLog:
    """Queryable in-process :class:`TurnLatencyLog` — good enough for tests and for wiring before a
    durable sink is needed. ``fast_lane_turns_for`` gives FR-020's "queryable after the fact",
    scoped to one session.
    """

    def __init__(self) -> None:
        self._fast_lane_turns: list[FastLaneTurnLatency] = []

    def record_fast_lane_turn(self, latency: FastLaneTurnLatency) -> None:
        self._fast_lane_turns.append(latency)

    def fast_lane_turns_for(self, session_id: str) -> list[FastLaneTurnLatency]:
        """All recorded fast-lane turn latencies for ``session_id`` (#97, T-015/T-016), in the
        order they were recorded.
        """
        return [t for t in self._fast_lane_turns if t.session_id == session_id]

    @property
    def all_fast_lane_turns(self) -> list[FastLaneTurnLatency]:
        return list(self._fast_lane_turns)


@dataclass(slots=True, frozen=True)
class TerminationRecord:
    """FR-021/SC-007: why one voice session ended, in observability-ready form.

    Wraps ``session.py``'s own :class:`~concierge.transport.session.TerminationReason` — never a
    parallel enum — so a cap ending is provably distinguishable from an error ending wherever this
    record ends up (trace, log, dashboard).
    """

    session_id: str
    reason: TerminationReason
    elapsed_seconds: float

    @property
    def is_error(self) -> bool:
        """SC-007: the one predicate a caller needs, reusing ``TerminationReason.is_error``."""
        return self.reason.is_error

    def as_trace_attributes(self) -> dict[str, Any]:
        """Flat, JSON-serializable shape for attaching to observability (a trace, a log line, ...).

        ``termination_reason`` is the plain string value (``TerminationReason`` is already
        ``str``-valued — session.py's own doc note) and ``termination_is_error`` is the boolean a
        dashboard/alert can filter on directly, without re-deriving it from the string.
        """
        return {
            "session_id": self.session_id,
            "termination_reason": self.reason.value,
            "termination_is_error": self.is_error,
            "elapsed_seconds": self.elapsed_seconds,
        }


def record_termination(
    *, session_id: str, reason: TerminationReason, elapsed_seconds: float
) -> TerminationRecord:
    """Build the FR-021 observability record for a session ending, and log it distinctly for a cap
    vs. an error (SC-007) so either case is visible in application logs even before a trace/log
    sink is inspected.

    Takes ``reason`` as ``session.py``'s own ``TerminationReason`` — this function does not decide
    *why* a session ended (that's ``VoiceSessionRegistry.end_session``'s job); it only shapes the
    already-decided reason for observability.
    """
    record = TerminationRecord(
        session_id=session_id, reason=reason, elapsed_seconds=elapsed_seconds
    )
    log_method = logger.error if record.is_error else logger.info
    log_method(
        "voice session termination recorded: session_id=%r reason=%s is_error=%s elapsed=%.1fs",
        session_id,
        reason.value,
        record.is_error,
        elapsed_seconds,
    )
    return record
