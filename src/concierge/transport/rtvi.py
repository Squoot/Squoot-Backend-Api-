"""RTVI client messages and the gate's spoken question, for the realtime voice pipeline.

Two small pieces of the voice session's RTVI surface:

* **Credential refresh** (FR-010): the app sends a ``credential_refresh`` client message before the
  dial-time token expires, and :class:`CredentialRefreshProcessor` rotates the session's
  :class:`~concierge.transport.credentials.VoiceCredentialBinding` in place, so a long call never
  has to restart. The token is opaque here; the brain authenticates it on the next turn.
* **The gate's question**: :func:`gate_question_text` reads the ``summary`` (or the brain's re-ask
  wording) the brain already put in a ``confirm`` payload — ``brain/graph.py``'s ``confirm`` node
  builds it from the hold, never from model free text. It performs no yes/no interpretation of
  anything (FR-008, INV-001).

This module never imports ``concierge.brain`` and routes only on an RTVI message's ``type`` label.
The cascade's action-card processor (``RtviActionProcessor``: RTVI ``action`` cards and tapped
confirms as gate resumes) went with the STT/TTS cascade (ADR-0012), removed 2026-10-12; the
realtime pipeline never carried it.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pipecat.frames.frames import DataFrame, Frame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.frames import RTVIClientMessageFrame

from concierge.observability.conversation_log import ConversationRecorder
from concierge.transport.credentials import (
    CredentialExpired,
    IdentityMismatch,
    VoiceCredentialBinding,
)

__all__ = [
    "RTVI_CLIENT_CREDENTIAL_REFRESH_TYPE",
    "CredentialRefreshFrame",
    "CredentialRefreshProcessor",
    "ClientMetricsProcessor",
    "RTVI_CLIENT_METRICS_TYPE",
    "kept_metrics_event",
    "apply_credential_refresh",
    "credential_refresh_frame",
    "gate_question_states_action",
    "gate_question_text",
]

logger = logging.getLogger(__name__)

RTVI_CLIENT_CREDENTIAL_REFRESH_TYPE = "credential_refresh"
"""RTVI client message type carrying a refreshed credential for the live session (FR-010).

The app sends this before the current token expires so a long call never has to restart. It is
routed on the message's *type label* only — the token inside is opaque to
this module, which neither decodes nor validates it (INV-001).

``data`` is ``{"token": str, "subject": str, "expires_at": number}``: the new access token, the
subject the session is already bound to, and the token's expiry as POSIX seconds (its ``exp``
claim, wall clock — not a duration, not milliseconds). A message missing any of the three, or with
the wrong types, is dropped and the current credential stays in force.
"""

RTVI_CLIENT_METRICS_TYPE = "client_metrics"
"""RTVI client message type carrying the client's connection metrics, ``{"events": [...]}``
(voice-connection-resilience T-24, FR-039)."""

MAX_METRICS_EVENTS_PER_MESSAGE = 50
"""A message with more events than this is dropped whole (FR-073)."""

MIN_METRICS_INTERVAL_SECONDS = 1.0
"""At most one metrics message per call per this many seconds is kept (FR-074)."""

_METRICS_ENUMS: dict[str, frozenset[str]] = {
    "kind": frozenset({"restart", "new_session", "first"}),
    "trigger": frozenset(
        {
            "ice_failed",
            "ice_disconnected",
            "network_change",
            "media_reset",
            "drain",
            "foreground",
            "try_again",
            "sign_in",
        }
    ),
    "outcome": frozenset(
        {"ready", "failed", "refused", "timeout", "cancelled", "abandoned", "ended"}
    ),
    "candidate": frozenset({"host", "srflx", "prflx", "relay"}),
    "network": frozenset({"wifi", "cellular", "wired", "other", "none"}),
}
_METRICS_NUMERICS = ("v", "status", "duration_ms", "gap_ms", "attempts", "t")
_METRICS_TYPES = frozenset({"attempt", "recovery", "interruption"})

ClockFn = Callable[[], float]


@dataclass
class CredentialRefreshFrame(DataFrame):
    """A refreshed credential for the live session, from an RTVI ``credential_refresh`` message.

    Carries the raw fields the app sent, untouched and unvalidated — this module has no opinion on
    whether the token is genuine (INV-001; the brain authenticates it on the next turn, as always).
    The stage that owns the session's :class:`~concierge.transport.credentials.VoiceCredentialBinding`
    picks this up and hands it to :func:`apply_credential_refresh`, which is where the INV-003
    same-subject check happens.
    """

    token: str
    subject: str
    expires_at: float
    """POSIX seconds, as the app sent it — NOT the binding's monotonic scale. Converted by
    :meth:`~concierge.transport.credentials.VoiceCredentialBinding.refresh_until`."""


def credential_refresh_frame(data: Any) -> CredentialRefreshFrame | None:
    """The :class:`CredentialRefreshFrame` a ``credential_refresh`` message's ``data`` describes, or
    ``None`` when it is malformed.

    Only the envelope's shape is checked (are the three fields present and of the right *type*?) —
    never whether the token is valid or who it belongs to (INV-001).
    """
    fields = data if isinstance(data, dict) else {}
    token = fields.get("token")
    subject = fields.get("subject")
    expires_at = fields.get("expires_at")
    if (
        isinstance(token, str)
        and token
        and isinstance(subject, str)
        and subject
        and isinstance(expires_at, int | float)
        and not isinstance(expires_at, bool)
    ):
        return CredentialRefreshFrame(token=token, subject=subject, expires_at=float(expires_at))
    return None


def apply_credential_refresh(
    credential: VoiceCredentialBinding,
    refresh: CredentialRefreshFrame,
    *,
    session_id: str,
    now: float,
) -> None:
    """Rotate the session's credential in place (FR-010).

    Never raises and never ends the call: a refusal leaves the current credential in force, which
    simply expires on its own if no acceptable refresh arrives (FR-011). INV-003 is enforced inside
    the binding — a credential naming a different subject is refused, so a mid-call rebind cannot
    slip past the brain (which trusts whatever token it is presented). ``now`` is the wall-clock
    time the refresh's POSIX ``expires_at`` is read against.
    """
    try:
        credential.refresh_until(
            token=refresh.token,
            subject=refresh.subject,
            deadline=refresh.expires_at,
            now=now,
        )
    except IdentityMismatch:
        logger.warning(
            "voice session %r: refusing credential refresh for a different subject", session_id
        )
    except CredentialExpired:
        # The session already lapsed before the refresh landed; the late token must not
        # resurrect it.
        logger.info("voice session %r: credential refresh arrived after expiry", session_id)


class CredentialRefreshProcessor(FrameProcessor):
    """Applies ``credential_refresh`` client messages to the session's binding.

    Without it a realtime session kept its dial-time access token for good: after the token's
    15 minutes every ``ask_the_concierge``/``submit_gate_answer`` call found the credential
    expired and spoke the recovery message instead of reaching the brain.

    Consumes ``credential_refresh`` messages (nothing downstream needs them, and the token should
    not travel further than it has to); every other frame — other client message types included —
    passes through untouched.
    """

    def __init__(
        self,
        credential: VoiceCredentialBinding,
        *,
        session_id: str,
        wall_clock: ClockFn = time.time,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self._credential = credential
        self._session_id = session_id
        self._wall_clock = wall_clock

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if (
            isinstance(frame, RTVIClientMessageFrame)
            and frame.type == RTVI_CLIENT_CREDENTIAL_REFRESH_TYPE
        ):
            refresh = credential_refresh_frame(frame.data)
            if refresh is None:
                logger.warning("rtvi: dropping malformed credential_refresh message")
                return
            apply_credential_refresh(
                self._credential, refresh, session_id=self._session_id, now=self._wall_clock()
            )
            return

        await self.push_frame(frame, direction)


def kept_metrics_event(raw: object) -> dict[str, str | int | float] | None:
    """The part of one client metrics event the trace may carry, or ``None`` for no event at all.

    An allowlist, never a denylist (FR-072): ``type`` only as one of the agreed event names, each
    enumerated field only as one of its agreed values, each numeric field only as a real number
    (a ``bool`` is not one). Every other field - free text, unknown keys - is left behind, so the
    client cannot put its own words on the call's trace.
    """
    if not isinstance(raw, dict):
        return None
    name = raw.get("type")
    if not isinstance(name, str) or name not in _METRICS_TYPES:
        return None
    kept: dict[str, str | int | float] = {"type": name}
    for field, agreed in _METRICS_ENUMS.items():
        value = raw.get(field)
        if isinstance(value, str) and value in agreed:
            kept[field] = value
    for field in _METRICS_NUMERICS:
        value = raw.get(field)
        if isinstance(value, int | float) and not isinstance(value, bool):
            kept[field] = value
    return kept


class ClientMetricsProcessor(FrameProcessor):
    """Records ``client_metrics`` client messages as one ``client_metrics`` step on the call's trace.

    Volume is bounded and dropping is silent - no log line, so a flooding client cannot flood the
    logs either: a message of more than 50 events is dropped whole (FR-073) and at most one message
    per second is kept per call (FR-074). The limit reads ``clock``, a monotonic clock; a message
    the limit drops does not restart the window, one dropped for its size or shape does. Only
    allowlisted fields are kept (FR-072).

    Consumes ``client_metrics`` messages; every other frame - other client message types included -
    passes through untouched, so an unknown message never ends the call (FR-040).
    """

    def __init__(
        self,
        call_flow: ConversationRecorder | None,
        *,
        clock: ClockFn = time.monotonic,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self._call_flow = call_flow
        self._clock = clock
        self._last_seen: float | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, RTVIClientMessageFrame) and frame.type == RTVI_CLIENT_METRICS_TYPE:
            try:
                self._record(frame.data)
            except Exception:
                # A malformed metrics message must never reach the call; the detail could carry
                # client text, so nothing is logged (FR-072).
                pass
            return

        await self.push_frame(frame, direction)

    def _record(self, data: object) -> None:
        now = self._clock()
        if self._last_seen is not None and now - self._last_seen < MIN_METRICS_INTERVAL_SECONDS:
            return
        self._last_seen = now
        if self._call_flow is None or not isinstance(data, dict):
            return
        events = data.get("events")
        if not isinstance(events, list) or len(events) > MAX_METRICS_EVENTS_PER_MESSAGE:
            return
        kept = [event for event in map(kept_metrics_event, events) if event is not None]
        if kept:
            self._call_flow.flow(RTVI_CLIENT_METRICS_TYPE, events=kept)


def gate_question_text(confirm_payload: dict[str, Any]) -> str:
    """The gate's own question, with no ask after it: the brain's re-ask wording when it gave one,
    else the ``summary``. "" when there is neither."""
    # ``assistant_reply`` wins when present. The brain adds it only on a RE-ASK, where it is the
    # side model's spoken-register explanation of why the answer was not understood ("I didn't
    # catch that — was that a yes?"). Speaking the raw ``summary`` again instead is what made the
    # 2026-08-21 call feel like a stuck loop: the caller heard the identical card text, "Book Men's
    # Haircut with Any stylist on Saturday 22 August at 2:00 PM", three times with no hint that
    # anything had gone wrong. ``summary`` remains the first-ask text and the fallback.
    reply = confirm_payload.get("assistant_reply")
    if isinstance(reply, str) and reply.strip():
        return reply
    summary = confirm_payload.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        return ""
    return summary.rstrip()


def gate_question_states_action(confirm_payload: dict[str, Any]) -> bool:
    """Whether :func:`gate_question_text` speaks the action itself (the ``summary``), rather than
    the brain's re-ask wording, which need not name it."""
    reply = confirm_payload.get("assistant_reply")
    return not (isinstance(reply, str) and reply.strip()) and bool(
        gate_question_text(confirm_payload)
    )
