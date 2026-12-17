"""Voice entrypoint — the third container command alongside ``api``/``worker`` (#13).

Mirrors ``api/__init__.py``'s shape: a small FastAPI app with a liveness endpoint for ECS, built
once per process via a ``lifespan`` that configures tracing and flushes it on shutdown. The only
voice-specific piece is the WebRTC signaling endpoint, which hands each offer to Pipecat's own
``SmallWebRTCRequestHandler`` (so this module never hand-rolls SDP/ICE handling) and, in the
connection callback, builds one real :class:`~concierge.transport.pipeline.PipelineStages` per
session via :func:`concierge.transport.pipeline.realtime_stages` (OpenAI Realtime, ADR-0014 — the
only voice pipeline since the STT/TTS cascade was removed on 2026-10-12) and runs it with a
``PipelineTask``/``PipelineRunner`` — released when Pipecat reports the peer connection closed.

INV-001: this module wires a transport, nothing else. It never imports ``concierge.brain`` — the
one thing it calls into the brain through is the already-built HTTP bridge (``BrainBridge``, via
``realtime_stages``' brain tools), which is exactly how the text API is called too (one brain, two
modalities).

Identity (voice-concurrency-control #23): under delegated admission, ``squoot_be`` decides — before
the dial — whether this caller may open a voice session, and hands the client a short-lived,
single-use permission artifact (A4) carrying the identity that decision was made for. The offer
presents that artifact in the ``X-Voice-Permission`` header; :func:`webrtc_offer` verifies it via an
injected :class:`~concierge.transport.permission.PermissionVerifier` (a signature check against a
known key — see that module for the format) and REJECTS a connection whose artifact is absent,
malformed, expired, or signature-invalid, recording every rejection (FR-010). Verification is not
authentication and not authorization (INV-003): this module never decides who the caller is (that
happened at ``squoot_be``, before the dial) and never decides what they may do (no roles, no scopes,
nothing here branches on the verified identity). The identity the artifact carries is bound to the
session for its whole life via :class:`~concierge.transport.credentials.VoiceCredentialBinding`,
constructed BEFORE the session is tracked, so a voice session with no bound identity is
unexpressible (INV-002). The artifact's ``act`` claim carries the bearer token the brain keeps
authenticating every turn against, unchanged — this artifact only replaces how the VOICE SERVICE
decides to start a session; the brain's own per-turn auth is untouched.

This REPLACES the previous unverified-JWT read: ``_opaque_subject``/``_session_credential`` (which
read the app's own bearer token WITHOUT verifying its signature) are gone, not merely bypassed.

Session lifecycle: this module owns it (``session.py`` supplies the mechanism). One process-wide
:class:`~concierge.transport.session.VoiceSessionRegistry` on ``app.state`` enforces the kill switch
(FR-023 — one implementation, not a second ``settings.voice_enabled`` read that could drift), tracks
the active-session gauge autoscaling reads (FR-024), and records exactly one ``TerminationReason``
per session however it ends (FR-021). The duration cap (FR-014/FR-015), when one is configured, is
enforced by a per-session watcher polling ``check_expiry``, which speaks a notice before tearing the
pipeline down. Each WebRTC peer connection id doubles as the session id, which keeps a
conversation's turns on one graph thread (``BrainBridge``/``/v1/chat`` derive ``thread_id`` from it).

**Always on (2026-10-02).** The iOS app holds ONE push-to-talk session from sign-in for as long as
it is open, and must never have to re-dial while it is. So nothing here ends a session for being
quiet or long: there is no idle timeout (see the ``PipelineTask`` construction), the duration cap is
off by default, and the backend admission lease — whose expiry is why the cap existed — is renewed
by a per-session heartbeat (:func:`_keep_lease_alive`) instead. A session ends when the peer goes
away, when the lease is reported gone, when the same caller opens a newer session, on an error, or
at a deploy's drain bound.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import time
import uuid
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import aioice.ice
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pipecat.frames.frames import TTSSpeakFrame

from concierge.api.auth import refuse_unverified_auth_in_production
from concierge.config import Settings, get_settings
from concierge.conversation_history import (
    ConversationNotFound,
    HistoryClient,
    HistoryMessage,
    HistoryUnavailable,
)
from concierge.location import parse_accuracy, parse_location_status
from concierge.observability import configure_tracing, flush
from concierge.observability.conversation_log import (
    ConversationRecorder,
    configure_conversation_log,
    conversation_log,
    shutdown_conversation_log,
)
from concierge.observability.logging import configure_log_hygiene
from concierge.textline import BearerValidator, TurnHints, mount_text_channel
from concierge.transport import jitter
from concierge.transport.capacity import (
    CapacityReporter,
    HeartbeatOutcome,
    NullCapacityReporter,
    SessionEndReport,
)
from concierge.transport.credentials import (
    CredentialExpired,
    SessionCredential,
    VoiceCredentialBinding,
)
from concierge.transport.heard import PlaybackGaps
from concierge.transport.history import ConversationHistory, ConversationStart
from concierge.transport.line_conversation import LineConversation
from concierge.transport.permission import (
    HmacPermissionVerifier,
    PermissionRejected,
    PermissionVerifier,
)
from concierge.transport.session import (
    TerminationReason,
    VoiceAtCapacityError,
    VoiceDisabledError,
    VoiceDrainingError,
    VoiceSessionRegistry,
)
from concierge.transport.telemetry import LogMetricsSink, route_type

if TYPE_CHECKING:
    import aiohttp
    from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

    from concierge.transport.bridge import BrainBridge
    from concierge.transport.permission import VoicePermissionArtifact

logger = logging.getLogger(__name__)

__all__ = ["app", "create_app"]

_RESTART_NOT_PERMITTED = "restart_not_permitted"
"""403 detail for a restart offer whose verified permission is not the call's own (T-2, #186)."""

_CALL_ENDED = "call_ended"
"""410 detail for a restart offer naming a call that is gone (T-3, #187)."""

_BAD_OFFER = "bad_offer"
"""400 detail for a malformed offer, or a ``pc_id`` sent without ``restart_pc: true`` (T-3, #187)."""

_RESTART_SUPERSEDED = "restart_superseded"
"""409 detail for a restart offer replaced by a newer one while it waited for its call's
negotiation slot (T-7, #191, FR-052)."""

_RESTART_FAILED = "restart_failed"
"""500 detail for an authorized, parseable restart offer whose negotiation raised (T-7, FR-050)."""

_CONVERSATION_NOT_FOUND = "conversation_not_found"
"""404 code for a first offer continuing a conversation that does not exist, has expired, or is not
the caller's (`concierge-chat-history` contract). The three are one answer (INV-001)."""


class _ConversationRefused(Exception):
    """A continue offer squoot_be found no conversation for: answered 404 ``conversation_not_found``
    by the app's handler, as ``{"code": ..., "detail": ...}``."""


_OFFER_KEYS = frozenset({"sdp", "type", "pc_id", "restart_pc", "request_data", "requestData"})
"""The keys Pipecat's offer wire defines; ``SmallWebRTCRequest.from_dict`` is ``cls(**data)``, so
any other key is a TypeError (a 500) unless it is refused first."""

_ICE_PATCH_FAILED = "ice_patch_failed"
"""500 detail for a valid trickle-ICE patch the media stack raised on (audit N4)."""

_ICE_PATCH_KEYS = frozenset({"pc_id", "candidates"})
_ICE_CANDIDATE_KEYS = frozenset({"candidate", "sdp_mid", "sdp_mline_index"})
"""The keys of Pipecat's trickle-ICE patch wire (``SmallWebRTCPatchRequest``/``IceCandidate``)."""

_ICE_CANDIDATES_PER_PATH = 50
"""Trickled candidates one media path takes, all patches together; a restart's new path starts its
own count. A phone gathers a handful per path; the cap bounds what one caller can make aiortc hold."""

_TOO_MANY_CANDIDATES = "too_many_candidates"
"""400 detail for a patch that would take its path past :data:`_ICE_CANDIDATES_PER_PATH`."""


def _validated_ice_patch(body: Any) -> tuple[str, list[tuple[str, str | None, int | None]]]:
    """Return a trickle-ICE patch's ``pc_id`` and ``(candidate, sdp_mid, sdp_mline_index)`` list,
    or raise 400 ``bad_offer`` (audit N4).

    Pipecat's wire, as the iOS SDK sends it: an object with exactly a non-empty string ``pc_id`` and
    a list of candidates. Each is a ``candidate`` string, empty for end-of-candidates, otherwise one
    aiortc can parse and with a string ``sdp_mid`` or an integer ``sdp_mline_index``. Checked in
    full before anything is added, so a bad patch adds no candidate at all.
    """
    from aiortc.sdp import candidate_from_sdp

    if not isinstance(body, dict) or set(body) != _ICE_PATCH_KEYS:
        raise HTTPException(status_code=400, detail=_BAD_OFFER)
    pc_id, raw_candidates = body["pc_id"], body["candidates"]
    if not isinstance(pc_id, str) or not pc_id or not isinstance(raw_candidates, list):
        raise HTTPException(status_code=400, detail=_BAD_OFFER)
    if len(raw_candidates) > _ICE_CANDIDATES_PER_PATH:
        raise HTTPException(status_code=400, detail=_TOO_MANY_CANDIDATES)
    candidates: list[tuple[str, str | None, int | None]] = []
    for raw in raw_candidates:
        if not isinstance(raw, dict) or not set(raw) <= _ICE_CANDIDATE_KEYS:
            raise HTTPException(status_code=400, detail=_BAD_OFFER)
        sdp, mid, index = raw.get("candidate"), raw.get("sdp_mid"), raw.get("sdp_mline_index")
        if (
            not isinstance(sdp, str)
            or not (mid is None or isinstance(mid, str))
            or not (index is None or (isinstance(index, int) and not isinstance(index, bool)))
        ):
            raise HTTPException(status_code=400, detail=_BAD_OFFER)
        if sdp:
            if mid is None and index is None:
                raise HTTPException(status_code=400, detail=_BAD_OFFER)
            try:
                candidate_from_sdp(sdp)
            except Exception:
                raise HTTPException(status_code=400, detail=_BAD_OFFER) from None
        candidates.append((sdp, mid, index))
    return pc_id, candidates


def _validated_offer_pc_id(body: Any) -> str | None:
    """Return the offer's ``pc_id`` (None when it names none), or raise 400 ``bad_offer``.

    T-3 (FR-033, EC-009, EC-015): the body must be an object with only the wire's keys, string
    ``sdp`` and ``type``, a string ``pc_id`` if present and a real bool ``restart_pc`` if present;
    and a ``pc_id`` names a call only together with ``restart_pc: true`` -- for any subject.
    """
    if not isinstance(body, dict) or not set(body) <= _OFFER_KEYS:
        raise HTTPException(status_code=400, detail=_BAD_OFFER)
    if not isinstance(body.get("sdp"), str) or not isinstance(body.get("type"), str):
        raise HTTPException(status_code=400, detail=_BAD_OFFER)
    pc_id = body.get("pc_id")
    if pc_id is not None and not isinstance(pc_id, str):
        raise HTTPException(status_code=400, detail=_BAD_OFFER)
    restart = body.get("restart_pc")
    if restart is not None and not isinstance(restart, bool):
        raise HTTPException(status_code=400, detail=_BAD_OFFER)
    if pc_id and restart is not True:
        raise HTTPException(status_code=400, detail=_BAD_OFFER)
    return pc_id or None


def _never_ask_to_renegotiate(connection: SmallWebRTCConnection) -> None:
    """Stop this connection from ever asking its caller to renegotiate.

    Pipecat's ``connect()`` sends a ``renegotiate`` message whenever the caller's offer carries a
    video transceiver (the iOS SDK always adds one), so it can recover lost video key frames. The
    caller answers with an offer naming its ``pc_id`` WITHOUT ``restart_pc``, which
    :func:`_validated_offer_pc_id` refuses 400 ``bad_offer`` (T-3, #187); the client then tears
    the live call down. A voice call reads no video, so the request is never sent.
    """

    def _skip() -> None:
        return None

    connection.ask_to_renegotiate = _skip  # type: ignore[method-assign]


def _connected_while_the_peer_is(connection: SmallWebRTCConnection) -> None:
    """Make this connection connected exactly while its peer connection says it is (audit N1).

    Once the caller has pinged at all, Pipecat's ``is_connected()`` means "a ``ping`` arrived in
    the last 3 s". Its output transport writes audio only while that holds, and its output loop
    does not pace a refused write, so one 3 s gap in the pings (dev 2026-10-14 03:31:30Z) drained
    and discarded the rest of a reply in milliseconds while the path was still up; a client
    message in that gap was parked for a ``connect()`` a running call never makes again. Ping
    silence stays the dead-path watcher's signal (:func:`_watch_signs_of_life`), which moves only
    the grace window's bookkeeping. ``pc`` is read on every call because a restart replaces it.

    A connection without Pipecat's internals (a test double) keeps its own ``is_connected``.
    """
    if not hasattr(connection, "_connect_invoked"):
        return

    def _is_connected() -> bool:
        # Pipecat's own rule before the pipeline connects: not connected until it has.
        return bool(connection._connect_invoked) and connection.pc.connectionState == "connected"

    connection.is_connected = _is_connected  # type: ignore[method-assign]


def _every_message_is_a_sign_of_life(connection: SmallWebRTCConnection) -> None:
    """Stamp the path's sign of life on every data-channel message, not only ``ping`` (audit N1).

    Pipecat stamps ``_last_received_time`` from a ``ping`` alone, but a push-to-talk release or a
    credential refresh shows just as well that the path carries the caller's data. Listens beside
    Pipecat's own handler on this call's peer connection and on each one a restart builds
    (``_initialize`` reruns ``_setup_listeners`` on the new one). A sync listener, so the stamp
    lands before Pipecat's async handler runs.

    A connection without Pipecat's internals (a test double) is left as it is.
    """
    if not hasattr(connection, "_setup_listeners"):
        return

    def _stamp(_message: Any) -> None:
        connection._last_received_time = time.time()

    def _listen(channel: Any) -> None:
        channel.on("message", _stamp)

    pipecat_setup_listeners: Callable[[], None] = connection._setup_listeners

    def _setup_listeners() -> None:
        pipecat_setup_listeners()
        connection.pc.on("datachannel", _listen)

    connection._setup_listeners = _setup_listeners  # type: ignore[method-assign]
    connection.pc.on("datachannel", _listen)
    if connection._data_channel is not None:
        _listen(connection._data_channel)


@dataclass(eq=False)
class _CallBinding:
    """What one live call was started with, for checking its restart offers (T-2, #186).

    Bound to the call's CONNECTION OBJECT (``_call_bindings`` in :func:`create_app`), never to a
    pc_id: Pipecat re-keys ``_pcs_map`` to a new pc_id on every answer, and its reuse path never
    runs the connection callback, so anything keyed by pc_id is stale after the first restart.
    The claims are the VERIFIED ones from the first offer; a restart is eligible only by comparing
    its own verified claims to these (INV-003) — the body and headers never count.
    """

    subject: str
    session_id: str | None
    accepted_jtis: set[str] = field(default_factory=set)
    """``jti``s this call accepted on restarts. Per call, ends with it (a weak map entry dies with
    the connection) — never a process-wide store."""
    call_id: str | None = None
    """The call's one identifier: the connection's pc_id when the call started, fixed then (T-1b,
    FR-003/FR-004). Pipecat mints a NEW pc_id for the same connection object on every restart, so
    anything that reads ``connection.pc_id`` later names a connection id, not the call."""
    recorder: ConversationRecorder | None = None
    """The call's own recorder (set by :func:`_run_voice_session`), so a refusal is a step of THIS
    call's flow under its original call_id, numbered in its sequence."""
    ended: bool = False
    """Set the moment the call's session task ends. Pipecat's ``_pcs_map`` keeps listing a peer
    until the media stack closes it, so "listed" alone does not mean "live" (T-3, FR-011)."""
    recent_pc_ids: list[str] = field(default_factory=list)
    """The call's most recent connection ids, oldest first, current id last, at most
    ``_RECENT_PC_IDS``. Pipecat files every answer's id in ``_pcs_map`` and never forgets an
    earlier one, so "listed" does not bound how old an id a restart may name (T-8, FR-005)."""
    ice_pc_id: str | None = None
    ice_candidates: int = 0
    """Trickled candidates taken for the path ``ice_pc_id`` names, the call's current one when it is
    patched (audit N4); a patch for a newer path starts the count again."""
    grace: _GraceWindow | None = None
    """The call's grace-window state (T-4), set by :func:`_run_voice_session`. The offer route
    tells it about an accepted restart offer; the session's own handlers tell it about the media
    path closing and connecting."""
    pcs_map: Any = None
    """Pipecat's handler ``_pcs_map`` (a dict; None for a handler without one). The session re-lists
    its connection in it while the call is inside its grace window (see :func:`_run_voice_session`)."""
    first_offer_at: float | None = None
    """``time.monotonic`` at receipt of the call's first offer (T-21, FR-026): the zero of every
    ``since_first_offer_ms``. Set once with the binding, so a restart cannot move it."""
    media: _MediaFlow | None = None
    """The call's media-condition recorder (T-21), set by :func:`_run_voice_session`. The offer route
    tells it about an accepted restart; the session's handlers tell it about the rest."""
    credential: VoiceCredentialBinding | None = None
    """The call's ONE credential binding, set by :func:`_run_voice_session` -- the very object the
    pipeline's brain tools hold. An accepted restart adopts the new permission's credential into it
    in place (T-11, FR-044); replacing the object would leave the tools on the old token."""

    restarts: int = 0
    """Restart offers this call has ACCEPTED, meaning the vendor answered them (T-9, FR-047). An
    offer refused 403/400/409/500 never counts, so the next valid one is still the 21st."""
    end_for_restart_cap: Callable[[], Awaitable[None]] | None = None
    """Set by :func:`_run_voice_session` once the call has a pipeline: records
    ``TerminationReason.RESTART_CAP`` FIRST, then cancels the pipeline task (T-9, FR-078)."""
    brain_session_id: str | None = None
    """The brain thread this call's tools send (T-12, FR-036): the lost call's own when this call
    carried it, else ``call_id``. Distinct from ``call_id`` on purpose -- logs and the flow record
    keep naming THIS call, while the brain thread is the conversation being continued."""
    history_start: ConversationStart | None = None
    """Where the call's concierge history begins (`concierge-chat-history`): set by the offer route
    before the session starts. None is a new conversation."""
    conversation_named: bool = False
    """The app named the conversation the line starts on (``X-Voice-Continue-Conversation``), so
    the line never announces it back (D3, ``line_conversation.py``)."""
    remembered: _RememberedCall | None = None
    """The lost-call entry this call is remembered under (T-12), set by the offer route. When
    history is on, :func:`_run_voice_session` leaves the call's history writer on it, so a call that
    resumes this one on this instance carries its conversation (EC-008). The entry never points
    back here: it outlives the call by the lost-call window, and this binding reaches the call's
    pipeline."""

    negotiating: bool = False
    """True while one restart offer holds the call's negotiation slot (T-7, FR-051)."""
    waiting: _WaitingRestart | None = None
    """The ONE restart offer queued for the slot (T-7, FR-052). A newer valid offer replaces it."""

    async def take_negotiation_slot(self, jti: str | None) -> bool:
        """Wait for this call's negotiation slot; True once held, False when superseded.

        T-7 (#191, FR-051/FR-052): at most one ``renegotiate`` per call is in flight, because
        Pipecat's restart closes the live path before it parses and two at once would close each
        other's. The slot is a flag plus a single waiting place, all mutated with no ``await``
        between a test and its set, so the loop cannot interleave them.

        A newer offer replaces the waiting one: the superseded offer's ``jti`` is taken back out of
        ``accepted_jtis`` AT ONCE, so it counts for nothing (FR-070) -- the same permission is
        accepted on a later restart -- while D-4 still holds for a waiting offer (its ``jti`` stays
        recorded until it is superseded). Callers must reach here only after the identity check
        passed and the SDP parsed, so a refused newer offer supersedes nothing.
        """
        if not self.negotiating:
            self.negotiating = True
            return True
        older = self.waiting
        if older is not None:
            if older.jti is not None:
                self.accepted_jtis.discard(older.jti)
            if not older.future.done():
                older.future.set_result(False)
        waiter = _WaitingRestart(asyncio.get_running_loop().create_future(), jti)
        self.waiting = waiter
        try:
            return await waiter.future
        except asyncio.CancelledError:
            # The caller gave up while queued. If the slot was already handed over, pass it on.
            if self.waiting is waiter:
                self.waiting = None
            elif waiter.future.done() and not waiter.future.cancelled() and waiter.future.result():
                self.release_negotiation_slot()
            raise

    def release_negotiation_slot(self) -> None:
        """Hand the slot to the waiting offer, or free it. Called when a negotiation settles."""
        waiter = self.waiting
        self.waiting = None
        if waiter is not None and not waiter.future.done():
            waiter.future.set_result(True)  # the slot stays taken: it passes straight over
        else:
            self.negotiating = False

    def note_pc_id(self, pc_id: str) -> None:
        """Record ``pc_id`` as the call's current id, dropping the oldest beyond the cap."""
        if pc_id in self.recent_pc_ids:
            self.recent_pc_ids.remove(pc_id)
        self.recent_pc_ids.append(pc_id)
        del self.recent_pc_ids[:-_RECENT_PC_IDS]


@dataclass(eq=False)
class _WaitingRestart:
    """A restart offer queued behind its call's running negotiation (T-7)."""

    future: asyncio.Future[bool]
    """Resolved True when the slot is handed over, False when a newer offer superseded this one."""
    jti: str | None
    """The permission this offer was admitted with, taken back if it is superseded (FR-070)."""


_MAX_RESTARTS = 20
"""FR-047: a call accepts at most 20 restart offers; the 21st valid one ends it (410 call_ended)."""

_LOST_CALL_WINDOW_SECONDS = 600.0
"""A call that ended stays a lost call this long (T-12, specification.md:46): 10 minutes."""


@dataclass(eq=False)
class _RememberedCall:
    """One call this instance held: whose it was and which brain thread it used (T-12)."""

    subject: str
    brain_session_id: str
    ended_at: float | None = None
    """Monotonic time the call ended; None while it is live (a live call is lost in any path state)."""
    history: ConversationHistory | None = None
    """The call's history writer (`concierge-chat-history` EC-008): a call resuming this one records
    into the same conversation. The writer alone, never the call's binding, which reaches the
    call's pipeline: an ended call's pipeline is not kept for the lost-call window."""


class _LostCallMemory:
    """Per app instance memory of the calls a new call may carry the conversation of (T-12, A12).

    Keyed by the lease sid a call's permission carried -- the id the client names in
    ``X-Voice-Resume-From``. Owned by :func:`create_app` (one per app), never module-level: a call
    another instance held is simply unknown here, and that is the supported answer (restored
    false). Bounded: a live call is one entry for as long as it lives, an ended one is dropped
    ``_LOST_CALL_WINDOW_SECONDS`` after it ended (pruned on every write and read).
    """

    def __init__(self, window_seconds: float = _LOST_CALL_WINDOW_SECONDS) -> None:
        self._window = window_seconds
        self._calls: dict[str, _RememberedCall] = {}

    def _prune(self, now: float) -> None:
        stale = [
            sid
            for sid, call in self._calls.items()
            if call.ended_at is not None and now - call.ended_at > self._window
        ]
        for sid in stale:
            del self._calls[sid]

    def remember(
        self, sid: str, subject: str, brain_session_id: str, now: float
    ) -> _RememberedCall:
        self._prune(now)
        call = _RememberedCall(subject=subject, brain_session_id=brain_session_id)
        self._calls.pop(sid, None)  # insertion order is offer order: a re-remembered sid is newest
        self._calls[sid] = call
        return call

    def has_newer_live_line(self, named_sid: str, subject: str) -> bool:
        """True when ``subject`` offered another call after ``named_sid`` that has not ended (T-13,
        EC-018). That newer line evicts ``named_sid`` as ``replaced`` when its session starts --
        which can be a moment AFTER its offer was handled -- so a naming offer arriving in between
        must not record the call's ending first: the newer line's offer was seen first."""
        seen = False
        for sid, call in self._calls.items():
            if sid == named_sid:
                seen = True
            elif seen and call.subject == subject and call.ended_at is None:
                return True
        return False

    def carry_for(self, named_sid: str, subject: str, now: float) -> str | None:
        """The brain session id to continue, or None. Only the VERIFIED ``subject`` can match: the
        named sid is client-asserted and decides nothing alone (INV-003, INV-007)."""
        call = self.carried_call(named_sid, subject, now)
        return call.brain_session_id if call is not None else None

    def carried_call(self, named_sid: str, subject: str, now: float) -> _RememberedCall | None:
        """The remembered call ``carry_for`` continues, on the same terms."""
        self._prune(now)
        call = self._calls.get(named_sid)
        if call is None or call.subject != subject:
            return None
        return call


_RECENT_PC_IDS = 5
"""FR-005: a restart reaches a live call only by one of its 5 most recent connection ids, the
current id counted as one of the 5. An older id is answered like a gone call (410)."""


def _release_connection_ids(handler: Any, connection: Any) -> None:
    """Drop every id Pipecat's handler still files ``connection`` under (T-8, INV-006).

    Pipecat's ``closed`` handler pops only the connection's CURRENT id, so each id a restart
    replaced stays in ``_pcs_map`` after the call ends. Matched by connection identity, so no id
    list has to be kept per call. Nothing is logged (FR-064, FR-080).
    """
    pcs = getattr(handler, "_pcs_map", None)
    if not isinstance(pcs, dict):
        return
    for pc_id in [k for k, v in pcs.items() if v is connection]:
        pcs.pop(pc_id, None)


_GAP_LOOKBACK_SECONDS = 30.0
"""T-14: a gap starts at the call's last sign of life, but a stamp older than this belongs to a client
that stopped pinging long before the path went down; the gap then starts at the media-down moment."""

_RESTART_FLOOR_SECONDS = 10.0
"""FR-048: an accepted restart offer keeps a downed call alive at least this long past the offer."""


class _GraceWindow:
    """One call's grace window (T-4, FR-012..FR-015, FR-035, FR-048).

    A call whose media path goes down -- a ``closed`` event with no hang-up, or an accepted restart
    offer -- stays fully alive until :attr:`deadline`, then ends as ``grace_expired``. Everything
    here is measured on ``time.monotonic`` (never ``time.time``), so a wall-clock step cannot move
    it, and tests drive it by replacing ``time.monotonic``.

    Nothing starts before the FIRST ``connected`` (FR-035): a first path that closes before it ever
    connected is the connect-timeout watcher's call, not this window's.
    """

    def __init__(self, length_seconds: float, *, windowless: bool = False) -> None:
        self.length_seconds = length_seconds
        self.windowless = windowless
        """T-6 (FR-061): a call whose permission named no session id cannot be restarted, so it has
        no grace window: its media-down moment IS its deadline and it ends as ``media_lost``."""
        self.connected_once = False
        self.down_at: float | None = None
        self.last_restart_at: float | None = None
        self.changed = asyncio.Event()
        """Set whenever the deadline may have moved or vanished, so the watcher recomputes."""
        self.press_cutter: Callable[[], Awaitable[None]] | None = None
        """T-18 (#202): set by the session to a coroutine that queues a ``PressCutFrame`` into the
        call's pipeline. Called by whoever signals a media-down moment (the ``closed`` handler, the
        offer route) through :meth:`cut_open_press`."""
        self.credential_changed = asyncio.Event()
        """The same signal for the credential-expiry watcher (T-11). A separate event: each watcher
        clears its own before reading, so one can never swallow the other's wake-up."""
        self.gaps = PlaybackGaps()
        """T-14 (#198, FR-017/FR-018): the call's gaps -- last sign of life before a media-down
        moment to the restore that follows -- shared with the playback trackers, so speech that
        played in one is not heard. Opened by every media-down moment (a declared-dead path, a close
        with no hang-up, an accepted restart), closed by :meth:`restore`."""
        self.sign_of_life_age: Callable[[], float | None] | None = None
        """How long ago the call's last sign of life arrived, in seconds, or None if it never had one
        (set by the session; Pipecat stamps it on ``time.time``, so only an AGE crosses to the
        monotonic clock -- the two clocks are never compared)."""

    def _open_gap(self, now: float) -> None:
        """A media-down moment at ``now``: the gap starts at the last sign of life before it, or at
        ``now`` when the path never had one (specification glossary)."""
        start = now
        age = self.sign_of_life_age() if self.sign_of_life_age is not None else None
        if age is not None and 0.0 <= age <= _GAP_LOOKBACK_SECONDS:
            start = min(now, time.monotonic() - age)
        self.gaps.open_gap(start)

    async def cut_open_press(self) -> None:
        """A media-down moment: end any press the lost path left open (T-18, FR-020/FR-021).

        Only the press ends -- the call stays fully alive (FR-012). Harmless when no press is
        open (the turn signal drops the frame) and before the session has a pipeline. Nothing is
        logged here: the press step itself is a call-flow line of ids, counts and enums (FR-064).
        """
        cutter = self.press_cutter
        if cutter is None:
            return
        try:
            await cutter()
        except Exception as exc:  # a pipeline already torn down must not break the close/offer path
            logger.warning("voice press cut not queued (%s)", type(exc).__name__)

    def _signal(self) -> None:
        self.changed.set()
        self.credential_changed.set()

    def credential_adopted(self) -> None:
        """The call's credential was replaced (T-11): the expiry watcher must recompute."""
        self._signal()

    @property
    def deadline(self) -> float | None:
        """When the call ends unless restored, or None while the path is up.

        FR-048: ``max(down + L, min(r + 10, down + L + 10))`` for the MOST RECENT accepted restart
        ``r`` -- a restart inside the window never shortens it, extends it only to ``r + 10``, and
        never past ``down + L + 10`` however many restarts arrive (FR-014).
        """
        if self.down_at is None:
            return None
        if self.windowless:
            return self.down_at  # FR-061: no window, no restart floor
        end = self.down_at + self.length_seconds
        if self.last_restart_at is None:
            return end
        return max(
            end, min(self.last_restart_at + _RESTART_FLOOR_SECONDS, end + _RESTART_FLOOR_SECONDS)
        )

    @property
    def expiry_reason(self) -> TerminationReason:
        """The one cause recorded when :attr:`deadline` is reached (T-6, FR-061)."""
        return TerminationReason.MEDIA_LOST if self.windowless else TerminationReason.GRACE_EXPIRED

    def connected(self, *, restores: bool = True) -> None:
        """The media path (re)connected: a restore clears the window (FR-015).

        ``restores=False`` still counts the first connection but leaves a running window alone: a
        replaced path that is "connected" while its data channel is not yet open is NOT restored
        (T-5, glossary restored)."""
        self.connected_once = True
        if restores:
            self.restore()

    def restore(self) -> None:
        """Clear the window and the media-down moment, so the next one is set afresh (T-5, FR-079).
        The next declared-dead, close or accepted restart starts a new window from its own time."""
        self.down_at = None
        self.last_restart_at = None
        self.gaps.close_gap()  # T-14: the gap ends where the restore does
        self._signal()

    def path_dead(self, now: float) -> None:
        """The path was declared dead by sign-of-life silence (T-5, FR-034): a media-down moment,
        exactly as a close is. Never before the first ``connected``."""
        self.path_closed(now)

    def path_closed(self, now: float) -> None:
        """The media path closed with no hang-up. Starts the window, unless one is already running
        (the down moment never moves) or the path never connected (FR-035)."""
        if self.connected_once and self.down_at is None:
            self.down_at = now
            self._open_gap(now)
            self._signal()

    def restart_accepted(self, now: float) -> None:
        """A restart offer was accepted. Over a downed path it only applies the FR-048 floor; over
        an up path it is itself the media-down moment (EC-001: the window starts at receipt)."""
        if not self.connected_once:
            # A restart before the first connection starts no window and never moves the
            # first-connection limit, which counts from the FIRST offer (FR-035, FR-059/FR-060).
            return
        if self.windowless:
            return  # no window to floor (FR-061); restart identity for no-sid calls is T-2's
        if self.down_at is None:
            self.down_at = now
            self._open_gap(now)
        self.last_restart_at = now
        self._signal()


def _stack_state(connection: Any) -> str:
    """The media stack's own connection state (aiortc ``connectionState``) right now, or ``unknown``.
    A declared-dead path still reads ``connected`` here: the stack has not noticed yet."""
    state = getattr(getattr(connection, "pc", None), "connectionState", None)
    return state if isinstance(state, str) and state else "unknown"


def _sign_silence(connection: Any) -> float:
    """Seconds since the path's last sign of life, 0 when it never had one (T-21, FR-028).

    Read BEFORE a restart replaces the path: Pipecat resets the stamp to None when it does, and the
    last sign of life would be lost with it."""
    stamp = _sign_of_life_stamp(connection)
    return 0.0 if stamp is None else max(0.0, time.time() - stamp)


class _MediaFlow:
    """One call's media-condition steps on its own recorder (T-21, FR-026..FR-029, FR-077).

    Records only: it changes nothing about the grace window, the dead-path watcher or restarts.
    ``state`` is None until the first connect, then ``up`` / ``down``; a step is written only on a
    change, so a path that stays up while pinging writes nothing. Every field is an id, a count or an
    enum -- never an address, never a subject (FR-064, FR-080).

    The restore gap (FR-028) is measured from the LAST SIGN OF LIFE before the media-down moment, not
    from the moment itself: ``silence_at_down`` (wall clock, both ends from the one stamp clock) plus
    the monotonic time since the down moment. A path that never pinged has silence 0, so its gap runs
    from the down moment.
    """

    def __init__(self, recorder: ConversationRecorder, first_offer_at: float) -> None:
        self.recorder = recorder
        self.first_offer_at = first_offer_at
        self.state: str | None = None
        self.restarts = 0
        self._down_at = 0.0
        self._silence_at_down = 0.0

    def _since_first_offer_ms(self, now: float) -> int:
        return max(0, int((now - self.first_offer_at) * 1000))

    def go_up(self, stack_state: str, *, at: float | None = None) -> None:
        """The path is up. ``at`` (monotonic) is when it came up, if that is earlier than now: the
        watcher notices a sign of life up to one poll late, and the restore belongs at its arrival."""
        if self.state == "up":
            return
        restored = self.state == "down"
        now = time.monotonic() if at is None else at
        self.state = "up"
        self.recorder.flow(
            "media_state",
            state="up",
            stack_state=stack_state,
            since_first_offer_ms=self._since_first_offer_ms(now),
        )
        if restored:
            gap = (now - self._down_at) + self._silence_at_down
            self.recorder.flow("media_restored", gap_ms=max(0, int(gap * 1000)))

    def go_down(self, stack_state: str, *, now: float, silence: float) -> None:
        """The media-down moment ``now`` (monotonic) with ``silence`` seconds since the last sign of
        life at that moment. Only an up path goes down; a path already down keeps its first moment."""
        if self.state != "up":
            return
        self.state = "down"
        self._down_at = now
        self._silence_at_down = silence
        self.recorder.flow(
            "media_state",
            state="down",
            stack_state=stack_state,
            since_first_offer_ms=self._since_first_offer_ms(now),
        )

    def restart_accepted(self, answer_ms: float) -> None:
        self.restarts += 1
        self.recorder.flow(
            "restart_accepted", attempt=self.restarts, answer_ms=max(0, int(answer_ms))
        )

    def route(self, connection: Any) -> None:
        """The route type of the path that just connected (FR-029); ``unknown`` if unreadable."""
        self.recorder.flow("media_route", route_type=route_type(getattr(connection, "pc", None)))


_SESSION_TASKS: set[asyncio.Task[None]] = set()
"""Strong references to in-flight session tasks.

``asyncio`` only holds a weak reference to a running task, so a task nobody else references can be
garbage-collected mid-session. Each entry removes itself on completion."""

_CAP_POLL_SECONDS = 5.0
"""How often the duration-cap watcher checks. Coarse on purpose: a few seconds of slack past a cap
measured in minutes is immaterial, and a tight poll would burn a wakeup per session per second."""

_DURATION_CAP_NOTICE = (
    "We've reached the maximum length for a single call. "
    "Please start a new call if you'd like to keep going."
)
"""Spoken when the duration cap ends a session (FR-014: "ends the session with notice")."""

_all_host_addresses = aioice.ice.get_host_addresses


def _routable_host_addresses(use_ipv4: bool, use_ipv6: bool) -> list[str]:
    # ECS Fargate's link-local interface (169.254.x.x) has no route to the STUN server: its
    # query never answers, so aioice waited out its full 5s on every offer.
    return [a for a in _all_host_addresses(use_ipv4, use_ipv6) if not a.startswith("169.254.")]


aioice.ice.get_host_addresses = _routable_host_addresses

# Audit U1: a lost packet costs the caller that packet, not the five aiortc's audio jitter buffer
# discards around it. Before the first peer connection, which is why it is done at import.
jitter.install()


def _permission_header(request: Request) -> str | None:
    """Pull the raw permission artifact off the offer request, unparsed.

    Deliberately returns ``None`` rather than raising on absence: :meth:`PermissionVerifier.verify`
    is the ONE place "absent" becomes a rejection (FR-010), so every caller — including this one —
    goes through the same code path instead of a header-presence check duplicating that rule.
    """
    header = request.headers.get("x-voice-permission")
    return header or None


def _resume_from_header(request: Request) -> str | None:
    """The lost call's session id a first offer names (``X-Voice-Resume-From``), or ``None`` when
    the header is absent (T-12). Client-asserted: it is only ever compared with the verified
    subject's remembered calls, never an authorization input (INV-003). A present but unusable
    value comes back as ``""``, which matches nothing: the offer still gets ``restored: false``."""
    raw = request.headers.get("x-voice-resume-from")
    if raw is None:
        return None
    return raw.strip()[:256]


def _continue_conversation_header(request: Request) -> str | None:
    """The conversation a FIRST offer continues from history (``X-Voice-Continue-Conversation``,
    `concierge-chat-history` FR-020), canonical, or ``None`` when the header is absent. Client-
    asserted, so it decides nothing alone: squoot_be decides whose it is when it is read with the
    caller's own bearer. A present value that is not a UUID comes back ``""``, which names no
    conversation and is refused like one that does not exist, without asking squoot_be."""
    raw = request.headers.get("x-voice-continue-conversation")
    if raw is None:
        return None
    try:
        return str(uuid.UUID(raw.strip()))
    except ValueError:
        return ""


async def _read_continued_conversation(
    client: HistoryClient, conversation_id: str, bearer_token: str
) -> tuple[list[HistoryMessage], bool] | None:
    """The continued conversation's messages, oldest first, read as the caller (FR-020/FR-022), and
    whether they could be read.

    ``None`` when there is no such conversation of the caller's (404, or an id that is not one): the
    offer is refused. No messages and ``False`` when squoot_be could not be read for another
    reason: the call goes ahead, recording into the conversation it continues, with nothing to
    seed, and the client is told the concierge does not have it (``context_restored``). A caller is
    not turned away because history was briefly unreadable. Logs no text and no subject.
    """
    if not conversation_id:
        return None
    try:
        return await client.read_messages(conversation_id, bearer_token=bearer_token), True
    except ConversationNotFound:
        return None
    except (HistoryUnavailable, Exception) as exc:  # noqa: BLE001 -- unreadable is not refused
        logger.warning(
            "continuing conversation %s without its messages: history read failed (%s)",
            conversation_id,
            exc if isinstance(exc, HistoryUnavailable) else type(exc).__name__,
        )
        return [], False


def _location_header(request: Request) -> tuple[float, float] | None:
    """Pull the caller's asserted position off the offer request, or ``None`` if unusable.

    Parsed here rather than forwarded verbatim so a malformed header dies at the edge instead of
    travelling as a string through five constructors. Every failure ends in ``None``: the value is
    a hint, absence is a supported state, and there is nothing to gain by refusing a connection
    over it.

    This is client-asserted and unsigned, so it may scope a SEARCH and nothing else — never what
    the caller is permitted to see. The permission artifact remains the only thing that decides
    that, and it is verified (FR-010).
    """
    raw = request.headers.get("x-user-location")
    if not raw:
        return None
    parts = raw.split(",")
    if len(parts) != 2:
        return None
    try:
        lat, lng = float(parts[0]), float(parts[1])
    except ValueError:
        return None
    # NaN/inf survive float() and would pass a naive range test, since NaN compares false to
    # everything — including the bounds below.
    if not (math.isfinite(lat) and math.isfinite(lng)):
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0):
        return None
    return lat, lng


def _location_accuracy_header(request: Request) -> float | None:
    """The accuracy of the caller's position, in metres, off the offer request — or ``None``.

    Validated by the same function the text API uses (``location.parse_accuracy``), so the two
    entrances cannot disagree on what is usable. A hint like the position beside it.
    """
    return parse_accuracy(request.headers.get("x-user-location-accuracy"))


def _location_status_header(request: Request) -> str | None:
    """Why the caller sent no precise position (``off``/``approximate``/``unavailable``), or ``None``.

    Validated by ``location.parse_location_status``, the same function the text API uses.
    """
    return parse_location_status(request.headers.get("x-user-location-status"))


def _timezone_header(request: Request) -> str | None:
    """The caller's device timezone off the offer request, or ``None`` if unusable.

    Same posture as :func:`_location_header`: validated at the edge so a malformed value dies here
    rather than travelling as a string, and every failure ends in ``None`` because absence is a
    supported state. It is client-asserted and unsigned, so it only ever seeds what DATE the
    concierge opens with — never what the caller may see, and never what a booking commits
    against (a business's own location governs that).

    Validated against the real tz database rather than pattern-matched: a plausible-looking but
    unknown zone would raise from ``ZoneInfo`` later, at the moment a date is being resolved.
    """
    raw = request.headers.get("x-timezone")
    if not raw or not raw.strip():
        return None
    candidate = raw.strip()
    try:
        ZoneInfo(candidate)
    except (ZoneInfoNotFoundError, ValueError):
        return None
    return candidate


def _text_hints(request: Request) -> TurnHints:
    """The text channel's client hints, read from the same headers, the same way, as an offer's."""
    return TurnHints(
        user_location=_location_header(request),
        location_accuracy_m=_location_accuracy_header(request),
        location_status=_location_status_header(request),
        caller_timezone=_timezone_header(request),
    )


async def _run_voice_session(
    connection: SmallWebRTCConnection,
    artifact: VoicePermissionArtifact,
    registry: VoiceSessionRegistry,
    bridge: BrainBridge,
    aiohttp_session: aiohttp.ClientSession,
    capacity_reporter: CapacityReporter | None = None,
    user_location: tuple[float, float] | None = None,
    caller_timezone: str | None = None,
    location_accuracy_m: float | None = None,
    location_status: str | None = None,
    call_binding: _CallBinding | None = None,
    context_restored: bool | None = None,
    history_client: HistoryClient | None = None,
    continued: Sequence[HistoryMessage] = (),
) -> None:
    """Build and run one voice pipeline for a connected WebRTC peer, until it closes.

    Runs as a background task per connection (started from the offer handler, not awaited by it —
    the HTTP response must return the SDP answer immediately). ``bridge``/``aiohttp_session`` are
    the ONE process-wide :class:`~concierge.transport.bridge.BrainBridge` and ONE process-wide
    ``aiohttp.ClientSession`` built once in :func:`lifespan` and reused across every session
    (FR-028) — this function never constructs either, and never closes either.

    FR-030/TC-035: the session is tracked (``registry.start_session``) BEFORE any vendor stage is
    constructed, so a throw anywhere in that construction window — ``realtime_stages``,
    ``build_pipeline``, ``PipelineTask`` — is caught here and recorded as :attr:`TerminationReason.
    ERROR` rather than escaping a detached background task with no termination record at all. The
    only resource acquired ahead of tracking is the credential binding, which owns nothing that
    needs releasing (no connection, no vendor handle).

    ``artifact`` is the ALREADY-VERIFIED :class:`~concierge.transport.permission.
    VoicePermissionArtifact` from the offer (verification happens once, in :func:`webrtc_offer`,
    before this task is even created — FR-001/FR-010: an unverifiable artifact never reaches this
    function at all). This function only binds the identity it carries; it never re-verifies or
    re-derives anything (INV-003/INV-009).

    ``capacity_reporter`` (voice-concurrency-control #24, FR-012/FR-014) is the ONE process-wide
    :class:`~concierge.transport.capacity.CapacityReporter` (built once in :func:`lifespan`,
    mirroring ``bridge``/``aiohttp_session``) — reported to on every ending path this function
    reaches: a refusal at connect, a setup failure, a hangup during setup, and the normal
    ``finally`` (hangup/error/duration-cap/lease lost). It also renews the session's lease while it
    runs (:func:`_keep_lease_alive`). ``None``
    defaults to a fresh :class:`~concierge.transport.capacity.NullCapacityReporter` so a caller
    that omits it (tests exercising this function directly) still runs, reporting nothing.

    ``context_restored`` (T-12, FR-037): None when the offer carried no ``X-Voice-Resume-From``;
    otherwise whether the call carried the named lost call's conversation. It is told to the client
    exactly once, after the client says it is ready. An offer that continues a conversation from
    history (`concierge-chat-history`) always tells it: whether the concierge was given the
    conversation's messages, or carried the lost call's thread.

    ``history_client`` (`concierge-chat-history`): squoot_be's history routes, the ONE process-wide
    client built in :func:`lifespan`. With it, ``Settings.history_enabled`` on and a lease to record
    against (``artifact.session_id``), the call's client turns and concierge replies are recorded
    by a second observer, and the card stage tells the same writer each booking card the app is
    sent; otherwise nothing is (INV-003).

    ``continued`` (`concierge-chat-history` FR-020): the earlier messages of the conversation the
    offer continues, read from squoot_be. The realtime model is seeded with them when its session
    starts, and the brain thread before the pipeline runs, so both hold them before the caller's
    first turn is answered.
    """
    from pipecat.pipeline.runner import PipelineRunner
    from pipecat.pipeline.task import PipelineParams, PipelineTask

    from concierge.transport.conversation_log import ConversationLogObserver
    from concierge.transport.pipeline import build_pipeline, realtime_stages
    from concierge.transport.turn_signal import PressCutFrame

    settings = get_settings()
    reporter: CapacityReporter = capacity_reporter or NullCapacityReporter()

    # T-1b (FR-003/FR-004): the call's identity is read ONCE, here, and every id and log line below
    # uses this value. A restart makes Pipecat mint a new ``connection.pc_id`` for this same
    # object, so a lazy read at the end would tell the brain to end a thread it never had and
    # leave a booking hold open until it lapses.
    call_id = (
        call_binding.call_id
        if call_binding is not None and call_binding.call_id
        else connection.pc_id
    )

    # T-12 (FR-036): the brain thread this call's tools send. A call that carried a lost call's
    # conversation reuses that call's thread id (never a copied transcript, never a reseeded
    # model); every other call's thread is its own call_id.
    brain_session_id = (
        call_binding.brain_session_id
        if call_binding is not None and call_binding.brain_session_id
        else call_id
    )

    # The conversation log (`concierge-pii-egress-controls` FR-014), keyed by the id the brain is
    # given as this session's — so the call and the delegations it made read back as one
    # conversation. With the log off the observer is never attached: nothing is watched, nothing
    # written (FR-016).
    # The same recorder logs the call's flow (`observability/call_flow.py`) whether the log is on
    # or off, under the connection's id as the call's — the id each brain turn is sent.
    recorder = ConversationRecorder(
        conversation_log(),
        service="voice",
        channel="voice",
        session_id=brain_session_id,
        user_id=artifact.subject,
        call_id=call_id,
    )
    if call_binding is not None:
        call_binding.recorder = recorder
    # T-21 (#205): this call's media-condition steps, on the recorder above, so every one carries the
    # starting call_id across restarts (D-1). Time zero is receipt of the call's FIRST offer.
    media = _MediaFlow(
        recorder,
        call_binding.first_offer_at
        if call_binding is not None and call_binding.first_offer_at is not None
        else time.monotonic(),
    )
    if call_binding is not None:
        call_binding.media = media
    observer = ConversationLogObserver(recorder) if recorder.enabled else None
    conversation_started = False

    # Listen for the peer closing from the very start, not once the pipeline is built: building it
    # takes seconds (the realtime path probes the vendor first), a caller can hang up inside that
    # window, and Pipecat never replays an event to a handler registered after it fired. A missed
    # close left the pipeline idling to the duration cap with the caller's lease held — every
    # retry read "Voice is busy" for ~15 minutes (dev, 2026-09-30).
    peer_closed = asyncio.Event()
    task: PipelineTask | None = None
    # T-4 (#188): the call's grace window, read from real Settings per call (FR-065).
    # T-6 (FR-061): a no-sid call cannot be restarted -- no window, it ends at its media-down moment.
    grace = _GraceWindow(settings.voice_grace_window_seconds, windowless=not artifact.session_id)
    # T-14 (#198): a gap starts at the last sign of life, so the window needs its age.
    grace.sign_of_life_age = lambda: _sign_of_life_age(connection)
    pcs_map = call_binding.pcs_map if call_binding is not None else None
    if call_binding is not None:
        call_binding.grace = grace
    relisted_pc_ids: set[str] = set()

    # T-4 (#188, FR-012/FR-016/FR-035): a close of the media path is NOT a hang-up and no longer
    # cancels the pipeline. A real hang-up (RTVI `disconnect-bot`) ends the pipeline ITSELF, so
    # `runner.run` returns and the `finally` below ends the call at once as CLIENT_CLOSED; a close
    # without that starts the grace window instead (only after the first `connected`). A call that
    # is down stays fully alive: same pipeline, brain thread and open hold, lease still renewed.
    @connection.event_handler("closed")  # type: ignore[untyped-decorator]
    async def _on_closed(_: SmallWebRTCConnection) -> None:
        peer_closed.set()
        closed_at = time.monotonic()
        grace.path_closed(closed_at)
        if not (call_binding is not None and call_binding.ended):  # a hang-up is session_end's
            media.go_down(
                _stack_state(connection), now=closed_at, silence=_sign_silence(connection)
            )
        # Pipecat's own `closed` handler (registered first, so it ran first) popped this pc_id from
        # its `_pcs_map`, and its reuse path -- the only way a restart offer reaches this same
        # connection object -- looks the id up there. Inside the window put it back; the `finally`
        # takes it out again when the call ends, so an ended call is not kept listed.
        if (
            grace.down_at is not None
            and not (
                call_binding is not None and call_binding.ended
            )  # a hang-up: closed follows the end
            and isinstance(pcs_map, dict)
            and connection.pc_id not in pcs_map
        ):
            pcs_map[connection.pc_id] = connection
            relisted_pc_ids.add(connection.pc_id)
        # T-18 (#202, FR-020/FR-021): the media-down moment ends a press the lost path left open.
        # Only the press -- the call stays alive. Not on a hang-up (`closed` follows the end).
        if grace.down_at is not None and not (call_binding is not None and call_binding.ended):
            await grace.cut_open_press()

    # One binding per session, for the session's whole life (INV-002/INV-003). Constructed BEFORE
    # the pipeline so a session can never exist without a bound identity — FR-009's "unauthenticated
    # voice session is unexpressible" holds structurally, not by convention. Built directly from the
    # verified artifact — no re-reading of any token, no re-derivation of the subject.
    binding = VoiceCredentialBinding(
        SessionCredential(
            token=artifact.access_token,
            subject=artifact.subject,
            expires_at=artifact.expires_at,
        ),
        clock=time.monotonic,
        expiry_is_own=artifact.expiry_is_credentials_own,
    )

    if call_binding is not None:
        call_binding.credential = binding

    # `concierge-chat-history`: the call's client turns and concierge replies, recorded to squoot_be
    # by an observer of their own. The conversation log above is a separate sink with its own switch.
    history = _call_history(history_client, artifact, call_binding, bridge, binding)
    history_observer = ConversationLogObserver(history) if history is not None else None

    # FR-014/FR-021/FR-022/FR-024/FR-030: the session is tracked from HERE — before any vendor
    # stage is built — so exactly one TerminationReason is recorded no matter which way the session
    # ends, INCLUDING a throw during pipeline construction (TC-035), and the active-session gauge
    # never leaks a session that never made it past setup.
    # Keyed by squoot_be's lease id when the artifact carries one (`sid`): that is the id the
    # end-of-session release must name, and the registry's id is what every ending path reports.
    # The pipecat connection id stays the session id for the pipeline/bridge (thread id, logs).
    try:
        session = registry.start_session(artifact.session_id or call_id, subject=artifact.subject)
    except VoiceDisabledError:
        # The kill switch flipped between the offer and the connection landing (FR-023). No
        # session was ever tracked, so there is nothing to end — only the connection to drop.
        logger.info("refusing voice session %s: voice is disabled", call_id)
        # FR-022 (#19): this refusal happens here, not at the offer, so it must be counted here too.
        registry.record_refusal(reason="voice_disabled")
        await _release_refused_lease(reporter, artifact)
        await connection.disconnect()  # type: ignore[no-untyped-call]
        return
    except VoiceDrainingError:
        # FR-025/TC-027: shutdown drain began between the offer and the connection landing — a
        # connection must not slip through by racing the shutdown signal. Distinct refusal reason
        # from the kill switch (DoD item 2), and still counted (#19, FR-022) so shutdown-time
        # refusals are visible on the published signal.
        logger.info("refusing voice session %s: instance is draining for shutdown", call_id)
        registry.record_refusal(reason="draining")
        await _release_refused_lease(reporter, artifact)
        await connection.disconnect()  # type: ignore[no-untyped-call]
        return
    except VoiceAtCapacityError as exc:
        # F1: the process filled up between the offer's `has_capacity` check and this connection
        # landing. Refused the same way as the kill switch and the drain — no pipeline, no vendor
        # stream, and no half-started session left in the registry to skew the autoscaling gauge.
        logger.warning("refusing voice session %s: at capacity (%d concurrent)", call_id, exc.limit)
        registry.record_refusal(reason="at_capacity")
        await _release_refused_lease(reporter, artifact)
        await connection.disconnect()  # type: ignore[no-untyped-call]
        return

    # Newest line wins: this caller's older session on this task ends now, before this one opens
    # its own vendor session.
    await _end_replaced_sessions(registry, session.session_id, artifact.subject)

    # D2/D3 (2026-10-29): the conversation the line is on. Every voice turn reads it as it starts,
    # and a press after the app's `chat_open`/`chat_close` moves it, with no redial.
    conversation = LineConversation(
        brain_session_id,
        named=call_binding.conversation_named if call_binding is not None else False,
    )
    line_tasks: set[asyncio.Task[None]] = set()

    async def _read_line_conversation(conversation_id: str) -> Sequence[HistoryMessage] | None:
        if history_client is None or not get_settings().history_enabled:
            return ()
        try:
            bearer_token = binding.bearer_token()
        except CredentialExpired:
            return ()
        read = await _read_continued_conversation(history_client, conversation_id, bearer_token)
        return None if read is None else read[0]

    async def _seed_line_conversation(
        conversation_id: str, messages: Sequence[HistoryMessage]
    ) -> None:
        await _seed_brain_thread(bridge, conversation_id, messages, binding)

    def _line_moved(old: str, new: str, _named: bool) -> None:
        if call_binding is not None:
            call_binding.brain_session_id = new
            if call_binding.remembered is not None:
                call_binding.remembered.brain_session_id = new
        # Leaving a conversation on the line ends it with the brain, as a hang-up does: a hold its
        # gate still waits on is released rather than left to lapse.
        task = asyncio.create_task(_end_brain_session(bridge, old, binding))
        line_tasks.add(task)
        task.add_done_callback(line_tasks.discard)

    def _history_moved(new: str, named: bool) -> None:
        if history is not None:
            history.switch_to(new, named=named)

    # `concierge-chat-history` FR-020: the brain thread is seeded while the stages are built, and the
    # pipeline does not run before it is done, so no delegation reaches a thread without them.
    brain_seed: asyncio.Task[None] | None = None
    try:
        if continued:
            brain_seed = asyncio.create_task(
                _seed_brain_thread(bridge, brain_session_id, continued, binding)
            )
        # OpenAI Realtime (`realtime-voice-front`, ADR-0014) is the only voice pipeline: the
        # STT/TTS cascade it once sat beside was removed on 2026-10-12. A vendor unreachable at
        # connect (FR-009, `realtime_stages`'s own probe) raises into the `except Exception`
        # below, the same setup-failure path every other construction error takes.
        stages = await realtime_stages(
            session_id=brain_session_id,
            credential=binding,
            realtime_api_key=settings.realtime_api_key,
            realtime_base_url=settings.realtime_base_url,
            realtime_model=settings.realtime_model,
            bridge=bridge,
            webrtc_connection=connection,
            # `realtime-voice-front` #96 (FR-003/FR-004): the SAME process-wide aiohttp
            # session every other HTTP call in this process reuses (FR-028), and the SAME host
            # `bridge` already POSTs `/v1/chat` to — the new `/v1/voice/context` endpoint lives
            # on that identical service, one path over.
            aiohttp_session=aiohttp_session,
            context_base_url=settings.brain_base_url,
            # Both client-asserted hints, both search-scope only, neither ever an
            # authorization input. Without `user_location` every search runs unbounded and the
            # agent tries to express "near West End" the only way left to it, by putting a
            # place name in `q`, which matches business names and finds nothing.
            user_location=user_location,
            caller_timezone=caller_timezone,
            # The voice session outlives OpenAI's 60-minute Realtime session; the vendor
            # session is replaced silently before then (transport/realtime.py).
            vendor_rotate_after_seconds=settings.realtime_rotate_after_seconds,
            location_accuracy_m=location_accuracy_m,
            location_status=location_status,
            # The id this session's start/end lines carry, so one search finds the
            # delegation lines too; `session_id` above stays the brain thread.
            voice_session_id=session.session_id,
            # A delegation still running after this long is covered by a short "still on it"
            # (transport/realtime.py); the agent itself stays quiet during tool calls.
            wait_ack_after_seconds=settings.voice_realtime_wait_ack_after_seconds,
            wait_ack_phrases=settings.voice_realtime_wait_ack_phrases,
            # A conversation's first delegation from a silent reply is greeted at once.
            opening_ack_phrases=settings.voice_realtime_opening_ack_phrases,
            # The caller's words, for the client's chat and the gate-answer verbatim check.
            input_transcription_model=settings.voice_realtime_input_transcription_model,
            # English, with domain context, so short answers are not heard as another language.
            input_transcription_language=settings.voice_realtime_input_transcription_language,
            input_transcription_prompt=settings.voice_realtime_input_transcription_prompt,
            call_flow=recorder,
            # T-14 (#198, FR-017/FR-018/FR-042): speech that plays in this call's gaps, or while the
            # client reports an audio interruption, is not heard (the window owns the gaps).
            gaps=grace.gaps,
            # How long a push-to-talk release waits for the caller's last words still in flight.
            release_tail_seconds=settings.voice_release_tail_seconds,
            # A conversation continued from history: its earlier messages (FR-020).
            continued=continued,
            # D3: the chat boundaries move the line between conversations at a press.
            conversation=conversation,
            read_conversation=_read_line_conversation,
            seed_brain=_seed_line_conversation,
            on_switch=_line_moved,
            on_history_switch=_history_moved,
            # The booking cards the app is sent, recorded beside the replies that asked them.
            card_sent=history.card_sent if history is not None else None,
        )
        if brain_seed is not None:
            await brain_seed
        # enable_metrics: the vendor service reports TTFB as MetricsFrames for free once asked
        # (FR-020) — off by default in Pipecat, and without it the only latency number is the
        # fast lane's own time-to-first-audio.
        #
        # idle_timeout_secs=None: Pipecat otherwise cancels a pipeline that sees no
        # BotSpeakingFrame/UserSpeakingFrame for 300s, which is every always-on session the
        # moment the caller stops talking for five minutes — and this function then records that
        # as a CLIENT_CLOSED hangup the caller never made. The app holds this session open on
        # purpose; a peer that genuinely vanishes is still ended by WebRTC itself (the `closed`
        # handler above), so silence is not a signal to act on. It is a constructor argument,
        # not a PipelineParams field.
        #
        # observers: the conversation log watches the frames from outside the pipeline (see
        # transport/conversation_log.py) — present only when the log is on.
        task = PipelineTask(
            build_pipeline(stages),
            params=PipelineParams(enable_metrics=True),
            idle_timeout_secs=None,
            observers=[o for o in (observer, history_observer) if o is not None] or None,
        )
        if context_restored is not None:
            _tell_context_restored(task, context_restored, call_id)
    except Exception:
        # FR-030/TC-035: setup failed before the pipeline ever ran — record it (never silent) and
        # release the one resource acquired so far (the registry slot). No vendor connection or
        # media negotiation was established beyond whatever the failed constructor itself opened
        # and is responsible for cleaning up; there is no pipeline task to cancel because none was
        # ever produced.
        logger.exception("voice session %s failed during setup", call_id)
        if brain_seed is not None:
            brain_seed.cancel()
        ended = registry.end_session(session.session_id, TerminationReason.ERROR)
        # FR-012/FR-030: a setup failure still ended a TRACKED session (start_session already ran
        # above) — its fleet-wide slot must be released exactly like any other ending path, not
        # just recorded locally.
        await reporter.report_ended(
            SessionEndReport(
                session_id=ended.session_id,
                reason=ended.termination_reason or TerminationReason.ERROR,
                subject=artifact.subject,
            )
        )
        await connection.disconnect()  # type: ignore[no-untyped-call]
        return

    # From here a newer session for the same caller tears this one down the way the lost-lease
    # path does. No await separates this from the REPLACED check before `run` below.
    session.teardown = task.cancel
    _end_as_error_on_fatal(task, registry, session.session_id, call_id)

    # T-18 (#202): how a media-down moment (the `closed` handler above, the offer route) reaches the
    # pipeline. Through the pipeline's head, so the frame meets the turn signal in order with the
    # caller's audio. Only the press is cut; the call is not ended (FR-012).
    # Only while a press is open (T-11, EC-016): a downed call with no press gets nothing queued.
    live_task = task
    turn_signal = getattr(stages, "turn_signal", None)

    async def _queue_press_cut() -> None:
        if turn_signal is None or not turn_signal.press_open:
            return
        await live_task.queue_frame(PressCutFrame())

    grace.press_cutter = _queue_press_cut

    # T-25 (#209, FR-041): tell the caller's client why this side ends the call, as an RTVI server
    # message sent on THIS call's own connection -- not a frame queued on a pipeline about to be
    # cancelled. Only while the media path is up: Pipecat's `send_app_message` QUEUES a message when
    # the data channel is not open, so a call in its grace window (path down, no hang-up) must be
    # skipped here, not left to the vendor. Exactly once per call. Nothing is logged: a log line
    # here could carry the subject or a network address (FR-064, FR-080). The kill switch never
    # reaches here -- it only refuses offers (Q24).
    call_ended_sent = False

    def _tell_client_call_ended(why: str) -> None:
        nonlocal call_ended_sent
        if call_ended_sent:
            return
        if not grace.connected_once or grace.down_at is not None:
            return  # path down (grace window) or never up: nothing to send on
        # Audit N1: `is_connected()` follows the peer connection now, which still reads connected
        # for a while after a path is lost. A path silent for the dead-path bound has no one
        # listening, also in the moment before the watcher's next poll declares it dead.
        silence = _sign_of_life_age(connection)
        if silence is not None and silence >= _SIGN_OF_LIFE_DEAD_AFTER_SECONDS:
            return
        try:
            if not connection.is_connected():
                return
            call_ended_sent = True
            connection.send_app_message(
                {
                    "label": "rtvi-ai",
                    "type": "server-message",
                    "data": {"type": "call_ended", "reason": why},
                }
            )
        except Exception:  # noqa: S110 -- a failed notice must never stop the call from ending
            pass

    session.tell_client = _tell_client_call_ended

    runner = PipelineRunner(name=f"voice-session-{call_id}", handle_sigint=False)

    # FR-017/TC-018: the connect greeting is a TTSSpeakFrame pushed straight onto the pipeline
    # task — the same mechanism `_end_at_duration_cap` uses for its notice — never through
    # `bridge`/the brain, so it plays even when the brain is completely unavailable.
    #
    # Queued when the peer connection reaches `connected`, not before the runner starts: queued
    # earlier it was synthesised and played out while ICE was still negotiating (dev 2026-08-20,
    # every session — TTS at 12:16:21.0, media connected at 12:16:24.5), so the caller never heard
    # it. `connected` is the first moment there is a media path to play into.
    # An empty greeting means SILENCE, not an empty utterance: the caller speaks first, so the
    # concierge has nothing to say yet. Guarded here rather than by removing the handler so the
    # setting stays live — configuring a phrase turns the greeting back on with no code change.
    media_connected = asyncio.Event()

    @connection.event_handler("connected")  # type: ignore[untyped-decorator]
    async def _on_connected(_: SmallWebRTCConnection) -> None:
        media_connected.set()
        # T-15 (FR-056, FR-043): the greeting belongs to the CALL, not to a media path. Read
        # whether this is the call's first `connected` BEFORE `grace.connected()` marks it, because
        # a replaced path's `connected` fires this handler again and must not greet a second time.
        restored = grace.connected_once
        # T-4 (FR-015): a `connected` after a restart is the restore; it clears the window.
        # T-5 (glossary restored): only if the path's data channel is open. Pipecat calls a path
        # "connected" while its channel is still opening; a call restored on that would be cleared
        # of its window with no sign of life behind it. A late-opening channel is restored by its
        # first sign of life instead (`_watch_signs_of_life`).
        grace.connected(restores=_data_channel_is_open(connection))
        # T-21 (FR-026/FR-028/FR-029): the path connected -- its route every time, and `up` unless a
        # replaced path is still waiting for its data channel (then a first sign of life restores it).
        media.route(connection)
        if grace.down_at is None:
            media.go_up(_stack_state(connection))
        if restored:
            # FR-043: Pipecat sends `bot-ready` only in reply to the client's `client-ready`, and a
            # restored path never sends one, so the service signals ready itself. First path: no
            # extra signal here -- the client's own `client-ready` still draws exactly one.
            # EC-011: nothing is spoken from here on a restore. Re-speaking an unheard reply (T-16)
            # is the gate tracker's: the grace window closing the gap (`PlaybackGaps.close_gap`)
            # reaches it through `listen_restored`, and it asks the realtime service to say it.
            # Best effort: a failure to signal must never break the restore itself (the window is
            # already cleared above). Logs the exception TYPE and call id only (FR-064, FR-080).
            try:
                await task.rtvi.set_bot_ready()
            except Exception as exc:
                logger.warning(
                    "voice session %s: could not re-signal ready on the restored path (%s)",
                    call_id,
                    type(exc).__name__,
                )
            return
        greeting = settings.voice_connect_greeting.strip()
        if greeting:
            await task.queue_frame(TTSSpeakFrame(text=greeting))

    reason = TerminationReason.CLIENT_CLOSED
    # The watchers live exactly as long as the pipeline runs and are cancelled in the same
    # `finally`. The cap watcher only exists when a cap is configured (none by default); the lease
    # keeper only when the artifact named a backend lease (`sid`) — without one there is nothing
    # to renew, exactly as there is nothing to release.
    cap_watcher: asyncio.Task[None] | None = None
    if session.max_session_seconds is not None:
        cap_watcher = asyncio.create_task(
            _end_at_duration_cap(
                registry, session.session_id, task, tell_client=_tell_client_call_ended
            )
        )
    lease_keeper: asyncio.Task[None] | None = None
    if artifact.session_id:
        lease_keeper = asyncio.create_task(
            _keep_lease_alive(
                reporter,
                registry,
                session.session_id,
                task,
                interval_seconds=settings.voice_lease_heartbeat_seconds,
            )
        )
    grace_watcher = asyncio.create_task(
        _end_at_grace_expiry(grace, registry, session.session_id, task)
    )

    # T-5 (#189): the sign-of-life watcher lives and dies with the pipeline, like the watchers above.
    sign_watcher = asyncio.create_task(_watch_signs_of_life(connection, grace, call_id, media))
    # Audit N5: the caller's inbound audio counters, logged while the pipeline runs.
    inbound_audio_logger = asyncio.create_task(_log_inbound_audio_periodically(connection, call_id))

    credential_watcher = asyncio.create_task(
        _end_at_credential_expiry(grace, binding, registry, session.session_id, task)
    )

    pipeline_task = task

    async def _end_for_connect_timeout() -> None:
        # Recorded first (`end_session` keeps the first reason), then the pipeline torn down, like
        # the lease keeper. A closed event no longer ends a call (T-4), so without this the timeout
        # would leave it running. The cause is neither CLIENT_CLOSED nor GRACE_EXPIRED (FR-035).
        # FR-059/FR-060: the one cause for a first path that never connected, counted from the FIRST
        # offer (the watcher is armed once; a restart never re-arms it).
        registry.end_session(session.session_id, TerminationReason.CONNECT_TIMEOUT)
        await pipeline_task.cancel()

    async def _end_for_restart_cap() -> None:
        # T-9 (FR-078): recorded first (`end_session` keeps the first reason, so the one report in
        # the `finally` names RESTART_CAP), then the pipeline torn down; the offer route answers
        # 410 only after this returns.
        registry.end_session(session.session_id, TerminationReason.RESTART_CAP)
        await pipeline_task.cancel()

    if call_binding is not None:
        call_binding.end_for_restart_cap = _end_for_restart_cap

    connect_watcher = asyncio.create_task(
        _end_if_never_connected(
            connection,
            media_connected,
            settings.voice_connect_timeout_seconds,
            call_id,
            on_timeout=_end_for_connect_timeout,
        )
    )
    try:
        # A close heard during setup means the caller is already gone: nothing to run. It ends
        # through the same `finally` as any hangup, so the lease is released now, not at expiry.
        # No await separates this check from `run` starting, so a close cannot slip between them.
        if peer_closed.is_set():
            logger.info("voice session %s: caller hung up during setup", call_id)
        elif session.termination_reason in (
            TerminationReason.REPLACED,
            TerminationReason.RESUMED_ELSEWHERE,
        ):
            # Replaced (or resumed elsewhere, T-13) while still in setup, before there was a
            # pipeline to tear down: never start one, and drop the peer ourselves since no pipeline
            # will.
            logger.info("voice session %s: replaced during setup", session.session_id)
            await connection.disconnect()  # type: ignore[no-untyped-call]
        else:
            # `pipeline` stays on the line so its shape outlives the cascade's removal.
            recorder.session_start(lease_id=artifact.session_id, pipeline="realtime")
            conversation_started = True
            await runner.run(task)
        if cap_watcher is not None and cap_watcher.done() and not cap_watcher.cancelled():
            # The cap fired and tore the pipeline down — that is a configured ending, not an
            # error, and must stay distinguishable from one (SC-007).
            reason = TerminationReason.DURATION_CAP
    except Exception:
        reason = TerminationReason.ERROR
        logger.exception("voice session %s ended with an error", call_id)
    finally:
        if call_binding is not None:
            # T-3 (FR-011): from here the call is gone, whatever the media stack still lists.
            call_binding.ended = True
        if cap_watcher is not None:
            cap_watcher.cancel()
        if lease_keeper is not None:
            lease_keeper.cancel()
        connect_watcher.cancel()
        grace_watcher.cancel()
        sign_watcher.cancel()
        inbound_audio_logger.cancel()
        audio_start = _inbound_audio_starts.get(connection)
        if audio_start is not None and audio_start.task is not None:
            audio_start.task.cancel()
        credential_watcher.cancel()
        for relisted in relisted_pc_ids:
            # Take back what the `closed` handler re-listed: the call is over, Pipecat will not.
            if isinstance(pcs_map, dict) and pcs_map.get(relisted) is connection:
                del pcs_map[relisted]
        if conversation_started:
            if observer is not None:
                observer.finish()
            if history_observer is not None:
                history_observer.finish()
            # The reason another path recorded first (a lost lease, a replacement) wins, as it
            # does for the report below.
            final_reason = session.termination_reason or reason
            recorder.session_end(
                reason=final_reason.value,
                media_connected=media_connected.is_set(),
                # A close heard is only a hang-up when the call ended as one: a grace expiry also
                # follows a close.
                caller_hung_up=peer_closed.is_set()
                and final_reason is TerminationReason.CLIENT_CLOSED,
                # T-22 (FR-032): accepted restart offers only (T-9 D-2) -- the binding's count,
                # which a refused 403/400/409/500 offer never moves. A call with no binding was
                # never replaced. A number, never an address or subject (FR-064, FR-080).
                restarts=call_binding.restarts if call_binding is not None else 0,
            )
        # INV-005's ONE rule, applied at every ending path in this module (see session.py::
        # VoiceSessionRegistry.end_session for why it is idempotent, not guarded ad hoc here):
        # call end_session unconditionally, with no try/except/suppress needed even if another
        # path (e.g. a racing drain during shutdown) already ended this same session.
        try:
            ended = registry.end_session(session.session_id, reason)
            # FR-012: report on EVERY ending path this function reaches — hangup (CLIENT_CLOSED),
            # error, the duration cap, a lost lease (LEASE_LOST, recorded by the lease keeper before
            # it tore the pipeline down) and a replacement (REPLACED, recorded the same way by the
            # caller's newer session) all fall through to this one `finally`. squoot_be
            # answers a release for a lease it no longer holds with success, so reporting a lost lease
            # is a harmless no-op on its side rather than a logged failure here. FR-014: the reporter
            # itself is idempotent per session id (capacity.py), so a racing drain that already
            # force-ended and reported this exact session (see `_drain_sessions`) makes this call a
            # cheap, safe no-op rather than a second release. `ended.termination_reason` (not the
            # local `reason`) is reported, so a session another path already ended is reported with
            # its ORIGINAL reason, never overwritten by this path's own view.
            await reporter.report_ended(
                SessionEndReport(
                    session_id=ended.session_id,
                    reason=ended.termination_reason or reason,
                    subject=artifact.subject,
                )
            )
            # After the capacity release, which the caller's next call is waiting on; only a session
            # that ran can have left anything open with the brain.
            # T-13 (D-8): a call that ended as resumed elsewhere shares its brain thread with the call
            # that continues it, so telling the brain "the call is over" would release the holds the
            # continuing call is using. That thread belongs to the new call now.
            if conversation_started and ended.termination_reason is not (
                TerminationReason.RESUMED_ELSEWHERE
            ):
                # The conversation the line is on now: the line may have moved since it started.
                await _end_brain_session(bridge, conversation.id, binding)
        finally:
            # After the release and the brain's end, which the caller's next call may be waiting
            # on: the call's last messages, and its title, go out within a bound (EC-004: never
            # raises). A `finally` of its own, so a cancel during the release cannot skip it and
            # leave what is queued unsent, its worker waiting forever.
            if history is not None:
                await history.aclose(timeout_seconds=_HISTORY_FLUSH_SECONDS)
        # Audit N5: last, so a diagnostic never delays the release or the brain's end.
        await _log_inbound_audio(connection, call_id, "session end")


async def _seed_brain_thread(
    bridge: BrainBridge,
    brain_session_id: str,
    messages: Sequence[HistoryMessage],
    credential: VoiceCredentialBinding,
) -> None:
    """Give the call's brain thread a continued conversation's earlier messages (FR-020). Never
    raises: a brain that could not be seeded still answers, without them; the realtime model still
    has them. Logs no text."""
    try:
        await bridge.seed_thread(brain_session_id, messages, bearer_token=credential.bearer_token())
    except Exception as exc:  # noqa: BLE001 -- the call goes ahead either way
        logger.warning("continued conversation: brain thread not seeded (%s)", type(exc).__name__)


_HISTORY_FLUSH_SECONDS = 10.0
"""How long a call's end waits for its history to go out: its queued messages and the title being
asked for (`concierge-chat-history` SC-001 shows the title within 10 seconds of closing)."""


def _call_history(
    client: HistoryClient | None,
    artifact: VoicePermissionArtifact,
    call_binding: _CallBinding | None,
    bridge: BrainBridge,
    credential: VoiceCredentialBinding,
) -> ConversationHistory | None:
    """The call's history writer, or ``None`` when nothing is to be recorded.

    INV-003: only with history switched on (read per call, like every other voice setting). INV-005:
    a record names the call's voice lease and the client it was granted to (the verified ``sub``),
    which squoot_be checks against each other while the lease lives, so a call without a lease is
    recorded for no one. The title is the brain's (INV-001), asked for with the
    call's own credential, refreshed as the call goes on.
    """
    if client is None or not get_settings().history_enabled or not artifact.session_id:
        return None

    async def _title(client_words: str, reply: str) -> str | None:
        return await bridge.title(client_words, reply, bearer_token=credential.bearer_token())

    history = ConversationHistory(
        client,
        session_id=artifact.session_id,
        # squoot_be keeps no lease after it ends, so a record names the client too (INV-005).
        user_id=artifact.subject,
        start=call_binding.history_start if call_binding is not None else None,
        titler=_title,
    )
    if call_binding is not None and call_binding.remembered is not None:
        call_binding.remembered.history = history
    return history


def _end_as_error_on_fatal(
    task: Any, registry: VoiceSessionRegistry, session_id: str, call_id: str
) -> None:
    """Record a call that a fatal pipeline error ends as ``error`` (audit N2).

    On a fatal ``ErrorFrame`` (the realtime vendor giving up pushes one) Pipecat cancels the
    pipeline itself and ``run`` returns normally, so without this the call fell through to
    ``client_closed`` and, once the path closed behind the cancel, ``caller_hung_up``. Recorded
    here, before Pipecat's cancel; ``end_session`` keeps the first reason, so a call another path
    already ended keeps its own. A non-fatal error ends nothing. Logs the call id only.

    A pipeline task without Pipecat's events (a test double) gets no handler.
    """
    register = getattr(task, "event_handler", None)
    if register is None:
        return

    @register("on_pipeline_error")  # type: ignore[untyped-decorator]
    async def _on_pipeline_error(_worker: Any, frame: Any) -> None:
        if getattr(frame, "fatal", False):
            logger.warning("voice session %s: a fatal pipeline error ends the call", call_id)
            registry.end_session(session_id, TerminationReason.ERROR)


def _tell_context_restored(task: Any, restored: bool, call_id: str) -> None:
    """Arrange for the client to be told, once, whether its lost call's conversation was carried
    (T-12, FR-037). Sent on the client's RTVI ``client-ready`` -- the moment Pipecat's own handler
    answers with ``bot-ready`` and this handler is registered after it -- on THIS call's own
    connection. Best effort: a failed send never breaks the call; only the exception type and the
    call id are logged (FR-064, FR-080)."""
    told = False

    @task.rtvi.event_handler("on_client_ready")  # type: ignore[untyped-decorator]
    async def _on_client_ready(_: Any) -> None:
        nonlocal told
        if told:
            return
        told = True
        try:
            await task.rtvi.send_server_message({"type": "context_restored", "restored": restored})
        except Exception as exc:
            logger.warning(
                "voice session %s: could not tell the client about the carried context (%s)",
                call_id,
                type(exc).__name__,
            )


async def _end_brain_session(
    bridge: BrainBridge, session_id: str, credential: VoiceCredentialBinding
) -> None:
    """Tell the brain this call is over, so a booking hold its gate still waits on is released.

    ``session_id`` is the brain's id for the call (the pipeline's, not the registry's), and the
    bearer is the one every turn of the call presented: the brain derives whose thread it is from
    that, never from anything the call said. Never raises — teardown must not fail for a courtesy,
    and a hold that is not released still lapses on its own.
    """
    try:
        bearer_token = credential.bearer_token()
    except CredentialExpired:
        logger.info("voice session %s: credential expired; open holds will lapse", session_id)
        return
    try:
        await bridge.end_session(session_id, bearer_token=bearer_token)
    except Exception:
        logger.warning(
            "voice session %s: could not tell the brain the call ended", session_id, exc_info=True
        )
        return
    logger.info("voice session %s: told the brain the call ended", session_id)


async def _release_refused_lease(
    reporter: CapacityReporter, artifact: VoicePermissionArtifact
) -> None:
    """Release the lease ``squoot_be`` granted for an offer this process refused before any
    session started.

    The backend reserves the caller's slot when it mints the artifact, and only this process can
    hand it back. Left alone, a refusal (kill switch, drain, capacity, no SDP answer) holds the
    caller's one slot (``VOICE_MAX_PER_CALLER=1``) until the lease expires, and every retry reads
    "Voice is busy". Only the lease id the backend signed into the artifact is released — there is
    nothing to release without one.
    """
    if not artifact.session_id:
        return
    await reporter.report_ended(
        SessionEndReport(
            session_id=artifact.session_id,
            reason=TerminationReason.REFUSED,
            subject=artifact.subject,
        )
    )


async def _end_if_never_connected(
    connection: SmallWebRTCConnection,
    connected: asyncio.Event,
    timeout_seconds: float,
    call_id: str | None = None,
    *,
    on_timeout: Callable[[], Awaitable[None]] | None = None,
) -> None:
    """End a session whose media path never arrives (``voice_connect_timeout_seconds``).

    A caller whose packets never reach this process cannot be heard hanging up, so nothing else
    ends the session until Pipecat's own 60s connect timeout — and until then it holds the
    caller's only lease, so every retry reads "Voice is busy" (dev, 2026-09-30 17:27).
    ``on_timeout`` ends the session (records its cause first, then cancels the pipeline):
    a ``closed`` event no longer ends a call (T-4), so disconnecting alone would leave it running.
    The disconnect then drops the peer itself.
    """
    try:
        await asyncio.wait_for(connected.wait(), timeout_seconds)
    except TimeoutError:
        logger.warning(
            "voice session %s: no media path after %.0fs — ending it",
            call_id or connection.pc_id,
            timeout_seconds,
        )
        if on_timeout is not None:
            await on_timeout()
        await connection.disconnect()  # type: ignore[no-untyped-call]


async def _end_at_grace_expiry(
    grace: _GraceWindow, registry: VoiceSessionRegistry, session_id: str, task: Any
) -> None:
    """End the call once its media path has been down past the grace window's deadline (FR-013).

    Waits on the window's deadline, which moves: a later accepted restart offer can push it (FR-048)
    and a restore removes it (FR-015). Recorded as :attr:`TerminationReason.GRACE_EXPIRED` FIRST --
    ``end_session`` keeps the first reason, so the ``finally`` in :func:`_run_voice_session` reports
    this one, once -- and then the pipeline is torn down, exactly as :func:`_keep_lease_alive` does
    for a lost lease. Measured on ``time.monotonic`` and the loop's own timers only.

    Cancelled by the caller when the pipeline stops; that ``CancelledError`` is the normal path.
    """
    while True:
        # Cleared BEFORE the deadline is read, with no await between them: a change after the read
        # leaves the event set, so the wait below returns at once instead of missing it.
        grace.changed.clear()
        deadline = grace.deadline
        if deadline is None:
            await grace.changed.wait()
            continue
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(grace.changed.wait(), remaining)
    logger.info(
        "voice session %s: media path not restored within the grace window — ending (%s)",
        session_id,
        grace.expiry_reason.value,
    )
    # FR-061: a no-sid call has no window and is recorded as media lost, still first.
    registry.end_session(session_id, grace.expiry_reason)
    await task.cancel()


_SIGN_OF_LIFE_DEAD_AFTER_SECONDS = 3.0
"""FR-034: a path with a sign of life and then none for this long is declared dead (NFR-003: the
watcher polls well inside the 5 s bound, so the declaration lands within ~3.25 s).

Kept at 3 s after audit N1. The declaration no longer stops audio or client messages (the path
stays connected while its peer connection is, :func:`_connected_while_the_peer_is`); it only starts
the grace window and its playback gap, which run from the last sign of life either way. 6-8 s
would break NFR-003's 5 s bound and leave a real 3-8 s outage out of what was heard."""

_SIGN_OF_LIFE_POLL_SECONDS = 0.25


def _sign_of_life_stamp(connection: Any) -> float | None:
    """When the client's data-channel ``ping`` last arrived, on ``time.time`` (Pipecat stamps it
    there, not on the monotonic clock), or None if this path never had one.

    Reads a vendor-private attribute that Pipecat resets to None whenever it replaces the path
    (``_initialize``). Tolerates its absence: test doubles have none, and then nothing is ever
    declared dead."""
    stamp = getattr(connection, "_last_received_time", None)
    return float(stamp) if isinstance(stamp, int | float) else None


def _sign_of_life_age(connection: Any) -> float | None:
    """Seconds since the client's last ``ping`` (T-14), or None if this path never had one.

    An age, not a time: the stamp is on ``time.time`` while the grace window and the playback
    trackers run on ``time.monotonic``, and the two clocks are never compared."""
    stamp = _sign_of_life_stamp(connection)
    return None if stamp is None else max(0.0, time.time() - stamp)


def _data_channel_is_open(connection: Any) -> bool:
    """Whether the path's data channel is open. A connection object with no such attribute at all
    (a test double) counts as open, so the T-4 behaviour is unchanged for it; a real Pipecat
    connection has the attribute, None until the channel arrives."""
    if not hasattr(connection, "_data_channel"):
        return True
    channel = connection._data_channel
    return channel is not None and getattr(channel, "readyState", None) == "open"


_INBOUND_AUDIO_STATS_EVERY_SECONDS = 30.0
"""Audit N5: how often a running call logs the caller's inbound audio counters."""

_INBOUND_AUDIO_STATS_TIMEOUT_SECONDS = 1.0
"""Audit N5: the most one stats read may take; aiortc's only copies counters, so far less."""

_INBOUND_AUDIO_BASELINE_POLL_SECONDS = 0.05
"""Audit N5: how often a path's first read of the caller's audio checks whether a packet has been
counted since (Opus sends one every 20 ms)."""

_INBOUND_AUDIO_BASELINE_POLLS = 100
"""Audit N5: the most checks one first read makes (5 s). A path with no packet by then logs its
counters raw, with ``startup_lost=n/a``."""


@dataclass
class _InboundAudioStart:
    """Where one path's caller inbound audio counters stood once its audio began to be read (audit
    N5): the zero its loss is counted from.

    Pipecat's audio track turns aiortc's receiver off when the track is made and on at its first
    read, and aiortc drops what arrives while it is off before counting it. The first packet counted
    after that read jumps the sequence, so every packet dropped reads as lost: 37-54 per call on a
    local loopback with no real gap, before any press. The counters as they stand after that packet
    hold the jump, and the log reports it once, as ``startup_lost``.
    """

    pc: Any
    received: int | None = None
    lost: int | None = None
    task: asyncio.Task[None] | None = None


_inbound_audio_starts: weakref.WeakKeyDictionary[Any, _InboundAudioStart] = (
    weakref.WeakKeyDictionary()
)
"""Each call's current :class:`_InboundAudioStart`, keyed by its connection."""


async def _inbound_audio_counts(pc: Any) -> tuple[int, int, int, int]:
    """``(received, lost, jitter, streams)`` over the caller's inbound audio streams on ``pc``."""
    report = await asyncio.wait_for(pc.getStats(), _INBOUND_AUDIO_STATS_TIMEOUT_SECONDS)
    streams = [
        stats
        for stats in report.values()
        if getattr(stats, "type", None) == "inbound-rtp" and getattr(stats, "kind", None) == "audio"
    ]
    return (
        sum(int(stats.packetsReceived) for stats in streams),
        sum(int(stats.packetsLost) for stats in streams),
        max((int(stats.jitter) for stats in streams), default=0),
        len(streams),
    )


async def _take_inbound_audio_start(start: _InboundAudioStart) -> None:
    """Fill ``start`` with its path's counters once a packet has been counted since its audio began
    to be read (audit N5). Gives up quietly: the log then shows the path's counters raw."""
    with contextlib.suppress(Exception):
        received_at_read = (await _inbound_audio_counts(start.pc))[0]
        for _ in range(_INBOUND_AUDIO_BASELINE_POLLS):
            await asyncio.sleep(_INBOUND_AUDIO_BASELINE_POLL_SECONDS)
            received, lost, _, _ = await _inbound_audio_counts(start.pc)
            if received > received_at_read:
                start.received, start.lost = received, lost
                return


def _count_inbound_audio_from_its_first_read(connection: SmallWebRTCConnection) -> None:
    """Count each path's caller audio loss from the first read of its audio (audit N5).

    Wraps ``audio_input_track`` so that the first ``recv`` on the track it makes for a path (a
    restart's new peer connection gets a new track) starts :func:`_take_inbound_audio_start`; that
    read, and every later one, is Pipecat's own.

    A connection without Pipecat's ``audio_input_track`` (a test double) is left as it is.
    """
    if not hasattr(connection, "audio_input_track"):
        return
    pipecat_audio_input_track: Callable[[], Any] = connection.audio_input_track

    def _audio_input_track() -> Any:
        track = pipecat_audio_input_track()
        if track is None or "recv" in vars(track):
            return track
        pc = connection.pc

        async def _first_recv() -> Any:
            del track.recv
            current = _inbound_audio_starts.get(connection)
            if current is None or current.pc is not pc:
                if current is not None and current.task is not None:
                    current.task.cancel()
                start = _InboundAudioStart(pc=pc)
                start.task = asyncio.create_task(_take_inbound_audio_start(start))
                _inbound_audio_starts[connection] = start
            return await track.recv()

        track.recv = _first_recv
        return track

    connection.audio_input_track = _audio_input_track  # type: ignore[method-assign]


async def _log_inbound_audio(connection: Any, call_id: str, when: str) -> None:
    """Log the caller's inbound audio RTP counters on the call's current path (audit N5).

    Tells the phone's uplink losing audio apart from the service losing it: aiortc counts, per
    received stream since the path was built, ``packetsReceived``, ``packetsLost`` (expected minus
    received, so duplicates can make it negative) and ``jitter`` in RTP timestamp units (Opus'
    clock is 48 kHz: divide by 48 for ms). Received and lost are counted from the path's
    :class:`_InboundAudioStart`, and the startup jump is logged as ``startup_lost``; before that
    start is known they are the raw counts, with ``startup_lost=n/a``. A restart builds a new peer
    connection, and the counters start again with it. ``getStats`` copies counters and does no I/O,
    and works on a closed peer connection; it is bounded by a timeout all the same. Numbers and the
    call id only, never an address or an SSRC (FR-064, FR-080). Any failure is logged by type and
    swallowed: a stats read never affects the call.
    """
    try:
        pc = getattr(connection, "pc", None)
        if pc is None:
            return
        received, lost, jitter, streams = await _inbound_audio_counts(pc)
    except Exception as exc:
        logger.warning(
            "voice session %s: caller inbound audio (%s) unavailable (%s)",
            call_id,
            when,
            type(exc).__name__,
        )
        return
    startup_lost = "n/a"
    start = _inbound_audio_starts.get(connection)
    if (
        start is not None
        and start.pc is pc
        and start.received is not None
        and start.lost is not None
    ):
        received, lost = received - start.received, lost - start.lost
        startup_lost = str(start.lost)
    expected = received + lost
    logger.info(
        "voice session %s: caller inbound audio (%s): packets_received=%d packets_lost=%d "
        "loss_pct=%.1f jitter_rtp_units=%d streams=%d startup_lost=%s",
        call_id,
        when,
        received,
        lost,
        100.0 * lost / expected if expected > 0 else 0.0,
        jitter,
        streams,
        startup_lost,
    )


async def _log_inbound_audio_periodically(connection: Any, call_id: str) -> None:
    """Log the caller's inbound audio counters every 30 s while the call runs (audit N5), so a
    path a restart replaces still left its counters in the log."""
    while True:
        await asyncio.sleep(_INBOUND_AUDIO_STATS_EVERY_SECONDS)
        await _log_inbound_audio(connection, call_id, "in call")


async def _watch_signs_of_life(
    connection: Any, grace: _GraceWindow, call_id: str, media: _MediaFlow | None = None
) -> None:
    """Declare a silent path dead and restore a revived one (T-5, FR-034/FR-067/FR-079).

    Pipecat takes 20-36 s to report a lost path closed. The client's data-channel ``ping`` is a sign
    of life Pipecat already stamps, so this polls that stamp: once the call has connected, a path
    that has had a sign of life and then none for 3 s is declared dead -- a media-down moment, so the
    grace window starts then. A path that never had one is never declared dead (the close event
    still starts its window, FR-067). A fresh sign of life while a window runs (a new stamp, not the
    one the window began under) restores the path: window cleared, no restart offer, no renegotiate,
    and the next media-down moment is set afresh (glossary media-down). Neither state is ever
    started by a refused restart offer: those never reach the window at all.

    Logs name the call by its starting ``call_id`` only (FR-064, FR-080): no address, no subject.
    """
    window_stamp: float | None = None
    window_seen = False
    while True:
        await asyncio.sleep(_SIGN_OF_LIFE_POLL_SECONDS)
        stamp = _sign_of_life_stamp(connection)
        silence = None if stamp is None else time.time() - stamp
        if grace.down_at is None:
            window_seen = False
            if (
                grace.connected_once
                and silence is not None
                and (silence >= _SIGN_OF_LIFE_DEAD_AFTER_SECONDS)
            ):
                dead_at = time.monotonic()
                grace.path_dead(dead_at)
                if media is not None:
                    media.go_down(_stack_state(connection), now=dead_at, silence=silence)
                window_seen, window_stamp = True, stamp
                logger.info(
                    "voice session %s: media path declared dead — no sign of life for %.0f s",
                    call_id,
                    _SIGN_OF_LIFE_DEAD_AFTER_SECONDS,
                )
            continue
        if not window_seen:
            # A window something else started (a close, an accepted restart): remember the stamp
            # it began under, so only a sign of life arriving AFTER it counts as a restore.
            window_seen, window_stamp = True, stamp
        elif (
            stamp is not None
            and stamp != window_stamp
            and silence is not None
            and silence < _SIGN_OF_LIFE_DEAD_AFTER_SECONDS
        ):
            grace.restore()
            if media is not None:
                # The restore is the moment the sign of life ARRIVED, not the poll that noticed it.
                media.go_up(_stack_state(connection), at=time.monotonic() - silence)
            window_seen = False
            logger.info("voice session %s: media path restored — sign of life resumed", call_id)


async def _end_at_credential_expiry(
    grace: _GraceWindow,
    credential: VoiceCredentialBinding,
    registry: VoiceSessionRegistry,
    session_id: str,
    task: Any,
) -> None:
    """End a call in its grace window the moment its brain credential expires (T-11, EC-016).

    Only while the media path is down (``grace.down_at`` set): nobody is listening, so nothing is
    spoken -- the only thing ever queued on the pipeline afterwards is the cancel. A path that is up
    keeps FR-011's behaviour (turns fail closed), which this does not change. Waits on the credential's
    CURRENT expiry, which moves when a restart adopts a new credential (``credential_adopted``) and
    on the window opening or closing. Recorded as CREDENTIAL_EXPIRED FIRST, then the pipeline torn
    down, exactly like :func:`_end_at_grace_expiry`; ``end_session`` keeps the first reason, so the
    one report names it. Measured on ``time.monotonic`` (the binding's clock) and loop timers only.
    Logs the session id only: no address, no subject (FR-064, FR-080).
    """
    while True:
        grace.credential_changed.clear()
        # A stand-in expiry (the credential carried none of its own) never ends a downed call: it is
        # a fail-closed bound on turns, not a statement that the credential died.
        if grace.down_at is None or not credential.expiry_is_own:
            await grace.credential_changed.wait()
            continue
        remaining = credential.expires_at - time.monotonic()
        if remaining <= 0:
            break
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(grace.credential_changed.wait(), remaining)
    logger.info("voice session %s: credential expired while the media path was down", session_id)
    registry.end_session(session_id, TerminationReason.CREDENTIAL_EXPIRED)
    await task.cancel()


def _candidate_types(sdp: str) -> dict[str, int]:
    """Count the ICE candidate types in an SDP (host/srflx/prflx/relay).

    Types only, never addresses: a caller's own addresses are personal data, and the types alone
    answer the question that matters — whether the answer offered anything reachable off-network.
    """
    counts: dict[str, int] = {}
    for line in sdp.splitlines():
        kind = _candidate_type(line)
        if kind is not None:
            counts[kind] = counts.get(kind, 0) + 1
    return counts


def _candidate_type(line: str) -> str | None:
    """The ICE candidate type an SDP line carries, or ``None`` when it is not a candidate line."""
    parts = line.split()
    if parts and parts[0].startswith("a=candidate:") and "typ" in parts[:-1]:
        return parts[parts.index("typ") + 1]
    return None


def _withhold_host_candidates(sdp: str) -> tuple[str, int]:
    """Drop the ``host`` candidates from an answer that also has a public (srflx/relay) one.

    Returns the SDP to send and how many candidates were withheld. Every other line goes back byte
    for byte, line endings included. An answer with no public candidate is returned untouched:
    there (local dev, no STUN) the host candidates are the only way in.
    """
    lines = sdp.splitlines(keepends=True)
    kinds = [_candidate_type(line) for line in lines]
    if "srflx" not in kinds and "relay" not in kinds:
        return sdp, 0
    kept = [line for line, kind in zip(lines, kinds, strict=True) if kind != "host"]
    return "".join(kept), len(lines) - len(kept)


async def _end_at_duration_cap(
    registry: VoiceSessionRegistry,
    session_id: str,
    task: Any,
    *,
    poll_seconds: float | None = None,
    tell_client: Callable[[str], None] | None = None,
) -> None:
    """End the session once it reaches its duration cap (FR-014), with notice (FR-011's spirit).

    Polls :meth:`VoiceSessionRegistry.check_expiry` — the hook ``session.py`` documents for exactly
    this — rather than sleeping for the whole cap up front, so a session that ends normally does
    not leave a long-lived timer behind, and a cap change on a *new* session is picked up without
    a redeploy (FR-015).

    Cancelled by the caller the moment the pipeline stops on its own; the ``CancelledError`` that
    raises here is the normal path, not a failure.
    """
    # Read the module constant at call time rather than binding it as a default, so the interval
    # stays overridable (tests squeeze it to near-zero to exercise the cap without a real wait).
    interval = _CAP_POLL_SECONDS if poll_seconds is None else poll_seconds
    while True:
        await asyncio.sleep(interval)
        try:
            if not registry.check_expiry(session_id):
                continue
        except KeyError:  # already ended by another path
            return
        logger.info("voice session %s reached its duration cap — ending", session_id)
        # Speak the notice before tearing down, so the cap is not a silent hangup (FR-014).
        with contextlib.suppress(Exception):
            await task.queue_frame(TTSSpeakFrame(text=_DURATION_CAP_NOTICE))
        # T-25 (FR-041): tell the client why, BEFORE the cancel closes the path. `tell_client` sends
        # nothing while the path is down (grace window): the call still ends as DURATION_CAP.
        if tell_client is not None:
            tell_client(TerminationReason.DURATION_CAP.value)
        await task.cancel()
        return


async def _keep_lease_alive(
    reporter: CapacityReporter,
    registry: VoiceSessionRegistry,
    session_id: str,
    task: Any,
    *,
    interval_seconds: float,
) -> None:
    """Renew the session's ``squoot_be`` admission lease every ``interval_seconds`` while it runs.

    The lease is granted with a TTL (960s in dev) when the permission artifact is minted. Left
    alone it lapses under a session the app is still holding open — the fleet stops counting a
    live call and can admit past its maximum — which is the only reason a duration cap ever
    existed. Renewing it here is what lets the cap be off.

    Three outcomes (:class:`~concierge.transport.capacity.HeartbeatOutcome`):

    - renewed: sleep and go again.
    - failed (5xx, timeout, refused connection): logged by the reporter; the session keeps running
      and the next tick retries. A heartbeat failure is never a reason to end a live call — the
      interval sits well below the TTL precisely so a failed tick or two is survivable.
    - lease lost (404): the backend no longer holds a slot for this session and will not re-create
      one (it may already be someone else's), so the session must end. It is recorded as
      :attr:`TerminationReason.LEASE_LOST` FIRST — ``end_session`` keeps the first reason, so the
      ``finally`` in :func:`_run_voice_session` reports this one rather than calling it a hangup —
      and then the pipeline is torn down. Silently: unlike the duration cap there is nothing the
      caller did or can do, and the app (which may not even be on the voice screen) sees the
      disconnect and decides what to show.

    Returns quietly once the session has been ended by any other path (the shutdown drain
    force-ends sessions whose tasks it leaves running). Cancelled by the caller when the pipeline
    stops; that ``CancelledError`` is the normal path.
    """
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            registry.get_session(session_id)
        except KeyError:  # already ended by another path
            return
        outcome = await reporter.report_heartbeat(session_id)
        if outcome is not HeartbeatOutcome.LEASE_LOST:
            continue
        logger.warning(
            "voice session %s: squoot_be no longer holds its lease (heartbeat 404) — ending",
            session_id,
        )
        registry.end_session(session_id, TerminationReason.LEASE_LOST)
        await task.cancel()
        return


async def _end_replaced_sessions(
    registry: VoiceSessionRegistry, session_id: str, subject: str
) -> None:
    """End the caller's other live sessions on this task now that ``session_id`` has started.

    Newest line wins: ``squoot_be`` evicted the caller's older lease when it admitted this one, so
    one person never holds two live vendor sessions. On this task that takes effect at once; a
    session on another task finds out from its next heartbeat's 404 (:func:`_keep_lease_alive`).
    This applies ``squoot_be``'s decision rather than making one — the subject is only compared,
    and it is the one the verified artifact carries.

    Like the lost-lease path, :attr:`TerminationReason.REPLACED` is recorded FIRST — ``end_session``
    keeps the first reason, so the older session's own ``finally`` reports it, once, rather than
    calling it a hangup — and then its pipeline is torn down. One still in setup has no pipeline
    yet; :func:`_run_voice_session` checks for the ending before starting one. A re-offer on a live
    connection never gets here: Pipecat renegotiates that connection without a new session.

    Never raises: a teardown that fails is logged, and must not take the caller's new line with it.
    """
    for older in registry.other_live_sessions(subject, excluding=session_id):
        logger.info(
            "voice session %s: replaced by the same caller's newer session %s — ending",
            older.session_id,
            session_id,
        )
        registry.end_session(older.session_id, TerminationReason.REPLACED)
        # T-25 (FR-041): the OLDER call's client is told; the newer line gets nothing. Before the
        # teardown below closes its path.
        if older.tell_client is not None:
            older.tell_client(TerminationReason.REPLACED.value)
        if older.teardown is None:
            continue
        try:
            await older.teardown()
        except Exception:
            logger.exception(
                "voice session %s: tearing down the replaced session failed", older.session_id
            )


async def _end_resumed_elsewhere(
    registry: VoiceSessionRegistry, named_sid: str, subject: str
) -> None:
    """End the lost call ``named_sid`` because a first offer of the same verified ``subject`` named
    it (T-13, FR-038, FR-068).

    :attr:`TerminationReason.RESUMED_ELSEWHERE` is recorded FIRST -- ``end_session`` keeps the first
    reason (INV-005), so the call's own ``finally`` reports it once, and a newer line's REPLACED or
    a heartbeat 404's LEASE_LOST arriving after cannot overwrite it; when one of those got there
    first, this records nothing more (the call is no longer live). Then its pipeline is torn down.
    A call still in setup has no pipeline; :func:`_run_voice_session` checks for the ending before
    starting one. Another subject's call is never touched, whatever the caller named. Only the
    session id is logged (FR-064, FR-080). Never raises.
    """
    try:
        lost = registry.get_session(named_sid)
    except KeyError:  # already ended by another path (or never held here)
        return
    if lost.subject != subject:
        return
    registry.end_session(named_sid, TerminationReason.RESUMED_ELSEWHERE)
    logger.info("voice session %s: resumed in a newer call — ending", named_sid)
    if lost.teardown is None:
        return
    try:
        await lost.teardown()
    except Exception:
        logger.exception("voice session %s: tearing down the resumed call failed", named_sid)


async def _drain_sessions(
    registry: VoiceSessionRegistry,
    session_tasks: set[asyncio.Task[None]],
    *,
    timeout_seconds: float,
    capacity_reporter: CapacityReporter | None = None,
) -> int:
    """Graceful shutdown drain (FR-025/FR-026/FR-027, TC-027..TC-031).

    Returns how many sessions OUTLASTED the bound — ``0`` when the drain completed cleanly. The
    caller needs that number: those sessions' tasks are still running and still hold the
    process-scoped resources :func:`lifespan` closes next, so closing underneath them turns a
    graceful drain into a use-after-close (see :func:`lifespan`'s ``finally``). It cannot be
    recovered from the registry afterwards — every one of them has been force-ended by the time
    this returns, so ``active_session_count()`` reads 0 either way.

    Called from :func:`lifespan`'s ``finally`` AFTER :meth:`VoiceSessionRegistry.begin_drain` has
    already stopped admission (so no new entry can join ``session_tasks`` while this runs — the
    offer endpoint and ``_run_voice_session`` both refuse once ``registry.draining`` is true).

    Deliberately does NOT cancel any in-progress session's task (TC-028: they must keep handling
    turns undisturbed) — it only *waits* on the SAME ``_SESSION_TASKS`` set the module already
    maintains for the weak-reference problem, rather than building a second per-session registry
    of waiters (the sub-issue explicitly calls this out as the preferred shape over new
    futures/events per session). Each session's own ``finally`` in ``_run_voice_session`` still
    calls ``end_session`` with its own real reason (CLIENT_CLOSED/DURATION_CAP/LEASE_LOST/ERROR)
    exactly as before; this function never overwrites that.

    With no duration cap (the default) a session the app holds open never ends on its own, so a
    drain normally runs to its full bound and then force-ends whatever is still live.

    Bounded wait (FR-026, TC-029/TC-030): ``asyncio.wait`` with ``timeout_seconds`` always returns,
    whether every task finished first (TC-029) or the bound elapsed first (TC-030) — there is no
    unbounded ``await`` anywhere in this function, so shutdown always terminates. A session still
    live once the bound elapses is force-ended here with :attr:`TerminationReason.SHUTDOWN`
    (never CLIENT_CLOSED — TC-031); ``end_session`` is idempotent (INV-005), so if that same
    session finishes on its own a moment later its own ``finally`` calling ``end_session`` again is
    a harmless no-op that does NOT overwrite the SHUTDOWN reason already recorded. Its task is left
    running, not cancelled — the process is about to exit either way, and TC-028's "not cancelled"
    guarantee holds for the whole drain, including its final moment.

    ``capacity_reporter`` (voice-concurrency-control #24, FR-012): a session force-ended here is
    reported IMMEDIATELY, in this loop — not left for its own still-running ``_run_voice_session``
    task to report later via its ``finally``, since that task is deliberately left running (not
    awaited, not cancelled) and the process may exit before it ever gets there. Reporting here
    guarantees the shutdown ending path releases capacity even if the process terminates right
    after this function returns. The reporter is idempotent per session id (capacity.py), so if
    that same task's own ``finally`` also reports a moment later, it is a safe, cheap no-op.
    """
    pending = {task for task in session_tasks if not task.done()}
    if not pending:
        return 0
    logger.info("draining %d in-flight voice session(s) on shutdown", len(pending))
    _done, still_pending = await asyncio.wait(pending, timeout=timeout_seconds)
    if not still_pending:
        return 0
    logger.warning(
        "%d voice session(s) outlasted the %.1fs shutdown drain bound — ending them now",
        len(still_pending),
        timeout_seconds,
    )
    reporter: CapacityReporter = capacity_reporter or NullCapacityReporter()
    for session_id in list(registry.active_session_ids()):
        # INV-005: idempotent — a session that finishes on its own between the wait above and this
        # loop is already gone from `active_session_ids()` (or, in the same race, `end_session`
        # below is a safe no-op that keeps that session's own real reason).
        # T-25 (FR-041): tell the client the instance is draining, before the session is ended. Its
        # task is still left running, never cancelled (TC-028/TC-030): this only sends a message.
        with contextlib.suppress(KeyError):
            tell = registry.get_session(session_id).tell_client
            if tell is not None:
                tell("drain")
        ended = registry.end_session(session_id, TerminationReason.SHUTDOWN)
        # FR-012/FR-027: report the shutdown ending immediately (see docstring above for why this
        # cannot wait for the still-running task's own `finally`).
        await reporter.report_ended(
            SessionEndReport(
                session_id=ended.session_id,
                reason=ended.termination_reason or TerminationReason.SHUTDOWN,
            )
        )
    return len(still_pending)


class TextOnlyServiceMisconfigured(RuntimeError):
    """A production-like voice service running only the text channel has nowhere to send a turn."""


def refuse_a_text_only_service_without_its_locations(settings: Settings) -> None:
    """Refuse to start a production-like voice service with voice off and the text channel on
    when the text channel cannot work (brain-voice-warm-path FR-019, A11).

    That is how this service runs once no app build dials its voice line: typing is all it serves.
    Every typed message streams ``/v1/chat`` from the brain (``CONCIERGE_BRAIN_BASE_URL``) and is
    first checked against squoot_be's ``GET /v1/auth/me`` (``history_backend_url``). Missing
    either, the service used to start, log one warning and refuse every message. For a deployment
    whose only job is the text channel, refusing to start is the fail-fast reading of P7.

    Here, not in ``Settings``' validator: the API process shares those settings, with the text
    channel on by default, and must keep starting without a brain URL it never uses. The voice
    settings (the realtime key, the permission secret) are not asked for: voice is off. Dev and
    test start as before (EC-013).
    """
    if not (
        settings.is_production_like and not settings.voice_enabled and settings.text_channel_enabled
    ):
        return
    missing = [
        name
        for name, value in (
            ("CONCIERGE_BRAIN_BASE_URL", settings.brain_base_url),
            (
                "CONCIERGE_VOICE_CAPACITY_RELEASE_URL (or CONCIERGE_BACKEND_BASE_URL)",
                settings.history_backend_url,
            ),
        )
        if not value
    ]
    if missing:
        raise TextOnlyServiceMisconfigured(
            f"refusing to start with env={settings.env!r}, voice off and the text channel on: "
            f"missing {', '.join(missing)} — every typed message would be refused"
        )


async def _emit_capacity_periodically(
    registry: VoiceSessionRegistry, *, interval_seconds: float
) -> None:
    """Republish the capacity snapshot on a timer (#19, FR-021, TC-023).

    A steady plateau of sessions produces no start/end transition at all, so without this a
    scaling system cannot tell "busy and stable" from "the emitter died" — the gap this coroutine
    closes. ONE task for the whole process (started once in :func:`lifespan`, never per session,
    per the sub-issue's bounded-structures requirement); cancelled cleanly by the caller on
    shutdown, which raises the ordinary ``CancelledError`` this coroutine lets propagate.
    """
    while True:
        await asyncio.sleep(interval_seconds)
        registry.publish_now()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Process-wide setup/teardown — mirrors ``api/__init__.py``'s lifespan exactly.

    No graph is built here: voice never reasons locally (INV-001), it only ever reaches the brain
    through the HTTP bridge, so there is nothing brain-shaped to construct per process.

    FR-028 (voice-concurrency-control #18): the ``BrainBridge`` and the ``aiohttp.ClientSession``
    the voice-context preload uses are BOTH resources not specific to any one conversation, so they are built
    exactly ONCE here, stashed on ``app.state`` for every session to share, and closed exactly once
    in the ``finally`` below — never per session. ``bridge.py``'s own docstring already says "build
    one per process ... and reuse it"; before this fix nothing in ``transport/`` ever did.

    FR-021/TC-023 (#19): also starts the ONE process-wide periodic capacity emitter here, and
    cancels it cleanly in the ``finally`` below — mirroring the bridge/aiohttp lifecycle exactly,
    so shutdown never leaves a dangling background task.

    FR-025/FR-026/FR-027 (#20): on shutdown, this used to end every live session IMMEDIATELY with
    no wait, recording each as ``CLIENT_CLOSED`` — asserting the caller hung up when in fact the
    deploy did. Now: stop admitting new sessions FIRST (``registry.begin_drain()``), THEN wait for
    whatever is already in progress up to the configurable ``voice_drain_timeout_seconds`` bound
    (never cancelling them — TC-028), and only force-end whatever outlasts that bound, with the
    dedicated :attr:`~concierge.transport.session.TerminationReason.SHUTDOWN` reason (TC-031). The
    shared ``BrainBridge``/``aiohttp.ClientSession`` (#18, FR-028) are closed AFTER the drain wait,
    not before, so a call still in flight during the wait is never cut off from the brain.

    FR-012/FR-014 (#24): also builds the ONE process-wide
    :class:`~concierge.transport.capacity.CapacityReporter` here — a real
    :class:`~concierge.transport.capacity.HttpCapacityReporter` when
    ``Settings.voice_capacity_release_url`` is configured, else the safe
    :class:`~concierge.transport.capacity.NullCapacityReporter` (mirrors ``redis_url``'s
    empty-falls-back-to-in-memory convention) — and closes it AFTER the drain wait, alongside
    ``bridge``/``aiohttp_session``, for the identical reason: a report still in flight during the
    drain wait must not be cut off.
    """
    import aiohttp

    from concierge.conversation_history import HttpHistoryClient
    from concierge.transport.bridge import BrainBridge
    from concierge.transport.capacity import HttpCapacityReporter

    logging.basicConfig(level=get_settings().log_level.upper())
    # Pin the vendor (loguru) sink too: basicConfig does not configure it, and its
    # DEBUG default prints caller transcripts and synthesised replies (FR-012).
    configure_log_hygiene(get_settings().log_level)
    refuse_unverified_auth_in_production()
    refuse_a_text_only_service_without_its_locations(get_settings())
    configure_tracing()
    configure_conversation_log()

    settings = get_settings()
    aiohttp_session = aiohttp.ClientSession()
    bridge = BrainBridge(settings.brain_base_url)
    app.state.aiohttp_session = aiohttp_session
    app.state.brain_bridge = bridge

    capacity_reporter: CapacityReporter
    http_reporter: HttpCapacityReporter | None = None
    if settings.voice_capacity_release_url:
        http_reporter = HttpCapacityReporter(
            settings.voice_capacity_release_url,
            service_secret=settings.voice_service_secret,
        )
        capacity_reporter = http_reporter
    else:
        capacity_reporter = NullCapacityReporter()
    app.state.voice_capacity_reporter = capacity_reporter

    # `concierge-chat-history`: ONE client to squoot_be's history routes, built only while history
    # is on (INV-003) and closed with the clients above.
    history_client: HttpHistoryClient | None = None
    if settings.history_enabled:
        if settings.history_backend_url:
            history_client = HttpHistoryClient(
                settings.history_backend_url, service_secret=settings.voice_service_secret
            )
        else:
            logger.warning(
                "concierge history is on but no squoot_be URL is configured "
                "(CONCIERGE_VOICE_CAPACITY_RELEASE_URL): nothing will be recorded"
            )
    app.state.history_client = history_client

    # The text channel's caller check: squoot_be's `GET /v1/auth/me`, at the same base URL.
    bearer_validator: BearerValidator | None = None
    if settings.text_channel_enabled and settings.history_backend_url:
        bearer_validator = BearerValidator(settings.history_backend_url)
    elif settings.text_channel_enabled:
        logger.warning(
            "the text channel is on but no squoot_be URL is configured "
            "(CONCIERGE_VOICE_CAPACITY_RELEASE_URL): every message is refused"
        )
    app.state.text_bearer_validator = bearer_validator

    registry: VoiceSessionRegistry | None = getattr(app.state, "voice_sessions", None)
    emitter_task: asyncio.Task[None] | None = None
    if registry is not None:
        emitter_task = asyncio.create_task(
            _emit_capacity_periodically(
                registry, interval_seconds=settings.voice_metrics_emit_interval_seconds
            )
        )
    app.state.voice_metrics_emitter_task = emitter_task

    try:
        yield
    finally:
        if emitter_task is not None:
            emitter_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await emitter_task
        # FR-025: stop admitting new sessions BEFORE waiting for in-progress ones — checked by the
        # offer endpoint AND by `start_session` itself (TC-027), so a connection cannot slip
        # through by racing this signal.
        outlasted = 0
        if registry is not None:
            registry.begin_drain()
            # FR-026/FR-027 (TC-028/TC-029/TC-030/TC-031): wait for in-progress sessions, bounded,
            # without cancelling them; force-end (SHUTDOWN reason) whatever outlasts the bound.
            # FR-012: report shutdown-forced endings too (#24).
            outlasted = await _drain_sessions(
                registry,
                _SESSION_TASKS,
                timeout_seconds=settings.voice_drain_timeout_seconds,
                capacity_reporter=capacity_reporter,
            )
        # FR-028: close exactly once, here, at process shutdown — never per session. AFTER the
        # drain wait above, so a call still in flight is never cut off from the brain mid-drain.
        #
        # ONLY when the drain actually finished, though. A session that outlasted the bound is
        # deliberately left running (TC-028/TC-030 forbid cancelling it), and it still holds these
        # exact objects: its next brain turn would hit a closed client, and its own `finally` would
        # try to release capacity through a closed reporter. That last one is the harmful case —
        # the drain already reported this session, but a report that FAILED (the normal case while
        # `squoot_be`'s release endpoint does not exist) leaves it unmarked, so the session's
        # `finally` legitimately retries and would now fail for a second, entirely self-inflicted
        # reason. Skipping the close leaks these handles into process exit instead, which costs
        # nothing: this branch is only reachable on the way out (ECS SIGTERM → SIGKILL), and the OS
        # reclaims sockets on exit far more reliably than a half-torn-down session can survive
        # having them pulled away mid-turn.
        if not outlasted:
            await bridge.aclose()
            await aiohttp_session.close()
            if http_reporter is not None:
                await http_reporter.aclose()
            if history_client is not None:
                await history_client.aclose()
            if bearer_validator is not None:
                await bearer_validator.aclose()
        else:
            logger.warning(
                "leaving shared brain/HTTP clients open at shutdown — %d voice session(s) "
                "outlasted the drain bound and still hold them; the process is exiting, so the "
                "OS reclaims them (closing here would break those sessions' final turns and "
                "their capacity release)",
                outlasted,
            )
        flush()
        # After the drain, so a finished call's last records are queued before the final send.
        await asyncio.to_thread(shutdown_conversation_log)


def create_app(
    *,
    lifespan_: Any = lifespan,
    permission_verifier: PermissionVerifier | None = None,
    capacity_reporter: CapacityReporter | None = None,
    history_client: HistoryClient | None = None,
    bearer_validator: BearerValidator | None = None,
) -> FastAPI:
    """Build the voice FastAPI app.

    ``lifespan_`` lets tests skip the real lifespan (tracing config, log setup) the same way
    ``api.create_app``'s ``graph`` parameter lets text tests skip building a graph — pass ``None``
    to disable it entirely.

    ``permission_verifier`` (FR-001/FR-009/FR-010, #23) defaults to the production
    :class:`~concierge.transport.permission.HmacPermissionVerifier` keyed from
    ``Settings.voice_permission_secret``; tests inject a verifier built from the SAME test signer
    that mints the artifacts they present (``tests/unit/_helpers.py::mint_test_artifact``), never a
    hand-built fake that skips verification — the offer path must exercise a REAL signature check,
    end to end, the same way `squoot_be`'s eventual verifier will.

    ``capacity_reporter`` (FR-012/FR-014, #24) lets a test inject a recording fake directly
    (mirrors ``permission_verifier``'s shape) without going through the real ``lifespan``; when
    ``lifespan_`` IS the real :func:`lifespan`, that lifespan overwrites this with its own
    URL-configured choice (production wiring lives there, not here — mirrors the registry's own
    ``metrics=`` split between this function and the real entrypoint).

    ``history_client`` (`concierge-chat-history`) is injected the same way; the real
    :func:`lifespan` replaces it with its own. ``None`` records and reads no history.

    ``bearer_validator`` is the text channel's caller check (``concierge.textline``, mounted
    here): injected the same way, and replaced by the real :func:`lifespan`'s. ``None`` answers
    every text message 503 ``auth_unavailable``.
    """
    from pipecat.transports.smallwebrtc.connection import IceServer
    from pipecat.transports.smallwebrtc.request_handler import (
        IceCandidate,
        SmallWebRTCPatchRequest,
        SmallWebRTCRequest,
        SmallWebRTCRequestHandler,
    )

    app = FastAPI(title="Squoot Concierge Voice", version="0.0.0", lifespan=lifespan_)
    # ICE servers are REQUIRED here, not an optimisation. Without them aiortc gathers only `host`
    # candidates — the task's own private VPC address — which no caller can route to. The task runs
    # on PUBLIC subnets with a public IP (1:1 NAT) precisely so its STUN-discovered
    # server-reflexive candidate is the reachable one, and squoot_IaC's voice module is built
    # around that contract: "Requires the service to pass its STUN servers to pipecat's
    # SmallWebRTCRequestHandler — squoot_AI wires that; nothing here can advertise an address on
    # the container's behalf" (envs/dev/main.tf).
    #
    # `voice_stun_servers` has existed in config since the service was written and was simply never
    # plumbed through to the handler, so every answer advertised unroutable candidates and no
    # off-LAN caller could complete ICE. The config test asserted the setting PARSED but never that
    # it was USED, which is how this shipped green — see test_voice_config.py.
    app.state.webrtc_handler = SmallWebRTCRequestHandler(
        ice_servers=[IceServer(urls=url) for url in get_settings().voice_stun_server_urls],
    )
    # Defaults for the process-wide bridge/aiohttp session (FR-028): the real `lifespan` overwrites
    # both with the actual shared instances; a caller that disables lifespan entirely (tests) gets
    # `None` here rather than an `AttributeError` reading `app.state.brain_bridge` — those callers
    # always fake `_run_voice_session` itself, so a `None` placeholder is never actually dereferenced.
    app.state.brain_bridge = None
    app.state.aiohttp_session = None
    # FR-012/FR-014 (#24): mirrors the bridge/aiohttp defaulting above — a caller that disables the
    # real lifespan gets whatever it injected (or a safe no-op), never `None` dereferenced as a
    # reporter at a call site.
    app.state.voice_capacity_reporter = capacity_reporter or NullCapacityReporter()
    app.state.history_client = history_client
    app.state.text_bearer_validator = bearer_validator
    # The text channel (2026-10-29): typing over its own HTTPS request on this host, never on the
    # voice line. Outside `transport/`: it checks the caller's bearer (identity logic).
    mount_text_channel(app, hints=_text_hints)

    @app.exception_handler(_ConversationRefused)
    async def _conversation_refused(_request: Request, _exc: _ConversationRefused) -> JSONResponse:
        # The contract's ``code``, and ``detail`` beside it like every other offer refusal.
        return JSONResponse(
            status_code=404,
            content={"code": _CONVERSATION_NOT_FOUND, "detail": _CONVERSATION_NOT_FOUND},
        )

    # ONE process-wide registry (session.py's documented "build one, reuse it" shape). It is the
    # single source of truth for the kill switch, the duration cap, the active-session gauge, and
    # per-session vendor usage — previously `voice_enabled` was read directly in two places here,
    # which meant two kill-switch implementations that could silently disagree.
    #
    # FR-021/FR-022 (#19): `metrics=LogMetricsSink()` is the fix for the gap this sub-issue closes —
    # previously no `metrics=` argument was passed here at all, so the registry silently fell back
    # to `NullMetricsSink` and the active/max/refused signal went nowhere. `max_concurrent_sessions`
    # is PUBLISHED only (never enforced here — fleet admission is squoot_be's job).
    settings = get_settings()
    # T-2 (#186): the claims each live call started with, keyed by the connection OBJECT (weakly,
    # so an entry ends with its call). See :class:`_CallBinding` for why not by pc_id.
    _call_bindings: weakref.WeakKeyDictionary[Any, _CallBinding] = weakref.WeakKeyDictionary()
    # T-12 (#196, A12): the calls this INSTANCE held, for carrying a lost call's conversation. Per
    # app, never module-level: a call another instance held is unknown here and answers
    # `restored: false`. A binding dies with its connection, so it cannot be this memory.
    _lost_calls = _LostCallMemory()
    registry = VoiceSessionRegistry(
        voice_enabled=settings.voice_enabled,
        max_session_seconds=settings.voice_max_session_seconds,
        max_concurrent_sessions=settings.voice_max_concurrent_sessions,
        clock=time.monotonic,
        metrics=LogMetricsSink(),
    )
    app.state.voice_sessions = registry

    # FR-001/FR-009/FR-010 (#23): the ONE verifier for the whole process, mirroring the registry's
    # "build one, reuse it" shape. Defaults to the real HS256 verifier so a deployment that forgets
    # to inject one still verifies for real, never silently accepting unverified artifacts.
    verifier: PermissionVerifier = permission_verifier or HmacPermissionVerifier(
        settings.voice_permission_secret
    )

    async def _release_refused_offer(request: Request) -> None:
        """Hand back the caller's backend lease when a NEW offer is refused before its artifact
        was checked (kill switch, drain, capacity) — see :func:`_release_refused_lease`.

        Verified here rather than trusted: a release names a lease, and an unsigned id would let
        anyone free someone else's slot. A renegotiation (``pc_id`` in the body) belongs to a
        session already running on that lease; that session's own ending releases it, never this.
        """
        try:
            artifact = verifier.verify(
                _permission_header(request), now=time.time(), monotonic_now=time.monotonic()
            )
            body = await request.json()
        except (PermissionRejected, ValueError):
            return
        if isinstance(body, dict) and body.get("pc_id"):
            return
        await _release_refused_lease(app.state.voice_capacity_reporter, artifact)

    async def _release_refused_new_offer(artifact: Any, offered_pc_id: Any) -> None:
        """Release the lease for a drain/capacity refusal whose artifact and body are already read.
        A body ``pc_id`` belongs to a session already running on that lease: never released here."""
        if not offered_pc_id:
            await _release_refused_lease(app.state.voice_capacity_reporter, artifact)

    def _check_restart_identity(connection: Any, artifact: Any) -> None:
        """Raise 403 ``restart_not_permitted`` unless ``artifact`` is the live call's own.

        Synchronous on purpose: the ``jti`` test-and-record below has no ``await`` in it, so two
        concurrent offers carrying one permission cannot both pass (the event loop does not switch
        between the check and the add). A ``jti`` is recorded only once every identity check has
        passed, and stays recorded even if the vendor then fails the exchange (fail closed).
        """
        binding = _call_bindings.get(connection)
        if binding is None:
            # A live connection this service never bound claims to cannot be shown to be the
            # caller's own: refuse, never fall open.
            reason = "subject_mismatch"
        elif artifact.subject != binding.subject:
            reason = "subject_mismatch"
        elif artifact.session_id is None:
            reason = "no_session_id"
        elif artifact.session_id != binding.session_id:
            reason = "session_id_mismatch"
        elif artifact.jti is not None and artifact.jti in binding.accepted_jtis:
            reason = "permission_already_accepted"
        else:
            if artifact.jti is not None:
                binding.accepted_jtis.add(artifact.jti)
            return
        # One step of the call's own flow. Reason only: no subject, no address (FR-064, FR-080).
        recorder = binding.recorder if binding is not None else None
        if recorder is None:
            recorder = ConversationRecorder(
                conversation_log(),
                service="voice",
                channel="voice",
                session_id=(binding.call_id if binding is not None else None) or connection.pc_id,
                call_id=(binding.call_id if binding is not None else None) or connection.pc_id,
            )
        recorder.flow("restart_refused", reason=reason)
        raise HTTPException(status_code=403, detail=_RESTART_NOT_PERMITTED)

    def _live_call_pc_id_for(live_pcs: dict[str, Any], artifact: Any) -> str | None:
        """The pc_id the media stack lists for the live call that ``artifact`` is the owner of, or
        None. Matched on the VERIFIED subject and session id only (INV-003); a call whose session
        already ended is not live, and an artifact with no session id matches nothing."""
        if artifact.session_id is None:
            return None
        for pc_id, connection in live_pcs.items():
            binding = _call_bindings.get(connection)
            if (
                binding is not None
                and not binding.ended
                and binding.subject == artifact.subject
                and binding.session_id == artifact.session_id
            ):
                return pc_id
        return None

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        if not registry.voice_enabled:
            if get_settings().text_channel_enabled:
                # D4 (2026-10-29): the voice kill switch must not take the text channel down. The
                # task stays in the load balancer for `/v1/concierge/messages`; `/webrtc/offer`
                # still refuses every offer with 503 by itself.
                return {"status": "ok", "voice": "disabled"}
            # Kill switch (FR-023): ECS should stop routing to this task, not crash-loop it.
            raise HTTPException(status_code=503, detail="voice disabled")
        # FR-024/TC-026: being at capacity is NOT unhealthy — only the kill switch above 503s.
        # Deliberately no occupancy check here; see registry.active_session_count() for the
        # (published, not enforced) figure a scaling system reads instead of this endpoint.
        return {"status": "ok"}

    @app.post("/webrtc/offer")
    async def webrtc_offer(request: Request) -> dict[str, str]:
        """Signaling endpoint: verify permission, then exchange SDP offer/answer, then run the
        session in the background.

        Delegates connection creation/reuse and SDP munging to Pipecat's own
        ``SmallWebRTCRequestHandler`` — this handler only supplies the verified identity and the
        per-connection callback that starts the actual pipeline, and withholds the answer's
        private ``host`` candidates whenever it has a public one (see below).
        """
        # FR-023/INV-005: one kill switch, the registry's — not a second `settings` read that could
        # drift from it. `start_session` enforces the same rule again when the connection lands, so
        # a session cannot slip through by racing a config change between offer and connect.
        if not registry.voice_enabled:
            # FR-022 (#19): count this as a refusal this instance observed, so kill-switch activity
            # is visible on the published signal — not only in logs.
            registry.record_refusal(reason="voice_disabled")
            await _release_refused_offer(request)
            raise HTTPException(status_code=503, detail="voice disabled")
        # FR-001/FR-010/EC-006: the order is kill switch, verify permission, read the body, THEN
        # decide on draining and capacity. A restart offer names a call this instance already
        # holds, and draining/capacity are about admitting NEW calls; checking them before the body
        # was read refused a live call's own restart 503, so every network switch dropped the call.
        # A new check placed ahead of the body read re-breaks this.
        # FR-001/FR-004/FR-010/TC-001/TC-005/TC-011 (#23): verify BEFORE touching the WebRTC
        # handler at all — an absent, malformed, expired, or signature-invalid artifact never
        # reaches `SmallWebRTCRequestHandler`, so no connection, no per-session vendor resource, and
        # no pipeline are ever created for a refused caller; `registry.active_session_count()` is
        # untouched (TC-001) because `start_session` is never called for this request.
        try:
            artifact = verifier.verify(
                _permission_header(request), now=time.time(), monotonic_now=time.monotonic()
            )
        except PermissionRejected as exc:
            # FR-010: "MUST record the rejection" — the SAME refusal-counting path the kill switch
            # and drain refusals already use, tagged with the specific rejection reason so a
            # dashboard/log can tell "no artifact" apart from "expired" apart from "forged".
            logger.info("rejecting voice offer: permission %s", exc.reason.value)
            registry.record_refusal(reason=f"permission_{exc.reason.value}")
            raise HTTPException(
                status_code=401, detail=f"permission artifact {exc.reason.value}"
            ) from exc

        # Read before the connection callback, while the request is still in scope; the callback
        # fires later, on the event loop, and has no access to it.
        user_location = _location_header(request)
        caller_timezone = _timezone_header(request)
        location_accuracy_m = _location_accuracy_header(request)
        location_status = _location_status_header(request)
        # T-12 (#196): the lost call a FIRST offer names, if any. Client-asserted -- only a match
        # against the verified subject carries anything (INV-003).
        resume_from = _resume_from_header(request)

        # T-3 (#187, FR-033/EC-009): a malformed body is refused 400 `bad_offer` right after the
        # read, before any live-call decision, so it never reaches Pipecat's handler: the call it
        # names is not renegotiated, disconnected, cancelled or released, and the vendor's
        # constructor never turns an unknown key into a 500.
        try:
            body: Any = await request.json()
        except ValueError:
            raise HTTPException(status_code=400, detail=_BAD_OFFER) from None
        offered_pc_id = _validated_offer_pc_id(body)
        handler: SmallWebRTCRequestHandler = app.state.webrtc_handler
        # The runner keeps no pc_id -> call map of its own; Pipecat's handler does, and re-keys it
        # to the new pc_id on every answer, so membership here means "a connection the media
        # stack lists".
        live_pcs = getattr(handler, "_pcs_map", None)
        listed_connection = (
            live_pcs.get(offered_pc_id) if offered_pc_id and isinstance(live_pcs, dict) else None
        )
        # T-3 (FR-011) refines T-1a's rule, which was a floor: a pc_id is live iff it is a key in
        # _pcs_map AND its call has not ended. T-4 (#188): a call inside its grace window stays
        # listed although its media path closed (Pipecat pops the id on `closed`; the session
        # re-lists it, see `_run_voice_session`), so a restart naming that id reaches the same
        # connection through Pipecat's reuse path; when the call ends it is unlisted and the id
        # gets 410. The media stack keeps listing a peer whose pipeline
        # already ended until the peer closes, and a restart reuse would renegotiate it back into a
        # call nothing runs. A listed connection this service never bound stays "live" here: T-2
        # refuses it 403, it is not an ended call.
        listed_binding = (
            _call_bindings.get(listed_connection) if listed_connection is not None else None
        )
        # T-8 (FR-005): and the id is one of the call's 5 most recent. An older id still sits in
        # _pcs_map (the vendor never forgets it) but is answered like a gone call, 410, with the
        # call itself untouched.
        is_live_call = listed_connection is not None and not (
            listed_binding is not None
            and (listed_binding.ended or offered_pc_id not in listed_binding.recent_pc_ids)
        )
        if not offered_pc_id and isinstance(live_pcs, dict):
            # T-10 (#194, FR-045/FR-069): a FIRST offer whose VERIFIED subject and session id are a
            # live call's own is that call's restart -- the client lost its connection identifier,
            # not its permission. It is routed as the restart it is: the call's own pc_id and
            # `restart_pc` are filled in here, and it goes through the same identity check, skips
            # drain and capacity, and releases no lease. A sid match wins over any lost-call
            # header, so that header is never read here.
            same_call_pc_id = _live_call_pc_id_for(live_pcs, artifact)
            if same_call_pc_id is not None:
                offered_pc_id = same_call_pc_id
                listed_connection = live_pcs[same_call_pc_id]
                # Re-read so the answer's log line names the call, not the connection (T-1b).
                listed_binding = _call_bindings.get(listed_connection)
                is_live_call = True
                body = {**body, "pc_id": same_call_pc_id, "restart_pc": True}
        # FR-058: an offer routed as a restart, accepted or refused, never releases the lease it
        # names -- `is_live_call` skips the drain/capacity release and the failure path below keys
        # on `webrtc_request.pc_id`, which the routing above filled in.
        if offered_pc_id and not is_live_call:
            # A restart offer naming no live call (ended, or never held here) is not a first
            # offer: it must not start a new, empty call. Refused before drain/capacity and
            # releasing no lease (the offer's lease belongs to the call it names). Nothing
            # caller-identifying is logged (FR-064, FR-080).
            raise HTTPException(status_code=410, detail=_CALL_ENDED)

        if not is_live_call:
            if registry.draining:
                # FR-025/TC-027: refuse for the remainder of shutdown. Distinct `detail` from the
                # kill switch above (DoD item 2) so a client can tell "voice is off entirely"
                # apart from "this instance only, briefly — retry elsewhere/shortly"; both are
                # still a 503 since neither is retryable against THIS instance.
                registry.record_refusal(reason="draining")
                await _release_refused_new_offer(artifact, offered_pc_id)
                raise HTTPException(status_code=503, detail="voice instance draining for shutdown")

            # F1: shed the request before the SDP exchange rather than after, so a full task costs
            # a caller one cheap 503 instead of a negotiated connection that is then torn down.
            # `start_session` re-checks when the connection actually lands.
            if not registry.has_capacity():
                registry.record_refusal(reason="at_capacity")
                await _release_refused_new_offer(artifact, offered_pc_id)
                raise HTTPException(status_code=503, detail="voice at capacity")

        # `concierge-chat-history` FR-020/FR-022: a FIRST offer that continues a conversation reads
        # its messages here, as the caller, so a conversation that is not the caller's is refused
        # before any media is negotiated, and the lease this offer was admitted with goes back at
        # once. A restart already has its conversation; with history off the header is ignored.
        history_client: HistoryClient | None = app.state.history_client
        continue_id = _continue_conversation_header(request) if not is_live_call else None
        continued: list[HistoryMessage] = []
        continued_read: bool | None = None
        if (
            continue_id is not None
            and history_client is not None
            and get_settings().history_enabled
        ):
            read = await _read_continued_conversation(
                history_client, continue_id, artifact.access_token
            )
            if read is None:
                logger.info("refusing voice offer: %s", _CONVERSATION_NOT_FOUND)
                await _release_refused_new_offer(artifact, offered_pc_id)
                raise _ConversationRefused
            continued, continued_read = read
        else:
            continue_id = None

        offer_received_at = time.monotonic()
        # T-21 (FR-028): the path's last sign of life and stack state, read at receipt -- Pipecat's
        # restart replaces the path and resets the stamp, so it cannot be read afterwards.
        restart_silence = _sign_silence(listed_connection) if is_live_call else 0.0
        restart_stack_state = _stack_state(listed_connection) if is_live_call else "unknown"
        if is_live_call:
            # T-2 (#186): a restart replaces a live call's media path, so it is eligible only by
            # comparing this offer's VERIFIED claims with the claims bound to the call. Never the
            # body or the headers (INV-003). Decided before Pipecat's handler sees the offer, so a
            # refusal renegotiates, disconnects, cancels and releases nothing (FR-009/FR-058): no
            # `report_ended`, no `end_session`, no `session_end`. D-1: keep this AFTER the body read.
            _check_restart_identity(handler._pcs_map[str(offered_pc_id)], artifact)
            # T-7 (#191, FR-049): Pipecat's restart closes the live media path and builds a new one
            # BEFORE it parses the offer, so an offer aiortc cannot parse would take a healthy call
            # down. Parse it here first; nothing has been touched, no grace window starts.
            try:
                from aiortc.sdp import SessionDescription

                SessionDescription.parse(str(body["sdp"]))
            except Exception:
                raise HTTPException(status_code=400, detail=_BAD_OFFER) from None

        webrtc_request = SmallWebRTCRequest.from_dict(body)

        # Once a session task exists, its own ending releases the lease; until then, a failed
        # exchange for a new offer must (see `_release_refused_lease`).
        session_started = False
        # The call's identifier, for the lines this offer writes (T-1b): the bound one for a
        # restart, the connection's own id once a first offer's callback has fixed it.
        started_call_id: str | None = None

        async def _on_connected(connection: SmallWebRTCConnection) -> None:
            nonlocal session_started, started_call_id
            session_started = True
            started_call_id = connection.pc_id
            # Before the session's connect() runs: a voice call never asks for a renegotiate that
            # this endpoint would refuse.
            _never_ask_to_renegotiate(connection)
            # Audit N1: a gap in the pings does not disconnect a path that is still up, and any
            # client message is a sign of life.
            _connected_while_the_peer_is(connection)
            _every_message_is_a_sign_of_life(connection)
            # Audit N5: the caller's audio loss is counted from its first read on each path.
            _count_inbound_audio_from_its_first_read(connection)
            # T-12 (#196, FR-036/FR-037, INV-007): a first offer that names a lost call of THIS
            # verified subject (a live call in any path state, one in its grace window, or one that
            # ended within the last 10 minutes) continues that call's brain thread. Carrying is
            # reusing the thread id: no transcript is copied and the realtime model is not reseeded
            # (references.md:135). A sid this instance never held, or another subject's, carries
            # nothing -- the call gets its own thread and `restored: false`.
            now = time.monotonic()
            carried = (
                _lost_calls.carried_call(resume_from, artifact.subject, now)
                if resume_from is not None
                else None
            )
            carried_brain_id = carried.brain_session_id if carried is not None else None
            # `concierge-chat-history` EC-008: the call keeps recording into the conversation of the
            # lost call it carries. A lost call another instance held is unknown here, so a call
            # resumed there starts a conversation of its own.
            carried_history = carried.history if carried is not None else None
            history_start = carried_history.resume_start() if carried_history else None
            if continue_id:
                # FR-021: a continued conversation is recorded into, from the first message.
                history_start = ConversationStart.continuing(continue_id)
            context_restored = None if resume_from is None else carried_brain_id is not None
            if continued_read is not None:
                # A continued line always says whether the concierge has the conversation: from
                # history, or from the lost call's thread. False only when neither, so the client
                # can show that it will not remember.
                context_restored = continued_read or carried_brain_id is not None
            if (
                carried_brain_id is not None
                and resume_from
                and resume_from != artifact.session_id
                # EC-018: a newer line of this subject offered BEFORE this naming offer owns the
                # call's ending (it evicts it as `replaced`); this records nothing more.
                and not _lost_calls.has_newer_live_line(resume_from, artifact.subject)
            ):
                # T-13 (#197, FR-038, FR-068, EC-018, EC-019): the named call is this subject's own
                # (`carry_for` matched the VERIFIED subject; another subject's naming never gets
                # here), so it is over now. Decided while handling THIS offer, before the new
                # session starts and could evict it as `replaced`, and recorded first so a later
                # heartbeat 404 cannot call it `lease_lost`.
                await _end_resumed_elsewhere(registry, resume_from, artifact.subject)
            # D2 (2026-10-29): the brain thread IS the conversation, so the text channel and this
            # line share it. A lost call's carried thread, else the conversation the offer
            # continues, else a new one minted here, before the caller's first words: history still
            # creates it only with the first client message (FR-002).
            brain_session_id = carried_brain_id or continue_id or str(uuid.uuid4())
            if history_start is None:
                history_start = ConversationStart.minted(brain_session_id)
            remembered = (
                _lost_calls.remember(artifact.session_id, artifact.subject, brain_session_id, now)
                if artifact.session_id
                else None
            )
            # T-2 (#186): bind the verified claims to the connection object, once, here — this
            # callback runs for first offers only, and a restart never runs it again.
            call_binding = _CallBinding(
                subject=artifact.subject,
                session_id=artifact.session_id,
                call_id=connection.pc_id,
                pcs_map=live_pcs if isinstance(live_pcs, dict) else None,
                brain_session_id=brain_session_id,
                first_offer_at=offer_received_at,  # T-21: zero of since_first_offer_ms
                history_start=history_start,
                conversation_named=bool(continue_id),
                remembered=remembered,
            )
            _call_bindings[connection] = call_binding
            call_binding.note_pc_id(str(getattr(connection, "pc_id", "")))
            # asyncio.create_task, NOT connection.create_task: this callback runs from
            # SmallWebRTCRequestHandler before any PipelineTask exists, and Pipecat only attaches a
            # TaskManager to the connection when one is built. Calling connection.create_task here
            # raises "TaskManager is not initialized", the handler swallows it into a log line, and
            # the peer connects to a pipeline that was never started — audio flows nowhere.
            #
            # T-12: passed by keyword and only when the offer named a lost call or continues a
            # conversation, so an offer with neither header reaches the session as it always did.
            session_extras: dict[str, Any] = (
                {} if context_restored is None else {"context_restored": context_restored}
            )
            if continued:
                session_extras["continued"] = continued
            # FR-028: the ONE process-wide bridge and aiohttp session (built once in `lifespan`, on
            # `app.state`) are read here and handed to every session — never rebuilt per connection.
            session_task = asyncio.create_task(
                _run_voice_session(
                    connection,
                    artifact,
                    registry,
                    app.state.brain_bridge,
                    app.state.aiohttp_session,
                    app.state.voice_capacity_reporter,
                    user_location,
                    caller_timezone,
                    location_accuracy_m,
                    location_status,
                    call_binding,
                    history_client=app.state.history_client,
                    **session_extras,
                )
            )
            # Keep a strong reference: the event loop only holds a weak one, so an un-referenced
            # task can be garbage-collected mid-session.
            _SESSION_TASKS.add(session_task)
            session_task.add_done_callback(_SESSION_TASKS.discard)
            # Also covers a session that fails before its own `finally` is reached.
            session_task.add_done_callback(lambda _t: setattr(call_binding, "ended", True))
            if remembered is not None:
                # T-12: from its end the call is a lost call for 10 minutes, no longer a live one.
                session_task.add_done_callback(
                    lambda _t: setattr(remembered, "ended_at", time.monotonic())
                )
            # T-8 (INV-006): when the call ends, none of the ids it ever held stays in the handler
            # map. Pipecat's `closed` handler pops only the current one. T-4's grace window
            # (#188) refines the `closed` -> pop path, not this: an ended call routes nothing.
            session_task.add_done_callback(lambda _t: _release_connection_ids(handler, connection))

        # T-7 (#191, FR-051/FR-052): one negotiation per call at a time. Reached with the identity
        # check passed and the SDP parsed, with no `await` since, so a newer offer that was refused
        # 403/400 never got here and supersedes nothing. A superseded offer is refused before the
        # vendor sees it: no `renegotiate`, no new connection id, and its jti is taken back out of
        # `accepted_jtis` (FR-070) -- D-4 still holds for every offer that is waiting or running.
        slot_binding = listed_binding if is_live_call else None
        if slot_binding is not None and not await slot_binding.take_negotiation_slot(artifact.jti):
            raise HTTPException(status_code=409, detail=_RESTART_SUPERSEDED)

        answer_started = time.monotonic()
        try:
            if slot_binding is not None and slot_binding.ended:
                # The call ended while this offer waited for its turn.
                raise HTTPException(status_code=410, detail=_CALL_ENDED)
            if slot_binding is not None and slot_binding.restarts >= _MAX_RESTARTS:
                # T-9 (FR-047/FR-078): the cap applies LAST -- this offer passed identity and the
                # parse, and only accepted restarts (vendor answered) are counted, so a 403/400
                # offer never got here. The call is ended (recorded, pipeline cancelled) BEFORE the
                # 410 goes out, and the offer never reaches the vendor. Only the call id is logged
                # (FR-064, FR-080).
                logger.info("voice restart limit reached, call_id=%s", slot_binding.call_id)
                if slot_binding.end_for_restart_cap is not None:
                    await slot_binding.end_for_restart_cap()
                raise HTTPException(status_code=410, detail=_CALL_ENDED)
            try:
                answer = await handler.handle_web_request(webrtc_request, _on_connected)
            except Exception as exc:
                if not session_started and not webrtc_request.pc_id:
                    await _release_refused_lease(app.state.voice_capacity_reporter, artifact)
                if is_live_call and not isinstance(exc, HTTPException):
                    # T-7 (FR-050, EC-020): a negotiation that failed is a server failure, not
                    # Starlette's bare 500, and the call is NOT ended: the media path is down from
                    # this offer's receipt (the vendor closed it before it failed), so the grace
                    # window runs and the client's next restart, naming the id it still holds, is
                    # answered. The exception's text may carry an address: only its type is logged.
                    failed_call = _call_bindings.get(listed_connection)
                    if failed_call is not None and failed_call.grace is not None:
                        failed_call.grace.restart_accepted(offer_received_at)
                        if (
                            failed_call.media is not None
                        ):  # the window opens, so the state mirrors it
                            failed_call.media.go_down(
                                restart_stack_state, now=offer_received_at, silence=restart_silence
                            )
                        await failed_call.grace.cut_open_press()  # T-18: the path is down
                    logger.warning(
                        "voice restart negotiation failed (%s), call_id=%s",
                        type(exc).__name__,
                        listed_binding.call_id if listed_binding is not None else None,
                    )
                    raise HTTPException(status_code=500, detail=_RESTART_FAILED) from None
                raise
            if answer is None:
                if not session_started and not webrtc_request.pc_id:
                    await _release_refused_lease(app.state.voice_capacity_reporter, artifact)
                raise HTTPException(status_code=500, detail="no SDP answer produced")
            if is_live_call:
                # T-4 (FR-014/FR-048/EC-001): an ACCEPTED restart offer is a media-down moment
                # (over an up path) or the FR-048 floor (over a downed one). Applied only now that
                # the vendor produced an answer, so a failed exchange never starts a window under a
                # healthy call.
                call = _call_bindings.get(listed_connection)
                if call is not None and call.credential is not None:
                    # T-11 (FR-044): adopt the restart permission's credential into the call's ONE
                    # binding, in place. Only here -- after T-2's identity checks and a vendor
                    # answer -- so a refused restart adopts nothing. `adopt`, not `refresh`: the
                    # dial-time credential may already be expired, and `refresh` refuses then. The
                    # expiry is the verifier's, already on the monotonic scale. Before
                    # `restart_accepted`, so the expiry watcher sees the new expiry when the window
                    # opens.
                    call.credential.adopt(
                        SessionCredential(
                            token=artifact.access_token,
                            subject=artifact.subject,
                            expires_at=artifact.expires_at,
                        ),
                        expiry_is_own=artifact.expiry_is_credentials_own,
                    )
                if call is not None:
                    # T-9 (FR-047): counted only here, once the vendor has answered.
                    call.restarts += 1
                if call is not None and call.media is not None:
                    # T-21 (FR-027/FR-077): receipt of the offer to its answer, which includes any
                    # wait for the negotiation slot. Recorded, never targeted (NFR-004 is MT-003).
                    call.media.restart_accepted((time.monotonic() - offer_received_at) * 1000)
                if call is not None and call.grace is not None:
                    call.grace.restart_accepted(offer_received_at)
                    if (
                        call.media is not None
                    ):  # over an up path the accepted offer IS the down moment
                        call.media.go_down(
                            restart_stack_state, now=offer_received_at, silence=restart_silence
                        )
                    # T-18 (#202, FR-020): the media-down moment ends any open press (and only it).
                    await call.grace.cut_open_press()
                    call.grace.credential_adopted()
        finally:
            if slot_binding is not None:
                slot_binding.release_negotiation_slot()
        # The caller gets the public candidates only, whenever there is one. A `host` candidate is
        # the task's private VPC address: no prod caller can route to it, but a dev tester whose
        # device accepts the tailnet's 10.10.0.0/16 subnet route DOES — through the Tailscale
        # router, which rewrites the source. ICE then completed on a path through the router (a
        # prflx from the router task's address), "Consent to send expired" ~30s later, and no data
        # channel, greeting or press got through: 37 calls, 0 turns, from 2026-10-09 ~08:00Z.
        # Dev must behave like prod whatever the tester's device runs. Every answer passes here —
        # a re-offer on a live connection (Pipecat's "Reusing existing connection") included.
        # With no srflx/relay at all (local dev, no STUN) the host candidates are the only way in
        # and are sent as they are.
        # T-8 (FR-005): the answer's id is now the call's current id. Every answer passes here, a
        # restart's included (the vendor re-keys on each), so the 5-most-recent window slides.
        answered_pc_id = answer.get("pc_id")
        answered_map = getattr(handler, "_pcs_map", None)
        answered_connection = (
            answered_map.get(answered_pc_id)
            if answered_pc_id and isinstance(answered_map, dict)
            else None
        )
        answered_binding = _call_bindings.get(answered_connection) if answered_connection else None
        if answered_binding is not None and answered_pc_id:
            answered_binding.note_pc_id(str(answered_pc_id))
        sent_sdp, withheld = _withhold_host_candidates(str(answer.get("sdp", "")))
        if withheld:
            answer["sdp"] = sent_sdp
        # What each side offered, so a call whose media never arrives can be diagnosed from the
        # logs: an answer with no public (srflx/relay) candidate is unreachable from any caller
        # off this network, and a slow answer points at STUN gathering timing out. The answer's
        # counts are what the caller was actually sent.
        answered = _candidate_types(sent_sdp)
        # T-1b (FR-004): a restart's answer names the NEW connection id; the line also carries the
        # id the call started with so one search finds the whole call. The call id only: no
        # address, no subject (FR-064, FR-080).
        line_call_id = (
            listed_binding.call_id if listed_binding is not None else None
        ) or started_call_id
        logger.info(
            "voice offer %s answered in %.2fs: caller candidates %s, answer candidates %s, "
            "host candidates withheld %d, call_id=%s",
            answer.get("pc_id"),
            time.monotonic() - answer_started,
            _candidate_types(webrtc_request.sdp),
            answered,
            withheld,
            line_call_id,
        )
        if not answered.get("srflx") and not answered.get("relay"):
            logger.warning(
                "voice offer %s: answer has no public candidate — a caller off this network "
                "cannot reach it (check STUN: voice_stun_servers), call_id=%s",
                answer.get("pc_id"),
                line_call_id,
            )
        return answer

    @app.patch("/webrtc/offer")
    async def webrtc_ice_patch(request: Request) -> dict[str, str]:
        """Trickle ICE: add the caller's late candidates to its call's current path (audit N4).

        The iOS SDK sends what it gathers after the offer here, with the offer's own headers. The
        same permission check as a restart, minus the ``jti`` record: the artifact must verify
        (401) and name the call's own subject and session (403), and checking it consumes
        nothing, since the SDK sends the restart offer's artifact again with each patch. Only
        the call's current pc_id is patched: a path that is gone or that a restart replaced is
        410, and its candidates never reach the new path. No kill switch, drain or capacity
        check: a patch admits no call. Logs the count and call id only, never a candidate
        (FR-064, FR-080).
        """
        try:
            artifact = verifier.verify(
                _permission_header(request), now=time.time(), monotonic_now=time.monotonic()
            )
        except PermissionRejected as exc:
            raise HTTPException(
                status_code=401, detail=f"permission artifact {exc.reason.value}"
            ) from exc
        try:
            body: Any = await request.json()
        except ValueError:
            raise HTTPException(status_code=400, detail=_BAD_OFFER) from None
        pc_id, candidates = _validated_ice_patch(body)
        handler: SmallWebRTCRequestHandler = app.state.webrtc_handler
        live_pcs = getattr(handler, "_pcs_map", None)
        connection = live_pcs.get(pc_id) if isinstance(live_pcs, dict) else None
        binding = _call_bindings.get(connection) if connection is not None else None
        if (
            connection is None
            or getattr(connection, "pc_id", None) != pc_id
            or (binding is not None and binding.ended)
        ):
            raise HTTPException(status_code=410, detail=_CALL_ENDED)
        if (
            binding is None
            or artifact.subject != binding.subject
            or artifact.session_id is None
            or artifact.session_id != binding.session_id
        ):
            # No session id is no match, as for a restart (_check_restart_identity).
            raise HTTPException(status_code=403, detail=_RESTART_NOT_PERMITTED)
        if binding.ice_pc_id != pc_id:
            binding.ice_pc_id, binding.ice_candidates = pc_id, 0
        if binding.ice_candidates + len(candidates) > _ICE_CANDIDATES_PER_PATH:
            raise HTTPException(status_code=400, detail=_TOO_MANY_CANDIDATES)
        # Counted before the await, so concurrent patches cannot pass the cap together.
        binding.ice_candidates += len(candidates)
        patch = SmallWebRTCPatchRequest(
            pc_id=pc_id,
            candidates=[
                IceCandidate(candidate=sdp, sdp_mid=mid, sdp_mline_index=index)  # type: ignore[arg-type]
                for sdp, mid, index in candidates
            ],
        )
        try:
            await handler.handle_patch_request(patch)
        except Exception as exc:
            logger.warning(
                "voice ice patch failed (%s), call_id=%s", type(exc).__name__, binding.call_id
            )
            raise HTTPException(status_code=500, detail=_ICE_PATCH_FAILED) from None
        logger.debug("voice ice patch: %d candidates, call_id=%s", len(candidates), binding.call_id)
        return {"status": "success"}

    return app


app = create_app()
