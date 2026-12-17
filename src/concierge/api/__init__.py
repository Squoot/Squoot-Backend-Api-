"""FastAPI text-chat entrypoint — the text concierge (milestone M-AI1).

Exposes:
- ``GET  /healthz``  — liveness for ECS/ALB.
- ``POST /v1/chat``  — a conversation turn; streams tokens + structured action results over SSE.

The signed-in user's ``Principal`` is resolved from the request (bearer) and injected out-of-band
into the graph's ``RunnableConfig`` — never passed to the model as content (FR-011).

This endpoint is also the voice stage's brain bridge (ADR-0012): ``svc_voice`` posts the final
transcript here with the user's forwarded JWT and maps the SSE events onto audio + RTVI cards. One
brain, two modalities (INV-011) — so nothing here may assume a text client.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping
from contextlib import aclosing, asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import FastAPI, Header, HTTPException, status
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from sse_starlette.sse import EventSourceResponse

from concierge.agent_ui import (
    approval_surface_id,
    confirm_surface_id,
    delete_surface,
    hold_of_confirm_surface,
    supports_catalog,
)
from concierge.agent_ui.actions import (
    CardAction,
    MalformedAction,
    RendererError,
    action_words,
    approval_report_for,
    confirm_answer,
    is_approval_report_action,
    is_payment_report_action,
    payment_report_for,
    read_renderer_message,
    reduced_approval_report,
    reduced_payment_report,
    stale_confirm_hold,
)
from concierge.agent_ui.cards import (
    approval_request,
    booking_summary,
    clash_card,
    confirm_card,
    new_surface_id,
    opening_cards,
    providers_of,
    service_menu,
    slot_pickers,
    venue_list,
)
from concierge.agent_ui.catalog import checked
from concierge.api.auth import CurrentPrincipal, refuse_unverified_auth_in_production
from concierge.api.call_flow import ToolFlowCallbacks, gate_hold_id, record_gate_verdict
from concierge.api.events import (
    ChatRequest,
    EventType,
    SessionEndRequest,
    SessionSeedRequest,
    TitleRequest,
    TitleResponse,
    VoiceContext,
    VoiceContextBooking,
    sse,
)
from concierge.api.handle_scrub import scrub_payload, scrub_reply
from concierge.api.heard import (
    apply_replies_heard,
    keep_spoken_reply,
    parse_replies_heard,
    spoken_reply_of,
)
from concierge.api.ratelimit import RateLimiter, build_chat_limiter
from concierge.api.relay import (
    ReplyCut,
    ask_to_repeat_sentence,
    parse_reply_cut,
    reply_unheard,
)
from concierge.api.suggestion_tap import TapTurn, resolve_tap
from concierge.api.thread_history import ThreadLoad, load_named_thread
from concierge.api.turns import ThreadRuns
from concierge.api.voice_history import VoiceHistory, VoiceTurn, conversation_id_of
from concierge.api.wait_lines import WaitLines
from concierge.brain.caller_pick import FIXED_REPLY_MARK, OPTIONS_INSTEAD_MARK
from concierge.brain.consent import HEARD_KEY
from concierge.brain.graph import NEXT_STEP_MARK, backend_now, model_factory_of, stamp_receipt
from concierge.brain.repeat_ask import model_ask_to_repeat
from concierge.brain.screen_claim import CARD_FOR_REPLY_MARK
from concierge.brain.spoken import SPOKEN_MARK
from concierge.brain.title import Titler, make_titler
from concierge.config import (
    LOCATION_ACCURACY_CONFIG_KEY,
    LOCATION_CONFIG_KEY,
    LOCATION_STATUS_CONFIG_KEY,
    MODALITY_CONFIG_KEY,
    SUGGESTION_CONFIG_KEY,
    SUGGESTION_EVIDENCE_CONFIG_KEY,
    TIMEZONE_CONFIG_KEY,
    get_settings,
)
from concierge.conversation_history import HistoryClient, HttpHistoryClient
from concierge.location import get_last_location_store, parse_accuracy, parse_location_status
from concierge.memory import checkpointer, thread_id
from concierge.observability import (
    TurnTrace,
    callbacks,
    configure_tracing,
    flush,
    trace_metadata,
)
from concierge.observability.call_flow import (
    bind_call_flow,
    call_sequence,
    flow_id,
    release_call_flow,
)
from concierge.observability.connections import turn_timing
from concierge.observability.conversation_log import (
    ConversationRecorder,
    configure_conversation_log,
    conversation_log,
    shutdown_conversation_log,
)
from concierge.observability.logging import configure_log_hygiene
from concierge.suggestions import SuggestionStore, get_suggestion_store, is_suggestion_id
from concierge.tools.backend import BackendError, CallerProfile
from concierge.tools.capabilities import my_bookings
from concierge.tools.contracts import Booking
from concierge.tools.handles import get_handle_store
from concierge.tools.last_options import OPTION_SOURCE_TOOLS, OPTION_TOOLS, SHOW_LAST_OPTIONS
from concierge.tools.prepaid import (
    APPROVAL_OPEN_KEY,
    APPROVAL_REQUEST_KEY,
    PAYMENT_OUTCOME_MARK,
    ApprovalReport,
    PaymentReport,
    known_prepaid,
    stale_approval_sentence,
    stale_report_sentence,
)
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

logger = logging.getLogger(__name__)

VOICE_CONTEXT_BOUND_SECONDS = 1.5
"""How long ``GET /v1/voice/context`` waits for its backend reads (brain-voice-warm-path FR-015, A6).

The gateway waits 2 s for the whole answer, and each backend read may take up to 2.5 s
(``backend_timeout_seconds``). Read in turn, one slow read cost the call its whole context: the
gateway gave up, and the conversation opened with no name, date or bookings. At this bound a read
still running is answered as unavailable, and the gateway still has 500 ms for the network both
ways. A partial context at 1.5 s is better than none at 2 s."""

# Closed set (FR-020/INV-011): an unrecognised caller-supplied value must never reach a trace tag
# verbatim, so it falls back to "text" rather than propagating arbitrary strings into Langfuse.
_MODALITIES = frozenset({"text", "voice"})


def _resolve_modality(raw: str | None) -> str:
    """Normalise the ``X-Modality`` header to a closed set, defaulting unset/unknown to ``text``."""
    if raw is None:
        return "text"
    candidate = raw.strip().lower()
    return candidate if candidate in _MODALITIES else "text"


def _resolve_location(raw: str | None) -> tuple[float, float] | None:
    """Parse ``X-User-Location: <lat>,<lng>`` into coordinates, or ``None`` if it is not usable.

    Defensive in the same way as :func:`_resolve_modality`, and for a stronger reason: this value is
    asserted by the client with no signature behind it, so every failure mode has to end in
    ``None`` rather than in something a caller chose. Anything malformed, out of range, or not a
    number is dropped silently — a missing location is a supported state (the concierge simply asks
    where to search), so there is nothing to gain by surfacing an error for a bad one.

    NaN and the infinities are rejected explicitly: they survive ``float()`` and would slip past a
    naive range check, since every comparison against NaN is false.
    """
    if raw is None:
        return None
    parts = raw.split(",")
    if len(parts) != 2:
        return None
    try:
        lat, lng = float(parts[0]), float(parts[1])
    except ValueError:
        return None
    if not (math.isfinite(lat) and math.isfinite(lng)):
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0):
        return None
    return lat, lng


def _resolve_timezone(raw: str | None) -> str | None:
    """Parse ``X-Timezone`` into an IANA zone name, or ``None`` if it is not one.

    Validated against the real tz database rather than pattern-matched, because a plausible-looking
    but unknown zone ("Australia/Brisbayne") would pass any regex and then raise from ``ZoneInfo``
    later — at the moment a date is being resolved, which is the one moment that must not fail.

    Dropped silently when unusable, like the location above: absent is a supported state (the date
    then resolves from a business location, or falls back to UTC), so there is nothing to surface.
    """
    if raw is None or not raw.strip():
        return None
    candidate = raw.strip()
    try:
        ZoneInfo(candidate)
    except (ZoneInfoNotFoundError, ValueError):
        return None
    return candidate


def _flag(raw: str | None) -> bool:
    """Read a boolean request header. Absent, empty, or anything but ``true`` reads as false.

    Deliberately strict rather than permissive: a value it does not recognise leaves behaviour
    unchanged rather than guessing. Every header read through here is client-asserted, so each one
    may only make the service MORE cautious or change something cosmetic — never widen what a turn
    may do.
    """
    return raw is not None and raw.strip().lower() == "true"


def _caller_words(request: ChatRequest, *, delegated: bool) -> str | None:
    """The caller's own words behind a delegated ``message`` (``ChatRequest.caller_words``), or
    ``None``: not delegated, no message, or nothing but whitespace. Widens nothing a turn may do —
    they are words, read exactly as ``message`` already is, and never identity."""
    if not delegated or request.message is None or request.caller_words is None:
        return None
    return request.caller_words.strip() or None


def _delegated_message(caller_words: str, request: str) -> str:
    """The message a new delegated turn is read as: the caller's own words first, the voice agent's
    wording of them after as a hint (P12). On 2026-10-09 a caller asked for "next week" and the
    agent's request said only the place, so the brain searched today. Its wording still rides along
    because it may carry what the caller said a turn earlier ("the second one"). An empty or
    identical wording adds nothing, so the caller's words go alone."""
    hint = request.strip()
    if not hint or hint.casefold() == caller_words.casefold():
        return caller_words
    return (
        f"{caller_words}\n\n"
        f'[The voice agent passed this on as: "{hint}". Go by the caller\'s own words above; use '
        "the agent's version only for what they leave unclear.]"
    )


_TURN_RECURSION_LIMIT = 60
"""How many graph steps one turn may take (an agent pass and a gate pass are two). The library's
default is thousands, and a model that kept proposing a refused hold ran at it for minutes (#273).
A real turn takes a handful of tool rounds, well inside this."""

_RUNAWAY_TURN_LINE = "Sorry, I got stuck on that. Could you say it again?"
"""What a turn that ran into :data:`_TURN_RECURSION_LIMIT` ends on: fixed, never an error."""

_MAX_INTERRUPTED_RESTATES = 1
"""How many times one hold's question is re-stated over a barge-in before the caller's words are
read. On 2026-11-27 the Go voice gateway reported a barge-in whenever the caller pressed during
reply audio; a caller who talked over the long readback heard it again, talked over it again, and
heard it nine times in two calls without one word read — only taps ever committed. Once they have
had the question re-stated, their next words answer it, judged by ``classify_confirmation`` as any
answer is, with one exception (#270): a bare yes over a readback still not fully heard is never
consent. The readback is not said again; one short question is asked in its place
(``GATE_SHORT_ASKED``), and only an explicit yes, or a bare yes to that question once it was heard
in full, commits."""


def _gate_restates(gate: Any) -> int:
    """How many times the armed gate's question was re-stated over a barge-in (``RESTATES_KEY``,
    counted in the checkpoint by ``confirm``)."""
    from concierge.brain.graph import RESTATES_KEY

    count = gate.get(RESTATES_KEY) if isinstance(gate, dict) else None
    return count if isinstance(count, int) and not isinstance(count, bool) else 0


def _must_restate_gate(
    tapped: bool,
    previous_turn_interrupted: bool,
    *,
    restates: int = 0,
    gate_unheard: bool = False,
    clear_yes: bool = False,
    model_decides: bool = False,
) -> bool:
    """Whether a pending gate must be re-stated instead of answered by this turn.

    Only words are withheld. The Book tap on the armed hold's card (``tapped``) is exempt: the tap
    is proof the user saw the action, so an interrupted turn says nothing about their intent — and
    withholding it would strand the very affordance built to resolve the gate unambiguously.

    A barge-in (``previous_turn_interrupted``) re-states the question only until it has been
    re-stated once for this hold (``restates``, :data:`_MAX_INTERRUPTED_RESTATES`), and never over
    a clear yes (``clear_yes``: the caller's own words, a yes that says to act). A bare "yes" is
    still re-stated over once: it may answer the question before, one that played into a gap.
    On the 2026-11-30 dev calls the caller pressed over the readback's tail and said "Yes, go ahead
    and book it" and "Yes, go ahead and add me to the waitlist"; each was thrown away for a
    restatement and the caller had to say yes again. The press is the Go gateway's barge-in, not
    proof the question went unheard, and the card is on screen while it plays. A question that
    never reached the client at all (``gate_unheard``, ``api/turns.py``) is re-stated every time:
    nobody heard it, so nothing said yet can answer it.
    """
    if tapped:
        return False
    if gate_unheard:
        return True
    if model_decides:
        # The model decides (#286): a barge-in is a fact it is given with the caller's words
        # (``consent.HEARD_KEY``), never a reason to withhold them.
        return False
    if clear_yes:
        return False
    return previous_turn_interrupted and restates < _MAX_INTERRUPTED_RESTATES


def _is_clear_yes(
    gate: Any, message: str | None, *, delegated: bool, cut_heard: bool = False
) -> bool:
    """Whether an answer at an armed gate is a yes the caller's own words make clear.

    By default a yes that says to act (``is_explicit_consent``): a bare "yes" over a barge-in of
    unknown extent may answer the question before. The relaxed reading (any yes
    ``classify_confirmation`` reads) is for a reply the relay gateway's cut fact says the caller
    HEARD (``cut_heard``: ``X-Previous-Reply-Cut`` came and :func:`~concierge.api.relay.reply_unheard`
    is false). A reply that played too little, to an unknown total, or came with a header that does
    not parse is not heard, so a bare "yeah" over it is restated once (#270): an explicit yes still
    proceeds (voice-gateway-relay-only FR-023).

    A delegated message is the voice agent's wording and is never a yes (``delegated_answer``)."""
    from concierge.brain.graph import Confirmation, classify_confirmation, is_explicit_consent

    if delegated or message is None or not isinstance(gate, dict):
        return False
    if cut_heard:
        return classify_confirmation(message, gate.get("action")) is Confirmation.YES
    return is_explicit_consent(message, gate.get("action"))


def _is_bare_yes(gate: Any, message: str | None, *, delegated: bool) -> bool:
    """Whether an answer at an armed gate is a yes in the caller's own words that does NOT say to
    act ("yeah", "sure", "yes"), and asks for nothing else. A yes the gate would read as consent
    but that a readback not fully heard cannot carry (#270)."""
    from concierge.brain.graph import Confirmation, carries_new_request, classify_confirmation

    if delegated or message is None or not isinstance(gate, dict):
        return False
    if classify_confirmation(message, gate.get("action")) is not Confirmation.YES:
        return False
    return not carries_new_request(
        message, str(gate.get("summary") or ""), action=gate.get("action")
    )


def _gate_marked_unheard(gate: Any) -> bool:
    """Whether the armed gate's interrupt says its last question was not fully heard, as the
    brain marked it in the checkpoint (``GATE_UNHEARD_CARRIED``)."""
    return isinstance(gate, dict) and gate.get(_UNHEARD_KEY) is True


def _gate_config(
    principal: Principal, tid: str, modality: str, caller_timezone: str | None
) -> dict[str, Any]:
    """The config a marker resume needs, before the turn's full one exists: identity and the
    thread, and the two hints the brain reads on a replay. Nothing is written for it (no location,
    no greeting)."""
    return {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: principal,
            "thread_id": tid,
            MODALITY_CONFIG_KEY: modality,
            TIMEZONE_CONFIG_KEY: caller_timezone,
        },
        "recursion_limit": _TURN_RECURSION_LIMIT,
    }


# What ``confirm`` adds to a gate's interrupt on a re-ask: the side model's reply ("Sorry, was that
# a yes?") and why it was asked. Every client speaks ``assistant_reply`` in place of the summary.
_RE_ASK_KEYS = frozenset({"assistant_reply", "clarification_needed"})
# What the brain adds to a gate's interrupt for this module alone: the approval request's facts and
# the mark that one was raised. Neither goes out on the ``confirm`` event.
_APPROVAL_KEYS = frozenset({APPROVAL_REQUEST_KEY, APPROVAL_OPEN_KEY})
# The brain's mark that the reply that last asked the gate was not fully heard (``UNHEARD_KEY``): read
# here to decide a turn, never sent. Spelt out so the wire filter needs no import of the graph.
_UNHEARD_KEY = "readback_unheard"
# The schedule clashes whose cards go out with a readback (``brain/clashes.py``'s
# ``CLASH_CARDS_KEY``): sent as cards, never on the ``confirm`` event.
_CLASH_CARDS_KEY = "clash_cards"


def _clash_cards(notes: Any) -> list[dict[str, Any]]:
    """The card of each schedule clash in ``notes`` (owner decision 2026-12-12, golden CL-05),
    built in code from the notes the schedule check made. A note that is not one, or a card the
    catalog refuses, is left out (INV-005)."""
    cards: list[dict[str, Any]] = []
    for note in notes if isinstance(notes, list) else []:
        messages = clash_card(note) if isinstance(note, dict) else None
        card = checked(messages, card="ScheduleClash") if messages is not None else None
        if card is not None:
            cards.append(card)
    return cards


def _confirm_card_event(gate: Any) -> dict[str, str] | None:
    """The ConfirmBooking card for an armed gate's hold, as an ``action`` event, or ``None`` when
    the gate names no hold or the card fails the catalog check (`concierge-agent-ui` FR-012)."""
    if not isinstance(gate, dict) or not gate.get("hold_id"):
        return None
    card = checked(
        confirm_card(str(gate["hold_id"]), str(gate.get("action") or "")),
        card="ConfirmBooking",
    )
    return sse(EventType.ACTION, card) if card is not None else None


def _card_down_event(hold_id: str) -> dict[str, str] | None:
    """The ``deleteSurface`` that takes ``hold_id``'s confirm card down (FR-014)."""
    card = checked([delete_surface(confirm_surface_id(hold_id))], card="deleteSurface")
    return sse(EventType.ACTION, card) if card is not None else None


def _approval_down_event(hold_id: str) -> dict[str, str] | None:
    """The ``deleteSurface`` that takes ``hold_id``'s approval request down."""
    card = checked([delete_surface(approval_surface_id(hold_id))], card="deleteSurface")
    return sse(EventType.ACTION, card) if card is not None else None


def _approval_request_event(facts: Any) -> dict[str, str] | None:
    """The ApprovalRequest card for a hold's facts, as an ``action`` event, or ``None`` when the
    facts are not a hold's or the card fails the catalog check."""
    if not isinstance(facts, dict) or not facts.get("hold_id"):
        return None
    try:
        message = approval_request(facts)
    except (KeyError, TypeError):
        return None
    card = checked(message, card="ApprovalRequest")
    return sse(EventType.ACTION, card) if card is not None else None


def speak_of(payload: Any) -> str:
    """The exact sentence a voice client says for a gate: the re-ask's ``assistant_reply`` when it
    carries one, else the hold's ``summary``, each as the brain wrote it (never trimmed). Blank when
    the payload has neither, and a blank ``speak`` says nothing.

    The one place that choice is made (voice-gateway-relay-only D11): the gateway speaks it
    verbatim and reads no other field of the event, and the conversation log records the same
    pick. The brain never also streams this question as ``token`` text (``graph.py``, ``nostream``).
    """
    if not isinstance(payload, dict):
        return ""
    for key in ("assistant_reply", "summary"):
        text = payload.get(key)
        if isinstance(text, str) and text.strip():
            return text
    return ""


def _wire_gate(payload: Any) -> Any:
    """``payload`` as the ``confirm`` event carries it: without the keys only this module reads
    (the approval facts and the mark that one was raised), and with ``speak``, the sentence a voice
    client says (:func:`speak_of`). The card carries the facts."""
    if not isinstance(payload, dict):
        return payload
    wire = {
        key: value
        for key, value in payload.items()
        if key not in _APPROVAL_KEYS and key not in (_UNHEARD_KEY, _CLASH_CARDS_KEY)
    }
    wire["speak"] = speak_of(wire)
    return wire


def _gate_card_events(payload: Any, *, again: bool, before: Any = None) -> list[dict[str, str]]:
    """The armed hold's ConfirmBooking card, for a client that draws cards.

    ``again`` — the card was sent before, on an earlier turn — takes it down first, as an event of
    its own. The app keeps a card sent again under the same surface id where it first stood
    (squoot_ios FR-013), which by then can be far up the chat: on dev call d3a55502 (2026-11-27)
    the caller said they could not see the Confirm button although every re-ask had re-sent it.
    Down and then up, in two messages, draws it again beside the question that asks it. A card is
    never consent: the Book tap still names the hold, and still has to be the caller's.
    """
    if isinstance(payload, dict) and APPROVAL_REQUEST_KEY in payload:
        # The caller agreed to a held booking: the APPROVAL REQUEST goes to the app in place of the
        # confirm card (voice-gateway-relay-only FR-033, FR-035), the payment card with it. The
        # confirm card comes down the first time (it is answered by this), and a request already
        # sent comes down before it is sent again, so it is drawn beside the sentence that says
        # it was sent, not far up the chat (FR-041).
        request = _approval_request_event(payload[APPROVAL_REQUEST_KEY])
        if request is None:
            return []
        hold_id = str(payload["hold_id"])
        asked_before = isinstance(before, dict) and (
            APPROVAL_REQUEST_KEY in before or APPROVAL_OPEN_KEY in before
        )
        down = _approval_down_event(hold_id) if asked_before else _card_down_event(hold_id)
        return [*([down] if down is not None else []), request]
    if isinstance(payload, dict) and APPROVAL_OPEN_KEY in payload:
        # A re-ask after an approval request went out: the app's own card asks again (FR-040), and
        # the confirm card it replaced is not drawn back.
        return []
    card = _confirm_card_event(payload)
    if card is None:
        return []
    down = _card_down_event(str(payload["hold_id"])) if again else None
    return [*([down] if down is not None else []), card]


def _restated_gate(
    gate: Any, tid: str, session_id: str, cards: bool, *, again: bool = False
) -> list[dict[str, str]]:
    """The events that re-state an armed gate and end the turn, answering nothing.

    The question re-stated is the ACTION, never the gate's last re-ask (P9, 2026-10-09). After an
    unclear answer the saved interrupt carries the short re-ask as ``assistant_reply``, which every
    client speaks in place of the summary — so a caller who never heard the question was asked
    "Sorry, was that a yes?" about it. ``again`` draws the card afresh (:func:`_gate_card_events`).
    """
    if isinstance(gate, dict):
        gate = {key: value for key, value in gate.items() if key not in _RE_ASK_KEYS}
    payload = scrub_payload(gate, tid)
    return [
        *(_gate_card_events(payload, again=again, before=payload) if cards else []),
        sse(EventType.CONFIRM, _wire_gate(payload)),
        sse(EventType.DONE, {"session_id": session_id}),
    ]


def _asks_to_see_the_gate(
    gate: Any, message: str | None, *, delegated: bool, caller_words: str | None
) -> bool:
    """Whether a message at an armed gate asks for the proposal to be shown again ("I can't see
    the Confirm button", "resend the confirmation") rather than answering it.

    Dev call d3a55502 (2026-11-27): the voice agent passed on "The caller cannot see a Confirm
    button … Please reset or resend the booking confirmation", the gate read it as unclear, as it
    reads every delegated answer, and the caller heard only "Sorry, was that a yes?". The answer
    to such a request is the gate re-stated: the readback and its card, the hold untouched.

    Restating is never consent, so the agent's wording may ask for it even though it may never
    answer the gate (P7); either it or the caller's own words will do. What the gate itself would
    read is still the gate's: a clear yes (only ever in the caller's own, undelegated words) and
    an answer asking for something else (``carries_new_request``) reach it as before.
    """
    from concierge.brain.graph import (
        Confirmation,
        asks_to_see_the_proposal,
        carries_new_request,
        classify_confirmation,
    )

    if not isinstance(gate, dict) or message is None:
        return False
    heard = (caller_words or message) if delegated else message
    if not delegated and classify_confirmation(heard, gate.get("action")) is Confirmation.YES:
        return False
    if carries_new_request(heard, str(gate.get("summary") or ""), action=gate.get("action")):
        return False
    asked = (caller_words, message) if delegated else (message,)
    return any(text is not None and asks_to_see_the_proposal(text) for text in asked)


def _enforce_rate_limit(limiter: RateLimiter, principal: Principal) -> None:
    """Refuse a turn that exceeds the caller's allowance (F1), with a ``Retry-After``.

    Keyed on the verified ``user_id``, never on anything the request supplies — a limiter keyed by
    a client-controlled value is a limiter with an unlimited supply of fresh keys.

    Enforced here rather than in middleware because the key only exists after authentication: the
    principal is resolved by a dependency, and middleware runs before that. It also means an
    unauthenticated request is rejected by the 401 path without ever consuming an allowance.
    """
    decision = limiter.check(principal.user_id)
    if decision.allowed:
        return
    logger.warning("rate-limited a turn for user=%s", principal.user_id)
    raise HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail="too many turns; slow down",
        # Ceiling, not round: a Retry-After that rounds down to the current second invites an
        # immediate retry that is refused again.
        headers={"Retry-After": str(math.ceil(decision.retry_after_seconds))},
    )


def _caller_timezone(profile_zone: str | None, asserted: str | None) -> tuple[str, str]:
    """The clock to state the caller's date in, and an honest label for where it came from.

    Precedence, best first — the same order ``concierge.tools._caller_timezone`` uses, so the
    realtime agent's "today" and the brain's never disagree:

    1. ``caller_device`` — the IANA zone the client reported: where the caller is right now, and
       the zone the iOS app renders their calendar in. Unsigned, which is fine: a zone only picks
       a wall clock and never gates access.
    2. ``profile`` — ``users.timezone``, when the device sent none. It can be stale (they
       travelled) or a deliberate ``UTC``, so it is a fallback rather than an override.
    3. ``utc`` — a last resort, LABELLED rather than disguised. A caller near midnight may be on
       a different date than this says, which is exactly why the source travels with the value.

    Never raises: a bad zone from either source degrades to the next one.

    ``profile_zone`` is what the caller's profile read answered, or ``None`` when it had none or
    did not answer in time (``voice_context``).
    """
    if asserted and asserted.strip():
        candidate = asserted.strip()
        try:
            ZoneInfo(candidate)
        except (ZoneInfoNotFoundError, ValueError):
            logger.warning("voice client asserted an unusable timezone; falling back")
        else:
            return candidate, "caller_device"

    if isinstance(profile_zone, str) and profile_zone.strip():
        candidate = profile_zone.strip()
        try:
            ZoneInfo(candidate)
        except (ZoneInfoNotFoundError, ValueError):
            logger.warning("caller profile has an unusable timezone; falling back")
        else:
            return candidate, "profile"

    return "UTC", "utc"


async def _caller_profile(backend: Any, principal: Principal, *, need_name: bool) -> CallerProfile:
    """The caller's profile, read once for both the greeting name and the zone (FR-014).

    Through the backend's ``caller_profile`` when it has one (the real client and the stub both
    do). A backend without it is asked the two older questions instead, the name only when the
    token carried none, as before.
    """
    reader = getattr(backend, "caller_profile", None)
    if reader is not None:
        profile: CallerProfile = await reader(principal)
        return profile
    name = None
    name_getter = getattr(backend, "caller_given_name", None)
    if need_name and name_getter is not None:
        name = await name_getter(principal)
    zone_getter = getattr(backend, "caller_timezone", None)
    zone = await zone_getter(principal) if zone_getter is not None else None
    return CallerProfile(given_name=name, timezone=zone)


async def _handled_bookings(
    principal: Principal, backend: Any, scope: str
) -> list[tuple[Booking, str]]:
    """The caller's upcoming bookings, each with the handle its ``booking_ref`` reaches the vendor
    as (FR-021c). The handles are minted together, not one awaited call after another."""
    bookings = await my_bookings(principal, backend)
    store = get_handle_store()
    handled = await asyncio.gather(
        *(store.substitute(scope, {"booking_ref": b.booking_ref}) for b in bookings)
    )
    return [(b, h["booking_ref"]) for b, h in zip(bookings, handled, strict=True)]


def _read_outcome(read: asyncio.Task[Any]) -> str:
    """``answered``, ``failed`` (a backend refusal) or ``timed_out`` (still running at the bound).

    Anything else a read raised is raised here, so it fails the request exactly as it did when the
    reads were awaited in turn.
    """
    if not read.done() or read.cancelled():
        return "timed_out"
    error = read.exception()
    if error is None:
        return "answered"
    if isinstance(error, BackendError):
        return "failed"
    raise error


def _build_backend() -> Any:
    """Pick the backend implementation (AI-D3).

    Stubs by default; with ``CONCIERGE_USE_STUB_TOOLS=false`` this returns the real
    :class:`~concierge.tools.backend_http.HttpBackend`, behind the same ``BookingBackend``
    protocol — which is why only this function changes.

    **The refusal below is load-bearing (FR-010).** ``Settings``' own validator already refuses an
    unstubbed configuration with no backend location, but only outside dev/test. Now that a real
    client exists to construct, this check is the only thing standing between an empty base URL and
    a client built over it, so it is made here too and it names the setting.
    """
    from concierge.tools.backend import StubBackend

    settings = get_settings()
    if settings.use_stub_tools:
        return StubBackend()

    if not settings.backend_base_url:
        raise RuntimeError(
            "CONCIERGE_USE_STUB_TOOLS=false but CONCIERGE_BACKEND_BASE_URL is not set — the real "
            "backend client has nowhere to send requests. Set CONCIERGE_BACKEND_BASE_URL, or "
            "leave stub mode on."
        )

    from concierge.tools.backend_http import HttpBackend

    return HttpBackend(
        base_url=settings.backend_base_url,
        timeout=settings.backend_timeout_seconds,
        write_timeout=settings.backend_write_timeout_seconds,
        default_search_radius_km=settings.search_default_radius_km,
        taxonomy_ttl_seconds=settings.taxonomy_cache_ttl_seconds,
        coverage_ttl_seconds=settings.coverage_cache_ttl_seconds,
        keepalive_seconds=settings.outbound_keepalive_seconds,
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build the long-lived graph once per process.

    The checkpointer holds a Redis connection pool and the graph binds the tools — both are
    per-process, not per-request. The real backend's coverage lists are kept warm by a background
    task started here and never awaited: startup must not depend on the backend answering.

    The turn path is warmed here too, before the first request (``api/warm_up.py``): bounded by
    ``WARM_UP_BOUND_SECONDS`` and never a reason to refuse a start (INV-006).
    """
    logging.basicConfig(level=get_settings().log_level.upper())
    # Pin the vendor (loguru) sink too: basicConfig does not configure it, and its
    # DEBUG default prints caller transcripts and synthesised replies (FR-012).
    configure_log_hygiene(get_settings().log_level)
    refuse_unverified_auth_in_production()
    configure_tracing()
    configure_conversation_log()

    from concierge.api.warm_up import warm_up
    from concierge.brain.graph import build_graph
    from concierge.tools import build_tools
    from concierge.tools.compact_schemas import model_catalog

    backend = _build_backend()
    app.state.backend = backend
    # One client to squoot_be's history routes for the process, built only while a voice call's
    # history is the brain's to write (`api/voice_history.py`) and closed with the app.
    history_client = _build_history_client()
    _install_voice_history(app, history_client)
    async with checkpointer() as saver:
        app.state.graph = build_graph(backend, checkpointer=saver)
        keep_warm = getattr(backend, "keep_coverage_warm", None)  # the stub has nothing to warm
        warmer = asyncio.create_task(keep_warm()) if keep_warm is not None else None
        # The turn path, readied before the first request (brain-voice-warm-path FR-008): both
        # tiers' models, the mantle bearer, a provider connection, the tracing code. Bounded, and
        # degrade-only: a step that fails is logged and done on first use, as before (FR-010).
        # The catalog is a second build of the graph's own, with its names: the model it binds is
        # the one every agent pass is handed.
        try:
            await warm_up(model_catalog(build_tools(backend)))
        except Exception:
            logger.exception("warm-up failed; the first turn sets up as it always did")
        try:
            yield
        finally:
            if warmer is not None:
                warmer.cancel()
            # Before the checkpointer closes: a run whose client the shutdown cut off still saves
            # what it did (`api/turns.py`).
            await app.state.thread_runs.drain()
            # Rows a turn left being written finish (bounded) before their client closes.
            if app.state.voice_history is not None:
                await app.state.voice_history.drain(VOICE_HISTORY_DRAIN_SECONDS)
            if history_client is not None:
                await history_client.aclose()
            flush()
            await asyncio.to_thread(shutdown_conversation_log)


VOICE_HISTORY_DRAIN_SECONDS = 10.0


def _build_history_client() -> HttpHistoryClient | None:
    """The history client the brain writes a voice call's turns through, or ``None`` while it is
    off: it needs ``history_enabled``, the service secret squoot_be authenticates this service by,
    and a squoot_be URL (``voice-gateway-relay-only`` FR-025)."""
    settings = get_settings()
    if not (settings.history_enabled and settings.voice_service_secret):
        return None
    if not settings.history_backend_url:
        logger.warning(
            "voice history is on but no squoot_be URL is configured: nothing will be recorded"
        )
        return None
    return HttpHistoryClient(
        settings.history_backend_url, service_secret=settings.voice_service_secret
    )


def _install_voice_history(app: FastAPI, client: HistoryClient | None) -> None:
    """Put the history client and the writer over it on ``app.state``; both ``None`` when off."""
    app.state.history_client = client
    # The titler is read from the app at the time it is used, so it is the one the app has.
    app.state.voice_history = (
        VoiceHistory(client, lambda words, reply: app.state.titler(words, reply))
        if client is not None
        else None
    )


def create_app(
    graph: Any = None,
    backend: Any = None,
    titler: Titler | None = None,
    history_client: HistoryClient | None = None,
    suggestions: SuggestionStore | None = None,
) -> FastAPI:
    """Build the FastAPI app.

    ``graph`` lets tests inject a pre-built graph (typically over a scripted ``model_factory``, see
    ``brain/graph.py``) and skip ``lifespan`` — so ``/v1/chat`` is fully testable without AWS. The
    real entrypoint (``app`` below) always goes through ``lifespan``.

    ``backend`` (`realtime-voice-front` #96, FR-003/FR-004) lets tests inject a
    :class:`~concierge.tools.backend.BookingBackend` for ``GET /v1/voice/context`` the same way
    ``graph`` is injected for ``/v1/chat`` — both skip ``lifespan``'s real construction. Defaults to
    the SAME stub ``lifespan`` would build when omitted (mirrors ``graph``'s own fallback shape:
    every existing ``create_app(graph=...)`` call site that never touches the new endpoint keeps
    working unchanged, and one that does gets a working default rather than an ``AttributeError``
    reading ``app.state.backend``).

    ``titler`` (`concierge-chat-history` FR-007) writes ``POST /v1/conversation/title``'s answer;
    omitted, it is the fast tier's model, built on the first title asked for.

    ``history_client`` lets tests inject the client a voice call's history is written through (no
    network); like the real one, built by ``lifespan``, it is used only while history is on.

    ``suggestions`` lets tests inject the store a tapped suggestion is read from; omitted, it is
    the process-wide one (:func:`~concierge.suggestions.get_suggestion_store`), built on the first
    tap, so with ``suggestion_taps_enabled`` off nothing is ever built.
    """
    app = FastAPI(title="Squoot Concierge", version="0.0.0", lifespan=None if graph else lifespan)
    # Per-app, not a module singleton: two apps in one process must not share buckets (F1).
    app.state.chat_limiter = build_chat_limiter()
    # Every graph run goes through this: one at a time per thread, and never cut by its client.
    app.state.thread_runs = ThreadRuns()
    # The timer the voice wait lines count with (`api/wait_lines.py`); tests drive time through it.
    app.state.wait_sleep = asyncio.sleep
    if graph is not None:
        app.state.graph = graph
    app.state.backend = backend if backend is not None else _build_backend()
    app.state.titler = titler if titler is not None else make_titler()
    app.state.suggestions = suggestions
    settings = get_settings()
    _install_voice_history(
        app,
        history_client if settings.history_enabled and settings.voice_service_secret else None,
    )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/voice/context")
    async def voice_context(
        principal: CurrentPrincipal,
        x_timezone: str | None = Header(default=None),
    ) -> VoiceContext:
        """The realtime voice preload: identity + upcoming bookings, nothing else (FR-003/FR-005).

        Read-only, and adds NO business logic of its own: ``my_bookings`` (``tools/capabilities.py``)
        already scopes bookings to the verified principal, so this is a thin authenticated read over
        it, exactly like ``/v1/chat`` is a thin authenticated entry into the graph.

        Fail-closed (T-006): ``CurrentPrincipal`` is the SAME dependency ``/v1/chat`` uses
        (``api.auth.require_principal``) — no bearer, or one that fails verification, raises 401
        before this body ever runs. There is no code path here that returns a preload without a
        verified ``Principal``.

        The response is built field-by-field from ``Booking`` (T-008/FR-005/INV-006) rather than by
        serializing the model directly — deliberately, so a field added to ``Booking`` later (a
        price, a slot) does not silently start riding into a realtime session; a new preload field
        requires a new line here, not an accidental one.

        FR-021c (T-7, #110): ``booking_ref`` is substituted for a handle here, on the SAME terms
        as every other read tool's outbound seam (``tools/__init__.py::_substitute_all``) — this is
        one-way seeding the model never sends back (no ``resolve`` call is ever made against it),
        but INV-003 still binds: it names the same identifier the handle layer already substitutes
        wherever else a ``Booking`` reaches a vendor, so leaving this ONE path unsubstituted would
        be the same identifier, same vendor boundary, just a different door. Scoped by
        ``principal.user_id`` rather than a conversation/thread id (FR-020's usual key): this
        endpoint takes no ``session_id`` and the voice stage never computes a ``thread_id`` (that
        derivation is brain-side, ``memory.thread_id``, and ``transport/`` may not import
        ``concierge.brain``) — a per-user key still satisfies INV-001 (never crosses callers) and
        still expires with ``settings.conversation_ttl_minutes`` via the same store.

        The gateway waits 2 s for this answer (brain-voice-warm-path). So the bookings and the
        profile are read at once, and the profile once, for both the name and the zone
        (FR-013, FR-014). The answer comes within :data:`VOICE_CONTEXT_BOUND_SECONDS` however slow
        the backend is, and a read still running then degrades exactly as a failed read does
        (FR-015). For the same backend answers, the context is what it always was (FR-016).
        """
        started = time.monotonic()
        backend = app.state.backend
        # Not `conversation_id_of(config)` — there is no `RunnableConfig`/thread id at this HTTP
        # boundary. See the docstring above for why a user-scoped key is the correct substitute.
        scope = f"voice-preload:{principal.user_id}"
        # The two reads at once, and the profile once (brain-voice-warm-path FR-013, FR-014). The
        # bookings read does not depend on the profile (it takes no caller zone), so reading them
        # together changes no answer, only how long the answer takes. A read still running at the
        # bound is answered as unavailable, exactly as a failed read is (FR-015), and is cancelled
        # rather than left running behind the response (EC-011).
        bookings_read = asyncio.ensure_future(_handled_bookings(principal, backend, scope))
        profile_read = asyncio.ensure_future(
            _caller_profile(backend, principal, need_name=not principal.display_name)
        )
        reads = (bookings_read, profile_read)
        try:
            _, pending = await asyncio.wait(reads, timeout=VOICE_CONTEXT_BOUND_SECONDS)
        finally:
            for read in reads:
                read.cancel()
        if pending:
            await asyncio.wait(pending)

        # The bookings read is ALLOWED TO FAIL without taking the name with it.
        #
        # `display_name` comes off the verified principal and is always available; the bookings
        # come from the backend and need an outbound credential the delegation-token work (T-8,
        # #111) has not shipped, so today they 403 against a real backend. Letting that propagate
        # made the whole endpoint 500, the voice preload fetch return None, and the agent open
        # every call not knowing who it was talking to — a greeting lost to a failure in an
        # unrelated field.
        #
        # Degrading here matches what the contract table already requires of the CALLER when this
        # endpoint is unavailable ("seed instructions only"): partial context beats none, and the
        # name is the half that always works. An empty booking list is explicit rather than
        # absent, which is EC-008's own rule — silence is what invites an invented booking. A read
        # that ran out of time degrades the same way (A7): there is no "unknown" marker.
        bookings_outcome = _read_outcome(bookings_read)
        handled: list[tuple[Booking, str]] = []
        if bookings_outcome == "answered":
            handled = bookings_read.result()
        elif bookings_outcome == "failed":
            logger.info(
                "voice context: bookings unavailable for this caller (%s) — seeding the name only",
                bookings_read.exception(),
            )
        # The name: the token's claim if it has one, else the caller's own profile.
        #
        # The delegation token carries no name claim at all — `sub`, `uid`, `roles`, `sid` and
        # timestamps — so `_display_name` finds nothing and the concierge opened every call not
        # knowing who it was speaking to. The name is not a claim to add: it is profile data that
        # changes without the token changing.
        #
        # The claim still WINS when present. The profile is read either way, since the same read
        # is the caller's zone (EC-007), and it cannot fail the session: a profile read that
        # failed or ran out of time is a nameless greeting, a slightly plainer hello, not a broken
        # call.
        profile_outcome = _read_outcome(profile_read)
        profile = profile_read.result() if profile_outcome == "answered" else CallerProfile()
        display_name = principal.display_name or profile.given_name

        # WHAT DAY IT IS, stated at the top of the call rather than discovered mid-sentence.
        #
        # The incident: asked for "this Friday", the agent had no date at all. `current_date` is
        # the tool for it, but with no business chosen it can only resolve a zone from a prose
        # AREA -- and `HttpBackend.area_timezone` raises, because squoot_be has no geocoding route.
        # So the tool failed twice, the agent guessed aloud ("if today is 15 September...") and
        # made the CALLER confirm the calendar. Seeding the date costs no tool call and removes
        # the only question in the conversation the concierge should never have to ask.
        #
        # Precedence is device first, then profile, then UTC, and `timezone_source` ships
        # alongside: the device zone is where the caller is right now (client-asserted, so a clock
        # and never an authority); the profile is their home zone, the fallback without one; UTC
        # is a last resort that is honestly labelled rather than silently wrong.
        #
        # None of this resolves a BOOKING date. A business's own location still governs that, and
        # the prompt's rule to re-call `current_date` before a hold is untouched -- the zones can
        # disagree about what day it is, and the business's is the one a booking is made against.
        timezone, timezone_source = _caller_timezone(profile.timezone, x_timezone)
        now_local = datetime.now(UTC).astimezone(ZoneInfo(timezone))
        # FR-025: how long the context took and how each read ended. Outcomes only, never what a
        # read said (INV-007).
        logger.info(
            "voice context duration_ms=%d bookings=%s profile=%s",
            round((time.monotonic() - started) * 1000),
            bookings_outcome,
            profile_outcome,
        )
        return VoiceContext(
            display_name=display_name,
            current_date=now_local.date().isoformat(),
            weekday=now_local.strftime("%A"),
            timezone=timezone,
            timezone_source=timezone_source,
            bookings=[
                VoiceContextBooking(
                    booking_ref=handled_ref,
                    business_name=b.business_name,
                    service=b.service,
                    start_at=b.start_at,
                    status=b.status.name.lower(),
                )
                for b, handled_ref in handled
            ],
        )

    @app.post("/v1/chat")
    async def chat(
        request: ChatRequest,
        principal: CurrentPrincipal,
        x_modality: str | None = Header(default=None),
        x_user_location: str | None = Header(default=None),
        x_user_location_accuracy: str | None = Header(default=None),
        x_user_location_status: str | None = Header(default=None),
        x_timezone: str | None = Header(default=None),
        x_previous_turn_interrupted: str | None = Header(default=None),
        x_previous_reply_cut: str | None = Header(default=None),
        x_transcription_failed: str | None = Header(default=None),
        x_voice_greeted: str | None = Header(default=None),
        x_delegated_request: str | None = Header(default=None),
        x_history_recorded: str | None = Header(default=None),
        x_call_id: str | None = Header(default=None),
        x_turn_id: str | None = Header(default=None),
        x_replies_heard: str | None = Header(default=None),
    ) -> EventSourceResponse:
        """Run one turn and stream it (FR-001, FR-041)."""
        # The turn's pre-model time counts from here (brain-voice-warm-path FR-023).
        received_at = time.monotonic()
        # Before the graph, the model, or any tool: the point of the limit is to refuse work, and a
        # 429 raised after the SSE response has begun would arrive as a truncated stream.
        _enforce_rate_limit(app.state.chat_limiter, principal)
        if (request.message is None) == (request.a2ui_action is None):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="send exactly one of 'message' or 'a2ui_action'",
            )
        if request.a2ui_action is not None:
            try:
                read_renderer_message(request.a2ui_action)
            except MalformedAction as malformed:
                # `concierge-agent-ui` FR-023: refused before the stream starts, so the client
                # gets a status, not a truncated stream. The reason names a field, never a value.
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST, detail=str(malformed)
                ) from None
        modality = _resolve_modality(x_modality)
        location = _resolve_location(x_user_location)
        # The conversation log (`concierge-pii-egress-controls` FR-014): this turn's words and tool
        # calls, under the session the client named — the voice stage writes its side of a call
        # under the same id. A no-op when the log is off. The call and turn the voice stage named
        # (`X-Call-Id`/`X-Turn-Id`) are stamped on every record, so the two services' logs join on
        # them; a turn sent without them is its session's call, under a turn id of its own.
        tid = thread_id(principal.user_id, request.session_id)
        call_id = flow_id(x_call_id) or request.session_id
        turn_id = flow_id(x_turn_id) or uuid.uuid4().hex
        recorder = ConversationRecorder(
            conversation_log(),
            service="agents",
            channel=modality,
            session_id=request.session_id,
            thread_id=tid,
            user_id=principal.user_id,
            call_id=call_id,
            turn_id=turn_id,
            sequence=call_sequence(call_id),
        )
        # The same two ids on the turn's Langfuse trace, and the trace's id back on `turn_end`, so
        # a CloudWatch turn and its trace join either way (no-ops with tracing off).
        turn_trace = TurnTrace(call_id=call_id, turn_id=turn_id)
        words = _caller_words(request, delegated=_flag(x_delegated_request))
        # The relay gateway's facts, judged here and nowhere else (voice-gateway-relay-only D0):
        # the cut fact decides whether the previous reply counts as heard, and a transcription that
        # failed (or an empty voice message: nothing was heard either) answers nothing.
        reply_cut = parse_reply_cut(x_previous_reply_cut)
        cut_unheard = (
            reply_unheard(reply_cut)
            if reply_cut is not None
            else _flag(x_previous_turn_interrupted)
        )
        transcription_failed = _flag(x_transcription_failed) or (
            modality == "voice" and request.message is not None and not request.message.strip()
        )
        recorder.flow(
            "turn_start",
            modality=modality,
            kind="message" if request.message is not None else "a2ui_action",
            previous_turn_interrupted=_flag(x_previous_turn_interrupted),
            # Numbers only: how much of the previous reply played, never what it said.
            reply_cut=reply_cut is not None,
            reply_played_ms=reply_cut.played_ms if reply_cut is not None else None,
            reply_total_ms=reply_cut.total_ms if reply_cut is not None else None,
            transcription_failed=transcription_failed,
            voice_greeted=_flag(x_voice_greeted),
            delegated=_flag(x_delegated_request),
            # Whether the caller's own words came with a delegated message, and how long they
            # were: never the words (FR-018).
            caller_words=words is not None,
            caller_words_chars=len(words or ""),
        )
        # The call's history is the brain's to write (voice-gateway-relay-only FR-025): voice turns
        # only, never a delegated one or one the Python voice service says it records itself
        # (``X-History-Recorded``: its gate answers, which are not delegated), and only
        # while it is on. The words are the transcript as received; a tap, or a transcription that
        # failed, has none to record.
        voice_history: VoiceHistory | None = app.state.voice_history
        voice_turn = (
            voice_history.begin(
                user_id=principal.user_id,
                session_id=request.session_id,
                turn_id=turn_id,
                words=None if transcription_failed else request.message,
            )
            if voice_history is not None
            and modality == "voice"
            and not _flag(x_delegated_request)
            and not _flag(x_history_recorded)
            else None
        )
        ran = False
        # A tapped suggestion (concierge-agent-parity FR-030/FR-031): resolved only inside the
        # turn, once it is known no gate is armed, so a live interrupt's resume always wins.
        suggestion_tap = (
            _suggestion_tap(app, principal, request.suggestion_id, request.session_id)
            if request.suggestion_id is not None and get_settings().suggestion_taps_enabled
            else None
        )

        def turn(gate_unheard: bool) -> AsyncGenerator[dict[str, str], None]:
            # Called only once the thread's previous run is done: ``turn_end`` tells a turn that
            # never ran (its client left, or the wait gave up) from one its client left mid-run.
            nonlocal ran
            ran = True
            # The cut fact describes the PREVIOUS reply, so it bears on a gate only when that reply
            # was the question. When this process saw the previous turn end on something else (an
            # ask to repeat, say, which leaves the gate armed) the readback was not the reply that
            # was cut; with nothing known of it, the cut is applied (`ThreadRuns.last_reply_asked`).
            cut_applies = app.state.thread_runs.last_reply_asked(tid) is not False
            # A readback cut on an earlier turn whose words never arrived (a failed transcription)
            # is still not heard. That fact is marked on the gate itself, in the checkpoint
            # (`_stream_turn`), never kept here: it must survive a restart and a second task.
            readback_unheard = cut_unheard and cut_applies
            events = _stream_turn(
                app.state.graph,
                principal,
                request,
                modality,
                location,
                _resolve_timezone(x_timezone),
                # Only meaningful beside a position: an accuracy with no fix describes nothing.
                location_accuracy_m=(
                    parse_accuracy(x_user_location_accuracy) if location is not None else None
                ),
                location_status=parse_location_status(x_user_location_status),
                # The client's own report of a barge-in, or the server's: the last turn's gate
                # question never reached its client at all (`api/turns.py`).
                previous_turn_interrupted=readback_unheard,
                reply_cut=reply_cut if cut_applies else None,
                transcription_failed=transcription_failed,
                greet_call_id=flow_id(x_call_id),
                gate_unheard=gate_unheard,
                # Client-asserted and unsigned, which is fine: all it can do is drop the
                # cosmetic "Hi …," below. A caller who forges it is greeted one fewer time.
                voice_greeted=_flag(x_voice_greeted),
                # Client-asserted too, and safe for the same reason: all it can do is stop the
                # message answering an armed gate (`_stream_turn`).
                delegated=_flag(x_delegated_request),
                caller_words=words,
                recorder=recorder,
                # A spoken reply is kept as said under this turn's id, and the voice stage's
                # reports of what the caller heard of earlier ones cut them to it (`api/heard.py`).
                # Client-asserted too: a report can only shorten what the model is told it said.
                turn_id=turn_id,
                replies_heard=parse_replies_heard(x_replies_heard),
                voice_turn=voice_turn,
                history_reader=app.state.history_client,
                wait_line_spoke=lambda: wait_lines is not None and wait_lines.spoke,
                # When the turn arrived, on the backend's clock: it rides a gate answer into the
                # checkpoint (`stamp_receipt`).
                received_at=backend_now(app.state.backend),
                suggestion_tap=suggestion_tap,
                turn_trace=turn_trace,
            )
            return _timed_turn(turn_id, received_at, events)

        def abandoned() -> Awaitable[bool]:
            return _settle_unheard_gate(app.state.graph, principal, tid, recorder, modality)

        # The brain's own wait line and check-in: the relay gateway says only what it is sent
        # (voice-gateway-relay-only FR-021). Voice only; a text client gets no `say`. Not for a
        # turn whose transcription failed: nothing was heard, so there is no work to wait for and
        # its one ask to repeat is the whole turn (FR-024).
        wait_lines = (
            WaitLines(
                wait_after=get_settings().voice_wait_line_after_seconds,
                check_in_after=get_settings().voice_check_in_after_seconds,
                sleep=app.state.wait_sleep,
            )
            if modality == "voice" and not transcription_failed
            else None
        )
        # Of the taps on one card waiting for this thread, only the newest runs (#278): an older
        # one ends with a `done` and nothing else (no reply, no history row) and one fact line.
        card = _tap_card(request)

        def superseded() -> list[dict[str, str]]:
            recorder.flow("tap_superseded", surface=card)
            return [sse(EventType.DONE, {"session_id": request.session_id})]

        run = app.state.thread_runs.stream(
            tid,
            turn,
            abandoned=abandoned,
            wait_lines=wait_lines,
            latest_of=card,
            superseded=superseded,
        )
        return EventSourceResponse(
            _recorded_turn(
                run,
                recorder,
                request,
                ran=lambda: ran,
                caller_words=words,
                voice_history=voice_history,
                voice_turn=voice_turn,
                turn_trace=turn_trace,
            ),
            ping=15,
        )

    @app.post("/v1/session/seed")
    async def seed_session(
        request: SessionSeedRequest, principal: CurrentPrincipal
    ) -> dict[str, bool]:
        """Give a new brain thread a continued conversation's earlier messages
        (`concierge-chat-history` FR-020, FR-022). The voice stage calls this before a continued
        call's first turn, so the brain answers knowing what was said, on any instance and long
        after this thread's own memory of it expired: the messages come from squoot_be.

        Written only into a thread that has no messages yet. A thread that already has turns (a call
        that resumed a lost call keeps that call's thread) is left as it is, so nothing is told
        twice. Written as the agent's own state, so the thread's next turn starts from the top of
        the graph with these messages before it. Only the verified caller's thread
        (``memory.thread_id``); the words are never logged.

        A client could call this with its own bearer and write words into a fresh thread of its
        own as the concierge's. That reaches no one else's thread, and every tool still acts with
        the caller's own bearer and squoot_be's checks, so it is no more than the client could say
        in a turn. Each seed spends one of the caller's turns (F1), like ``/v1/chat``.
        """
        _enforce_rate_limit(app.state.chat_limiter, principal)
        tid = thread_id(principal.user_id, request.session_id)
        graph = app.state.graph
        config = {"configurable": {PRINCIPAL_CONFIG_KEY: principal, "thread_id": tid}}
        state = await graph.aget_state(config)
        if state.values.get("messages") or not request.messages:
            return {"seeded": False}
        messages = [
            HumanMessage(content=m.text) if m.speaker == "client" else AIMessage(content=m.text)
            for m in request.messages
        ]
        await graph.aupdate_state(config, {"messages": messages}, as_node="agent")
        logger.info("seeded a continued conversation's thread with %d messages", len(messages))
        return {"seeded": True}

    @app.post("/v1/conversation/title")
    async def conversation_title(
        request: TitleRequest, principal: CurrentPrincipal
    ) -> TitleResponse:
        """A 3-6 word title for a new conversation, from its first exchange (`concierge-chat-history`
        FR-007). The voice stage asks once per conversation and sets the answer in squoot_be.

        Only for a signed-in client (the same bearer every turn presents), and each title spends
        one of the caller's turns (F1): it is a model call, like a turn. Nothing is stored here and
        the words are never logged: a model that errors or answers with something that is not a
        title gives ``None``, and the conversation keeps its fallback (EC-003).
        """
        _enforce_rate_limit(app.state.chat_limiter, principal)
        try:
            title = await app.state.titler(request.client_words, request.reply)
        except Exception as exc:  # noqa: BLE001 -- EC-003: no title is an answer, not an error
            logger.warning("conversation title failed (%s)", type(exc).__name__)
            title = None
        return TitleResponse(title=title)

    @app.post("/v1/session/end", status_code=status.HTTP_202_ACCEPTED)
    async def end_session(
        request: SessionEndRequest, principal: CurrentPrincipal
    ) -> dict[str, str]:
        """The caller's conversation is over: release what its armed gate still holds (P8).

        The voice stage calls this when a call ends, with the bearer every turn of that call
        presented, so the thread is the verified caller's own — the body names a session, never a
        person. Accepted at once and done in the background, after the thread's last run: a run
        still finishing may yet arm a gate, and the caller's teardown must not wait for it.
        """
        tid = thread_id(principal.user_id, request.session_id)
        runs: ThreadRuns = app.state.thread_runs
        # The call flow: the voice stage's session id is its call id, so the end joins the call's
        # turns (which send it as ``X-Call-Id``) and numbers on from them.
        recorder = ConversationRecorder(
            conversation_log(),
            service="agents",
            channel="voice",
            session_id=request.session_id,
            thread_id=tid,
            user_id=principal.user_id,
            sequence=call_sequence(request.session_id),
        )
        runs.run_detached(
            tid, lambda: _end_session(app.state.graph, runs, principal, tid, recorder)
        )
        return {"status": "accepted"}

    return app


async def _end_session(
    graph: Any,
    runs: ThreadRuns,
    principal: Principal,
    tid: str,
    recorder: ConversationRecorder,
) -> None:
    """Resolve an armed gate on an ended session: ``confirm`` releases its hold and answers it.

    Resumed rather than rewritten, so ``confirm`` stays the held call's only answerer, and stopped
    before ``agent``: the caller is gone, so nothing is generated for them. A thread with no gate
    armed is left exactly as it is. Without this the hold blocked its slot until it expired, and
    the gate took the thread's next message as its answer.

    The call flow has the brain's side of the end: ``session_end`` (gate_armed), then for an armed
    gate its ``gate_verdict`` (a no, via the session end — not the caller's decline) and the
    release's own ``hold_released``.
    """
    from langgraph.types import Command

    from concierge.brain.graph import SESSION_ENDED

    runs.forget_unheard(tid)
    config = {
        "configurable": {PRINCIPAL_CONFIG_KEY: principal, "thread_id": tid},
        "callbacks": callbacks(),
        "metadata": trace_metadata(user_id=principal.user_id, session_id=tid, modality="voice"),
    }
    binding = bind_call_flow(recorder)
    try:
        state = await graph.aget_state(config)
        recorder.flow("session_end", gate_armed=bool(state.interrupts))
        if not state.interrupts:
            return
        logger.info("session ended with a gate armed; releasing its hold (thread=%s)", tid)
        recorder.flow(
            "gate_verdict", verdict="no", via="session_end", hold_id=gate_hold_id(state.interrupts)
        )
        async for _ in graph.astream(
            Command(resume=SESSION_ENDED), config, interrupt_before=["agent"]
        ):
            pass
    finally:
        release_call_flow(binding)
        recorder.flush()


async def _settle_unheard_gate(
    graph: Any,
    principal: Principal,
    tid: str,
    recorder: ConversationRecorder,
    modality: str,
) -> bool:
    """Release a proposal its caller never heard; True when the thread has no gate left to re-state.

    The run proposed it after its client had gone (``ThreadRuns.stream``'s ``abandoned``): the
    caller moved on, so nobody will answer it, and re-stated it held the slot and met their next
    request in its place (audit 2026-10-14). Resumed with ``GATE_UNHEARD`` and stopped before
    ``agent``, as a session end is. Only a first asking is released: a re-ask (one carrying an
    ``assistant_reply``) is about a proposal the caller heard and is deciding on, so it stays to be
    re-stated. A commit never arms a gate, so a hold whose commit outcome is unknown never gets
    here.
    """
    from langgraph.types import Command

    from concierge.brain.graph import GATE_UNHEARD

    config = {
        "configurable": {PRINCIPAL_CONFIG_KEY: principal, "thread_id": tid},
        "callbacks": callbacks(),
        "metadata": trace_metadata(user_id=principal.user_id, session_id=tid, modality=modality),
    }
    binding = bind_call_flow(recorder)
    try:
        state = await graph.aget_state(config)
        if not state.interrupts:
            return True
        gate = state.interrupts[0].value
        if not isinstance(gate, dict) or "assistant_reply" in gate:
            return False
        logger.info(
            "a gate's question never reached its client; releasing its hold (thread=%s)", tid
        )
        recorder.flow(
            "gate_verdict", verdict="no", via="unheard", hold_id=gate_hold_id(state.interrupts)
        )
        async for _ in graph.astream(
            Command(resume=GATE_UNHEARD), config, interrupt_before=["agent"]
        ):
            pass
        return True
    finally:
        release_call_flow(binding)
        recorder.flush()


def _chunk_has_tool_calls(message: AIMessageChunk) -> bool:
    """True when this (accumulated) reply is calling tools rather than answering the user.

    Checked across all three shapes a streaming provider may use, because the filter that depends
    on this must not silently stop working when the model backend changes (local dev runs DeepSeek
    over the OpenAI-compatible endpoint; dev runs Bedrock):

    - ``tool_calls`` — fully parsed calls, present once arguments finish streaming.
    - ``tool_call_chunks`` — partial calls, present from the FIRST delta. This is the one that
      matters for suppression: it flags the reply as tool-calling before the arguments are
      complete, which is exactly when the preamble text is still arriving.
    - ``finish_reason == "tool_calls"`` — the provider's own verdict, as a backstop.
    """
    if getattr(message, "tool_calls", None):
        return True
    if getattr(message, "tool_call_chunks", None):
        return True
    metadata = getattr(message, "response_metadata", None) or {}
    return metadata.get("finish_reason") == "tool_calls"


# Openings that mark a sentence as the model thinking rather than answering. Matched at a sentence
# START only: "let me" mid-sentence ("tell me what suits and let me know") is ordinary speech, while
# "Let me check..." as an opener is narration. Kept as prefixes because that is where deliberation
# announces itself; a substring match would eat legitimate sentences.
_DELIBERATION_OPENERS = (
    "let me",
    "let's see",
    "lets see",
    "i need to",
    "i should",
    "i'll need to",
    "first i",
    "now i",
    "so i need",
    "wait",
    "hmm",
    "actually, let",
    "the user wants",
    "the user wanted",
    "the user asked",
    "the user said",
    "the user is",
    "they want",
    "they wanted",
    "the location isn't",
    "the location is not",
    "looking at",
    "checking",
    "reconsider",
    "let me reconsider",
    "okay, so",
    "ok, so",
)

# Content-free openers: sentences that announce a reply instead of being part of one. Distinct from
# deliberation — the model is talking to the caller, just wasting their time doing it. Cut for the
# same reason: a listener waits through every word, and "here's what I found" carries none.
_EMPTY_OPENERS = (
    "here's what i found",
    "heres what i found",
    "here's what i've found",
    "here is what i found",
    "here's what i have",
    "here are your options",
    "here's what's available",
    "i've had a look",
    "i have had a look",
    "great question",
    "good question",
    "sure thing",
    "of course",
    "no problem",
    "absolutely",
    # Greetings. The system already prepends "Hi, " (see `_greeting_text`), so a greeting the
    # model writes for itself is always the SECOND one the caller hears — "Hi, Hello! How can I
    # help you today?" was a real 2026-08-24 call. The voice register forbids these, but a prompt
    # rule can be talked out of and this cannot, and the ≤6-word bound below keeps
    # "Hello, Sharp and Co. can do Thursday" intact.
    "hello",
    "hi there",
    "hey there",
    "good morning",
    "good afternoon",
    "good evening",
    "how can i help",
    "how may i help",
    "how can i assist",
    "what can i do for you",
    "what can i help you with",
    "what would you like to book",
    "how can i help you",
    "thanks for calling",
    "thank you for calling",
)

# Third-person references to the caller. A concierge speaking TO someone never calls them "the
# user" — its presence is near-proof the sentence was addressed to the model itself.
_THIRD_PERSON_MARKERS = ("the user", "the caller")

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _is_deliberation(sentence: str) -> bool:
    """True when a sentence is the model reasoning aloud rather than talking to the caller."""
    normalized = sentence.strip().lower().lstrip("*_-— ").strip()
    if not normalized:
        return False
    if any(marker in normalized for marker in _THIRD_PERSON_MARKERS):
        return True
    return normalized.startswith(_DELIBERATION_OPENERS)


def _is_empty_opener(sentence: str) -> bool:
    """True for a sentence that only announces the reply rather than carrying any of it.

    Cut only when it stands as its own sentence: "Here's what I found." adds nothing, whereas
    "Here's what I found at QuickClips: nothing before one" is the answer. The length bound is what
    separates them — an opener that runs on is carrying content.
    """
    normalized = sentence.strip().lower().lstrip("*_-— ").strip()
    if not normalized.startswith(_EMPTY_OPENERS):
        return False
    return len(normalized.rstrip(".!?:,").split()) <= 6


def _strip_deliberation(text: str) -> str:
    """Remove thinking-aloud sentences, keeping what was actually addressed to the caller.

    The prompt already forbids this, and the model does it anyway when a turn needs working out —
    the 2026-08-21 call spoke "Let me reconsider — the user wanted today around 3pm" mid-answer.
    That text arrives in the SAME message as the answer with no tool call attached, so the
    tool-call filter cannot see it; this is the backstop that keeps it off the wire.

    Deliberately conservative: it drops whole sentences that announce themselves as deliberation
    and keeps everything else. Over-trimming a real answer is the worse failure — the caller would
    lose information and have no way to know — so an ambiguous sentence is spoken, not cut.

    Returns the original text when every sentence looks like deliberation, on the same principle:
    saying something odd beats saying nothing at all, and silence would leave the caller waiting on
    a turn that already finished.
    """
    if not text.strip():
        return text
    sentences = _SENTENCE_SPLIT.split(text.strip())
    kept = [s for s in sentences if not (_is_deliberation(s) or _is_empty_opener(s))]
    if not kept:
        logger.warning("every sentence looked like deliberation; speaking it rather than nothing")
        return text
    if len(kept) != len(sentences):
        dropped = [s for s in sentences if _is_deliberation(s) or _is_empty_opener(s)]
        dropped_chars = sum(len(s) for s in dropped)
        logger.warning(
            "stripped model deliberation from spoken reply: sentences=%d chars=%d",
            len(dropped),
            dropped_chars,
        )
    return " ".join(kept)


async def _remember_location(
    principal: Principal, location: tuple[float, float] | None, accuracy_m: float | None
) -> None:
    """Remember the position this turn carried, per user, as their last-known location.

    A later turn with no live position — location permission off, or a client that did not send
    one — can then still search near where the caller was (``tools.__init__`` reads it back, and
    says it is last-known). Both entrances land here, text directly and voice through the bridge's
    ``/v1/chat`` call, so one write covers both.

    Never raises: remembering a position is a courtesy, and a store outage must not fail the turn.
    The log line carries no coordinates (they are personal data).
    """
    if location is None:
        return
    try:
        await get_last_location_store().remember(principal.user_id, location, accuracy_m)
    except Exception:  # noqa: BLE001 — a store outage must never fail the turn
        logger.warning("could not remember the caller's last location; continuing without")


def _suggestion_tap(
    app: FastAPI, principal: Principal, suggestion_id: str, session_id: str
) -> Callable[[str], Awaitable[TapTurn | None]]:
    """The turn's tapped suggestion, resolved when called with the thread id
    (:func:`~concierge.api.suggestion_tap.resolve_tap`): owner, expiry, live slot re-check. The
    session (the conversation id, when shaped like an id) is logged with it (FR-034)."""

    def resolve(tid: str) -> Awaitable[TapTurn | None]:
        store: SuggestionStore = app.state.suggestions or get_suggestion_store()
        return resolve_tap(
            store,
            app.state.backend,
            principal,
            suggestion_id,
            thread_id=tid,
            now=backend_now(app.state.backend),
            conversation_id=flow_id(session_id),
        )

    return resolve


# The checkpoint metadata key a suggestion-opened conversation's suggestion id rides (FR-034).
SUGGESTION_METADATA_KEY = "concierge_suggestion_id"


def _attribute_turn(
    config: dict[str, Any], recorder: ConversationRecorder | None, suggestion_id: str
) -> None:
    """Record this turn against ``suggestion_id`` and carry it into the turn's checkpoints, so
    the next turn is attributed too (FR-034). An id not shaped like one is dropped."""
    if not is_suggestion_id(suggestion_id):
        return
    metadata = config.get("metadata")
    if isinstance(metadata, dict):
        metadata[SUGGESTION_METADATA_KEY] = suggestion_id
    if recorder is not None:
        recorder.attribute(suggestion_id=suggestion_id)


async def _stream_turn(
    graph: Any,
    principal: Principal,
    request: ChatRequest,
    modality: str = "text",
    location: tuple[float, float] | None = None,
    caller_timezone: str | None = None,
    location_accuracy_m: float | None = None,
    location_status: str | None = None,
    *,
    previous_turn_interrupted: bool = False,
    reply_cut: ReplyCut | None = None,
    transcription_failed: bool = False,
    greet_call_id: str | None = None,
    gate_unheard: bool = False,
    voice_greeted: bool = False,
    delegated: bool = False,
    caller_words: str | None = None,
    recorder: ConversationRecorder | None = None,
    turn_id: str | None = None,
    replies_heard: Mapping[str, int] | None = None,
    voice_turn: VoiceTurn | None = None,
    history_reader: HistoryClient | None = None,
    wait_line_spoke: Callable[[], bool] | None = None,
    received_at: datetime | None = None,
    suggestion_tap: Callable[[str], Awaitable[TapTurn | None]] | None = None,
    turn_trace: TurnTrace | None = None,
) -> AsyncGenerator[dict[str, str], None]:
    """Drive one graph turn, translating its stream into the action protocol.

    Errors are streamed as an ``error`` event rather than raised: SSE headers are already sent by
    the time the graph runs, so a raised exception would just truncate the stream with no
    explanation for the client. That covers everything after the thread id — the checkpoint read,
    the gate re-statement and the greeting's profile read as much as the graph itself. They used
    to run before the guard, and an exception there reaches the client as ``RemoteProtocolError:
    peer closed connection without sending complete message body (incomplete chunked read)``: the
    voice delegation that dropped 69ms after it started on 2026-10-08, with nothing logged here.

    ``previous_turn_interrupted`` says the caller's previous turn never reached a terminal event —
    barge-in cancelled it, or the stream dropped — or that the relay gateway's cut fact says the
    reply played too little to count as heard (:func:`~concierge.api.relay.reply_unheard`). It
    changes only one thing: whether a *spoken* message is allowed to answer a pending gate. See the
    re-statement branch below. ``reply_cut`` is that cut fact itself: it is what the re-statement is
    recorded with, and a cut that was heard is what lets a bare yes proceed (:func:`_is_clear_yes`).

    ``transcription_failed`` says nothing was heard: the turn answers with one ask to repeat, in
    the model's own words (:func:`~concierge.brain.repeat_ask.model_ask_to_repeat`; the fixed
    :func:`~concierge.api.relay.ask_to_repeat_sentence` when that call fails or times out) and
    touches no graph state and no armed gate, so consent stays in ``confirm``. ``greet_call_id`` is the call the turn belongs to
    (``X-Call-Id``): with it the greeting is decided by the call and the user's last call start
    (:mod:`concierge.voice_greeting`); without it, by the thread having no history.
    ``gate_unheard`` says the thread's last gate question never reached its client at all
    (``api/turns.py``); it re-states the gate however often it happens, where a barge-in re-states
    it once per hold.

    ``voice_greeted`` says the voice stage has already greeted the caller itself (the realtime
    path's opening ack and greeting cue), so the first-turn greeting below is not prepended again.

    ``delegated`` says ``message`` is the realtime agent's own wording of a request
    (``ask_the_concierge``), not the caller's words, so it may never answer a pending gate.
    ``caller_words`` are the caller's own words behind it (:func:`_caller_words`): a new turn reads
    them as the message, with the agent's wording as a note (:func:`_delegated_message`). At an
    armed gate they are what the gate reads, the agent's wording only when they did not come, and
    either way still never a yes or a no (``delegated_answer``).

    ``recorder`` receives every tool call and tool result the turn produces (the conversation log);
    the turn's words are recorded around this generator, by :func:`_recorded_turn`.

    ``turn_id`` and ``replies_heard`` keep a spoken reply in the history as the caller heard it
    (``api/heard.py``): a voice turn's reply is saved as the text it sent, under ``turn_id``, and
    ``replies_heard`` (the voice stage's ``{turn id: characters heard}``) cuts earlier ones to what
    the caller heard of them before the model is called.

    ``history_reader`` is the history client a voice turn (``voice_turn`` is set) reads the
    conversation its session names through, when its thread has nothing in it yet
    (:func:`~concierge.api.thread_history.load_named_thread`).

    ``suggestion_tap`` resolves the suggestion the turn names (:func:`_suggestion_tap`), called
    with the thread id only for a new turn in words: an armed gate is answered as always and the
    suggestion is ignored. Its context rides ``SUGGESTION_CONFIG_KEY``; a live one's tap is the
    turn's words.
    """
    from langgraph.types import Command

    from concierge.brain.graph import delegated_answer

    tid = thread_id(principal.user_id, request.session_id)
    greeting_claimed = False  # a greeting the call's store recorded for this turn, not yet said
    # The turn's tracing: its call and turn ids on the trace, its handlers remembered so the turn's
    # `turn_end` can name the trace (`observability.TurnTrace`). A bare one for a caller without.
    trace = turn_trace if turn_trace is not None else TurnTrace(turn_id=turn_id)
    try:
        if transcription_failed:
            # Nothing was heard (FR-024): one ask to repeat, in the model's own words. The call is
            # made outside the graph: no thread read, no gate read or answer, no greeting spent, no
            # location written. An empty turn is no answer to anything, and consent stays in
            # `confirm`. The fixed sentence is only the fallback for a call that failed or ran out
            # of time.
            if previous_turn_interrupted:
                # The readback this turn would have answered was cut before it was heard, and no
                # words came: mark that on the armed gate, in the checkpoint, so the next turn's
                # bare yes meets it on any task and after any restart (#270). Not an answer, and
                # a thread with no gate armed is left exactly as it is. A failure here is raised,
                # not swallowed: a lost mark could let a bare yes commit.
                from concierge.brain.graph import GATE_UNHEARD_CARRIED

                carry_config = _gate_config(principal, tid, modality, caller_timezone)
                carry_state = await graph.aget_state(carry_config)
                carried = carry_state.interrupts[0].value if carry_state.interrupts else None
                if isinstance(carried, dict) and not _gate_marked_unheard(carried):
                    await graph.ainvoke(Command(resume=GATE_UNHEARD_CARRIED), carry_config)
            ask = None
            factory = model_factory_of(graph)
            if factory is not None:
                ask = await model_ask_to_repeat(
                    factory,
                    timeout_seconds=get_settings().repeat_ask_timeout_seconds,
                    config={
                        "callbacks": trace.callbacks(),
                        "metadata": trace_metadata(
                            user_id=principal.user_id,
                            session_id=tid,
                            modality=modality,
                            call_id=trace.call_id,
                            turn_id=trace.turn_id,
                        ),
                    },
                )
            if recorder is not None:
                recorder.flow("transcription_failed", asked_by="model" if ask else "fallback")
            yield sse(EventType.TOKEN, {"text": ask or ask_to_repeat_sentence()})
            yield sse(EventType.DONE, {"session_id": request.session_id})
            return
        await _remember_location(principal, location, location_accuracy_m)
        config = {
            "configurable": {
                # Out-of-band identity: the model never sees this (FR-011, INV-014).
                PRINCIPAL_CONFIG_KEY: principal,
                "thread_id": tid,
                # Selects the system prompt's register (spoken vs written), nothing more — the
                # behavioural rules are identical across modalities.
                MODALITY_CONFIG_KEY: modality,
                # A search hint only (see LOCATION_CONFIG_KEY): out-of-band like the two above, so
                # it never enters the message history and the model cannot be talked into changing
                # it.
                LOCATION_CONFIG_KEY: location,
                # How tight that fix is (metres), so a coarse position is searched with a radius at
                # least as wide as the fix. Same posture as the position: a hint, never authority.
                LOCATION_ACCURACY_CONFIG_KEY: location_accuracy_m,
                # Why there is no precise position, if the device said: it words one Settings tip
                # per conversation, and is a hint like the two above, never authority.
                LOCATION_STATUS_CONFIG_KEY: location_status,
                # The caller's own clock, out-of-band for the same reason as the two above: the
                # model must not be able to talk itself into a different timezone, and a date stated
                # in the wrong zone is wrong by a whole day near midnight.
                TIMEZONE_CONFIG_KEY: caller_timezone,
            },
            "recursion_limit": _TURN_RECURSION_LIMIT,
            # The tracing callbacks, and the call flow's tool spans (`api/call_flow.py`).
            "callbacks": [
                *trace.callbacks(),
                *([ToolFlowCallbacks(recorder)] if recorder is not None else []),
            ],
            # Must be set on the OUTERMOST invocation or Langfuse won't back-fill it (ADR-0011).
            "metadata": trace_metadata(
                user_id=principal.user_id,
                session_id=tid,
                modality=modality,
                call_id=trace.call_id,
                turn_id=trace.turn_id,
            ),
        }

        # A live interrupt on this thread MUST be resumed, not bypassed — feeding a plain message
        # into ``ainvoke`` while ``confirm`` is paused starts a fresh super-step instead of
        # answering it, stranding the hold (it sits until TTL expiry, never released, never
        # committed). So: whatever the client sent — a card tap (`confirm`) or a typed/spoken "yes"
        # (`message`) — becomes the resume value whenever the thread has a pending gate. Text taps,
        # typed replies, and spoken replies all resume identically (INV-011);
        # ``classify_confirmation`` accepts either shape.
        pending_state = await graph.aget_state(config)
        if voice_turn is not None:
            # A thread with nothing in its checkpoint is the call's first turn: its history
            # conversation is titled after this exchange. Unless the session names a chat
            # conversation the caller already has: then its messages are this thread's context,
            # read here once, and the conversation is not new (`api/thread_history.py`).
            voice_turn.new_thread = _is_new_conversation(pending_state)
            named = conversation_id_of(request.session_id)
            if (
                voice_turn.new_thread
                and history_reader is not None
                and named is not None
                and principal.access_token
            ):
                loaded = await load_named_thread(
                    graph,
                    config,
                    history_reader,
                    conversation_id=named,
                    bearer_token=principal.access_token,
                    timeout_seconds=get_settings().history_load_timeout_seconds,
                )
                if loaded is ThreadLoad.LOADED:
                    pending_state = await graph.aget_state(config)
                if loaded is not ThreadLoad.NEW:
                    # Loaded: it exists and has its title. Unknown: the read failed, so it may be
                    # the caller's own chat with a title they gave it; titling it would overwrite.
                    voice_turn.new_thread = False
        if replies_heard:
            await apply_replies_heard(graph, tid, pending_state, replies_heard, recorder)
        # A conversation a suggestion opened (concierge-agent-parity FR-034): what it holds and
        # books is recorded against it, on every turn, the yes that commits included. The id rides
        # the checkpoint's metadata (the run's config metadata lands there), never the graph
        # state the model reads, and each turn carries it on into its own checkpoints.
        opened_from = (pending_state.metadata or {}).get(SUGGESTION_METADATA_KEY)
        if isinstance(opened_from, str):
            _attribute_turn(config, recorder, opened_from)
        gate = pending_state.interrupts[0].value if pending_state.interrupts else None
        armed_hold = gate_hold_id(pending_state.interrupts)
        # Not fully heard: this turn's own cut fact says so, or the gate was marked so on an
        # earlier turn that had no words (and its mark outlives every process). When it is the
        # mark, the cut fact on this turn describes the ask to repeat, not the readback, so it
        # never counts as the readback having been heard.
        marked_unheard = _gate_marked_unheard(gate)
        previous_turn_interrupted = previous_turn_interrupted or marked_unheard
        # Cards only for a client that can draw them (`concierge-agent-ui` FR-003).
        cards = supports_catalog(request.a2ui_capabilities)
        tap = (
            read_renderer_message(request.a2ui_action) if request.a2ui_action is not None else None
        )
        if isinstance(tap, RendererError):
            # The app could not draw a card (FR-005): noted, answered with nothing. The code and
            # surface are the renderer's words about our card, never the caller's.
            logger.warning(
                "agent ui: the app refused a card (code=%s surface=%s)", tap.code, tap.surface_id
            )
            yield sse(EventType.DONE, {"session_id": request.session_id})
            return
        answer = confirm_answer(tap, armed_hold) if isinstance(tap, CardAction) else None
        stale_hold = stale_confirm_hold(tap, armed_hold) if isinstance(tap, CardAction) else None
        if stale_hold is not None:
            # A Book tap answers only its card's hold (FR-021). A card left on screen after its
            # gate was answered, replaced or released, e.g. answered by voice on the same
            # conversation, must not resume whatever gate is armed now: nothing is resumed, and
            # the card comes down.
            if recorder is not None:
                recorder.flow(
                    "confirm_stale",
                    hold_id=stale_hold,
                    armed=gate is not None,
                )
            down = _card_down_event(stale_hold) if cards else None
            if down is not None:
                yield down
            yield sse(EventType.DONE, {"session_id": request.session_id})
            return
        report: PaymentReport | ApprovalReport | None = None
        if isinstance(tap, CardAction) and is_payment_report_action(tap):
            # The app's word that the card payment ended (concierge-prepaid-checkout FR-009..013).
            # It answers ONLY the open gate of the prepaid hold it names: anything else (a hold
            # that is not armed, one not known to be prepaid, a context that is not the contract)
            # resumes nothing and is told that nothing changed from here. Never a yes or a no, and
            # never a "booked" that the backend's own read has not said.
            candidate = payment_report_for(tap)
            pending_now = pending_state.values.get("pending_confirmation")
            if (
                candidate is not None
                and gate is not None
                and candidate.hold_id == armed_hold
                and known_prepaid(pending_now)
            ):
                report = candidate
            else:
                if recorder is not None:
                    recorder.flow("payment_report_stale", armed=gate is not None)
                yield sse(EventType.TOKEN, {"text": stale_report_sentence()})
                yield sse(EventType.DONE, {"session_id": request.session_id})
                return
        if isinstance(tap, CardAction) and is_approval_report_action(tap):
            # The app's word on the approval request (voice-gateway-relay-only FR-040): read only
            # from the request's own surface for the armed hold. ``not_approved`` resumes the gate
            # and the brain says nothing was booked; the hold stays open. ``approved`` answers
            # nothing here: a booking paid in the app is made from its payment report, and a free
            # one only from a yes, until the approval switches that on (#275). Anything else, a
            # hold that is not armed or a context that is not the contract, changes nothing.
            approval = approval_report_for(tap)
            if approval is not None and gate is not None and approval.hold_id == armed_hold:
                if recorder is not None:
                    recorder.flow("approval_report", hold_id=armed_hold, outcome=approval.outcome)
                if approval.outcome == "not_approved":
                    report = approval
                else:
                    yield sse(EventType.DONE, {"session_id": request.session_id})
                    return
            else:
                if recorder is not None:
                    recorder.flow("approval_report_stale", armed=gate is not None)
                yield sse(EventType.TOKEN, {"text": stale_approval_sentence()})
                yield sse(EventType.DONE, {"session_id": request.session_id})
                return
        tapped = answer is not None or report is not None
        restates = _gate_restates(gate)
        # The model decides (#286): the barge-in restate and the short question are skipped, and
        # what the caller heard goes to the model with their words instead (below).
        decides = get_settings().model_decides
        if gate is not None and _must_restate_gate(
            tapped,
            previous_turn_interrupted,
            restates=restates,
            gate_unheard=gate_unheard,
            model_decides=decides,
            clear_yes=_is_clear_yes(
                gate,
                request.message,
                delegated=delegated,
                cut_heard=(
                    reply_cut is not None and not reply_unheard(reply_cut) and not marked_unheard
                ),
            ),
        ):
            # The gate is armed but the caller never heard it: the previous turn was cut off, and
            # the confirm event carrying the spoken restatement may never have been delivered. The
            # utterance that CAUSED a barge-in is exactly the one that would otherwise resume the
            # gate, and "yeah"/"sure" are the commonest things to say over someone still talking —
            # so resuming here can commit a booking the user was never told about.
            #
            # Re-emit the gate instead of answering it, and end the turn. Nothing is committed, the
            # hold is untouched, and the user hears the action in full before answering. The cost of
            # being wrong is one repeated question; the cost of the alternative is an unwanted
            # booking.
            #
            # A barge-in re-states it once per hold (`_must_restate_gate`): the re-statement is
            # recorded by resuming the gate with `GATE_RESTATED`, which `confirm` counts in the
            # interrupt it re-arms, in the checkpoint. A question never delivered at all is not
            # counted: it is re-stated however often that happens.
            logger.info("re-stating an unheard gate after an interrupted turn (thread=%s)", tid)
            if not gate_unheard:
                from concierge.brain.graph import GATE_RESTATED

                try:
                    await graph.ainvoke(Command(resume=GATE_RESTATED), config)
                    restates += 1
                except Exception:  # noqa: BLE001 — still re-state: the protective outcome
                    logger.warning(
                        "could not record a gate re-statement (thread=%s)", tid, exc_info=True
                    )
            if recorder is not None:
                reason = (
                    "gate_unheard"
                    if gate_unheard
                    else "reply_cut"
                    if reply_cut is not None
                    else "previous_turn_interrupted"
                )
                recorder.flow(
                    "gate_restated",
                    reason=reason,
                    hold_id=armed_hold,
                    restates=restates,
                    played_ms=reply_cut.played_ms if reply_cut is not None else None,
                    total_ms=reply_cut.total_ms if reply_cut is not None else None,
                )
            for event in _restated_gate(gate, tid, request.session_id, cards):
                yield event
            return

        if (
            gate is not None
            and not decides
            and not tapped
            and previous_turn_interrupted
            and not gate_unheard
            and restates >= _MAX_INTERRUPTED_RESTATES
            and not _is_clear_yes(gate, request.message, delegated=delegated)
            and _is_bare_yes(gate, request.message, delegated=delegated)
        ):
            # A bare yes over a readback that was not fully heard, after the one restatement: the
            # whole readback is not said a third time, and the yes does not commit. One short
            # yes/no question in its place, written by the brain from the hold's own facts. Only
            # an explicit yes, or a bare yes to this question once it was heard in full, commits
            # (#270). Nothing is answered and the hold is untouched.
            from concierge.brain.graph import GATE_SHORT_ASKED

            logger.info("asking a short question over an unheard readback (thread=%s)", tid)
            await graph.ainvoke(Command(resume=GATE_SHORT_ASKED), config)
            asked_state = await graph.aget_state(config)
            asked_gate = asked_state.interrupts[0].value if asked_state.interrupts else None
            if recorder is not None:
                recorder.flow("gate_short_question", hold_id=armed_hold, restates=restates)
            if asked_gate is not None:
                yield sse(EventType.CONFIRM, _wire_gate(scrub_payload(asked_gate, tid)))
            yield sse(EventType.DONE, {"session_id": request.session_id})
            return

        if tap is None and _asks_to_see_the_gate(
            gate, request.message, delegated=delegated, caller_words=caller_words
        ):
            # "I can't see the Confirm button" / "resend it": the gate re-stated, card drawn
            # afresh, nothing answered and no attempt spent (`_asks_to_see_the_gate`).
            logger.info("re-stating a gate the caller asked to see again (thread=%s)", tid)
            if recorder is not None:
                recorder.flow("gate_restated", reason="asked_to_see", hold_id=armed_hold)
            for event in _restated_gate(gate, tid, request.session_id, cards, again=True):
                yield event
            return

        if (
            gate is not None
            and previous_turn_interrupted
            and not tapped
            and recorder is not None
            and not decides
        ):
            if restates < _MAX_INTERRUPTED_RESTATES:
                # A barge-in whose words are a clear yes: read, not re-stated (`_must_restate_gate`).
                recorder.flow("restate_waived", reason="clear_yes", hold_id=armed_hold)
            else:
                # A barge-in over a question already re-stated for this hold: the words are read
                # this time (`_MAX_INTERRUPTED_RESTATES`).
                recorder.flow("gate_restate_capped", hold_id=armed_hold, restates=restates)

        # Any other tap is the caller's turn in words (FR-022).
        tap_words = action_words(tap) if isinstance(tap, CardAction) and not tapped else None
        if gate is not None:
            resume_value: Any
            if report is not None:
                # Four fields and nothing else reach the graph, the model and the traces.
                resume_value = report.resume_value()
            elif answer is not None:
                # The Book tap on the armed hold's card: the one tap that answers a gate (FR-020).
                resume_value = {"confirmed": answer}
            elif tap_words is not None:
                # A tap that is not the Book tap is never a yes or a no (FR-022, INV-001): a
                # Button named `confirm`, a SlotPicker's Hold, anything. Marked as the delegated
                # answer is, the gate reads it as neither; one asking for something else releases
                # the hold and becomes the turn, anything else gets the side reply.
                resume_value = delegated_answer(tap_words)
            else:
                resume_value = request.message
                if delegated and request.message is not None:
                    # The realtime agent's own words never answer a gate (P7, 2026-10-09): an
                    # `ask_the_concierge` request is its paraphrase of the caller, and "yes,
                    # please go ahead" in its wording committed a booking as if the caller had
                    # said it. Marked, `confirm` reads it as neither yes nor no
                    # (`delegated_answer`). The caller's own words, when they came, are what it
                    # reads: "can we do Tuesday?" passed on as "a question about the booking"
                    # otherwise kept the Saturday hold (audit 2026-10-14).
                    resume_value = delegated_answer(caller_words or request.message)
            # Stamped with the instant it arrived: the answer rides the checkpoint, so whether a
            # yes to a prepaid hold came in time reads the same on every replay, on any task and
            # after a restart (#274). Taken on the backend's clock, which holds' expiries use.
            resume_value = stamp_receipt(resume_value, received_at or datetime.now(UTC))
            if decides and isinstance(resume_value, dict) and "text" in resume_value:
                # What the caller heard of the question they answer, as facts for the model to
                # weigh (#286): numbers and flags only, never words.
                resume_value = {
                    **resume_value,
                    HEARD_KEY: {
                        "interrupted": previous_turn_interrupted,
                        "readback_unheard": marked_unheard,
                        "played_ms": reply_cut.played_ms if reply_cut is not None else None,
                        "total_ms": reply_cut.total_ms if reply_cut is not None else None,
                    },
                }
            payload: Any = Command(resume=resume_value)
            if recorder is not None and report is None and decides and not tapped:
                # The words go to the model, which ``confirm`` logs the verdict of; the word
                # classifier's reading would be a verdict nobody acted on.
                recorder.flow(
                    "gate_to_model",
                    hold_id=armed_hold,
                    interrupted=previous_turn_interrupted,
                    words_chars=len(str(resume_value.get("text") or ""))
                    if isinstance(resume_value, dict)
                    else 0,
                )
            elif recorder is not None and report is None:
                record_gate_verdict(
                    recorder,
                    resume_value,
                    tapped=tapped,
                    hold_id=armed_hold,
                    action=gate.get("action") if isinstance(gate, dict) else None,
                )
        else:
            turn_text = tap_words if tap_words is not None else (request.message or "")
            if caller_words is not None and tap_words is None:
                # The caller's own words lead, so a date or place the agent left out is still the
                # turn (P12, 2026-10-09: "next week" was lost).
                turn_text = _delegated_message(caller_words, turn_text)
            suggested = (
                await suggestion_tap(tid)
                if suggestion_tap is not None and tap_words is None
                else None
            )
            if suggested is not None:
                configurable = config["configurable"]
                assert isinstance(configurable, dict)
                configurable[SUGGESTION_CONFIG_KEY] = suggested.context
                if suggested.evidence:
                    configurable[SUGGESTION_EVIDENCE_CONFIG_KEY] = suggested.evidence
                if suggested.turn_text is not None:
                    turn_text = suggested.turn_text
                # FR-034: the tap, and every step after it in this conversation, carries the
                # suggestion id (opaque) beside the conversation's own ids.
                _attribute_turn(config, recorder, request.suggestion_id or "")
                if recorder is not None:
                    recorder.flow(
                        "suggestion_tap",
                        outcome=suggested.outcome.value,
                        suggestion_id=request.suggestion_id,
                        session_id=request.session_id,
                    )
            payload = {"messages": [HumanMessage(content=turn_text)]}

        # The hold this turn answers, for the booking summary its commit sends (FR-013).
        resumed_hold = armed_hold if gate is not None else None
        card_reads = _CardReads(graph, config, tid)

        # Per-run state for the preamble filter below. `accumulated` merges the deltas of the reply
        # currently being streamed so a tool call appearing late still suppresses the text that
        # preceded it; `buffered` holds text withheld while that verdict is still open. Both reset
        # at each agent-pass boundary — the turn runs the agent node once per tool round, and the
        # FINAL pass is the real answer, which must stream normally.
        accumulated: AIMessageChunk | None = None
        buffered = ""
        suppressed = False
        end_call_requested = False
        # Tool names by call id, so a result the graph wrote without a name is still recorded as its
        # tool's (gate's refusals, confirm's outcomes).
        tool_names: dict[str, str] = {}
        # What this turn sent to be spoken — what its reply is kept as (`api/heard.py`).
        said = _Said()

        # The first-turn greeting, spoken rather than requested (FR: "welcome message ... say hey
        # and name", 2026-08-21). Asking the model to greet did not work: the voice register carries
        # several strong rules pulling the other way ("start with the answer itself", "keep replies
        # to one or two sentences"), and across repeated live runs the model followed those and
        # dropped the greeting every time. Prepending it here makes it certain, costs no tokens, and
        # cannot be talked out of — the model keeps owning the ANSWER, this owns the hello.
        #
        # Voice only: a chat window shows who you are, and a typed "Hi Radik," every session is
        # noise. The caller's name for the greeting: the token's claim, else their PROFILE.
        #
        # This used to fall back to `dev_caller_name`, a locally-configured stand-in that existed
        # for exactly one reason — squoot_be's token carries no name claim, so
        # `principal.display_name` is always None against a real backend and the greeting had
        # nothing to say. That made the concierge greet every caller by whatever name sat in an env
        # var, which is wrong twice over: it is the same name for everyone, and it is not theirs.
        #
        # The profile is the real source and is now read for it (`caller_given_name`). The env var
        # is gone. A verified claim still wins when a deployment's tokens carry one; when nothing is
        # known the greeting is simply nameless, which is the correct degrade.
        #
        # Not when the voice stage already said hello (``X-Voice-Greeted``): on the realtime path the
        # agent's own reply or its opening ack greets, and on 2026-10-09 the caller heard "Hi Ann
        # — sure, I'm on it." and then "Hi Ann, One option came up…".
        #
        # With a call id (the relay gateway names every call) the BRAIN decides from the call and
        # the user's last call start, not from the thread: a user with a chat history who rings is
        # still greeted when no call of theirs began in the window (voice-gateway-relay-only
        # FR-026). Without one, the thread having no history is the first turn, as before.
        greeting = ""
        greets = False
        if modality == "voice" and not voice_greeted:
            if greet_call_id is not None:
                greets = await _greets_this_call(principal, greet_call_id)
                # Claimed now, said only with the reply's first words: given back at the end of the
                # turn if it was not (`greeting_claimed`, #270).
                greeting_claimed = greets
            else:
                greets = _is_new_conversation(pending_state)
        if greets and not pending_state.interrupts:
            caller_name = principal.display_name
            if not caller_name:
                getter = getattr(app.state.backend, "caller_given_name", None)
                if getter is not None:
                    caller_name = await getter(principal)
            greeting = _greeting_text(caller_name)

        async for mode, chunk in graph.astream(
            payload, config=config, stream_mode=["messages", "updates"]
        ):
            if mode == "messages":
                message, _meta = chunk
                if not isinstance(message, AIMessageChunk):
                    continue
                # Suppress the model's PREAMBLE — the text it emits alongside a tool call
                # ("Let me first check today's date and search for providers"). That is
                # reasoning-in-progress, not an answer: the turn loops agent -> gate -> agent
                # once per tool round, so streaming it narrates every internal step aloud. In
                # voice that is unbearable — the 2026-08-21 transcript spoke five such fragments
                # before saying anything useful. The caller is kept company by the deliberate,
                # generic acknowledgements instead (FR-018/FR-062), which is what those exist for.
                #
                # Detected on the ACCUMULATED chunk, not this delta: providers stream a reply's
                # text before its tool_calls, so a per-delta test would let the first fragments
                # through before the tool call ever appeared. `chunk_has_tool_calls` tracks the
                # merged message for this run, so once a tool call shows up the whole reply is
                # withheld — including text already buffered.
                accumulated = message if accumulated is None else accumulated + message
                if _chunk_has_tool_calls(accumulated):
                    # This pass is calling tools: drop everything it has said, including text
                    # already buffered, and stay silent for the rest of the pass.
                    buffered = ""
                    suppressed = True
                    continue
                if suppressed:
                    continue
                text = message.text()
                if text:
                    # BUFFER rather than emit. A provider streams a reply's text BEFORE the tool
                    # call that follows it (DeepSeek does exactly this), so text that looks
                    # answer-like right now may turn out to be preamble one delta later. Emitting
                    # on arrival is unrecoverable once it reaches TTS — the caller has already
                    # heard it. So hold the words until the pass ends and the verdict is final;
                    # the flush at the agent-pass boundary below releases them in order.
                    buffered += text
                continue

            # An `updates` chunk marks the end of a node — i.e. an agent-pass boundary. The
            # verdict on the pass that just finished is now final, so release whatever it buffered:
            # text still held here belongs to a pass that called no tools, which makes it the
            # answer. Then reset, so the NEXT pass is judged on its own merits — the last pass of a
            # turn carries no tool calls and is what the user is waiting to hear.
            #
            # Unless the brain wrote this reply itself: a model reply that proposed a service or
            # time the caller never picked is replaced by the options (`brain/caller_pick.py`,
            # FR-031). The words the model streamed are dropped unsent; the brain's line goes out.
            options_line = _options_instead_words(chunk)
            if options_line is not None:
                buffered = options_line
            if buffered:
                spoken = _strip_deliberation(buffered) if modality == "voice" else buffered
                if spoken.strip():
                    greeted = len(greeting)
                    if greeting:
                        spoken, greeting = _prepend_greeting(greeting, spoken), ""
                        greeting_claimed = False
                    sent = scrub_reply(spoken, tid)
                    said.add(sent, greeted)
                    yield sse(EventType.TOKEN, {"text": sent})
            accumulated = None
            buffered = ""
            suppressed = False
            for node, update in (chunk or {}).items():
                if recorder is not None:
                    _record_tool_events(recorder, update, tool_names)
                if _requests_end_call(update):
                    # HELD BACK, not yielded here. `end_call` is a read tool, so the graph runs it
                    # and loops back to `agent`, which only THEN generates the farewell — the tool
                    # result therefore arrives BEFORE the words the caller is supposed to hear.
                    # Emitting on sight would hang up on a silent line. The flag is drained at the
                    # end of the stream instead, after every token, which is the ordering the tool
                    # docstring promises ("the farewell is spoken first").
                    end_call_requested = True
                for event in await _events_for_update(
                    node, update, cards=cards, resumed_hold=resumed_hold, reads=card_reads
                ):
                    yield event
                outcome_words = _payment_outcome_words(update)
                if outcome_words is not None:
                    # A node's fixed reply is not a model chunk, so it is streamed here: the
                    # sentence the payment report ended the turn with (FR-009..011).
                    sent = scrub_reply(outcome_words, tid)
                    said.add(sent, 0)
                    yield sse(EventType.TOKEN, {"text": sent})

        # Safety flush: release any text still buffered when the stream ended. The pass-boundary
        # flush above covers the normal path, but a stream that finishes without a trailing
        # `updates` chunk would otherwise swallow the reply entirely — silence being a far worse
        # failure than a late word.
        if buffered:
            spoken = _strip_deliberation(buffered) if modality == "voice" else buffered
            if spoken.strip():
                greeted = len(greeting)
                if greeting:
                    spoken, greeting = _prepend_greeting(greeting, spoken), ""
                    greeting_claimed = False
                sent = scrub_reply(spoken, tid)
                said.add(sent, greeted)
                yield sse(EventType.TOKEN, {"text": sent})
            buffered = ""

        # An interrupt leaves the graph paused: surface what the user must answer. Two distinct
        # events carry the SAME payload deliberately, for two different clients (VOICE.md §4): the
        # `action` card is what the text client renders and what the voice stage draws as the
        # simultaneous RTVI card; the dedicated `confirm` event is what the voice stage's brain
        # bridge listens for specifically to trigger the SPOKEN summary — it must not have to infer
        # that intent by pattern-matching action.type out of the generic card stream.
        state = await graph.aget_state(config)
        if greeting_claimed and greet_call_id is not None:
            # The hello is spent as soon as the turn speaks anything: reply text, the readback of a
            # gate the caller is about to hear, or a wait line. It goes back only when the turn
            # spoke nothing at all, so the call's next turn greets instead; a "Hi Ann," in the
            # middle of a call is the failure this guards (#270).
            if (
                said.chars == 0
                and not state.interrupts
                and not (wait_line_spoke and wait_line_spoke())
            ):
                await _release_greeting(principal, greet_call_id)
            greeting_claimed = False
        reply = spoken_reply_of(state, pending_state) if modality == "voice" else None
        if reply is not None:
            # The reply the model wrote is not what the caller was told: keep what was sent.
            await keep_spoken_reply(
                graph,
                tid,
                reply,
                said.text,
                turn_id=turn_id or uuid.uuid4().hex,
                offset=said.offset,
                recorder=recorder,
            )
        if state.interrupts:
            asked = gate_hold_id(state.interrupts)
            reask = asked is not None and asked == gate_hold_id(pending_state.interrupts)
            if recorder is not None:
                recorder.flow("gate_asked", hold_id=asked, reask=reask)
            payload_ = scrub_payload(state.interrupts[0].value, tid)
            if cards:
                if not reask and isinstance(payload_, dict):
                    # A clash the hold met is shown as a card, once per call, ahead of the
                    # confirm card (owner decision 2026-12-12, golden CL-05). A re-ask's clash
                    # card is already on screen.
                    for clash in _clash_cards(payload_.get(_CLASH_CARDS_KEY)):
                        yield sse(EventType.ACTION, clash)
                # A re-ask's card was sent when the gate was first asked: drawn again beside the
                # re-ask, never left where it first stood (`_gate_card_events`).
                for card in _gate_card_events(payload_, again=reask, before=gate):
                    yield card
            yield sse(EventType.CONFIRM, _wire_gate(payload_))

        # Every token for this turn has been yielded, so the farewell is fully queued ahead of
        # this. Ordered before DONE so a client that stops reading at DONE still receives it.
        if end_call_requested:
            yield sse(EventType.HANGUP, {})

        yield sse(EventType.DONE, {"session_id": request.session_id})
    except GraphRecursionError:
        # The turn would not end by itself: end it on a fixed line, not an error. The next turn
        # starts from the checkpoint, and the agent answers any call left without a result.
        logger.warning("turn hit the recursion limit (thread=%s)", tid)
        sent = _RUNAWAY_TURN_LINE
        yield sse(EventType.TOKEN, {"text": sent})
        yield sse(EventType.DONE, {"session_id": request.session_id})
    except Exception as exc:
        # Log the detail; tell the client only that the turn failed — and, for the one failure the
        # caller can act on, why: a model quota/throttle is not an outage, and retrying a minute
        # later is the right move. Everything else stays a generic message (no internals leak).
        logger.exception("turn failed (thread=%s)", tid)
        # The error line is spoken, so a claimed greeting is spent with it, as with any other speech.
        yield sse(EventType.ERROR, {"message": turn_error_message(exc)})


def _tap_card(request: ChatRequest) -> str | None:
    """The card a tap was made on, when a newer tap on it may take its place (#278): the surface
    of a caller's tap on a card, or ``None``. Words, a confirm card's Book or Cancel (a gate
    answer, ADR-0008), the app's payment or approval report, and a renderer error are never
    replaced by a later tap."""
    if request.a2ui_action is None:
        return None
    try:
        action = read_renderer_message(request.a2ui_action)
    except MalformedAction:
        return None
    if (
        not isinstance(action, CardAction)
        or hold_of_confirm_surface(action.surface_id) is not None
        or is_payment_report_action(action)
        or is_approval_report_action(action)
    ):
        return None
    return action.surface_id or None


def _payment_outcome_words(update: object) -> str | None:
    """The fixed sentence the brain ended the turn with (a payment report's, or its own question
    after a refused hold was proposed again), when ``update`` carries it."""
    if not isinstance(update, dict):
        return None
    for message in update.get("messages") or []:
        if isinstance(message, AIMessage) and (
            message.additional_kwargs.get(PAYMENT_OUTCOME_MARK)
            or message.additional_kwargs.get(FIXED_REPLY_MARK)
        ):
            text = message.text()
            return text if text.strip() else None
    return None


def _options_instead_words(update: object) -> str | None:
    """The line the brain wrote in place of a model reply that picked for the caller, or a reply
    whose claim that options are on the screen the brain checked (and cut when no card exists),
    or a reply the spoken-replies sanitizer reshaped (``brain/spoken.py``), when this ``updates``
    chunk carries it."""
    if not isinstance(update, dict):
        return None
    for node_update in update.values():
        if not isinstance(node_update, dict):
            continue
        for message in node_update.get("messages") or []:
            if isinstance(message, AIMessage) and (
                message.additional_kwargs.get(OPTIONS_INSTEAD_MARK)
                or message.additional_kwargs.get(CARD_FOR_REPLY_MARK)
                or message.additional_kwargs.get(SPOKEN_MARK)
                or message.additional_kwargs.get(NEXT_STEP_MARK)
            ):
                text = message.text()
                return text if text.strip() else None
    return None


async def _timed_turn(
    turn_id: str, received_at: float, events: AsyncGenerator[dict[str, str], None]
) -> AsyncGenerator[dict[str, str], None]:
    """Pass a turn's events through unchanged, writing its one pre-model record when it ends
    (brain-voice-warm-path FR-023).

    The turn runs while this iterates it, in the run's own task (``api/turns.py``), so the model
    calls it makes see the timing the block sets: how long from ``received_at`` until its first
    model request was on the wire, and whether that request reused a connection or opened one.
    """
    with turn_timing(turn_id, received_at):
        async with aclosing(events):
            async for event in events:
                yield event


def _recordable_action(raw: object) -> object:
    """A tap as the conversation log may keep it. A payment report is cut to its contract's four
    fields (INV-008) before it is written; every other tap is kept as it came."""
    try:
        action = read_renderer_message(raw)
    except MalformedAction:
        return raw
    if isinstance(action, CardAction) and is_payment_report_action(action):
        return reduced_payment_report(action)
    if isinstance(action, CardAction) and is_approval_report_action(action):
        return reduced_approval_report(action)
    return raw


async def _recorded_turn(
    events: AsyncGenerator[dict[str, str], None],
    recorder: ConversationRecorder,
    request: ChatRequest,
    *,
    ran: Callable[[], bool],
    caller_words: str | None = None,
    voice_history: VoiceHistory | None = None,
    voice_turn: VoiceTurn | None = None,
    turn_trace: TurnTrace | None = None,
) -> AsyncIterator[dict[str, str]]:
    """Pass a turn's events through unchanged, writing its words to the conversation log.

    The caller's message (or the tapped confirmation, as JSON) is recorded before the turn runs —
    with the caller's own words, when a delegated message came with them (:func:`_delegated_message`),
    the one place they are written down (FR-018) —
    and the reply after it ends — however it ends, a dropped client included — as the text the
    client was sent: the ``token`` text, an ``error`` notice, and the confirmation question when the
    turn stops at the gate. Recording queues and returns, so the stream never waits on it.

    It is also the turn's call flow: the recorder is bound for the capabilities' own steps
    (``observability/call_flow.py``) while the turn runs, and ``turn_end`` says how it ended for
    its client. ``ran`` says whether the turn's run began (``api/turns.py``): one that never did is
    ``not_started`` (its client left while it waited for the thread) or ``busy`` (the wait gave up);
    ``cancelled`` is a client that left mid-run, whose run carries on and keeps logging its steps.

    A voice turn's words and reply are also collected for the conversation history and handed to
    ``voice_history`` once the stream ends, for a turn that ran (`api/voice_history.py`).

    With tracing on, ``turn_end`` also names the Langfuse trace the turn's run opened
    (``trace_id``, from ``turn_trace``); with it off, or for a turn that opened none, the field is
    left off.
    """
    binding = bind_call_flow(recorder)
    started = time.monotonic()
    seen: set[str] = set()
    if request.message is not None:
        recorder.user_turn(
            request.message
            if caller_words is None
            else _delegated_message(caller_words, request.message)
        )
    elif request.a2ui_action is not None:
        recorder.user_turn(json.dumps(_recordable_action(request.a2ui_action), default=str))
    reply: list[str] = []
    try:
        async with aclosing(events):
            async for event in events:
                seen.add(str(event.get("event")))
                if recorder.enabled:
                    _collect_reply(reply, event)
                if voice_turn is not None:
                    voice_turn.observe(event)
                yield event
    finally:
        if voice_history is not None and voice_turn is not None and ran():
            # A turn that never ran (its client left, or the wait gave up) said nothing to record.
            # The rows are written in the background: this stream has already sent its last event.
            voice_history.submit(voice_turn)
        recorder.assistant_turn(" ".join(reply))
        if not ran():
            # A turn that never ran yet ended on `done` was a tap a newer one on its card replaced.
            if EventType.ERROR in seen:
                outcome = "busy"
            else:
                outcome = "superseded" if EventType.DONE in seen else "not_started"
        elif EventType.ERROR in seen:
            outcome = "error"
        else:
            outcome = "done" if EventType.DONE in seen else "cancelled"
        ending: dict[str, Any] = {
            "outcome": outcome,
            "duration_ms": round((time.monotonic() - started) * 1000),
            "gate_armed": EventType.CONFIRM in seen,
            "hangup": EventType.HANGUP in seen,
        }
        trace_id = turn_trace.trace_id if turn_trace is not None else None
        if trace_id is not None:
            ending["trace_id"] = trace_id
        recorder.flow("turn_end", **ending)
        release_call_flow(binding)
        recorder.flush()


def _collect_reply(reply: list[str], event: dict[str, str]) -> None:
    """Add the text one SSE event carries to the client, if it carries any. Never raises."""
    try:
        _collect_event_text(reply, event)
    except Exception:
        logger.warning("conversation log: could not read a %s event's text", event.get("event"))


def _collect_event_text(reply: list[str], event: dict[str, str]) -> None:
    kind = event.get("event")
    if kind not in (EventType.TOKEN, EventType.ERROR, EventType.CONFIRM):
        return
    try:
        data = json.loads(event.get("data") or "{}")
    except ValueError:
        return
    if not isinstance(data, dict):
        return
    if kind == EventType.CONFIRM:
        # What the gate asks, as the client was told to say it (``speak``): the side reply on a
        # re-ask, the hold's summary otherwise. An event without the field is read the same way.
        text = data.get("speak") if "speak" in data else speak_of(data)
    else:
        text = data.get("text") if kind == EventType.TOKEN else data.get("message")
    if isinstance(text, str) and text.strip():
        reply.append(text.strip())


def _record_tool_events(recorder: ConversationRecorder, update: Any, names: dict[str, str]) -> None:
    """Write one node's tool calls and results to the conversation log (FR-014).

    Read off the graph's state updates rather than from inside its nodes: LangGraph replays a node
    on resume, so a record made inside ``confirm`` would be made again on every replay, while each
    update here is streamed once, when its node completes. A held write's call is answered by the
    gate's ``pending_confirmation`` first and by ``confirm``'s outcome once the caller decides, so
    it gets both results, in that order. Never raises: the turn must not fail for its record.
    """
    if not recorder.enabled or not isinstance(update, dict):
        return
    try:
        _record_update(recorder, update, names)
    except Exception:
        logger.warning("conversation log: could not record a node's tool events")


def _record_update(recorder: ConversationRecorder, update: dict, names: dict[str, str]) -> None:
    for message in update.get("messages") or []:
        if isinstance(message, ToolMessage):
            result: Any = message.content
            if message.artifact is not None:
                result = {"content": message.content, "artifact": message.artifact}
            tool = message.name or names.get(message.tool_call_id)
            recorder.tool_result(tool, message.tool_call_id, result)
            continue
        for call in getattr(message, "tool_calls", None) or []:
            call_id = call.get("id") or ""
            names[call_id] = call.get("name") or ""
            recorder.tool_call(call.get("name"), call_id, call.get("args"))
    pending = update.get("pending_confirmation")
    if isinstance(pending, dict):
        call_id = pending.get("tool_call_id") or ""
        recorder.tool_result(names.get(call_id), call_id, {"pending_confirmation": pending})


def turn_error_message(exc: BaseException) -> str:
    """The client-facing text for a failed turn: generic, except a model throttle is named.

    Matched on the exception's class name and message rather than on provider-specific types so
    both Bedrock surfaces map the same way — botocore raises ``ThrottlingException`` (the runtime
    endpoint; dev 2026-08-20: "Too many tokens per day" after 4 retries, ~14 s), the OpenAI SDK
    raises ``RateLimitError`` (HTTP 429 on mantle).
    """
    name = type(exc).__name__
    text = str(exc)
    if (
        "Throttling" in name
        or "RateLimit" in name
        or "ThrottlingException" in text
        or "Too many tokens" in text
    ):
        return "the concierge is over its usage limit right now — please try again in a minute"
    return "the concierge hit an error on this turn"


async def _greets_this_call(principal: Principal, call_id: str) -> bool:
    """Whether this turn of ``call_id`` opens with the brain's greeting (FR-026).

    Asks :mod:`concierge.voice_greeting`, which decides and records in one step. Any error from the
    store means no greeting (A27): a missed hello costs a courtesy, and a store that cannot say
    whether the caller was already greeted could greet them twice.
    """
    from concierge.voice_greeting import get_voice_greetings

    try:
        return await get_voice_greetings().greets(principal.user_id, call_id)
    except Exception:  # noqa: BLE001 — a store outage must never fail the turn, nor greet twice
        logger.warning("could not decide the voice greeting; not greeting", exc_info=True)
        return False


async def _release_greeting(principal: Principal, call_id: str) -> None:
    """Give back a greeting this turn claimed but never said, so the call's next turn greets.

    Best effort: a store that cannot release leaves the greeting spent, the same courtesy lost as a
    store that could not decide (A27)."""
    from concierge.voice_greeting import get_voice_greetings

    try:
        await get_voice_greetings().release(principal.user_id, call_id)
    except Exception:  # noqa: BLE001 -- never fail the turn over a hello
        logger.warning("could not release the voice greeting", exc_info=True)


def _is_new_conversation(state: Any) -> bool:
    """True when this thread has no history yet — i.e. the caller's very first turn.

    Read from the checkpoint the turn already fetched, so this costs nothing extra. Derived from
    state rather than tracked in a counter for the same reason the brain does it that way: the
    graph replays on resume, and anything increment-based would greet twice or not at all.
    """
    values = getattr(state, "values", None)
    if not isinstance(values, dict):
        return True  # no checkpoint at all — nothing has been said on this thread
    return not values.get("messages")


def _greeting_text(display_name: str | None) -> str:
    """The spoken hello, with the caller's name when the credential carries one.

    Usually nameless: `squoot_be`'s client JWT has no name claim (see `Principal.display_name`), so
    the second form is what runs today and must read naturally on its own. Ends with a space so it
    joins the model's first sentence as one utterance rather than a separate one — the greeting
    rides ON the answer, it does not cost the caller a turn.
    """
    return f"Hi {display_name}, " if display_name else "Hi, "


def _prepend_greeting(greeting: str, reply: str) -> str:
    """Join the greeting onto the model's first spoken text as ONE utterance.

    Deliberately does NOT lower-case the reply's first word, though "Hi Radik, QuickClips can take
    you" would read marginally better as one sentence. There is no reliable way to tell an ordinary
    capitalised word from a business name — "Sharp & Co." and "Tomorrow" have the same shape — and
    lower-casing a name makes TTS say "sharp", mangling the one word the caller most needs to hear
    correctly. A capital after a comma is barely audible; a corrupted business name is not.
    """
    return greeting + reply


class _Said:
    """What a turn sent to be spoken: how many characters so far, and the last agent pass's text —
    the reply the turn ends on — with where it starts among them, after any greeting."""

    __slots__ = ("chars", "offset", "text")

    def __init__(self) -> None:
        self.chars = 0
        self.offset = 0
        self.text = ""

    def add(self, sent: str, greeted: int) -> None:
        """``sent`` went out as one ``token`` event, its first ``greeted`` characters a greeting."""
        self.text, self.offset = sent[greeted:], self.chars + greeted
        self.chars += len(sent)


def _requests_end_call(update: Any) -> bool:
    """True when this node update contains a successful ``end_call`` tool result.

    Read from the tool RESULT rather than from the model's tool CALL: a call that the gate refused
    (over its write budget, a disabled tool) still appears as a call, and hanging up on a refusal
    would end the session on a turn the caller never got an answer to.
    """
    if not isinstance(update, dict):
        return False
    for message in update.get("messages") or []:
        if getattr(message, "name", None) != "end_call":
            continue
        if _parse_content(getattr(message, "content", None)) == {"ended": True}:
            return True
    return False


class _CardReads:
    """What a turn's cards need beyond their own tool result (`concierge-agent-ui` FR-010, FR-011),
    gathered as the turn runs and read from the thread at most once.

    A SlotPicker names its venue, which an availability result does not: the venue is the one the
    call's ``business_id`` handle names, in a search result of this turn or an earlier one. A
    VenueList row carries the venue's own id, which the model only ever saw as a handle: the handle
    is resolved here, for the app, never for the model.
    """

    def __init__(self, graph: Any, config: Any, tid: str) -> None:
        self._graph = graph
        self._config = config
        self._tid = tid
        self._calls: dict[str, dict[str, Any]] = {}
        self._venues: dict[str, str] = {}
        self._results: dict[str, Any] = {}
        self._read_thread = False
        self.drawn: set[str] = set()
        """Tool call ids whose cards this turn already sent, so the options the brain sends in
        place of a model's pick are not drawn a second time beside them."""
        self.option_surface: str | None = None
        """The surface of the option card this turn has up (`concierge-ask-first-booking`
        FR-012): a reply puts one choice to the caller, so a later one replaces it."""

    def one_option_card(self, cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """What to send for a tool's option cards so the turn shows ONE: its first card, after a
        ``deleteSurface`` for the option card this turn already put up. The latest is the one the
        reply is about (a search's venues, then the picked venue's menu)."""
        if not cards:
            return []
        card = cards[0]
        out: list[dict[str, Any]] = []
        if self.option_surface is not None:
            down = checked([delete_surface(self.option_surface)], card="deleteSurface")
            if down is not None:
                out.append(down)
        out.append(card)
        self.option_surface = _surface_of(card)
        return out

    def note(self, message: Any) -> None:
        """Remember a tool call's arguments, an options result, and a search result's venue
        names."""
        for call in getattr(message, "tool_calls", None) or []:
            if isinstance(call, dict) and call.get("id"):
                self._calls[str(call["id"])] = dict(call.get("args") or {})
        call_id = getattr(message, "tool_call_id", None)
        if call_id and getattr(message, "name", None) in {*OPTION_TOOLS, "get_service_pricing"}:
            self._results[str(call_id)] = message
        if getattr(message, "name", None) == "search_providers":
            for row in providers_of(_parse_content(getattr(message, "content", None))):
                if row.get("business_id"):
                    self._venues[str(row["business_id"])] = str(row["name"]).strip()

    async def venue_of(self, tool_call_id: str | None) -> str | None:
        """The venue name an availability call was for, or ``None`` when it cannot be told."""
        if not tool_call_id:
            return None
        if tool_call_id not in self._calls and not self._read_thread:
            await self._read()
        business = self._calls.get(tool_call_id, {}).get("business_id")
        if business is None:
            return None
        if str(business) not in self._venues and not self._read_thread:
            await self._read()
        return self._venues.get(str(business))

    async def timed_search(self, tool_call_id: str | None) -> bool:
        """Whether a ``search_providers`` call was asked for a day (its When filter)."""
        if not tool_call_id:
            return False
        if tool_call_id not in self._calls and not self._read_thread:
            await self._read()
        args = self._calls.get(tool_call_id, {})
        return any(
            isinstance(args.get(field), str) and args[field].strip()
            for field in ("date", "date_from", "date_to")
        )

    async def business_of(self, tool_call_id: str | None) -> str | None:
        """The business handle a call named in its ``business_id`` argument, or ``None``."""
        business = (await self.args_of(tool_call_id)).get("business_id")
        return str(business) if business else None

    async def args_of(self, tool_call_id: str | None) -> dict[str, Any]:
        """The arguments a tool call was made with, or ``{}`` when the call cannot be found."""
        if not tool_call_id:
            return {}
        if tool_call_id not in self._calls and not self._read_thread:
            await self._read()
        return self._calls.get(tool_call_id, {})

    async def result_of(self, tool_call_id: str) -> Any:
        """The options result (a search or an availability check) a call id names, from this turn
        or the thread's history, or ``None``."""
        if tool_call_id not in self._results and not self._read_thread:
            await self._read()
        return self._results.get(tool_call_id)

    async def _read(self) -> None:
        self._read_thread = True
        try:
            state = await self._graph.aget_state(self._config)
        except Exception as exc:  # a card is never worth failing the turn for (INV-005)
            logger.warning("agent ui: thread not read for a card (%s)", type(exc).__name__)
            return
        for message in (getattr(state, "values", None) or {}).get("messages") or []:
            self.note(message)

    async def resolve(self, handles: set[str]) -> dict[str, str]:
        """The real identifiers the given handles stand for in this conversation."""
        store = get_handle_store()
        resolved: dict[str, str] = {}
        for handle in handles:
            try:
                real = await store.resolve(self._tid, handle)
            except Exception as exc:  # INV-005
                logger.warning("agent ui: a handle was not resolved (%s)", type(exc).__name__)
                continue
            if real:
                resolved[handle] = real
        return resolved


async def _events_for_update(
    node: str,
    update: Any,
    *,
    cards: bool = False,
    resumed_hold: str | None = None,
    reads: _CardReads | None = None,
) -> list[dict[str, str]]:
    """Map a node's state update onto action-protocol events: tool activity, and a card for each
    tool result that has one, when the client can draw cards (`concierge-agent-ui` FR-003)."""
    if not isinstance(update, dict):
        return []

    events: list[dict[str, str]] = []
    for message in update.get("messages") or []:
        if reads is not None:
            reads.note(message)
        name = getattr(message, "name", None)
        marks = getattr(message, "additional_kwargs", {})
        # The brain's own options line, or a reply that says options are on the screen: either
        # names the result whose card goes out with it (`brain/screen_claim.py`).
        mark = marks.get(OPTIONS_INSTEAD_MARK) or marks.get(CARD_FOR_REPLY_MARK)
        if (
            isinstance(mark, dict)
            and mark.get("tool_call_id")
            and cards
            and reads is not None
            and str(mark.get("tool_call_id")) not in reads.drawn
        ):
            # The brain's own reply, sent in place of the model's pick: its options as a card,
            # unless this turn already drew it.
            try:
                source = await reads.result_of(str(mark.get("tool_call_id")))
                for card in reads.one_option_card(
                    await _cards_for_tool(str(mark.get("tool")), source, None, reads)
                    if source is not None
                    else []
                ):
                    events.append(sse(EventType.ACTION, card))
            except Exception as exc:  # a card is never worth failing the turn for (INV-005)
                logger.warning("agent ui: options card not built (%s)", type(exc).__name__)
        if name is None:
            continue

        # Tool activity drives the voice stage's spoken ack — it must be emitted as the tool runs,
        # not after (VOICE.md §5, FR-062).
        events.append(sse(EventType.TOOL_ACTIVITY, {"tool": name, "node": node}))

        if not cards or reads is None:
            continue
        try:
            built = await _cards_for_tool(name, message, resumed_hold, reads)
            if name in OPTION_CARD_TOOLS:
                built = reads.one_option_card(built)
            for card in built:
                events.append(sse(EventType.ACTION, card))
                reads.drawn.add(str(getattr(message, "tool_call_id", "")))
        except Exception as exc:  # a card is never worth failing the turn for (INV-005)
            logger.warning("agent ui: %s card not built (%s)", name, type(exc).__name__)

    return events


OPTION_CARD_TOOLS = frozenset({*OPTION_TOOLS, "get_service_pricing", SHOW_LAST_OPTIONS})
"""The tools whose cards put a choice to the caller: at most one such card per turn (FR-012).
The confirm card and a booking summary are not choices and are never counted."""


async def _cards_for_tool(
    tool_name: str, message: Any, resumed_hold: str | None, reads: _CardReads
) -> list[dict[str, Any]]:
    """The cards a tool result is shown as (FR-010, FR-011, FR-013), each checked against the
    catalog (FR-002); a refused one is left out.

    Reads ``artifact`` where the gate sets one (a commit), otherwise the JSON ``content`` the read
    tools return. A refusal or recovery instruction is prose, not a result, and has no card.
    """
    artifact = getattr(message, "artifact", None)
    if (
        tool_name.startswith("hold_")
        and isinstance(artifact, dict)
        and "hold_id" not in artifact
        and artifact.get("clashes")
    ):
        # A proposal refused over one of the caller's own bookings: the clash as a card, once per
        # call (the gate keeps only a clash not shown before). The model says the refusal.
        return _clash_cards(artifact.get("clashes"))
    if tool_name == "confirm_hold" and isinstance(artifact, dict) and artifact.get("booking_ref"):
        if resumed_hold is None:
            return []
        card = checked(booking_summary(resumed_hold), card="BookingSummary")
        return [card] if card is not None else []

    if tool_name == SHOW_LAST_OPTIONS:
        # The options shown again (`tools/last_options.py`): the cards of the result the tool
        # found, built from the thread's own copy of it as they were the first time — no backend
        # call. Fresh surface ids, so they are drawn as new cards beside the reply.
        source_id = artifact.get("tool_call_id") if isinstance(artifact, dict) else None
        source = await reads.result_of(str(source_id)) if source_id else None
        source_name = getattr(source, "name", None)
        if source is None or source_name not in OPTION_SOURCE_TOOLS:
            return []
        reads.drawn.add(str(source_id))
        return await _cards_for_tool(str(source_name), source, None, reads)

    data = _parse_content(getattr(message, "content", None))
    if data is None:
        return []

    match tool_name:
        case "find_openings":
            # One card at most, and only for a real choice (`concierge-ask-first-booking` FR-007..
            # FR-011): one time and nothing free are said, not drawn.
            if not isinstance(data, dict):
                return []
            venues = data.get("openings")
            handles = {
                str(row[field])
                for row in venues or []
                if isinstance(row, dict)
                for field in ("business_id", "location_id", "logo_url")
                if row.get(field)
            }
            real = await reads.resolve(handles)
            messages = opening_cards(data, real)
            kind = {"venues": "VenueList", "times": "SlotPicker", "services": "ServiceMenu"}
            card = (
                checked(messages, card=kind.get(str(data.get("offer")), "Openings"))
                if messages is not None
                else None
            )
            return [card] if card is not None else []
        case "search_providers":
            if await reads.timed_search(getattr(message, "tool_call_id", None)):
                # A search asked for a day or time keeps a venue when ANYONE there is free then,
                # whatever they do: its venues are not bookable times, so they are not drawn as a
                # choice (`concierge-ask-first-booking` FR-012). `find_openings` draws real ones.
                return []
            providers = providers_of(data)
            handles = {
                str(row[field])
                for row in providers
                for field in ("business_id", "location_id", "logo_url")
                if row.get(field)
            }
            real = await reads.resolve(handles)
            messages = venue_list(new_surface_id("venues"), providers, real, real, real)
            card = checked(messages, card="VenueList") if messages is not None else None
            return [card] if card is not None else []
        case "get_availability":
            call_id = getattr(message, "tool_call_id", None)
            venue = await reads.venue_of(call_id)
            # The service the times were read for and the venue's handle ride on the Hold tap,
            # so the tap is the caller's pick of both (dev chat 66016a6d, 2026-12-02).
            args = await reads.args_of(call_id)
            service, business = args.get("service"), args.get("business_id")
            built = [
                checked(messages, card="SlotPicker")
                for messages in slot_pickers(
                    data,
                    venue,
                    service=service if isinstance(service, str) else None,
                    business_id=business if isinstance(business, str) else None,
                )
            ]
            return [card for card in built if card is not None]
        case "get_service_pricing":
            # A venue with several services: the caller picks one on a card, the concierge never
            # does (`voice-gateway-relay-only` FR-030). One service is no choice, so no card.
            call_id = getattr(message, "tool_call_id", None)
            business = await reads.business_of(call_id)
            if business is None:
                return []
            venue = await reads.venue_of(call_id)
            messages = service_menu(data, venue, business)
            card = checked(messages, card="ServiceMenu") if messages is not None else None
            return [card] if card is not None else []
    return []


def _surface_of(card: dict[str, Any]) -> str | None:
    """The surface id a checked card creates, or ``None``."""
    for message in (card.get("data") or {}).get("messages") or []:
        surface = (message.get("createSurface") or {}).get("surfaceId")
        if isinstance(surface, str) and surface:
            return surface
    return None


def _parse_content(content: Any) -> Any:
    """Tool content arrives JSON-serialized; return the structure, or None if it is plain prose."""
    if not isinstance(content, str):
        return content
    try:
        return json.loads(content)
    except ValueError:
        return None


app = create_app()
