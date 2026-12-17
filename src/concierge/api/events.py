"""The SSE event contract for ``POST /v1/chat`` — the action protocol (D1.15, revised 2026-11-22).

One contract, two clients: the iOS text client renders these directly; the voice stage maps them
onto Pipecat frames — ``token`` → sentence-chunked TTS, ``tool_activity`` → a spoken ack that holds
the floor during long tool runs, ``action`` → an RTVI server message the app draws as a card,
``hangup`` → close the session once the farewell has been spoken (ADR-0012, VOICE.md §3). Adding an event
type here is a protocol change for BOTH clients.

Every ``action`` is one Squoot A2UI message, ``{"type": "a2ui", "data": {"messages": [...]}}``,
built and checked by :mod:`concierge.agent_ui` (`_spec/features/concierge-agent-ui` FR-001). No
other action type is sent (FR-040).

Wire format is SSE: ``event: <type>`` + ``data: <json>``.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, Field


class EventType(StrEnum):
    TOKEN = "token"
    TOOL_ACTIVITY = "tool_activity"
    ACTION = "action"
    CONFIRM = "confirm"
    DONE = "done"
    ERROR = "error"
    SAY = "say"
    """A line to say NOW, while the turn goes on (voice-gateway-relay-only FR-021, D0).

    Data ``{"text": "<line>"}``: one complete short line, the brain's own wait line (after
    ``voice_wait_line_after_seconds`` with no reply text) or its one check-in (at
    ``voice_check_in_after_seconds``), see :mod:`concierge.api.wait_lines`. NOT reply text: it is
    never part of what the caller is told, never written to the conversation log or history, and
    never counted as the turn's reply. Sent for ``X-Modality: voice`` only; a text client never
    receives one and may ignore it anyway. A gateway that does not know the event ignores it."""
    HANGUP = "hangup"
    """The conversation is over and the session should close (2026-08-21).

    A TRANSPORT CONTROL SIGNAL, deliberately not an ``action``. An action is a card the app
    draws, and the voice stage passes every one of them on without branching on what it means —
    that indifference is INV-001, so an action that had to be *acted on* would
    quietly break the invariant for all the others. This is a separate event type precisely so the
    voice stage can treat it as the one control signal it does interpret, while actions stay
    uninterpreted.

    Text clients may ignore it: a chat window has no call to hang up. Voice speaks the farewell
    that arrived as ordinary ``token`` events, then ends the session.

    Named for what the TRANSPORT does, not for the tool that triggers it. ``transport/`` is barred
    from containing any tool name (INV-001, enforced by
    ``test_no_transport_module_contains_reasoning_tool_or_identity_logic``), and that guard is worth
    keeping strict — so the signal the voice stage consumes deliberately does not share a name with
    the brain-side tool that produces it. The stage reacts to "the session should close"; it never
    learns which tool decided that, or why."""


class ChatRequest(BaseModel):
    """A turn. ``session_id`` is the conversation (== graph ``thread_id`` suffix, FR-041).

    Exactly one of ``message`` (the user said something) or ``a2ui_action`` (they tapped a card) is
    expected. A typed or spoken "yes" arrives as ``message`` and is classified by the graph, never
    by the client. A tap answers a gate only when it is the Book action on the armed hold's confirm
    card (``concierge.agent_ui.actions.confirm_answer``, `concierge-agent-ui` FR-020); every other
    tap is the caller's turn in words.
    """

    session_id: str
    message: str | None = None
    a2ui_action: Any = None
    """An A2UI renderer-to-agent message as the app sent it: ``{"version": "1.0", "action": {...}}``
    or the bare action (`concierge-agent-ui` FR-005, A4). A renderer ``error`` is accepted too, and
    answers nothing. Typed loosely so a value that is not an object is the route's 400 (FR-023),
    not a 422."""
    a2ui_capabilities: dict[str, Any] | None = None
    """The app's A2UI renderer capabilities, ``{"1.0": {"supportedCatalogIds": [...]}}``. Cards are
    sent only when they list ``squoot.concierge.v1`` (FR-003)."""
    caller_words: str | None = None
    """The caller's own words behind a DELEGATED ``message`` (P12): the voice agent's
    ``ask_the_concierge`` request is its paraphrase of the caller, and on 2026-10-09 it dropped
    "next week". With them, a new turn reads the caller's words as the message and the agent's as a
    note beside them. Honoured only with ``X-Delegated-Request`` and only for a new turn: an armed
    gate is answered from ``message`` exactly as before, and never by these. Words only — never
    identity, which travels out-of-band (``PRINCIPAL_CONFIG_KEY``)."""
    suggestion_id: str | None = None
    """The concierge suggestion whose push the caller tapped to open this conversation
    (concierge-agent-parity FR-030): the push's opaque id, sent with the first turn after the tap.
    Honoured only with ``suggestion_taps_enabled``, only for a new turn (a live gate is answered as
    before) and only when the suggestion is the verified caller's own; otherwise ignored. On a live
    suggestion the turn is the tap, so ``message`` may be any text (an empty string will do)."""


class SessionEndRequest(BaseModel):
    """The conversation ``session_id`` is over (``POST /v1/session/end``): the voice stage's
    hang-up. Names the session only — whose it is comes from the bearer."""

    session_id: str


SEED_TEXT_MAX_CHARS = 20_000
"""One seeded message's longest text: the longest squoot_be stores, so a message read back always
fits."""

TITLE_CLIENT_WORDS_MAX_CHARS = 4000
TITLE_REPLY_MAX_CHARS = 8000
"""What a title is asked from: a title needs the request and the answer's gist, not all of them. The
voice stage cuts to these before it asks."""


class SeedMessage(BaseModel):
    """One earlier message of a continued conversation: who said it and what."""

    speaker: Literal["client", "concierge"]
    text: str = Field(min_length=1, max_length=SEED_TEXT_MAX_CHARS)


class SessionSeedRequest(BaseModel):
    """A continued conversation's earlier messages, oldest first, for the brain thread of
    ``session_id`` (``POST /v1/session/seed``, `concierge-chat-history` FR-020). Whose thread it is
    comes from the bearer, never from here. squoot_be returns at most 1,000 messages."""

    session_id: str
    messages: list[SeedMessage] = Field(max_length=1000)


class TitleRequest(BaseModel):
    """A conversation's first exchange, to be titled (``POST /v1/conversation/title``,
    `concierge-chat-history` FR-007). Words only: whose conversation it is never travels here."""

    client_words: str = Field(min_length=1, max_length=TITLE_CLIENT_WORDS_MAX_CHARS)
    reply: str = Field(min_length=1, max_length=TITLE_REPLY_MAX_CHARS)


class TitleResponse(BaseModel):
    """A 3-6 word title, or ``None`` when there is none to give (EC-003: the fallback stays)."""

    title: str | None


class VoiceContextBooking(BaseModel):
    """One upcoming booking as it may enter a realtime session's preload (`realtime-voice-front`
    #96, FR-005/INV-006).

    Deliberately narrow: no ``price`` (``Booking`` itself never carries one), no ``location_id``,
    ``timezone``, ``staff_name`` or ``end_at`` — nothing that reads as availability or an
    operational fact the fast agent could restate as though it looked it up. What is here is only
    what a caller would want said back to them by name: which business, what service, when, and its
    status. ``business_name`` is optional because ``Booking.business_name`` is (older/stub records).

    FR-021d (T-7, #110): the excluded ``staff_name`` is also the bound this feature adds on a
    THIRD PARTY's name reaching a vendor. A caller's own upcoming booking names a staff member
    they already selected by booking with them — so adding ``staff_name`` back here would be
    within FR-021d's "selected" branch, not a violation of it — but this type stays narrower than
    the bound strictly requires and omits it anyway, the same way it omits every other field not
    needed for the caller to be greeted and reminded what they booked. A future addition of
    ``staff_name`` here MUST still cite FR-021d and MUST source it only from ``Booking.staff_name``
    (a booking the caller made), never from an availability/search result enumerating candidates
    the caller has not chosen (`tools/__init__.py::get_availability`'s ``Slot.staff_name`` is the
    unbounded case FR-021d exists to stop, and it is a distinct backend result shape from
    ``Booking`` — never plumb that shape through this preload without the same bound applied there).
    """

    booking_ref: str
    business_name: str | None
    service: str
    start_at: AwareDatetime
    status: str


class VoiceContext(BaseModel):
    """The realtime voice preload envelope: identity, upcoming bookings, and the caller's clock
    (FR-005).

    No ``availability``, ``slot`` or ``price`` field exists on this type or on
    :class:`VoiceContextBooking` — T-008 asserts that absence on the actual JSON this model
    serializes to, not on Python attributes, precisely so a field added here later is caught the
    same way a field added to the wire contract for any other event is.

    ``current_date``/``weekday``/``timezone`` are the ONE widening of that envelope, and they sit
    on the right side of the line T-008 draws: a calendar date is a fact about the world, true for
    everyone, not an operational fact about a business that a fast agent could restate as though
    it had looked it up. It is here because the agent was otherwise date-blind at the moment it
    most needs a date — asked about "this Friday" it could not resolve a weekday at all, guessed
    one aloud, and asked the caller to confirm the calendar for it.

    They do NOT license resolving a booking date: ``timezone_source`` states where the clock came
    from precisely so a zone that is merely the caller's device (or UTC) is visibly weaker than a
    business's own location. The rule the prompt enforces is unchanged — ``current_date`` is
    re-called against the business's location before any hold, because the two can disagree about
    what day it is.
    """

    display_name: str | None
    bookings: list[VoiceContextBooking]
    current_date: str | None = None
    weekday: str | None = None
    timezone: str | None = None
    timezone_source: str | None = None


def sse(event: EventType, data: dict[str, Any]) -> dict[str, str]:
    """Format one event for ``sse-starlette``'s ``EventSourceResponse``."""
    import json

    return {"event": str(event), "data": json.dumps(data, default=str)}
