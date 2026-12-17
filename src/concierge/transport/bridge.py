"""The brain bridge — transport-only SSE client over ``POST /v1/chat`` (docs/VOICE.md §3).

This is the one stage that turns a final transcript into a brain turn and the brain's SSE reply
back into typed frames a transport (Pipecat, or anything else) can act on. It is deliberately
**dumb**: it does not reason, does not touch tools, does not resolve or enforce identity, and does
not decide what a spoken "yes" means (FR-008, INV-001) — it forwards a transcript out and forwards
events back, with the caller's bearer token passed through opaquely.

Wire contract (imported, never restated, per ``api/events.py``):
``EventType`` — ``token`` · ``tool_activity`` · ``action`` · ``confirm`` · ``done`` · ``error``.

Session sharing (FR-001): the caller passes the SAME ``session_id`` the text client would use for
this conversation; ``/v1/chat`` derives ``thread_id`` from ``(user_id, session_id)``
(``memory.thread_id``), so a turn submitted here and a later turn submitted by the text client
against the same ``session_id`` share one graph thread and one history. This module never computes
or sees ``thread_id`` itself — that derivation is entirely server-side.

Mid-turn drop (FR-018): if the HTTP stream ends or errors before a ``done``/``error`` event was
seen, ``iter_turn`` raises ``StreamDropped`` instead of hanging or returning a truncated-but-silent
end. The caller (a future pipeline stage) can catch it and end the spoken turn gracefully. The POST
is never retried here — a resubmitted transcript would be a second user turn, not a resumed one;
the next real user utterance is what resumes the thread (the brain's own checkpoint carries any
pending gate).

Cancellation (consumed by barge-in, #7): ``iter_turn`` is an async generator that owns the
in-flight HTTP response. Closing it (``aclose()``, or simply letting a ``break``/exception unwind
out of a ``async for`` loop over it, or cancelling the task awaiting it) aborts the underlying
stream and releases the connection — there is nothing else to cancel. No background task is
spawned, so there is no separate handle to leak.

The call flow (2026-10-09): given the call's recorder, a turn sends the call's id and a fresh turn
id as ``X-Call-Id``/``X-Turn-Id`` — the brain stamps both on every record of the turn — and logs
``brain_turn_start``/``brain_turn_end`` around it, so the two services' logs join on them.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from concierge.api.events import (
    SEED_TEXT_MAX_CHARS,
    TITLE_CLIENT_WORDS_MAX_CHARS,
    TITLE_REPLY_MAX_CHARS,
    EventType,
)
from concierge.conversation_history import HistoryMessage
from concierge.observability.conversation_log import ConversationRecorder

__all__ = [
    "BrainBusy",
    "BrainUnauthorized",
    "BridgeEvent",
    "BrainBridge",
    "EventType",
    "StreamDropped",
    "TERMINAL_EVENTS",
    "followed",
]

logger = logging.getLogger(__name__)

# Terminal events: seeing one of these means the turn ended as the brain intended it to. Anything
# else (stream simply closes, or the socket errors) before either arrives is a drop (FR-018).
TERMINAL_EVENTS = frozenset({EventType.DONE, EventType.ERROR})

# Ending a session is a courtesy sent from a call's teardown: short, so teardown never waits on it.
_END_SESSION_TIMEOUT_SECONDS = 5.0

# Seeding a continued conversation's brain thread is one state write, awaited before the call's
# pipeline runs: short, so a slow brain delays the call's start by this at most.
_SEED_THREAD_TIMEOUT_SECONDS = 5.0

# A conversation's title is one short model call (`concierge-chat-history` FR-007). Past this the
# fallback title stays (EC-003).
_TITLE_TIMEOUT_SECONDS = 15.0


class StreamDropped(Exception):
    """The brain's SSE stream ended (or errored) mid-turn, before a ``done``/``error`` event.

    A distinct exception type so a caller can tell "the turn finished (possibly with a brain-side
    error event)" apart from "the connection to the brain itself died" (FR-018) — the latter needs
    to end the spoken turn gracefully and must never be mistaken for a normal completion, and must
    never trigger a retry of the POST (a resubmit would be a second user turn).
    """

    def __init__(self, session_id: str, *, cause: BaseException | None = None) -> None:
        super().__init__(f"brain stream dropped mid-turn for session_id={session_id!r}")
        self.session_id = session_id
        if cause is not None:
            self.__cause__ = cause


class BrainUnauthorized(StreamDropped):
    """The brain refused the caller's credential (401 or 403): the turn never ran.

    Not an outage, so not spoken as one: the caller has to reopen or sign back in to the app, and
    trying again as they are would be refused the same way. A ``StreamDropped`` still, so a caller
    that only knows drops ends its spoken turn gracefully as before.
    """

    def __init__(self, session_id: str, *, status: int) -> None:
        super().__init__(session_id)
        self.status = status


class BrainBusy(StreamDropped):
    """The brain turned the turn away for now (429): too many turns, or a model throttle.

    Not an outage either: the same request a moment later goes through. A ``StreamDropped`` for the
    same reason as :class:`BrainUnauthorized`.
    """


_UNAUTHORIZED_STATUSES = frozenset({401, 403})
_BUSY_STATUS = 429


@dataclass(frozen=True, slots=True)
class BridgeEvent:
    """One parsed SSE frame from the brain, typed against ``api/events.EventType``."""

    type: EventType
    data: dict[str, Any]


def followed(
    call_flow: ConversationRecorder | None,
    *,
    turn_id: str | None = None,
    tool_call_id: str | None = None,
    replies_heard: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """The call-flow arguments of :meth:`BrainBridge.iter_turn` for a call being followed — none at
    all when it is not, so such a turn is submitted exactly as before they existed. The voice runner
    follows every call it serves. ``replies_heard`` is passed on only when it reports something."""
    if call_flow is None:
        return {}
    arguments: dict[str, Any] = {
        "call_flow": call_flow,
        "turn_id": turn_id,
        "tool_call_id": tool_call_id,
    }
    if replies_heard:
        arguments["replies_heard"] = dict(replies_heard)
    return arguments


class BrainBridge:
    """Transport-agnostic client for one brain (``POST {base_url}/v1/chat``).

    Holds no session/conversation state of its own — every call is a self-contained turn. Build one
    per process (or per pipeline) and reuse it; it owns nothing that needs per-turn cleanup beyond
    the request itself.
    """

    def __init__(
        self,
        base_url: str,
        *,
        client: httpx.AsyncClient | None = None,
        connect_timeout: float = 5.0,
        read_timeout: float = 45.0,
    ) -> None:
        """``read_timeout`` bounds a silent stall: a stream that stops emitting bytes for longer
        than this raises ``httpx.ReadTimeout`` (surfaced here as ``StreamDropped``) instead of
        hanging forever (FR-018). It equals ``delegation.DEFAULT_DELEGATION_TIMEOUT_SECONDS`` so
        neither gives up on a slow brain turn before the other. ``client`` lets tests/callers inject a transport (e.g.
        ``httpx.MockTransport``) without touching the network.
        """
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(connect_timeout, read=read_timeout),
        )
        self._base_url = base_url

    async def aclose(self) -> None:
        """Release the underlying HTTP client, if this instance owns one."""
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> BrainBridge:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def iter_turn(
        self,
        session_id: str,
        *,
        bearer_token: str,
        message: str | None = None,
        a2ui_action: dict[str, Any] | None = None,
        a2ui_capabilities: dict[str, Any] | None = None,
        user_location: tuple[float, float] | None = None,
        caller_timezone: str | None = None,
        location_accuracy_m: float | None = None,
        location_status: str | None = None,
        previous_turn_interrupted: bool = False,
        voice_greeted: bool = False,
        delegated: bool = False,
        history_recorded: bool = False,
        call_flow: ConversationRecorder | None = None,
        turn_id: str | None = None,
        tool_call_id: str | None = None,
        replies_heard: Mapping[str, int] | None = None,
        caller_words: str | None = None,
        modality: str = "voice",
    ) -> AsyncIterator[BridgeEvent]:
        """Submit one turn and yield its SSE events as they arrive.

        Exactly one of ``message``/``a2ui_action`` must be set — mirrors ``ChatRequest`` (``api/
        events.py``) exactly; this bridge does not add a voice-specific field or branch (FR-002,
        TC-002). ``a2ui_action`` is a tap on a card as the app sent it, passed on unread: the brain
        alone decides whether it answers a gate (`concierge-agent-ui` FR-020).
        ``a2ui_capabilities`` is the app's A2UI renderer capabilities, sent with every turn they
        are known for, so the brain sends cards only to an app that can draw them (FR-003).
        ``session_id`` must be the same id the text client uses for this conversation (FR-001).

        ``user_location`` and ``caller_timezone`` ride HEADERS for exactly that reason: the body has to stay
        ``ChatRequest``-shaped, and location is per-session context rather than part of the turn —
        the same argument that already puts ``X-Modality`` there. Omitted entirely when unknown, so
        the server sees no header at all rather than a placeholder it would have to interpret.
        ``previous_turn_interrupted`` reports whether the PREVIOUS turn on this session ended
        without reaching a terminal event — barge-in cancelled it, or the stream dropped. It is a
        fact about this transport's own stream, not a claim about what the user meant: the brain
        decides what to do with it (it declines to treat the next utterance as a gate answer, since
        the spoken restatement may never have played). Reporting it here rather than acting on it
        keeps INV-001/INV-014 intact — this module still classifies nothing.
        ``voice_greeted`` says the caller of this method has already greeted the caller itself (the
        realtime path does), so the brain does not prepend its own first-turn "Hi …," as well. Left
        off, the brain's greeting is the only one.
        ``delegated`` says ``message`` is the realtime agent's own wording (``ask_the_concierge``),
        not the caller's words, so the brain never lets it answer a pending confirmation. Only the
        caller's verbatim answer may (``submit_gate_answer``).
        ``history_recorded`` says the voice stage writes this turn's conversation history itself, so
        the brain, which writes a voice call's history unless told otherwise (``api/voice_history``),
        does not write it a second time. A delegation needs no such mark: ``delegated`` says it.
        ``caller_words`` is the caller's own transcript of the turn a delegated ``message`` came
        from (P12): the brain reads those words as the turn, with the agent's wording as a note
        beside them. It is ``ChatRequest.caller_words``, so the body is still ``ChatRequest``-
        shaped, and is sent only beside a delegated message and only when there are words — an
        ordinary turn's body is unchanged. A body field, not a header, because it is the turn
        itself: a transcript is any Unicode, and headers are latin-1 and land in access logs.
        ``call_flow`` is the call's recorder (see the module docstring); ``turn_id`` names the turn
        (a fresh one when omitted) and ``tool_call_id`` the voice tool call that asked for it.
        The brain keeps the turn's spoken reply under that turn id, and ``replies_heard`` —
        ``{turn id: characters heard}`` for earlier replies the caller did not hear to the end
        (``transport/heard.py``) — cuts those to what was heard (``api/heard.py``).
        ``modality`` is the ``X-Modality`` header: ``voice`` for every turn the realtime agent's
        tools send, ``text`` for a turn the caller typed in the chat (``textline/``), whose reply
        is shown, never spoken. The brain picks its written or spoken register from it.

        Cancellation: stop iterating (``break``, an exception, or cancelling the awaiting task) to
        abort the request and release the connection — nothing further to call.

        Raises ``StreamDropped`` if the connection drops or the stream ends before a terminal
        ``done``/``error`` event was seen; never retries the POST.
        """
        if (message is None) == (a2ui_action is None):
            raise ValueError("send exactly one of 'message' or 'a2ui_action'")

        body: dict[str, Any] = {"session_id": session_id}
        if message is not None:
            body["message"] = message
        else:
            body["a2ui_action"] = a2ui_action
        if a2ui_capabilities is not None:
            body["a2ui_capabilities"] = a2ui_capabilities
        words = caller_words.strip() if delegated and message and caller_words else ""
        if words:
            # The caller's own words, in the BODY unlike every per-turn hint above: they are the
            # turn, and a transcript is arbitrary Unicode a latin-1 header cannot carry and that
            # proxies and access logs record (FR-018 keeps words to the conversation log).
            body["caller_words"] = words

        headers = {
            "Authorization": f"Bearer {bearer_token}",
            "Accept": "text/event-stream",
            # Client-side only, falls out of the caller's modality — the server decides what (if
            # anything) to do with it (#4); this module never branches on it itself.
            "X-Modality": modality,
        }
        if user_location is not None:
            lat, lng = user_location
            headers["X-User-Location"] = f"{lat},{lng}"
            if location_accuracy_m is not None:
                # How tight the fix is, in metres. Only meaningful beside a position, so it is
                # never sent without one; the server re-validates it exactly as it does the
                # position itself.
                headers["X-User-Location-Accuracy"] = f"{location_accuracy_m:g}"
        if location_status is not None:
            # WHY there is no precise position (off / approximate / unavailable). Unlike the
            # accuracy it travels WITHOUT a position too — that is exactly when it says something.
            headers["X-User-Location-Status"] = location_status
        if caller_timezone is not None:
            # The caller's clock, on a header for the same reason as their position: per-session
            # context, not part of the turn. The brain is a SEPARATE model from the realtime agent
            # and cannot see the voice preload that already resolved this, so without it the only
            # date it could reach was UTC.
            headers["X-Timezone"] = caller_timezone
        if previous_turn_interrupted:
            # Sent only when true, so the header's absence is unambiguous rather than something the
            # server has to parse a falsey value out of.
            headers["X-Previous-Turn-Interrupted"] = "true"
        if voice_greeted:
            # Sent only when true, like the header above.
            headers["X-Voice-Greeted"] = "true"
        if delegated:
            headers["X-Delegated-Request"] = "true"
        if history_recorded:
            headers["X-History-Recorded"] = "true"
        if replies_heard:
            headers["X-Replies-Heard"] = ", ".join(
                f"{turn}={chars}" for turn, chars in replies_heard.items()
            )
        if call_flow is not None:
            turn_id = turn_id or uuid.uuid4().hex
            headers["X-Call-Id"] = call_flow.call_id
            headers["X-Turn-Id"] = turn_id
            call_flow.flow(
                "brain_turn_start",
                turn_id=turn_id,
                tool_call_id=tool_call_id,
                kind="message" if message is not None else "a2ui_action",
                previous_turn_interrupted=previous_turn_interrupted,
                delegated=delegated,
                # Whether the caller's own words went with the agent's, and how long they were:
                # never the words (FR-018).
                caller_words=bool(words),
                caller_words_chars=len(words),
            )

        seen: set[EventType] = set()
        started = time.monotonic()
        outcome = "cancelled"
        try:
            async with self._client.stream(
                "POST", "/v1/chat", json=body, headers=headers
            ) as response:
                # Refusals the caller can act on are told apart from an outage, which every other
                # failed status is (``raise_for_status`` below).
                if response.status_code in _UNAUTHORIZED_STATUSES:
                    outcome = "unauthorized"
                    raise BrainUnauthorized(session_id, status=response.status_code)
                if response.status_code == _BUSY_STATUS:
                    outcome = "busy"
                    raise BrainBusy(session_id)
                response.raise_for_status()
                async for frame in _parse_sse(response.aiter_lines()):
                    seen.add(frame.type)
                    if frame.type in TERMINAL_EVENTS:
                        # Before the yield: a consumer that stops at the terminal event closes the
                        # stream there.
                        outcome = frame.type.value
                    yield frame
            if outcome == "cancelled":
                outcome = "dropped"
                raise StreamDropped(session_id)
        except httpx.HTTPError as exc:
            outcome = "dropped"
            raise StreamDropped(session_id, cause=exc) from exc
        finally:
            if call_flow is not None:
                call_flow.flow(
                    "brain_turn_end",
                    turn_id=turn_id,
                    outcome=outcome,
                    duration_ms=round((time.monotonic() - started) * 1000),
                    gate_asked=EventType.CONFIRM in seen,
                    hangup=EventType.HANGUP in seen,
                )

    async def end_session(self, session_id: str, *, bearer_token: str) -> None:
        """Tell the brain the conversation ``session_id`` is over (``POST /v1/session/end``).

        The brain releases whatever an armed confirmation gate still holds, and disarms it, so a
        call that ended mid-question leaves no slot blocked until its hold expires. The same bearer
        every turn presented: the brain finds the thread from the caller it verifies, never from
        anything this sends. Returns once the brain has accepted it, not once it is done; raises
        ``httpx.HTTPError`` when it could not be delivered.
        """
        response = await self._client.post(
            "/v1/session/end",
            json={"session_id": session_id},
            headers={"Authorization": f"Bearer {bearer_token}"},
            timeout=_END_SESSION_TIMEOUT_SECONDS,
        )
        response.raise_for_status()

    async def seed_thread(
        self, session_id: str, messages: Sequence[HistoryMessage], *, bearer_token: str
    ) -> bool:
        """Give the brain thread ``session_id`` a continued conversation's earlier messages
        (``POST /v1/session/seed``, `concierge-chat-history` FR-020). The brain writes them only
        into a thread with no turns yet, and says whether it did. The caller's bearer, so the
        thread is the verified caller's own. Raises ``httpx.HTTPError`` when it could not be
        delivered."""
        response = await self._client.post(
            "/v1/session/seed",
            json={
                "session_id": session_id,
                "messages": [
                    {"speaker": m.speaker, "text": m.text[:SEED_TEXT_MAX_CHARS]} for m in messages
                ],
            },
            headers={"Authorization": f"Bearer {bearer_token}"},
            timeout=_SEED_THREAD_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return bool(response.json().get("seeded"))

    async def title(self, client_words: str, reply: str, *, bearer_token: str) -> str | None:
        """A 3-6 word title for a conversation from its first exchange (``POST
        /v1/conversation/title``, `concierge-chat-history` FR-007), or ``None`` when the brain had
        none. The caller's bearer, so the brain only titles for a signed-in client. Raises
        ``httpx.HTTPError`` when it could not be asked."""
        # Cut to what the brain takes, so a long first reply still gets its conversation a title.
        response = await self._client.post(
            "/v1/conversation/title",
            json={
                "client_words": client_words[:TITLE_CLIENT_WORDS_MAX_CHARS],
                "reply": reply[:TITLE_REPLY_MAX_CHARS],
            },
            headers={"Authorization": f"Bearer {bearer_token}"},
            timeout=_TITLE_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        title = response.json().get("title")
        return title if isinstance(title, str) else None


async def _parse_sse(lines: AsyncIterator[str]) -> AsyncIterator[BridgeEvent]:
    """Decode ``event:``/``data:`` SSE lines (``sse-starlette``'s wire format) into ``BridgeEvent``.

    Minimal by design: one event name + one JSON data line per frame, blank-line terminated, which
    is exactly what ``api/events.py::sse`` emits (and all ``EventSourceResponse`` needs to produce).
    Unrecognised event names are skipped rather than raised on, so a future additive protocol change
    on the server does not crash an older bridge build.
    """
    import json

    event_name: str | None = None
    async for raw_line in lines:
        line = raw_line.rstrip("\n").rstrip("\r")
        if not line:
            event_name = None
            continue
        if line.startswith(":"):
            continue  # comment / keep-alive ping (sse-starlette's ``ping``)
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
            continue
        if line.startswith("data:") and event_name is not None:
            raw_data = line.split(":", 1)[1].strip()
            try:
                event_type = EventType(event_name)
            except ValueError:
                logger.debug("brain bridge: skipping unrecognised event type %r", event_name)
                event_name = None
                continue
            try:
                data = json.loads(raw_data)
            except ValueError:
                logger.warning("brain bridge: unparseable SSE data for event %r", event_name)
                event_name = None
                continue
            yield BridgeEvent(type=event_type, data=data)
            event_name = None
