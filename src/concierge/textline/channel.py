"""One typed message in, one streamed reply out: the text channel's turn (``POST
/v1/concierge/messages``).

A turn is independent of the voice line by construction: it takes no voice lease, no permission and
no WebRTC state, and never reaches the realtime model. It is one brain turn (``/v1/chat`` through
the process's :class:`~concierge.transport.bridge.BrainBridge`, ``X-Modality: text``) on the brain
thread of the conversation, the thread a voice line on the same conversation uses too (D2), so a
caller who switches between typing and talking keeps the context, an armed gate included.

The route is stateless per request: the client carries the conversation id, and any voice task can
serve any message. What a task keeps is only this process's idempotency ledger (a replayed
``client_message_id`` gets the same events again) and which conversations have a turn running.

The turn runs in a task of its own, never in the response: a client that leaves before the end
does not cut the brain off, and the reply is still recorded to history and kept for a replay.

A turn that asked a booking confirmation also records its card (``concierge-chat-history``
FR-049): a concierge message naming its hold, right after the reply and stamped with it, so a
reopened chat redraws the card with how it ended. Its message id is derived from the conversation
and the hold (:func:`~concierge.conversation_history.card_message_id`), as the voice line's is, so
a re-ask of the same hold on either channel stores no second card.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from concierge.agent_ui import (
    A2UI_MESSAGE_TYPE,
    confirm_surface_id,
    delete_surface,
    for_history,
    hold_of_confirm_surface,
    supports_catalog,
)
from concierge.agent_ui.actions import MalformedAction, read_renderer_message
from concierge.agent_ui.catalog import checked
from concierge.api.events import EventType
from concierge.conversation_history import (
    CLIENT,
    CONCIERGE,
    TEXT_MAX_CHARS,
    ConversationNotFound,
    HistoryMessage,
    HistoryUnavailable,
    RecordAnswer,
    RecordOutcome,
    card_message_id,
)
from concierge.observability.conversation_log import ConversationRecorder, conversation_log
from concierge.transport.bridge import BrainBusy, BrainUnauthorized, StreamDropped
from concierge.transport.history import is_title

__all__ = [
    "NS_TEXT_REPLY",
    "TextChannel",
    "TextChannelError",
    "TextRequest",
    "TextTurn",
    "TurnHints",
    "canonical_uuid",
    "parse_request",
]

logger = logging.getLogger(__name__)

NS_TEXT_REPLY = uuid.UUID("7d1b6a52-4c55-4b0e-9a64-2f7a4c0d1e93")
"""The namespace a reply's history message id is derived in: ``uuid5(NS_TEXT_REPLY,
client_message_id)``, so a retried message's reply is stored once."""

_LEDGER_SECONDS = 600.0
_LEDGER_MAX = 10_000
_HISTORY_TIMEOUT_SECONDS = 3.0
_TITLE_WAIT_SECONDS = 3.0

_TURN_TASKS: set[asyncio.Task[Any]] = set()
"""Strong references to running turns: the loop keeps only weak ones."""


class TextChannelError(Exception):
    """A refusal before the stream starts: ``status`` with ``{"code", "detail"}``."""

    def __init__(self, status: int, code: str, detail: str | None = None) -> None:
        super().__init__(code)
        self.status = status
        self.code = code
        self.detail = detail or code


@dataclass(frozen=True)
class TurnHints:
    """The client-asserted hints the offer takes too: search scope and clock, never authority."""

    user_location: tuple[float, float] | None = None
    location_accuracy_m: float | None = None
    location_status: str | None = None
    caller_timezone: str | None = None


@dataclass(frozen=True)
class TextRequest:
    """One validated request body."""

    client_message_id: str
    conversation_id: str | None
    resume: bool
    text: str | None
    a2ui_action: dict[str, Any] | None
    """A tap on a card that came on this channel: an A2UI action as the app sent it, passed on to
    the brain, which alone decides what it means (`concierge-agent-ui` FR-005, FR-020)."""
    shown_hold_id: str | None
    a2ui_capabilities: dict[str, Any] | None = None
    """The app's A2UI renderer capabilities, passed on with the turn (FR-004)."""


def canonical_uuid(value: Any, name: str) -> str:
    """``value`` as a canonical lowercase uuid string, or a 400 ``bad_request``."""
    if not isinstance(value, str):
        raise TextChannelError(400, "bad_request", f"{name} must be a uuid")
    try:
        return str(uuid.UUID(value.strip()))
    except ValueError:
        raise TextChannelError(400, "bad_request", f"{name} must be a uuid") from None


def parse_request(body: Any, *, max_chars: int) -> TextRequest:
    """The request body as the contract has it, or :class:`TextChannelError`."""
    if not isinstance(body, dict):
        raise TextChannelError(400, "bad_request", "body must be an object")
    client_message_id = canonical_uuid(body.get("client_message_id"), "client_message_id")
    raw_conversation = body.get("conversation_id")
    conversation_id = (
        None if raw_conversation is None else canonical_uuid(raw_conversation, "conversation_id")
    )
    resume = body.get("resume", False)
    if not isinstance(resume, bool):
        raise TextChannelError(400, "bad_request", "resume must be a boolean")
    text, action = body.get("text"), body.get("a2ui_action")
    if (text is None) == (action is None):
        raise TextChannelError(400, "bad_request", "send exactly one of 'text' or 'a2ui_action'")
    shown = body.get("shown_hold_id")
    if shown is not None and (not isinstance(shown, str) or not shown.strip()):
        raise TextChannelError(400, "bad_request", "shown_hold_id must be a string")
    capabilities = body.get("a2ui_capabilities")
    if capabilities is not None and not isinstance(capabilities, dict):
        raise TextChannelError(400, "bad_request", "a2ui_capabilities must be an object")
    if resume and conversation_id is None:
        raise TextChannelError(400, "bad_request", "resume needs a conversation_id")
    if text is not None:
        if not isinstance(text, str):
            raise TextChannelError(400, "bad_request", "text must be a string")
        words = text.strip()
        if not words:
            raise TextChannelError(422, "empty")
        if len(words) > max_chars:
            raise TextChannelError(422, "too_long")
        return TextRequest(
            client_message_id,
            conversation_id,
            resume,
            words,
            None,
            shown.strip() if shown else None,
            capabilities,
        )
    try:
        read_renderer_message(action)
    except MalformedAction as malformed:
        # FR-023: the reason names a field, never a value.
        raise TextChannelError(400, "bad_request", str(malformed)) from None
    if conversation_id is None:
        raise TextChannelError(400, "bad_request", "an a2ui_action needs a conversation_id")
    assert isinstance(action, dict)
    return TextRequest(
        client_message_id,
        conversation_id,
        resume,
        None,
        action,
        shown.strip() if shown else None,
        capabilities,
    )


class TextBridge(Protocol):
    """The parts of :class:`~concierge.transport.bridge.BrainBridge` a text turn uses."""

    def iter_turn(self, session_id: str, **kwargs: Any) -> AsyncIterator[Any]: ...

    async def seed_thread(self, session_id: str, messages: Any, *, bearer_token: str) -> bool: ...

    async def title(self, client_words: str, reply: str, *, bearer_token: str) -> str | None: ...

    async def end_session(self, session_id: str, *, bearer_token: str) -> None: ...


class TextHistory(Protocol):
    """The parts of :class:`~concierge.conversation_history.HttpHistoryClient` a turn uses."""

    async def record_detailed(
        self,
        *,
        session_id: str,
        user_id: str,
        conversation_id: str,
        message_id: str,
        speaker: str,
        text: str,
        spoken_at: datetime,
        hold_id: str | None = None,
        a2ui: list[dict[str, Any]] | None = None,
    ) -> RecordAnswer: ...

    async def set_title(
        self, *, session_id: str, user_id: str, conversation_id: str, title: str
    ) -> bool: ...

    async def read_messages(
        self, conversation_id: str, *, bearer_token: str
    ) -> list[HistoryMessage]: ...


def _sse(event: str, data: dict[str, Any]) -> dict[str, str]:
    return {"event": event, "data": json.dumps(data, default=str)}


class TextTurn:
    """One turn's events, in order, for the response streaming them and for any replay."""

    def __init__(self, conversation_id: str, client_message_id: str, *, new: bool) -> None:
        self.conversation_id = conversation_id
        self.client_message_id = client_message_id
        self.new = new
        self.events: list[dict[str, str]] = []
        self.finished = False
        self._changed = asyncio.Event()

    def emit(self, event: str, data: dict[str, Any]) -> None:
        self.events.append(_sse(event, data))
        self._changed.set()

    def finish(self) -> None:
        self.finished = True
        self._changed.set()

    async def stream(self) -> AsyncIterator[dict[str, str]]:
        """Every event, from the first, until the turn is over. A reader that leaves early stops
        reading; the turn goes on."""
        index = 0
        while True:
            while index < len(self.events):
                yield self.events[index]
                index += 1
            if self.finished:
                return
            self._changed.clear()
            if index < len(self.events) or self.finished:
                continue
            await self._changed.wait()


async def _single(*events: dict[str, str]) -> AsyncIterator[dict[str, str]]:
    for event in events:
        yield event


class TextChannel:
    """The text channel of one process: the ledger, the running conversations, the turn."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 45.0,
        ledger_seconds: float = _LEDGER_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._timeout_seconds = timeout_seconds
        self._ledger_seconds = ledger_seconds
        self._clock = clock
        self._ledger: OrderedDict[tuple[str, str], tuple[TextTurn, float]] = OrderedDict()
        self._running: set[tuple[str, str]] = set()

    # --- the ledger ---------------------------------------------------------------------------

    def _seen(self, key: tuple[str, str]) -> TextTurn | None:
        now = self._clock()
        while self._ledger:
            oldest_key, (_turn, at) = next(iter(self._ledger.items()))
            if now - at <= self._ledger_seconds and len(self._ledger) <= _LEDGER_MAX:
                break
            del self._ledger[oldest_key]
        entry = self._ledger.get(key)
        return entry[0] if entry is not None else None

    def _remember(self, key: tuple[str, str], turn: TextTurn) -> None:
        self._ledger[key] = (turn, self._clock())

    def _forget(self, key: tuple[str, str]) -> None:
        self._ledger.pop(key, None)

    # --- a request ----------------------------------------------------------------------------

    async def open(
        self,
        request: TextRequest,
        *,
        user_id: str,
        bearer_token: str,
        hints: TurnHints,
        bridge: TextBridge,
        history: TextHistory | None,
    ) -> AsyncIterator[dict[str, str]]:
        """Start (or replay) the turn ``request`` asks for, and return its event stream. Raises
        :class:`TextChannelError` for a refusal that comes before the stream."""
        key = (user_id, request.client_message_id)
        seen = self._seen(key)
        if seen is not None:
            if seen.finished:
                return seen.stream()
            # The same message is still being answered (a retry that overtook its original).
            return _single(
                *seen.events[:1],
                _sse("error", _error("duplicate", "already being answered", retryable=False)),
            )
        new = request.conversation_id is None
        conversation_id = request.conversation_id or str(uuid.uuid4())
        running = (user_id, conversation_id)
        if running in self._running:
            raise TextChannelError(409, "busy", "a turn for this conversation is in flight")
        turn = TextTurn(conversation_id, request.client_message_id, new=new)
        self._remember(key, turn)
        self._running.add(running)
        recorder = ConversationRecorder(
            conversation_log(),
            service="voice",
            channel="text",
            session_id=conversation_id,
            user_id=user_id,
            call_id=conversation_id,
        )
        started = False
        try:
            messages = await self._resume(request, conversation_id, bearer_token, history)
            duplicate = False
            if request.text is not None and history is not None:
                duplicate = await self._record_client(request, conversation_id, user_id, history)
            turn.emit(
                "accepted",
                {
                    "conversation_id": conversation_id,
                    "client_message_id": request.client_message_id,
                    "new": new,
                },
            )
            recorder.flow(
                "text_turn",
                kind="message" if request.text is not None else "a2ui_action",
                outcome="duplicate" if duplicate else "accepted",
                new_conversation=new,
                resume=request.resume,
                chars=len(request.text or ""),
            )
            if duplicate:
                # Stored by another task's run of this message: its answer is not replayable here.
                turn.emit(
                    "error",
                    _error("duplicate", "already answered; reload the conversation", False),
                )
                turn.finish()
                self._running.discard(running)
                return turn.stream()
            task = asyncio.create_task(
                self._run(
                    turn,
                    request,
                    user_id=user_id,
                    bearer_token=bearer_token,
                    hints=hints,
                    bridge=bridge,
                    history=history,
                    messages=messages,
                    recorder=recorder,
                    running=running,
                )
            )
            started = True
            _TURN_TASKS.add(task)
            task.add_done_callback(_TURN_TASKS.discard)
            task.add_done_callback(lambda _t: self._running.discard(running))
            return turn.stream()
        except BaseException:
            if not started:
                self._running.discard(running)
                self._forget(key)
            raise

    async def _resume(
        self,
        request: TextRequest,
        conversation_id: str,
        bearer_token: str,
        history: TextHistory | None,
    ) -> list[HistoryMessage]:
        """A kept conversation's messages, read as the caller, for seeding its brain thread."""
        if not request.resume or history is None:
            return []
        try:
            return await asyncio.wait_for(
                history.read_messages(conversation_id, bearer_token=bearer_token),
                _HISTORY_TIMEOUT_SECONDS,
            )
        except ConversationNotFound:
            raise TextChannelError(404, "conversation_not_found") from None
        except (HistoryUnavailable, TimeoutError, Exception) as exc:  # noqa: BLE001
            # Unreadable is not refused: the turn goes ahead on the thread as it is.
            logger.warning("text channel: history read failed (%s)", type(exc).__name__)
            return []

    async def _record_client(
        self,
        request: TextRequest,
        conversation_id: str,
        user_id: str,
        history: TextHistory,
    ) -> bool:
        """Record the typed message before the brain runs (a new conversation is created here).
        Returns whether squoot_be already had it (a retry another task answered)."""
        assert request.text is not None
        try:
            answer = await asyncio.wait_for(
                history.record_detailed(
                    session_id=uuid.UUID(conversation_id).hex,
                    user_id=user_id,
                    conversation_id=conversation_id,
                    message_id=request.client_message_id,
                    speaker=CLIENT,
                    text=request.text[:TEXT_MAX_CHARS],
                    spoken_at=datetime.now(UTC),
                ),
                _HISTORY_TIMEOUT_SECONDS,
            )
        except (TimeoutError, Exception) as exc:  # noqa: BLE001 -- history is best-effort
            logger.warning("text channel: client message not recorded (%s)", type(exc).__name__)
            return False
        if answer.not_found:
            raise TextChannelError(404, "conversation_not_found")
        if answer.outcome is not RecordOutcome.RECORDED:
            logger.warning("text channel: client message not recorded (%s)", answer.status)
        return answer.created is False

    # --- the turn -----------------------------------------------------------------------------

    async def _run(
        self,
        turn: TextTurn,
        request: TextRequest,
        *,
        user_id: str,
        bearer_token: str,
        hints: TurnHints,
        bridge: TextBridge,
        history: TextHistory | None,
        messages: list[HistoryMessage],
        recorder: ConversationRecorder,
        running: tuple[str, str],
    ) -> None:
        begun = time.monotonic()
        outcome = "ok"
        gate_hold: str | None = None
        card: tuple[str, str] | None = None
        """The hold whose card this turn sent and its summary, recorded after the reply (FR-049)."""
        try:
            if messages:
                with contextlib.suppress(Exception):
                    await bridge.seed_thread(
                        turn.conversation_id, messages, bearer_token=bearer_token
                    )
            pieces: list[str] = []
            cards = 0
            cleared: set[str] = set()
            sent: list[dict[str, Any]] = []
            """Every A2UI message this turn relayed, in order, for history (AUI-4)."""
            failure: tuple[str, str, bool] | None = None
            try:
                async with asyncio.timeout(self._timeout_seconds):
                    async for event in bridge.iter_turn(
                        turn.conversation_id,
                        bearer_token=bearer_token,
                        message=request.text,
                        a2ui_action=request.a2ui_action,
                        a2ui_capabilities=request.a2ui_capabilities,
                        modality="text",
                        user_location=hints.user_location,
                        caller_timezone=hints.caller_timezone,
                        location_accuracy_m=hints.location_accuracy_m,
                        location_status=hints.location_status,
                        call_flow=recorder,
                        turn_id=turn.client_message_id,
                    ):
                        kind = event.type
                        if kind is EventType.TOKEN:
                            piece = event.data.get("text")
                            if isinstance(piece, str) and piece:
                                pieces.append(piece)
                                turn.emit("text", {"text": piece})
                        elif kind is EventType.TOOL_ACTIVITY:
                            turn.emit("activity", {})
                        elif kind is EventType.ACTION:
                            if _relay_action(turn, event.data, cleared, sent):
                                cards += 1
                        elif kind is EventType.CONFIRM:
                            # The paired ConfirmBooking card already carried the hold, and the app
                            # draws everything its summary says from the backend: the summary is never reply
                            # text (voice speaks it; a chat would only repeat it under the card).
                            # A re-ask's `assistant_reply` is kept: it says why a typed answer was
                            # not read as a yes or a no, which the card does not.
                            hold = event.data.get("hold_id")
                            gate_hold = str(hold) if hold else None
                            summary = event.data.get("summary")
                            if gate_hold and isinstance(summary, str) and summary.strip():
                                card = (gate_hold, summary.strip()[:TEXT_MAX_CHARS])
                            re_ask = event.data.get("assistant_reply")
                            if isinstance(re_ask, str) and re_ask.strip():
                                piece = f" {re_ask.strip()}" if pieces else re_ask.strip()
                                pieces.append(piece)
                                turn.emit("text", {"text": piece})
                        elif kind is EventType.ERROR:
                            failure = ("brain_error", "the concierge could not answer", True)
                            break
                        elif kind is EventType.DONE:
                            break
                        # `hangup`: a chat has no call to end; dropped.
            except TimeoutError:
                failure = ("timeout", "no answer in time", True)
            except BrainUnauthorized:
                failure = ("unauthorized", "sign in again", False)
            except BrainBusy:
                failure = ("busy", "the concierge is busy", True)
            except StreamDropped:
                failure = ("dropped", "the answer was cut off", True)
            reply = "".join(pieces).strip()
            if failure is None and not reply and cards == 0 and card is None:
                failure = ("empty_reply", "the concierge had no answer", True)
            if (
                failure is None
                and request.shown_hold_id
                and request.shown_hold_id != gate_hold
                and request.shown_hold_id not in cleared
                and supports_catalog(request.a2ui_capabilities)
            ):
                # The card on screen is no longer the armed one: it comes down (FR-014).
                down = checked(
                    [delete_surface(confirm_surface_id(request.shown_hold_id))],
                    card="deleteSurface",
                )
                if down is not None:
                    turn.emit("action", down)
            reply_message_id = str(uuid.uuid5(NS_TEXT_REPLY, turn.client_message_id))
            if history is not None and (reply or card is not None):
                said_at = datetime.now(UTC)
                reply_cards, card_messages = _history_cards(sent, card[0] if card else None)
                if reply:
                    # A turn whose only answer is the card records no empty reply.
                    await self._record(
                        turn,
                        CONCIERGE,
                        reply,
                        reply_message_id,
                        said_at,
                        user_id,
                        history,
                        a2ui=for_history(reply_cards),
                    )
                if card is not None:
                    # The card goes right under the reply that asked it, stamped with it (squoot_be
                    # orders ties by arrival), so a reopened chat redraws it there; with no reply,
                    # right under the client's message. Its id is the hold's in this conversation,
                    # the same as the voice line's: a re-ask, on either channel, stores no second
                    # card.
                    hold_id, summary = card
                    await self._record(
                        turn,
                        CONCIERGE,
                        summary,
                        card_message_id(turn.conversation_id, hold_id),
                        said_at,
                        user_id,
                        history,
                        hold_id=hold_id,
                        a2ui=for_history(card_messages),
                    )
            if failure is not None:
                outcome = failure[0]
                turn.emit("error", _error(*failure))
                return
            # A new conversation is titled from its first exchange; one whose only answer was a card
            # is titled from the card's summary.
            title_from = reply or (card[1] if card is not None else "")
            if turn.new and request.text is not None and title_from:
                await self._title(
                    turn, request.text, title_from, user_id, bearer_token, bridge, history
                )
            turn.emit(
                "done",
                {
                    "conversation_id": turn.conversation_id,
                    "client_message_id": turn.client_message_id,
                    "reply_message_id": reply_message_id,
                },
            )
        except Exception as exc:  # the stream must end with a terminal event, whatever happened
            logger.exception("text channel: turn failed")
            outcome = "error"
            turn.emit("error", _error("dropped", type(exc).__name__, True))
        finally:
            recorder.flow(
                "text_turn_end",
                outcome=outcome,
                duration_ms=round((time.monotonic() - begun) * 1000),
                gate_asked=gate_hold is not None,
            )
            # Before the stream ends: a client that sends its next message the moment it reads
            # `done` finds the conversation free.
            self._running.discard(running)
            turn.finish()

    async def _record(
        self,
        turn: TextTurn,
        speaker: str,
        text: str,
        message_id: str,
        spoken_at: datetime,
        user_id: str,
        history: TextHistory,
        *,
        hold_id: str | None = None,
        a2ui: list[dict[str, Any]] | None = None,
    ) -> None:
        """One concierge message (the reply, or its card) into history, with the A2UI messages it
        was sent with. Best-effort: never raises, logs the kind and status only."""
        kind = "card" if hold_id is not None else "reply"
        try:
            answer = await asyncio.wait_for(
                history.record_detailed(
                    session_id=uuid.UUID(turn.conversation_id).hex,
                    user_id=user_id,
                    conversation_id=turn.conversation_id,
                    message_id=message_id,
                    speaker=speaker,
                    text=text[:TEXT_MAX_CHARS],
                    spoken_at=spoken_at,
                    hold_id=hold_id,
                    a2ui=a2ui,
                ),
                _HISTORY_TIMEOUT_SECONDS,
            )
        except (TimeoutError, Exception) as exc:  # noqa: BLE001 -- history is best-effort
            logger.warning("text channel: %s not recorded (%s)", kind, type(exc).__name__)
            return
        if answer.outcome is not RecordOutcome.RECORDED:
            logger.warning("text channel: %s not recorded (%s)", kind, answer.status)

    async def _title(
        self,
        turn: TextTurn,
        words: str,
        reply: str,
        user_id: str,
        bearer_token: str,
        bridge: TextBridge,
        history: TextHistory | None,
    ) -> None:
        """Title a conversation this request started: sent before ``done`` when the brain has one
        within 3 s, else set in the background (the Chats list reads it on close)."""

        async def _ask() -> str | None:
            try:
                title = await bridge.title(words, reply, bearer_token=bearer_token)
            except Exception as exc:  # noqa: BLE001 -- squoot_be keeps its fallback title
                logger.info("text channel: no title (%s)", type(exc).__name__)
                return None
            if not is_title(title):
                return None
            assert title is not None
            if history is not None:
                with contextlib.suppress(Exception):
                    await history.set_title(
                        session_id=uuid.UUID(turn.conversation_id).hex,
                        user_id=user_id,
                        conversation_id=turn.conversation_id,
                        title=title,
                    )
            return title

        task = asyncio.create_task(_ask())
        _TURN_TASKS.add(task)
        task.add_done_callback(_TURN_TASKS.discard)
        try:
            title = await asyncio.wait_for(asyncio.shield(task), _TITLE_WAIT_SECONDS)
        except TimeoutError:
            return
        if title:
            turn.emit("title", {"conversation_id": turn.conversation_id, "title": title})


def _relay_action(turn: TextTurn, data: Any, cleared: set[str], sent: list[dict[str, Any]]) -> bool:
    """Pass an A2UI card message on verbatim; whether it was one (FR-001). Confirm cards it takes
    down are noted, so the same card is not taken down twice in one turn; every message relayed
    is added to ``sent``."""
    if not isinstance(data, dict) or data.get("type") != A2UI_MESSAGE_TYPE:
        return False
    payload = data.get("data")
    messages = payload.get("messages") if isinstance(payload, dict) else None
    if not isinstance(messages, list):
        return False
    for message in messages:
        deleted = message.get("deleteSurface") if isinstance(message, dict) else None
        hold = (
            hold_of_confirm_surface(deleted.get("surfaceId")) if isinstance(deleted, dict) else None
        )
        if hold:
            cleared.add(hold)
    sent.extend(message for message in messages if isinstance(message, dict))
    turn.emit("action", {"type": A2UI_MESSAGE_TYPE, "data": payload})
    return True


def _history_cards(
    sent: list[dict[str, Any]], card_hold: str | None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """A turn's relayed A2UI messages split for history (AUI-4): those of the armed hold's confirm
    card go on the card's message, the rest on the reply. A confirm card taken down is not
    replayed: a reopened chat shows no card for a hold that is gone."""
    reply: list[dict[str, Any]] = []
    card: list[dict[str, Any]] = []
    confirm = confirm_surface_id(card_hold) if card_hold else None
    for message in sent:
        created = message.get("createSurface")
        surface = created.get("surfaceId") if isinstance(created, dict) else None
        if surface is not None and surface == confirm:
            card.append(message)
        elif "deleteSurface" in message or (
            isinstance(surface, str) and hold_of_confirm_surface(surface)
        ):
            continue
        else:
            reply.append(message)
    return reply, card


def _error(code: str, message: str, retryable: bool) -> dict[str, Any]:
    return {"code": code, "message": message, "retryable": retryable}
