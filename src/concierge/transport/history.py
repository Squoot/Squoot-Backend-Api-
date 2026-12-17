"""The client's concierge history (``concierge-chat-history``, squoot #1526): one call's writer.

A conversation is kept by squoot_be for 90 days from its last message and listed on the client's
Chats tab. The routes it is recorded through are ``concierge.conversation_history``'s; this module
decides what a call records and when:

- **Recording (FR-001..FR-006).** A :class:`ConversationHistory` is the sink of a second
  :class:`~concierge.transport.conversation_log.ConversationLogObserver`, so a client turn is each
  final transcript of the caller and a concierge reply is the text the client's sheet showed for one
  response. Nothing else is a message: the tool-call hooks are no-ops (INV-004). The conversation id
  is minted at the call's first client turn, so a call in which the client never spoke records
  nothing and makes no record call (FR-002). The vendor transcribes the caller on its own, so a
  short reply can end before the words it answers are transcribed: a reply that comes before the
  first client turn waits for it, goes out right after it, and is dropped with the call if the
  client never spoke. Each message gets its own id when it is observed, and a
  retry sends that same id, which squoot_be stores once (EC-001). Messages go out one at a time per
  call, in the order they were spoken (FR-005), so a concierge message never reaches squoot_be
  before the client message that started its conversation.
- **Confirmation cards (FR-049).** The booking card the app is sent is recorded too, so a reopened
  chat shows it with how it ended (squoot_be keeps the hold's snapshot and outcome with the
  message). :meth:`ConversationHistory.card_sent` hears it at the moment ``confirm_card.py`` sends
  its confirm card, so only for a result that will be said. One card per hold per conversation:
  a re-ask of the same hold records nothing, a call that resumes this one (EC-008) is told which
  holds already have theirs. The card's text is the brain's summary and it names its hold. Its
  message id is derived from the conversation and the hold (``card_message_id``), the same id the
  text channel (``textline/channel.py``) records a typed turn's card under, so squoot_be keeps one
  card per hold per conversation whichever channel asked it, and a line that moves to another
  conversation (D3) need not know which of its holds already have one. It goes
  right after the reply that asked it, stamped no earlier than that reply. The reply is the first
  one whose response began after the card was sent: a wait ack or the agent's own words already
  playing when the brain's result landed end later, but began earlier, and are not it. A card
  whose reply never came is flushed at the call's end, stamped when it was sent and no earlier than
  the latest reply recorded, so it never sorts above a reply that ended after it. Like a reply, a
  card never goes before the conversation's first client turn: one asked before it waits with its
  reply, and is dropped with the call if the client never spoke (FR-002).
- **Title (FR-007).** After a new conversation's first exchange is recorded, the brain is asked for
  a 3-6 word title (the bridge's :meth:`~concierge.transport.bridge.BrainBridge.title`) and it is
  set on the conversation. A title that cannot be had leaves squoot_be's fallback, the client's
  first words (EC-003).
- **Failure isolation (EC-004).** Nothing here raises into the call or makes it wait. A message that
  cannot be recorded is dropped from history and logged with its speaker, outcome and ids, never its
  text (``concierge-pii-egress-controls`` FR-012/FR-012a, FR-021).

INV-001 (voice): nothing here reasons. The title is the brain's, reached over HTTP.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

from concierge.conversation_history import (
    CLIENT,
    CONCIERGE,
    TEXT_MAX_CHARS,
    TITLE_MAX_CHARS,
    HistoryClient,
    RecordOutcome,
    card_message_id,
)

__all__ = [
    "ConversationHistory",
    "ConversationStart",
    "Titler",
    "is_title",
]

logger = logging.getLogger(__name__)

TITLE_MIN_WORDS = 3
TITLE_MAX_WORDS = 6
"""FR-007: a title names what the client asked for in 3-6 words."""

_RETRY_DELAYS_SECONDS = (0.5, 1.5)
"""Waits before the second and third attempt at one message. A message is retried only when no
answer came back or squoot_be was briefly unable; the same message id goes each time."""

_MAX_PENDING = 256
"""Messages one call may have waiting to be sent. A backend that stops answering costs the call this
many messages of history at most, never memory without bound; past it a message is dropped."""

_MAX_HELD_REPLIES = 4
"""Concierge replies held while the client's first words are still being transcribed. More than a
few before any client turn is not a reply to it, and is dropped."""

_MAX_WAITING_CARDS = 4
"""Cards waiting for the reply that asked them. One hold is armed at a time, so more than a few
with no reply between them is not a conversation, and the rest are dropped."""

_FIRST_WORDS_MAX_CHARS = 2000
"""The client's words the title is asked from are cut to this. A title needs the request, not a
monologue."""

Titler = Callable[[str, str], Awaitable[str | None]]
"""Asks for a title from the client's first words and the concierge's first reply."""


def is_title(title: str | None) -> bool:
    """FR-007: 3-6 words, and no longer than squoot_be keeps."""
    return (
        title is not None
        and TITLE_MIN_WORDS <= len(title.split()) <= TITLE_MAX_WORDS
        and len(title) <= TITLE_MAX_CHARS
    )


@dataclass(frozen=True)
class ConversationStart:
    """Where a call's history begins.

    A new conversation has no id until the client speaks (FR-002). A conversation the client
    continues from history has its id from the start and keeps the title it has (FR-021). A call
    that resumed a lost call on this instance carries that call's id and title state (EC-008).
    """

    conversation_id: str | None = None
    titled: bool = False
    """A title was already asked for, or the conversation is not a new one: none is asked for."""
    first_words: str | None = None
    """The client's words so far, when the title is still to be asked for."""
    started: bool | None = None
    """squoot_be has the conversation: a client message was recorded into it. ``None`` means it
    has one exactly when it has an id. A line's conversation id is minted when the line starts (D2,
    ``line_conversation.py``), before the client speaks: such a start is ``started=False``, and the
    conversation is created by its first client message as before (FR-002)."""
    carded: frozenset[str] = frozenset()
    """The holds whose card the conversation has, or will have once the lost call's last messages
    go out: a re-ask on the resuming call records no second one."""

    @classmethod
    def continuing(cls, conversation_id: str) -> ConversationStart:
        return cls(conversation_id=conversation_id, titled=True)

    @classmethod
    def minted(cls, conversation_id: str) -> ConversationStart:
        """A new conversation whose id the line minted ahead of the client's first words."""
        return cls(conversation_id=conversation_id, started=False)


@dataclass(frozen=True)
class _Pending:
    conversation_id: str
    message_id: str
    speaker: str
    text: str
    spoken_at: datetime
    title_from: tuple[str, str] | None = None
    """Set on a new conversation's first concierge reply: the exchange its title is asked from,
    once this message is recorded (so the conversation exists to be titled)."""
    hold_id: str | None = None
    """Set on a confirmation card: the hold squoot_be snapshots with it. Never logged."""

    @property
    def kind(self) -> str:
        """What the message is, for a log line: its speaker, or ``card``."""
        return "card" if self.hold_id is not None else self.speaker


@dataclass(frozen=True)
class _Card:
    """A hold's card, waiting for the reply that asked it."""

    hold_id: str
    summary: str
    sent_at: datetime


@dataclass(frozen=True)
class _HeldReply:
    """A reply observed before the conversation has a client turn, with the cards it asked."""

    text: str
    ended_at: datetime
    cards: tuple[_Card, ...] = ()


class ConversationHistory:
    """One call's concierge history: the sink its history observer reports turns to, and what the
    card stage tells each card it sends (:meth:`card_sent`).

    The observer calls in from the event loop and never waits: a turn is put on this call's queue
    and one task sends the queue in order. :meth:`aclose`, at the call's end, lets what is queued
    (and a title being asked for) go out within a bound.
    """

    def __init__(
        self,
        client: HistoryClient,
        *,
        session_id: str,
        user_id: str,
        start: ConversationStart | None = None,
        titler: Titler | None = None,
        retry_delays: tuple[float, ...] = _RETRY_DELAYS_SECONDS,
        max_pending: int = _MAX_PENDING,
    ) -> None:
        start = start or ConversationStart()
        self._client = client
        self._session_id = session_id
        self._user_id = user_id
        self._conversation_id = start.conversation_id
        self._started = (
            start.conversation_id is not None if start.started is None else start.started
        )
        self._titled = start.titled
        self._first_words = start.first_words
        self._held: list[_HeldReply] = []
        """Replies observed before the conversation has a client turn."""
        self._carded: set[str] = set(start.carded)
        """The holds whose card this conversation has taken: each is recorded once."""
        self._cards_due: list[_Card] = []
        """Cards sent whose reply has not been observed yet, oldest first."""
        self._response_began: datetime | None = None
        """When the observer last reported on a response: it reports at each response's start and
        end, so at a reply's end this is when the reply began."""
        self._last_reply_at: datetime | None = None
        """When the latest reply recorded was said, as it was stamped."""
        self._titler = titler
        self._retry_delays = retry_delays
        self._max_pending = max_pending
        self._queue: asyncio.Queue[_Pending] = asyncio.Queue()
        self._worker: asyncio.Task[None] | None = None
        self._title_task: asyncio.Task[None] | None = None
        self._closed = False
        self._sending = False
        self.dropped = 0
        """Messages that were not recorded, for any reason. A count, never their text."""

    @property
    def conversation_id(self) -> str | None:
        """The conversation this call records into; ``None`` until the client first speaks in a
        new one."""
        return self._conversation_id

    def resume_start(self) -> ConversationStart:
        """Where a call that resumes this one begins: the same conversation (EC-008), and the
        title still to be asked for if this call never got to it. The title is then the resuming
        call's to ask for, so this call no longer asks: a conversation is titled once."""
        start = ConversationStart(
            conversation_id=self._conversation_id,
            titled=self._titled,
            first_words=self._first_words,
            started=self._started,
            # With no conversation yet, this call's cards go with it: the resuming call records its
            # own.
            carded=frozenset(self._carded) if self._started else frozenset(),
        )
        if self._conversation_id is not None:
            self._titled = True
        return start

    def switch_to(self, conversation_id: str, *, named: bool) -> None:
        """The line moved to another conversation (D3, ``line_conversation.py``): from the next
        client turn this writer records into ``conversation_id``. A conversation the app named
        exists and keeps its title (FR-021); a new one is created by its first client message and
        titled after its first exchange (FR-002, FR-007). Messages already queued go out under the
        conversation they were spoken in, and a title being asked for is still set on its own."""
        # A card the old conversation's reply never took is still that conversation's (as at the
        # call's end): it goes out under it before the line moves on.
        self._flush_cards_due()
        self._conversation_id = conversation_id
        self._started = named
        self._titled = named
        self._first_words = None
        self._held = []
        # Which of the new conversation's holds already have a card is squoot_be's to know: a
        # card's message id is derived from its conversation and hold, so a second is stored once.
        self._carded = set()
        self._last_reply_at = None

    # --- ConversationSink ---------------------------------------------------------------------

    def user_turn(self, text: str | None, *, at: datetime | None = None) -> None:
        words = (text or "").strip()[:TEXT_MAX_CHARS]
        if not words or self._closed:
            return
        if self._conversation_id is None:
            # FR-001/FR-002: the conversation starts with the client's first words, not the call.
            self._conversation_id = str(uuid.uuid4())
        self._started = True
        if not self._titled:
            joined = f"{self._first_words} {words}" if self._first_words else words
            self._first_words = joined[:_FIRST_WORDS_MAX_CHARS]
        client = self._pending(CLIENT, words, at)
        self._enqueue(client)
        # A reply that ended before these words were transcribed answers them: it goes right after
        # them, never stamped earlier, since squoot_be orders a conversation by when it was said.
        held, self._held = self._held, []
        for reply in held:
            self._add_reply(reply.text, max(reply.ended_at, client.spoken_at), reply.cards)

    def assistant_turn(self, text: str | None, *, at: datetime | None = None) -> None:
        ended_at = at or datetime.now(UTC)
        began, self._response_began = self._response_began, ended_at
        words = (text or "").strip()[:TEXT_MAX_CHARS]
        if not words or self._closed:
            return
        if not self._started:
            # No client turn yet, so no conversation (FR-002): the reply waits for the words it
            # answers, with the cards it asked, and is dropped with the call if they never come.
            if len(self._held) < _MAX_HELD_REPLIES:
                self._held.append(_HeldReply(words, ended_at, self._cards_asked_by(began)))
            return
        self._add_reply(words, ended_at, self._cards_asked_by(began))

    def card_sent(self, confirm_payload: Mapping[str, Any], *, at: datetime | None = None) -> None:
        """The app was sent ``confirm_payload``'s card (``confirm_card.py``), for a result about to
        be said. Its hold's first card is kept for the reply that asks it; a re-ask is not (FR-049).
        Called on the call's own path, so it never raises (EC-004)."""
        try:
            self._take_card(confirm_payload, at or datetime.now(UTC))
        except Exception as exc:  # noqa: BLE001 -- EC-004: never into the call
            self.dropped += 1
            logger.warning("concierge history: a card was not taken (%s)", type(exc).__name__)

    def _take_card(self, confirm_payload: Mapping[str, Any], sent_at: datetime) -> None:
        hold_id, summary = confirm_payload.get("hold_id"), confirm_payload.get("summary")
        words = summary.strip()[:TEXT_MAX_CHARS] if isinstance(summary, str) else ""
        if self._closed or not hold_id or not words or str(hold_id) in self._carded:
            return
        if len(self._cards_due) >= _MAX_WAITING_CARDS:
            self.dropped += 1
            logger.warning(
                "concierge history: dropped a card of conversation %s (%d waiting for a reply)",
                self._conversation_id,
                len(self._cards_due),
            )
            return
        self._carded.add(str(hold_id))
        self._cards_due.append(_Card(str(hold_id), words, sent_at))

    def _cards_asked_by(self, began: datetime | None) -> tuple[_Card, ...]:
        """The cards a reply that began at ``began`` asked: those sent before it began. One sent
        after was asked by a later reply. ``None``, a reply with no report before it, asked all."""
        asked: list[_Card] = []
        later: list[_Card] = []
        for card in self._cards_due:
            (asked if began is None or card.sent_at <= began else later).append(card)
        self._cards_due = later
        return tuple(asked)

    def _add_reply(self, words: str, at: datetime, cards: tuple[_Card, ...] = ()) -> None:
        title_from: tuple[str, str] | None = None
        if not self._titled and self._first_words:
            self._titled = True
            title_from = (self._first_words, words)
        reply = self._pending(CONCIERGE, words, at, title_from)
        self._enqueue(reply)
        self._last_reply_at = max(reply.spoken_at, self._last_reply_at or reply.spoken_at)
        # squoot_be orders a conversation by when it was said: a card goes right after its reply.
        for card in cards:
            self._enqueue(self._card(card, max(card.sent_at, reply.spoken_at)))

    def tool_call(
        self, tool: str | None, tool_call_id: str | None, args: Any, *, at: datetime | None = None
    ) -> None:
        """INV-004: a tool call is never a message."""

    def tool_result(
        self, tool: str | None, tool_call_id: str | None, result: Any, *, at: datetime | None = None
    ) -> None:
        """INV-004: a tool result is never a message."""

    # --- sending ------------------------------------------------------------------------------

    def _pending(
        self,
        speaker: str,
        text: str,
        at: datetime | None,
        title_from: tuple[str, str] | None = None,
        hold_id: str | None = None,
    ) -> _Pending:
        assert self._conversation_id is not None  # noqa: S101 -- every caller sets or checks it
        return _Pending(
            conversation_id=self._conversation_id,
            message_id=str(uuid.uuid4()),
            speaker=speaker,
            text=text,
            spoken_at=at or datetime.now(UTC),
            title_from=title_from,
            hold_id=hold_id,
        )

    def _card(self, card: _Card, at: datetime) -> _Pending:
        pending = self._pending(CONCIERGE, card.summary, at, hold_id=card.hold_id)
        # One card per hold per conversation, whichever channel asked it (the text channel derives
        # the same id): squoot_be stores a message id once (EC-001).
        return replace(pending, message_id=card_message_id(pending.conversation_id, card.hold_id))

    def _flush_cards_due(self) -> None:
        """Cards whose reply never came go out stamped when they were sent, and no earlier than the
        latest reply (one that ended after a card began before it, else it would have taken it),
        unless there is no conversation to put them in (FR-002)."""
        due, self._cards_due = self._cards_due, []
        if not self._started:
            return
        for card in due:
            last = self._last_reply_at or card.sent_at
            self._enqueue(self._card(card, max(card.sent_at, last)))

    def _enqueue(self, pending: _Pending) -> None:
        if self._queue.qsize() >= self._max_pending:
            self.dropped += 1
            logger.warning(
                "concierge history: dropped a %s message of conversation %s (%d waiting)",
                pending.kind,
                pending.conversation_id,
                self._queue.qsize(),
            )
            return
        if self._worker is None:
            try:
                self._worker = asyncio.get_running_loop().create_task(self._send_in_order())
            except RuntimeError:
                self.dropped += 1
                logger.warning("concierge history: no event loop to record a message on")
                return
        self._queue.put_nowait(pending)

    async def _send_in_order(self) -> None:
        while True:
            pending = await self._queue.get()
            self._sending = True
            try:
                outcome = await self._send(pending)
                if outcome is RecordOutcome.RECORDED and pending.title_from is not None:
                    self._ask_for_title(pending.conversation_id, *pending.title_from)
            except Exception as exc:  # noqa: BLE001 -- EC-004: never into the call
                self.dropped += 1
                logger.warning(
                    "concierge history: a %s message was not recorded (%s)",
                    pending.kind,
                    type(exc).__name__,
                )
            finally:
                self._sending = False
                self._queue.task_done()

    async def _send(self, pending: _Pending) -> RecordOutcome:
        outcome = RecordOutcome.FAILED
        for delay in (0.0, *self._retry_delays):
            if delay:
                await asyncio.sleep(delay)
            try:
                outcome = await self._client.record(
                    session_id=self._session_id,
                    user_id=self._user_id,
                    conversation_id=pending.conversation_id,
                    message_id=pending.message_id,
                    speaker=pending.speaker,
                    text=pending.text,
                    spoken_at=pending.spoken_at,
                    hold_id=pending.hold_id,
                )
            except Exception as exc:  # noqa: BLE001 -- a client that raises is one that failed
                logger.info(
                    "concierge history: record of message %s raised %s",
                    pending.message_id,
                    type(exc).__name__,
                )
                outcome = RecordOutcome.FAILED
            if outcome is not RecordOutcome.FAILED:
                break
        if outcome is not RecordOutcome.RECORDED:
            # EC-004: the call carries on; the message is lost from history. Never its text.
            self.dropped += 1
            logger.warning(
                "concierge history: a %s message of conversation %s was not recorded (%s)",
                pending.kind,
                pending.conversation_id,
                outcome.value,
            )
        return outcome

    def _ask_for_title(self, conversation_id: str, first_words: str, reply: str) -> None:
        if self._titler is None or self._title_task is not None:
            return
        self._title_task = asyncio.get_running_loop().create_task(
            self._title(conversation_id, first_words, reply)
        )

    async def _title(self, conversation_id: str, first_words: str, reply: str) -> None:
        """FR-007, EC-003: anything short of a 3-6 word title leaves the fallback in place."""
        assert self._titler is not None  # noqa: S101 -- only started with one
        try:
            title = await self._titler(first_words, reply)
        except Exception as exc:  # noqa: BLE001 -- EC-003: a failed title is no title
            logger.warning(
                "concierge history: no title for conversation %s (%s)",
                conversation_id,
                type(exc).__name__,
            )
            return
        title = " ".join(title.split()) if title else None
        if title is None or not is_title(title):
            logger.info("concierge history: no usable title for conversation %s", conversation_id)
            return
        with contextlib.suppress(Exception):
            await self._client.set_title(
                session_id=self._session_id,
                user_id=self._user_id,
                conversation_id=conversation_id,
                title=title,
            )

    async def aclose(self, *, timeout_seconds: float = 10.0) -> None:
        """The call is over: send what is queued and finish asking for the title, within
        ``timeout_seconds``, then stop. Whatever is left is dropped and counted. Never raises.
        A reply still waiting for a client turn is no message: the client never spoke (FR-002). A
        card whose reply never came is the conversation's all the same: it goes out stamped when it
        was sent, and no earlier than the latest reply (one that ended after it began before it,
        else it would have taken the card), unless there is no conversation to put it in."""
        self._closed = True
        self._held.clear()
        self._flush_cards_due()
        try:
            await asyncio.wait_for(self._drain(), timeout_seconds)
        except TimeoutError:
            left = self._queue.qsize() + (1 if self._sending else 0)
            self.dropped += left
            logger.warning(
                "concierge history: call ended with %d message(s) of conversation %s unsent",
                left,
                self._conversation_id,
            )
        except Exception as exc:  # noqa: BLE001 -- teardown never raises
            logger.warning("concierge history: closing failed (%s)", type(exc).__name__)
        finally:
            for task in (self._worker, self._title_task):
                if task is not None and not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task
            # A call that resumes this one keeps this writer for its conversation's state only.
            self._titler = None

    async def _drain(self) -> None:
        if self._worker is not None:
            await self._queue.join()
        if self._title_task is not None:
            await self._title_task
