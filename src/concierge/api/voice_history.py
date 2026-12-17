"""The brain writes a voice call's conversation history, each turn once
(`voice-gateway-relay-only` FR-025, INV-006; squoot_AI #272).

The relay gateway passes the caller's transcript to ``POST /v1/chat`` and speaks what comes back;
it writes nothing to history. So the brain does, from the stream it is already sending, in the
shapes the text channel (``textline/channel.py``) records a typed turn in:

- **the caller row**: the transcript as received, under the turn's id. Not written for a tap (an
  answer, not words), for a transcription that failed (nothing was heard: an empty row is refused
  by squoot_be), or for a thread whose session id is not a conversation uuid;
- **the reply row**: the ``token`` text as sent (a gate re-ask's ``assistant_reply`` after it, an
  ``error`` notice as sent). ``say`` wait lines and check-ins are not reply text and are not
  recorded: a caller who waited hears them, a reopened chat does not need them;
- **the card row**: the booking question, once. Its text is the gate's summary and it names its
  hold; its id is :func:`~concierge.conversation_history.card_message_id`, the id the Python voice
  service and the text channel record the same hold's card under, so a re-ask of the same question
  (a cut readback restated, an unclear answer asked again) writes the same row and squoot_be keeps
  one. The summary is the question, so it is in this row and never also in the reply row.

Each row has an id fixed by its turn (or, for the card, its hold), and a retry sends that same id,
which squoot_be stores once: a write whose answer was lost never doubles a row (INV-006). A turn's
rows go in order, caller row first, because only a caller row creates a conversation and squoot_be
refuses a concierge row for one that does not exist yet.

**Never on the response path.** :meth:`VoiceHistory.submit` schedules the writes and returns; the
turn has already sent its last event. A write that fails is retried on a short ladder, then given up
on and logged with its kind and ids, never its text (PII posture, ``concierge-pii-egress-controls``
FR-012). A new thread is titled after its first exchange the way the gateway did: a 3-6 word title
from the fast model, set on the conversation; a title that cannot be had leaves squoot_be's
fallback.

Off unless ``history_enabled`` and ``voice_service_secret`` are both set (the writer is not built
at all otherwise), voice only, and never for a delegated turn: the Python voice service records its
own side of a call and marks the brain calls it makes delegated, so those would be written twice.

Deploy coupling: with this on, the Go gateway must not also write the call's history
(squoot #2186), or every turn appears twice.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from concierge.agent_ui import (
    A2UI_MESSAGE_TYPE,
    confirm_surface_id,
    for_history,
    hold_of_confirm_surface,
)
from concierge.api.events import EventType
from concierge.brain.title import TITLE_MAX_WORDS, TITLE_MIN_WORDS
from concierge.conversation_history import (
    CLIENT,
    CONCIERGE,
    TEXT_MAX_CHARS,
    TITLE_MAX_CHARS,
    HistoryClient,
    RecordOutcome,
    card_message_id,
)

__all__ = ["NS_VOICE_ROW", "VoiceHistory", "VoiceTurn"]

logger = logging.getLogger(__name__)

NS_VOICE_ROW = uuid.UUID("5b8d3c1e-2f4a-4a77-9c0e-7d1f6a3b9e42")
"""The namespace a voice turn's caller and reply message ids are derived in."""

RETRY_DELAYS_SECONDS = (0.5, 1.5)
"""Waits before the second and third attempt at a row that failed (the Python voice writer's)."""

_WRITE_TIMEOUT_SECONDS = 5.0
_TITLE_TIMEOUT_SECONDS = 10.0
_DRAIN_SECONDS = 10.0

Titler = Callable[[str, str], Awaitable[str | None]]


class VoiceTurn:
    """What one voice turn said and sent, collected from its events as they stream past.

    ``words`` is the caller's transcript as received, or ``None`` when there is no caller row to
    write. ``new_thread`` is set by the turn itself once it has read its thread's checkpoint.
    """

    def __init__(
        self,
        *,
        user_id: str,
        conversation_id: str,
        turn_id: str,
        words: str | None,
        started_at: datetime,
    ) -> None:
        self.user_id = user_id
        self.conversation_id = conversation_id
        self.turn_id = turn_id
        self.words = words if words is not None and words.strip() else None
        self.started_at = started_at
        self.new_thread = False
        self._pieces: list[str] = []
        self._messages: list[dict[str, Any]] = []
        self.card: tuple[str, str] | None = None
        """The hold this turn asked about and its summary, the booking question."""

    @property
    def reply(self) -> str:
        return "".join(self._pieces).strip()

    def observe(self, event: dict[str, str]) -> None:
        """Take in one SSE event. Never raises: the turn must not fail for its record."""
        try:
            self._observe(event)
        except Exception:  # noqa: BLE001 -- a record is never a reason to break a turn
            logger.warning("voice history: could not read a %s event", event.get("event"))

    def _observe(self, event: dict[str, str]) -> None:
        kind = event.get("event")
        if kind not in (EventType.TOKEN, EventType.ERROR, EventType.CONFIRM, EventType.ACTION):
            return  # `say` wait lines, tool activity, done and hangup are not recorded
        data = json.loads(event.get("data") or "{}")
        if not isinstance(data, dict):
            return
        if kind == EventType.TOKEN:
            text = data.get("text")
            if isinstance(text, str) and text:
                self._pieces.append(text)
        elif kind == EventType.ERROR:
            self._add_sentence(data.get("message"))
        elif kind == EventType.CONFIRM:
            hold = data.get("hold_id")
            summary = data.get("summary")
            if hold and isinstance(summary, str) and summary.strip():
                self.card = (str(hold), summary.strip()[:TEXT_MAX_CHARS])
            # A re-ask says why an answer was not read as a yes or a no; the summary is the card's.
            self._add_sentence(data.get("assistant_reply"))
        else:
            payload = data.get("data")
            messages = payload.get("messages") if isinstance(payload, dict) else None
            if data.get("type") == A2UI_MESSAGE_TYPE and isinstance(messages, list):
                self._messages.extend(m for m in messages if isinstance(m, dict))

    def _add_sentence(self, text: Any) -> None:
        if isinstance(text, str) and text.strip():
            self._pieces.append(f" {text.strip()}" if self._pieces else text.strip())

    def a2ui(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """The A2UI messages this turn sent, split for history: those of the asked hold's confirm
        card go on the card row, the rest on the reply row. A confirm card taken down is not
        replayed, so a reopened chat shows no card for a hold that is gone."""
        reply: list[dict[str, Any]] = []
        card: list[dict[str, Any]] = []
        confirm = confirm_surface_id(self.card[0]) if self.card else None
        for message in self._messages:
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


class _Row:
    __slots__ = ("a2ui", "hold_id", "kind", "message_id", "speaker", "spoken_at", "text")

    def __init__(
        self,
        kind: str,
        speaker: str,
        message_id: str,
        text: str,
        spoken_at: datetime,
        *,
        hold_id: str | None = None,
        a2ui: list[dict[str, Any]] | None = None,
    ) -> None:
        self.kind = kind
        self.speaker = speaker
        self.message_id = message_id
        self.text = text
        self.spoken_at = spoken_at
        self.hold_id = hold_id
        self.a2ui = a2ui


def conversation_id_of(session_id: str) -> str | None:
    """The conversation a voice turn belongs to: the session id when it is a canonical uuid (the
    gateway uses its chat thread's uuid as both), else ``None``: squoot_be refuses any other id."""
    try:
        parsed = uuid.UUID(session_id)
    except ValueError:
        return None
    return str(parsed) if str(parsed) == session_id.lower() else None


class VoiceHistory:
    """Writes voice turns to squoot_be's history. Built once per process (``api.lifespan``) and kept
    on ``app.state.voice_history``; the client it writes through is ``app.state.history_client``."""

    def __init__(
        self,
        client: HistoryClient,
        titler: Titler,
        *,
        retry_delays: tuple[float, ...] = RETRY_DELAYS_SECONDS,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._client = client
        self._titler = titler
        self.retry_delays = retry_delays
        self.sleep = sleep
        self._tasks: set[asyncio.Task[None]] = set()

    @property
    def pending(self) -> int:
        """Turns whose rows are still being written."""
        return len(self._tasks)

    def begin(
        self, *, user_id: str, session_id: str, turn_id: str, words: str | None
    ) -> VoiceTurn | None:
        """The record of one turn, or ``None`` when it is not one history can hold: a session or a
        caller that is not a uuid is refused by squoot_be, so it is not sent."""
        conversation = conversation_id_of(session_id)
        if conversation is None or conversation_id_of(user_id) is None:
            return None
        return VoiceTurn(
            user_id=user_id,
            conversation_id=conversation,
            turn_id=turn_id,
            words=words,
            started_at=datetime.now(UTC),
        )

    def submit(self, turn: VoiceTurn) -> None:
        """Write the turn's rows in the background and return at once."""
        rows = self._rows(turn)
        if not rows:
            return
        task = asyncio.ensure_future(self._write(turn, rows))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def drain(self, within: float | None = None) -> None:
        """Wait for the rows still being written; past ``within`` seconds the rest are given up on."""
        tasks = list(self._tasks)
        if not tasks:
            return
        _, still = await asyncio.wait(tasks, timeout=within)
        for task in still:
            task.cancel()
        if still:
            await asyncio.gather(*still, return_exceptions=True)
            logger.warning(
                "voice history: gave up on %d turn(s) still writing at shutdown", len(still)
            )

    def _rows(self, turn: VoiceTurn) -> list[_Row]:
        said_at = datetime.now(UTC)
        conversation = turn.conversation_id
        rows: list[_Row] = []
        if turn.words is not None:
            rows.append(
                _Row(
                    "caller",
                    CLIENT,
                    str(uuid.uuid5(NS_VOICE_ROW, f"{conversation}/{turn.turn_id}/caller")),
                    turn.words[:TEXT_MAX_CHARS],
                    turn.started_at,
                )
            )
        reply_messages, card_messages = turn.a2ui()
        if turn.reply:
            rows.append(
                _Row(
                    "reply",
                    CONCIERGE,
                    str(uuid.uuid5(NS_VOICE_ROW, f"{conversation}/{turn.turn_id}/reply")),
                    turn.reply[:TEXT_MAX_CHARS],
                    said_at,
                    a2ui=for_history(reply_messages),
                )
            )
        if turn.card is not None:
            hold_id, summary = turn.card
            rows.append(
                _Row(
                    "card",
                    CONCIERGE,
                    card_message_id(conversation, hold_id),
                    summary,
                    said_at,
                    hold_id=hold_id,
                    a2ui=for_history(card_messages),
                )
            )
        return rows

    async def _write(self, turn: VoiceTurn, rows: list[_Row]) -> None:
        try:
            caller_recorded = False
            for row in rows:
                recorded = await self._send(turn, row)
                if row.kind == "caller":
                    caller_recorded = recorded
                    if not recorded and turn.new_thread:
                        # Nothing created the conversation, so squoot_be would refuse the rest.
                        return
            title_from = turn.reply or (turn.card[1] if turn.card else "")
            if turn.new_thread and caller_recorded and turn.words is not None and title_from:
                await self._title(turn, turn.words, title_from)
        except Exception as exc:  # noqa: BLE001 -- history is best-effort, and never loud
            logger.warning(
                "voice history: turn %s of conversation %s not fully recorded (%s)",
                turn.turn_id,
                turn.conversation_id,
                type(exc).__name__,
            )

    async def _send(self, turn: VoiceTurn, row: _Row) -> bool:
        """One row, retried with its own id while squoot_be could not answer. ``True`` when stored."""
        outcome = RecordOutcome.FAILED
        reason = "no answer"
        for attempt, delay in enumerate((0.0, *self.retry_delays)):
            if attempt:
                await self.sleep(delay)
            try:
                outcome = await asyncio.wait_for(
                    self._client.record(
                        session_id=uuid.UUID(turn.conversation_id).hex,
                        user_id=turn.user_id,
                        conversation_id=turn.conversation_id,
                        message_id=row.message_id,
                        speaker=row.speaker,
                        text=row.text,
                        spoken_at=row.spoken_at,
                        hold_id=row.hold_id,
                        a2ui=row.a2ui,
                    ),
                    _WRITE_TIMEOUT_SECONDS,
                )
            except Exception as exc:  # noqa: BLE001 -- includes the timeout
                outcome, reason = RecordOutcome.FAILED, type(exc).__name__
                continue
            if outcome is RecordOutcome.RECORDED:
                return True
            if outcome is RecordOutcome.REFUSED:
                reason = "refused"
                break
            reason = "unavailable"
        logger.warning(
            "voice history: %s row %s of conversation %s not recorded (%s)",
            row.kind,
            row.message_id,
            turn.conversation_id,
            reason,
        )
        return False

    async def _title(self, turn: VoiceTurn, words: str, reply: str) -> None:
        """Title a thread this turn started, from its first exchange (the gateway's rule)."""
        try:
            title = await asyncio.wait_for(self._titler(words, reply), _TITLE_TIMEOUT_SECONDS)
            if (
                title is None
                or not TITLE_MIN_WORDS <= len(title.split()) <= TITLE_MAX_WORDS
                or len(title) > TITLE_MAX_CHARS
            ):
                return
            await self._client.set_title(
                session_id=uuid.UUID(turn.conversation_id).hex,
                user_id=turn.user_id,
                conversation_id=turn.conversation_id,
                title=title,
            )
        except Exception as exc:  # noqa: BLE001 -- squoot_be keeps its fallback title
            logger.info(
                "voice history: no title for conversation %s (%s)",
                turn.conversation_id,
                type(exc).__name__,
            )
