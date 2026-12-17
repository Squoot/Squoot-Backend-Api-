"""Doubles for the concierge history tests (``concierge-chat-history``).

A plain module, imported explicitly, like ``_helpers``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from concierge.conversation_history import (
    ConversationNotFound,
    HistoryMessage,
    HistoryUnavailable,
    RecordAnswer,
    RecordOutcome,
)

__all__ = ["Attempt", "RecordingHistoryClient"]


@dataclass(frozen=True)
class Attempt:
    """One record call, as squoot_be would receive it."""

    session_id: str
    user_id: str
    conversation_id: str
    message_id: str
    speaker: str
    text: str
    spoken_at: datetime
    hold_id: str | None = None
    a2ui: list[dict[str, Any]] | None = None


@dataclass
class RecordingHistoryClient:
    """squoot_be's history routes, kept in memory.

    ``outcomes`` answers the record calls in order (``RECORDED`` once they run out); ``raises``
    makes every record call raise. A message id already stored is stored once (EC-001).
    ``conversations`` is what a read returns, by id and caller bearer; any other id is not found.
    """

    outcomes: list[RecordOutcome] = field(default_factory=list)
    raises: Exception | None = None
    conversations: dict[tuple[str, str], list[HistoryMessage]] = field(default_factory=dict)
    read_fails: bool = False
    attempts: list[Attempt] = field(default_factory=list)
    titles: list[tuple[str, str, str, str]] = field(default_factory=list)
    """Each title set: (session, user, conversation, title)."""
    reads: list[tuple[str, str]] = field(default_factory=list)
    stored: dict[str, Attempt] = field(default_factory=dict)
    closed: bool = False
    not_found: set[str] = field(default_factory=set)
    """Conversation ids squoot_be answers 404 for (another client's, expired, deleted)."""

    async def record(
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
    ) -> RecordOutcome:
        attempt = Attempt(
            session_id,
            user_id,
            conversation_id,
            message_id,
            speaker,
            text,
            spoken_at,
            hold_id,
            a2ui,
        )
        self.attempts.append(attempt)
        if self.raises is not None:
            raise self.raises
        outcome = self.outcomes.pop(0) if self.outcomes else RecordOutcome.RECORDED
        if outcome is RecordOutcome.RECORDED:
            self.stored.setdefault(message_id, attempt)
        return outcome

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
    ) -> RecordAnswer:
        """``record`` with squoot_be's status and ``created`` (the text channel's call)."""
        if conversation_id in self.not_found:
            self.attempts.append(
                Attempt(
                    session_id,
                    user_id,
                    conversation_id,
                    message_id,
                    speaker,
                    text,
                    spoken_at,
                    hold_id,
                    a2ui,
                )
            )
            return RecordAnswer(RecordOutcome.REFUSED, 404, None)
        already = message_id in self.stored
        outcome = await self.record(
            session_id=session_id,
            user_id=user_id,
            conversation_id=conversation_id,
            message_id=message_id,
            speaker=speaker,
            text=text,
            spoken_at=spoken_at,
            hold_id=hold_id,
            a2ui=a2ui,
        )
        if outcome is RecordOutcome.RECORDED:
            return RecordAnswer(outcome, 201 if not already else 200, not already)
        return RecordAnswer(outcome, 503 if outcome is RecordOutcome.FAILED else 422, None)

    async def set_title(
        self, *, session_id: str, user_id: str, conversation_id: str, title: str
    ) -> bool:
        self.titles.append((session_id, user_id, conversation_id, title))
        return True

    async def read_messages(
        self, conversation_id: str, *, bearer_token: str
    ) -> list[HistoryMessage]:
        self.reads.append((conversation_id, bearer_token))
        if self.read_fails:
            raise HistoryUnavailable("503")
        try:
            return list(self.conversations[(conversation_id, bearer_token)])
        except KeyError:
            raise ConversationNotFound(conversation_id) from None

    async def aclose(self) -> None:
        self.closed = True

    def messages(self) -> list[tuple[str, str, str]]:
        """What squoot_be holds, in the order it was stored: (conversation, speaker, text)."""
        return [(a.conversation_id, a.speaker, a.text) for a in self.stored.values()]

    def cards(self) -> list[tuple[str, str, str]]:
        """The card messages squoot_be holds, in the order stored: (conversation, hold, text)."""
        return [
            (a.conversation_id, a.hold_id, a.text)
            for a in self.stored.values()
            if a.hold_id is not None
        ]
