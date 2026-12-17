"""squoot_be's concierge history routes (``concierge-chat-history``, squoot #1526), as this
service calls them.

A conversation is kept by squoot_be for 90 days from its last message and listed on the client's
Chats tab. The voice stage records into it (``transport/history.py``) and reads it back to continue
one. This module is only the wire: the routes, their bodies and what each answer means.

- ``POST /v1/voice/conversations/messages`` and ``PUT /v1/voice/conversations/{id}/title`` are this
  service's (``X-Voice-Service-Secret``), on behalf of the client the voice lease was granted to.
  They name the lease (``session_id``) and that client (``user_id``, the verified permission's
  ``sub``). squoot_be keeps no lease after it ends, so it checks ``user_id`` against the lease while
  the lease lives (403 when they differ) and takes it on this service's word after, so a message or
  title that lands after hang-up is still the call's client's (INV-005).
- ``GET /v1/me/concierge/conversations/{id}/messages`` is the client's own, with the client's
  bearer, so squoot_be decides whose a conversation is: another client's id answers like a missing
  one (INV-001), :class:`ConversationNotFound`.

**Confirmation cards (FR-049).** A booking confirmation card is recorded as a concierge message
whose text is the card's summary and which names its hold (``hold_id``, only with ``role``
``concierge``). squoot_be stores it with a snapshot of that hold, so a reopened chat redraws the
card with how it ended; a hold squoot_be cannot find for the client stores the text alone
(FR-051). A continue does not reseed a card message (FR-055): its text repeats the question the
reply before it already asked.

Retention: this service stores nothing. squoot_be deletes a conversation 90 days after its last
message, which is how history meets squoot_AI INV-004 (no durable conversation state without an
expiry).

Nothing here logs a message's text (``concierge-pii-egress-controls`` FR-012/FR-012a): only ids,
status codes and exception types.
"""

from __future__ import annotations

import enum
import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

import httpx

__all__ = [
    "CLIENT",
    "CONCIERGE",
    "TEXT_MAX_CHARS",
    "TITLE_MAX_CHARS",
    "ConversationNotFound",
    "HistoryClient",
    "HistoryMessage",
    "HistoryUnavailable",
    "HttpHistoryClient",
    "RecordAnswer",
    "RecordOutcome",
    "card_message_id",
]

logger = logging.getLogger(__name__)

CLIENT = "client"
CONCIERGE = "concierge"
"""Who said a message (FR-006), as squoot_be's contract spells it."""

TEXT_MAX_CHARS = 20_000
"""The longest message text squoot_be stores; a longer one is refused (422), so it is cut first."""

TITLE_MAX_CHARS = 200
"""The longest title squoot_be stores."""


NS_CARD = uuid.UUID("d44e506a-d6b7-49a7-8eb5-46baba88cc25")
"""The namespace a confirmation card's message id is derived in (FR-049)."""


def card_message_id(conversation_id: str, hold_id: str) -> str:
    """A hold's card message id in a conversation: the same whichever channel or call records it,
    so squoot_be stores one card per hold per conversation (EC-001) and a re-ask records none."""
    return str(uuid.uuid5(NS_CARD, f"{conversation_id}/{hold_id}"))


class RecordOutcome(enum.Enum):
    """What came of one attempt to record a message."""

    RECORDED = "recorded"
    """squoot_be stored it, or already had it (a replay of the same message id, EC-001)."""
    REFUSED = "refused"
    """squoot_be answered no (a 4xx): sending it again cannot help."""
    FAILED = "failed"
    """No answer, or squoot_be was briefly unable (408/429/5xx): the same message id may go again."""


@dataclass(frozen=True)
class RecordAnswer:
    """squoot_be's full answer to one record call, for a caller that must tell its cases apart
    (the text channel, ``concierge.textline``): the outcome, the status (``None`` when no answer
    came) and ``created`` (``False``: squoot_be already had this message id; ``None``: not said)."""

    outcome: RecordOutcome
    status: int | None = None
    created: bool | None = None

    @property
    def not_found(self) -> bool:
        """The conversation does not exist, has expired, or is not the client's (404)."""
        return self.status == 404


class ConversationNotFound(Exception):
    """The conversation does not exist, has expired, or is not the caller's (404
    ``conversation_not_found``). The three are one answer on purpose (INV-001)."""


class HistoryUnavailable(Exception):
    """A read of a conversation failed for any other reason (unreachable, 5xx, a body that is not
    the contract's). Carries a status or an exception type, never message text."""


@dataclass(frozen=True)
class HistoryMessage:
    """One message read back: who said it (:data:`CLIENT` or :data:`CONCIERGE`) and what."""

    speaker: str
    text: str


class HistoryClient(Protocol):
    """squoot_be's history routes."""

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
    ) -> RecordOutcome: ...

    async def set_title(
        self, *, session_id: str, user_id: str, conversation_id: str, title: str
    ) -> bool: ...

    async def read_messages(
        self, conversation_id: str, *, bearer_token: str
    ) -> list[HistoryMessage]: ...

    async def aclose(self) -> None: ...


class HttpHistoryClient:
    """:class:`HistoryClient` over HTTP. Built once per process (the voice ``lifespan``) and closed
    once, like the capacity reporter beside it."""

    def __init__(
        self,
        base_url: str,
        *,
        service_secret: str = "",
        client: httpx.AsyncClient | None = None,
        timeout_seconds: float = 3.0,
    ) -> None:
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds))
        self._base_url = base_url.rstrip("/")
        self._service_secret = service_secret

    def _service_headers(self) -> dict[str, str]:
        if not self._service_secret:
            return {}
        return {"X-Voice-Service-Secret": self._service_secret}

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
        answer = await self.record_detailed(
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
        return answer.outcome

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
        """:meth:`record`, with squoot_be's status and whether it stored the message just now.

        ``a2ui`` is the A2UI messages a concierge message was sent with (squoot_be ``a2ui``,
        AUI-4), within squoot_be's limits (:func:`concierge.agent_ui.for_history`)."""
        # squoot_be decodes strictly: exactly these fields, or 422. `hold_id` goes only on a card,
        # so every other message keeps the body a squoot_be without cards accepts.
        body: dict[str, Any] = {
            "session_id": session_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "message_id": message_id,
            "role": speaker,
            "text": text,
            "spoken_at": spoken_at.astimezone(UTC).isoformat(),
        }
        if hold_id:
            body["hold_id"] = hold_id
        if a2ui:
            body["a2ui"] = a2ui
        try:
            response = await self._client.post(
                f"{self._base_url}/v1/voice/conversations/messages",
                json=body,
                headers=self._service_headers(),
            )
        except httpx.HTTPError as exc:
            logger.info(
                "concierge history: record of message %s got no answer (%s)",
                message_id,
                type(exc).__name__,
            )
            return RecordAnswer(RecordOutcome.FAILED)
        created: bool | None = None
        if response.is_success:
            try:
                stored: Any = response.json()
            except ValueError:
                stored = None
            if isinstance(stored, dict) and isinstance(stored.get("created"), bool):
                created = stored["created"]
        return RecordAnswer(
            _outcome_of(response.status_code, message_id), response.status_code, created
        )

    async def set_title(
        self, *, session_id: str, user_id: str, conversation_id: str, title: str
    ) -> bool:
        try:
            response = await self._client.put(
                f"{self._base_url}/v1/voice/conversations/{conversation_id}/title",
                json={"session_id": session_id, "user_id": user_id, "title": title},
                headers=self._service_headers(),
            )
        except httpx.HTTPError as exc:
            logger.warning(
                "concierge history: title of conversation %s not set (%s)",
                conversation_id,
                type(exc).__name__,
            )
            return False
        if response.is_success:
            return True
        logger.warning(
            "concierge history: title of conversation %s not set (%d)",
            conversation_id,
            response.status_code,
        )
        return False

    async def read_messages(
        self, conversation_id: str, *, bearer_token: str
    ) -> list[HistoryMessage]:
        """The conversation's messages a continue is seeded with, oldest first, read as the client
        ``bearer_token`` is. A card message is left out (FR-055): its text is the question the reply
        before it asked, so seeding it would say that question twice."""
        try:
            response = await self._client.get(
                f"{self._base_url}/v1/me/concierge/conversations/{conversation_id}/messages",
                headers={"Authorization": f"Bearer {bearer_token}"},
            )
        except httpx.HTTPError as exc:
            raise HistoryUnavailable(type(exc).__name__) from None
        if response.status_code == 404:
            raise ConversationNotFound(conversation_id)
        if not response.is_success:
            raise HistoryUnavailable(str(response.status_code))
        try:
            body = response.json()
        except ValueError:
            raise HistoryUnavailable("body") from None
        items = body.get("items") if isinstance(body, dict) else None
        if not isinstance(items, list):
            raise HistoryUnavailable("body")
        return [message for item in items if (message := _message_of(item)) is not None]

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


def _outcome_of(status_code: int, message_id: str) -> RecordOutcome:
    if 200 <= status_code < 300:
        return RecordOutcome.RECORDED
    if status_code in (408, 429) or status_code >= 500:
        logger.info("concierge history: record of message %s answered %d", message_id, status_code)
        return RecordOutcome.FAILED
    logger.info("concierge history: record of message %s refused %d", message_id, status_code)
    return RecordOutcome.REFUSED


def _message_of(item: Any) -> HistoryMessage | None:
    """One read item as a message, or ``None`` for one that is not the contract's shape or is a
    confirmation card (``card`` not null)."""
    if not isinstance(item, dict) or item.get("card") is not None:
        return None
    speaker, text = item.get("role"), item.get("text")
    if speaker not in (CLIENT, CONCIERGE) or not isinstance(text, str) or not text.strip():
        return None
    return HistoryMessage(speaker=speaker, text=text.strip())
