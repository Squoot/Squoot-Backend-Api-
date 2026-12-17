"""Sending a stored suggestion to its user's phone through Go (concierge-agent-parity FR-029,
INV-007; plan T2.10; companions/contracts.md §6).

``SuggestionPusher.push`` asks Go to push one suggestion. Go builds the APNs payload itself: the
alert text plus ``push_payload`` (type and suggestion id only, INV-007). The request carries what
Go needs and nothing more: the user, the suggestion id (Go's dedupe key), the message and the
expiry. No option detail, no other id, no token.

- ``StubSuggestionPusher`` records what it was asked to send (tests, local runs, stub backend);
- ``HttpSuggestionPusher`` calls ``POST /v1/concierge/suggestions/push`` with the worker's own
  service secret. With no secret configured it refuses to send (``PushNotConfigured``), rather
  than send a request Go would answer 401.

Go's answers map to a ``PushResult`` (queued, duplicate, skipped with a reason, rejected, user
gone). A bad or missing secret, a 5xx or no answer raises: the job fails and SQS retries it (§7).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol

from concierge.suggestions import Suggestion, push_payload

if TYPE_CHECKING:
    from concierge.config import Settings
    from concierge.tools.backend_http import Transport

logger = logging.getLogger(__name__)

PUSH_PATH = "/v1/concierge/suggestions/push"
SERVICE_SECRET_HEADER = "X-Concierge-Service-Secret"


class PushStatus(StrEnum):
    QUEUED = "queued"  # 202: push rows written
    DUPLICATE = "duplicate"  # 200: this suggestion id was already queued
    SKIPPED = "skipped"  # 200: Go chose not to send (preference off, no device)
    REJECTED = "rejected"  # 400: a body Go refuses; a retry cannot fix it
    USER_GONE = "user_gone"  # 404: unknown or deleted user


@dataclass(frozen=True)
class PushResult:
    status: PushStatus
    reason: str | None = None  # Go's reason word for SKIPPED, never free text

    @property
    def sent(self) -> bool:
        """Whether the user gets (or already got) this push."""
        return self.status in (PushStatus.QUEUED, PushStatus.DUPLICATE)


class PushNotConfigured(RuntimeError):
    """The pusher has no service secret or no URL: nothing was sent."""


class PushFailed(RuntimeError):
    """Go answered with an auth error or a server fault, or did not answer: retry the job."""


class SuggestionPusher(Protocol):
    async def push(self, user_id: str, suggestion: Suggestion) -> PushResult: ...


@dataclass
class StubSuggestionPusher:
    """Records every push it is asked for and answers ``queued``. ``sent`` holds, per push, the
    user, the payload the phone would get (``push_payload``), the message and the expiry."""

    answer: PushResult = field(default_factory=lambda: PushResult(PushStatus.QUEUED))
    sent: list[dict[str, Any]] = field(default_factory=list)

    async def push(self, user_id: str, suggestion: Suggestion) -> PushResult:
        self.sent.append(
            {
                "user_id": user_id,
                "payload": push_payload(suggestion),
                "message": suggestion.message,
                "expires_at": suggestion.expires_at,
            }
        )
        return self.answer


def push_request_body(user_id: str, suggestion: Suggestion) -> dict[str, str]:
    """The body of the push call (contracts.md §6): the user, the suggestion id, the message and
    the expiry. Nothing about the option behind it."""
    return {
        "user_id": user_id,
        "suggestion_id": push_payload(suggestion)["suggestion_id"],
        "message": suggestion.message,
        "expires_at": suggestion.expires_at.isoformat(),
    }


class HttpSuggestionPusher:
    """``POST {base_url}/v1/concierge/suggestions/push`` with ``X-Concierge-Service-Secret``.

    Over the same ``Transport`` seam as ``tools/backend_http.py`` (one long-lived httpx client,
    built on first use), so a test substitutes the socket and nothing else.
    """

    def __init__(
        self,
        base_url: str,
        secret: str,
        *,
        transport: Transport | None = None,
        timeout_seconds: float = 5.0,
    ) -> None:
        self._url = f"{base_url.rstrip('/')}{PUSH_PATH}" if base_url else ""
        self._secret = secret
        self._timeout = timeout_seconds
        if transport is None:
            from concierge.tools.backend_http import HttpxTransport

            transport = HttpxTransport()
        self._transport = transport

    @classmethod
    def from_settings(
        cls, settings: Settings, *, transport: Transport | None = None
    ) -> HttpSuggestionPusher:
        return cls(
            settings.backend_base_url,
            settings.routine_service_secret,
            transport=transport,
            timeout_seconds=settings.backend_write_timeout_seconds,
        )

    async def push(self, user_id: str, suggestion: Suggestion) -> PushResult:
        if not self._secret or not self._url:
            raise PushNotConfigured("suggestion push needs a backend URL and a service secret")
        try:
            status, body = await self._transport.request(
                "POST",
                self._url,
                headers={SERVICE_SECRET_HEADER: self._secret},
                json=push_request_body(user_id, suggestion),
                timeout=self._timeout,
            )
        except Exception as exc:
            raise PushFailed(f"suggestion push got no answer ({type(exc).__name__})") from exc
        return _result(status, body)


def _result(status: int, body: bytes) -> PushResult:
    if status == 404:
        return PushResult(PushStatus.USER_GONE)
    if status == 400:
        return PushResult(PushStatus.REJECTED)
    if status in (401, 403) or status >= 500 or not 200 <= status < 300:
        raise PushFailed(f"suggestion push answered {status}")
    try:
        parsed = json.loads(body or b"{}")
    except ValueError:
        parsed = {}
    answer = parsed.get("status") if isinstance(parsed, dict) else None
    if answer == "duplicate":
        return PushResult(PushStatus.DUPLICATE)
    if answer == "skipped":
        reason = parsed.get("reason") if isinstance(parsed, dict) else None
        word = reason if isinstance(reason, str) and reason.isidentifier() else "unknown"
        return PushResult(PushStatus.SKIPPED, word)
    # 202 queued, or a 2xx this client does not know more about: Go accepted it.
    return PushResult(PushStatus.QUEUED)
