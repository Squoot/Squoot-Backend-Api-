"""Concierge suggestions: what a background run leaves for its user (concierge-agent-parity
FR-025, FR-029, FR-030; references.md "How one job runs" step 8 and "Tap → live turn").

A top-level module so the worker that writes a suggestion and the API that reads one on a tap share
one model and one store, and neither imports the other.

- :class:`Suggestion` is one suggestion: its owner, the routine that produced it, the short message
  the user was sent, the concrete option behind it and its expiry.
- :class:`SuggestionStore` keeps it under ``suggestion:{id}`` for the expiry plus a day
  (:data:`ATTRIBUTION_SECONDS`), so a late tap is still attributable to it. Redis when
  ``redis_url`` is set, in-process otherwise (the same fallback rule as ``tools/handles.py``).
- :func:`push_payload` is what the push carries besides the alert text: the type and the
  suggestion id, nothing else (INV-007).

The suggestion id is the only thing a client ever holds: opaque and unguessable
(:func:`new_suggestion_id`). Holding it proves nothing; a reader checks the owner against the
verified caller (INV-002, INV-003).
"""

from __future__ import annotations

import re
import secrets
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, Protocol

from pydantic import AwareDatetime, BaseModel, ConfigDict, ValidationError

PUSH_TYPE = "concierge_suggestion"
"""The push's ``type``: the app's handler for a concierge suggestion (FR-029)."""

KEY_PREFIX = "suggestion:"

ATTRIBUTION_SECONDS = 24 * 3600
"""How long a suggestion is kept past its expiry: a tap a day late still names what it was for
(FR-034). It can no longer be booked from: an expired suggestion only says it is gone (FR-031)."""

_ID_BYTES = 24
_ID_SHAPE = re.compile(r"\A[A-Za-z0-9_-]{16,64}\Z")


def new_suggestion_id() -> str:
    """A fresh opaque id: 24 random bytes, URL-safe (32 characters)."""
    return secrets.token_urlsafe(_ID_BYTES)


def is_suggestion_id(value: object) -> bool:
    """Whether ``value`` has the shape of an id :func:`new_suggestion_id` issues. A client's value
    that does not is never looked up."""
    return isinstance(value, str) and bool(_ID_SHAPE.match(value))


class SuggestionOption(BaseModel):
    """The concrete option behind a suggestion: what a hold for it needs, and what to say."""

    model_config = ConfigDict(frozen=True)

    service: str
    business_name: str
    staff_name: str | None = None
    start_at: AwareDatetime
    price: Decimal | None = None
    currency: str | None = None
    location_id: str
    business_id: str
    service_id: str
    staff_id: str | None = None
    # D10: when set, the suggestion moves this booking of the owner's (its ``booking_ref``) to
    # ``start_at`` instead of making a new one. Server-side only: never in the push (INV-007); on
    # a tap it is checked again against the caller's own bookings before the model sees a handle.
    reschedule_of: str | None = None


class Suggestion(BaseModel):
    """One suggestion (FR-025). ``owner_user_id`` is the job's user (INV-002), never a model's."""

    model_config = ConfigDict(frozen=True)

    suggestion_id: str
    owner_user_id: str
    routine: str
    message: str
    option: SuggestionOption
    created_at: AwareDatetime
    expires_at: AwareDatetime

    def expired(self, now: datetime) -> bool:
        return now >= self.expires_at


def retention_seconds(suggestion: Suggestion, now: datetime | None = None) -> int:
    """How long to keep ``suggestion`` from ``now``: until its expiry plus a day, at least 1 s."""
    at = now or datetime.now(UTC)
    left = (suggestion.expires_at - at) + timedelta(seconds=ATTRIBUTION_SECONDS)
    return max(1, int(left.total_seconds()))


def push_payload(suggestion: Suggestion) -> dict[str, str]:
    """The push's data besides its alert text: the type and the suggestion id, nothing else.
    No identity, no token, no other id and no booking detail (INV-007)."""
    return {"type": PUSH_TYPE, "suggestion_id": suggestion.suggestion_id}


class SuggestionStore(Protocol):
    async def put(self, suggestion: Suggestion, ttl_seconds: int | None = None) -> None:
        """Keep ``suggestion`` for ``ttl_seconds``; by default :func:`retention_seconds`."""
        ...

    async def get(self, suggestion_id: str) -> Suggestion | None:
        """The suggestion, or ``None`` when there is none (never stored, gone, or unreadable).
        Does not check the owner: that is the reader's job, against the verified caller."""
        ...


class InMemorySuggestionStore:
    """Process-local store: the dev/test fallback, with an injectable clock (seconds)."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._items: dict[str, tuple[float, str]] = {}

    async def put(self, suggestion: Suggestion, ttl_seconds: int | None = None) -> None:
        ttl = ttl_seconds if ttl_seconds is not None else retention_seconds(suggestion)
        now = self._clock()
        self._items = {k: v for k, v in self._items.items() if v[0] > now}
        self._items[suggestion.suggestion_id] = (now + ttl, suggestion.model_dump_json())

    async def get(self, suggestion_id: str) -> Suggestion | None:
        item = self._items.get(suggestion_id)
        if item is None:
            return None
        if item[0] <= self._clock():
            del self._items[suggestion_id]
            return None
        return Suggestion.model_validate_json(item[1])


class RedisSuggestionStore:
    """Redis-backed store: ``suggestion:{id}`` holds the suggestion as JSON, with a TTL."""

    def __init__(self, redis_client: Any) -> None:
        self._redis = redis_client

    async def put(self, suggestion: Suggestion, ttl_seconds: int | None = None) -> None:
        ttl = ttl_seconds if ttl_seconds is not None else retention_seconds(suggestion)
        await self._redis.set(
            f"{KEY_PREFIX}{suggestion.suggestion_id}", suggestion.model_dump_json(), ex=ttl
        )

    async def get(self, suggestion_id: str) -> Suggestion | None:
        raw = await self._redis.get(f"{KEY_PREFIX}{suggestion_id}")
        if raw is None:
            return None
        try:
            return Suggestion.model_validate_json(raw)
        except ValidationError:
            return None  # a value this code did not write names nothing


_default_store: SuggestionStore | None = None


def get_suggestion_store() -> SuggestionStore:
    """The process-wide store, built once: Redis when ``redis_url`` is set, in-process otherwise."""
    global _default_store
    if _default_store is not None:
        return _default_store

    from concierge.config import get_settings

    settings = get_settings()
    if not settings.redis_url:
        _default_store = InMemorySuggestionStore()
        return _default_store

    import redis.asyncio as redis_asyncio

    _default_store = RedisSuggestionStore(redis_asyncio.from_url(settings.redis_url))
    return _default_store


def reset_suggestion_store(store: SuggestionStore | None = None) -> None:
    """Replace (or clear) the process-wide store. For tests: it is module state."""
    global _default_store
    _default_store = store
