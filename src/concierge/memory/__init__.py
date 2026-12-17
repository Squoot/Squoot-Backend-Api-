"""Session/turn state (Redis) and learned preferences (Postgres JSONB).

- **Session state (Redis):** the LangGraph checkpointer, so a pending confirmation survives across
  turns — and across modalities: the same thread is resumed whether the user answers by tap, by
  typing, or by voice (FR-041, INV-011).
- **Learned memory (Postgres):** long-term prefs — favourite venues, usual service, preferred
  staff/times — so "book my usual" works (D1.11). pgvector only if semantic recall is
  measured-needed. Includes user data-rights (view/edit/delete own memory).

P1 implements the checkpointer. Learned memory stays a seam until P4.

**Superseded for stated preferences (concierge-agent-parity D14, 2026-12-11):** what the caller
states ("I prefer mornings") is stored in Go next to their account and reached through the backend
seam (``BookingBackend.concierge_preferences`` and friends, ``tools/preferences.py``), so the data
rights live with the account. ``LearnedMemory`` below is not used for them.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Protocol

from concierge.config import get_settings

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from langgraph.checkpoint.base import BaseCheckpointSaver


def thread_id(user_id: str, session_id: str) -> str:
    """The graph thread for a conversation: ``<user_id>:<session_id>`` (PHASING P1, ADR-0011).

    Namespacing by user means a leaked or guessed session id still cannot address another user's
    thread, and ``session_id == thread_id`` keeps trace correlation one-to-one with Langfuse.
    """
    return f"{user_id}:{session_id}"


@asynccontextmanager
async def checkpointer() -> AsyncIterator[BaseCheckpointSaver]:
    """Yield the configured checkpointer for the process lifetime.

    Redis when ``CONCIERGE_REDIS_URL`` is set; otherwise an in-memory saver. The in-memory fallback
    is dev-only — a restart drops every pending confirmation — so config fail-fasts on a missing
    Redis URL outside dev rather than letting a deployment silently run without durability.

    INV-004 ("no code path writes durable conversation state exempt from an expiry"): the
    ``InMemorySaver`` branch is out of INV-004's scope, not an exemption from it — process memory
    is not durable storage. It holds no state across a restart, so there is nothing there for an
    expiry to bound; FR-008 only has force against a store that outlives the process, which is
    exactly the Redis branch below.
    """
    settings = get_settings()

    if not settings.redis_url:
        from langgraph.checkpoint.memory import InMemorySaver

        yield InMemorySaver()
        return

    from langgraph.checkpoint.redis.aio import AsyncRedisSaver

    # FR-008/FR-009: every persisted key carries a bounded expiry (settings.conversation_ttl_minutes
    # is already validated > 0 — see _coerce_conversation_ttl_minutes). FR-010: refresh_on_read
    # extends that expiry on continued use so an active conversation is never expired mid-turn.
    # NOTE: ttl_minutes=-1 is the library's sentinel for "remove the TTL" (make the key persistent)
    # — never let a coerced/validated value collapse to that; the settings validator guarantees > 0.
    ttl = {"default_ttl": settings.conversation_ttl_minutes, "refresh_on_read": True}
    async with AsyncRedisSaver.from_conn_string(settings.redis_url, ttl=ttl) as saver:
        # Creates the RediSearch indices the saver queries; idempotent across restarts.
        await saver.asetup()
        yield saver


class LearnedMemory(Protocol):
    """Long-term per-user preference store (Postgres-backed). Seam — implemented at P4."""

    async def get_preferences(self, user_id: str) -> dict: ...

    async def set_preference(self, user_id: str, key: str, value: object) -> None: ...

    async def delete_all(self, user_id: str) -> None:
        """User data-right: erase all stored preferences for a user."""
        ...
