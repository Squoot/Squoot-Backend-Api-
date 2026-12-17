"""Who is greeted when a voice call starts (voice-gateway-relay-only FR-026).

The brain decides, from the call's id (``X-Call-Id``) and the user, never the gateway: a call the
brain has not seen before greets only when the user started no other voice call within the greeting
window (``voice_greeting_window_seconds``, 30 minutes: the gateway's old ``GreetingWindow``). A
user who keeps calling back inside the window is never greeted again, and each call start slides the
window, as the gateway's own greeter did.

The decision and its record are one atomic step per question, so two turns cannot both greet:

1. ``concierge:voicecall-seen:{user}:{call}`` is set only if absent. A turn that finds it is a
   later turn of a call already seen, and does not greet, however long the call has run.
2. ``concierge:voicecall:{user}`` is set only if absent, for the window. A call that finds it is
   within the window of the user's last call start: the window starts again from now, and it does
   not greet.

A store that cannot answer raises; the caller treats that as "do not greet" (A27): a missed hello
costs a courtesy, a double one costs the caller's patience.

The claim is made before the turn runs (two turns must not both greet), but the hello is only said
when the turn has reply text for it to ride on. A turn that ended without sending it gives the claim
back with :meth:`VoiceGreetings.release`, so the call's next turn greets instead of the hello being
spent on nothing (#270).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Protocol

CALL_SEEN_TTL_SECONDS = 24 * 3600
"""How long a call id is remembered as seen. Longer than any call; the key only has to outlive the
call it names, and expires so the store does not grow."""


class VoiceGreetings(Protocol):
    async def greets(self, user_id: str, call_id: str) -> bool:
        """Whether ``call_id``'s turn greets ``user_id``; records the call either way."""
        ...

    async def release(self, user_id: str, call_id: str) -> None:
        """Undo what a ``greets`` that answered ``True`` recorded, because the greeting was not
        said: the call is not seen and the user's window is not started."""
        ...


class InMemoryVoiceGreetings:
    """Process-local store: the dev/test fallback, with an injectable clock."""

    def __init__(self, window_seconds: float, clock: Callable[[], float] = time.time) -> None:
        self._window = window_seconds
        self._clock = clock
        self._calls: dict[tuple[str, str], float] = {}
        self._last_start: dict[str, float] = {}
        self._claims: dict[tuple[str, str], tuple[float, float | None]] = {}

    async def greets(self, user_id: str, call_id: str) -> bool:
        # No await between the reads and writes below: one event-loop step, so atomic here.
        now = self._clock()
        self._calls = {
            key: at for key, at in self._calls.items() if now - at < CALL_SEEN_TTL_SECONDS
        }
        if (user_id, call_id) in self._calls:
            return False
        self._calls[(user_id, call_id)] = now
        last = self._last_start.get(user_id)
        self._last_start[user_id] = now
        greets = last is None or now - last >= self._window
        if greets:
            self._claims[(user_id, call_id)] = (now, last)
        return greets

    async def release(self, user_id: str, call_id: str) -> None:
        claim = self._claims.pop((user_id, call_id), None)
        if claim is None:
            return
        at, before = claim
        self._calls.pop((user_id, call_id), None)
        # Only the window this claim itself started: a later call's start is not undone.
        if self._last_start.get(user_id) == at:
            if before is None:
                del self._last_start[user_id]
            else:
                self._last_start[user_id] = before


class RedisVoiceGreetings:
    """Redis-backed store (see the module docstring for the two keys)."""

    def __init__(self, redis_client: Any, window_seconds: int) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        self._redis = redis_client
        self._window = window_seconds

    async def greets(self, user_id: str, call_id: str) -> bool:
        seen = await self._redis.set(
            f"concierge:voicecall-seen:{user_id}:{call_id}",
            "1",
            ex=CALL_SEEN_TTL_SECONDS,
            nx=True,
        )
        if not seen:
            return False
        user_key = f"concierge:voicecall:{user_id}"
        first = await self._redis.set(user_key, "1", ex=self._window, nx=True)
        if first:
            return True
        await self._redis.expire(user_key, self._window)
        return False

    async def release(self, user_id: str, call_id: str) -> None:
        # Both keys were set by the claim that greeted, so both go: the call is unseen and the
        # user's window is not running. A call that began in between loses its record of that, which
        # costs at most one more hello, the cheaper way to be wrong.
        await self._redis.delete(
            f"concierge:voicecall-seen:{user_id}:{call_id}", f"concierge:voicecall:{user_id}"
        )


_default_store: VoiceGreetings | None = None


def get_voice_greetings() -> VoiceGreetings:
    """The process-wide store, built once: Redis when ``redis_url`` is set, in-process otherwise."""
    global _default_store
    if _default_store is not None:
        return _default_store

    from concierge.config import get_settings

    settings = get_settings()
    window = settings.voice_greeting_window_seconds
    if not settings.redis_url:
        _default_store = InMemoryVoiceGreetings(window)
        return _default_store

    import redis.asyncio as redis_asyncio

    _default_store = RedisVoiceGreetings(redis_asyncio.from_url(settings.redis_url), window)
    return _default_store


def reset_voice_greetings(store: VoiceGreetings | None = None) -> None:
    """Replace (or clear) the process-wide store. For tests: it is module state."""
    global _default_store
    _default_store = store
