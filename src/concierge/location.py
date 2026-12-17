"""The caller's device location: header validation and the per-user last-known store.

Everything here is a SEARCH HINT, never an authorization input — the position and its accuracy are
asserted by the client and signed by nothing (see ``config.LOCATION_CONFIG_KEY``). Two jobs live
here because the text API and the voice runner both need them and neither should import the other:

* :func:`parse_accuracy` — the one validator for ``X-User-Location-Accuracy`` (metres), so the text
  edge and the WebRTC edge cannot drift on what "usable" means.
* :func:`parse_location_status` — the one validator for ``X-User-Location-Status`` (why there is
  no precise position: ``off``, ``approximate`` or ``unavailable``).
* the **nudge ledger**: the Settings tip that status earns is given at most once per conversation
  (one voice call is one conversation), so the ledger remembers it was given.
* the **last-known location** store: whenever a turn carries a valid position it is remembered per
  user, so a later turn with NO live position (permission off, a client that did not send one) can
  still search near where the caller was. The model never sees the stored value as an argument; it
  only chooses whether to search near the caller (Constitution P4).

**Storage** follows ``tools/handles.py``: Redis when ``settings.redis_url`` is set, in-process
otherwise, built once. A deployed environment always sets ``redis_url`` (the in-memory store holds
nothing across a restart, which is fine for dev and tests); the TTL is
``settings.last_location_ttl_seconds`` and is applied as a Redis ``EXPIRE`` on every write, so a
caller who keeps sharing a position keeps it fresh and one who stops loses it after a few days.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

# The largest fix accuracy believed. Beyond this the device is saying "somewhere in this region",
# which is no position at all — and a radius that wide would be clamped to the backend's 100 km
# maximum anyway. 100 km, in metres.
MAX_ACCURACY_M = 100_000.0


def parse_accuracy(raw: str | None) -> float | None:
    """Parse ``X-User-Location-Accuracy`` (metres) into a number, or ``None`` if unusable.

    Finite, strictly positive and at most :data:`MAX_ACCURACY_M`; anything else — malformed, zero,
    negative, NaN, infinite, absurdly large — is ignored rather than refused, because absence is a
    supported state and a bad accuracy must never cost the caller the position beside it. NaN and
    the infinities survive ``float()`` and would slip past a naive range check, since every
    comparison against NaN is false.
    """
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw.strip())
    except ValueError:
        return None
    if not math.isfinite(value) or not 0 < value <= MAX_ACCURACY_M:
        return None
    return value


LOCATION_STATUSES = frozenset({"off", "approximate", "unavailable"})
"""What ``X-User-Location-Status`` may say. A precise fix sends no status at all."""


def parse_location_status(raw: str | None) -> str | None:
    """Parse ``X-User-Location-Status`` into one of :data:`LOCATION_STATUSES`, or ``None``.

    Case- and whitespace-insensitive. Anything else is ignored rather than refused, like a bad
    accuracy: the status only words a tip, and an unknown one must cost the caller nothing.
    """
    if raw is None:
        return None
    value = raw.strip().casefold()
    return value if value in LOCATION_STATUSES else None


class NudgeLedger(Protocol):
    async def first(self, conversation_id: str, nudge: str) -> bool:
        """``True`` the first time ``nudge`` is asked for in this conversation, ``False`` after."""
        ...


class InMemoryNudgeLedger:
    """Process-local ledger — the dev/test fallback. The clock is injectable, as the store's is."""

    def __init__(
        self, ttl_seconds: float = 24 * 3600, clock: Callable[[], float] = time.time
    ) -> None:
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._given: dict[tuple[str, str], float] = {}

    async def first(self, conversation_id: str, nudge: str) -> bool:
        now = self._clock()
        key = (conversation_id, nudge)
        given_at = self._given.get(key)
        if given_at is not None and now - given_at <= self._ttl_seconds:
            return False
        self._given[key] = now
        return True


class RedisNudgeLedger:
    """Redis-backed ledger: ``SET concierge:nudge:{conversation}:{nudge} 1 NX EX ttl``.

    ``NX`` makes "first" atomic, so two turns racing on two API tasks cannot both give the tip.
    The key names a conversation and a tip, nothing about where the caller is.
    """

    def __init__(self, redis_client: Any, ttl_seconds: int) -> None:
        self._redis = redis_client
        self._ttl_seconds = ttl_seconds

    async def first(self, conversation_id: str, nudge: str) -> bool:
        key = f"concierge:nudge:{conversation_id}:{nudge}"
        return bool(await self._redis.set(key, "1", nx=True, ex=self._ttl_seconds))


_default_ledger: NudgeLedger | None = None


def get_nudge_ledger() -> NudgeLedger:
    """The process-wide ledger, built once — Redis when ``redis_url`` is set, in-process otherwise.

    It lives as long as a conversation does (``conversation_ttl_minutes``): a tip given in a call
    is remembered for that call and no longer.
    """
    global _default_ledger
    if _default_ledger is not None:
        return _default_ledger

    from concierge.config import get_settings

    settings = get_settings()
    ttl_seconds = settings.conversation_ttl_minutes * 60
    if not settings.redis_url:
        _default_ledger = InMemoryNudgeLedger(ttl_seconds)
        return _default_ledger

    import redis.asyncio as redis_asyncio

    _default_ledger = RedisNudgeLedger(redis_asyncio.from_url(settings.redis_url), ttl_seconds)
    return _default_ledger


def reset_nudge_ledger(ledger: NudgeLedger | None = None) -> None:
    """Replace (or clear) the process-wide ledger. For tests: it is module state."""
    global _default_ledger
    _default_ledger = ledger


@dataclass(frozen=True)
class LastLocation:
    """The last valid position a user shared, with the accuracy it came with and when it was seen."""

    lat: float
    lng: float
    accuracy_m: float | None
    at: float
    """Seconds since the epoch, from the store's clock."""


class LastLocationStore(Protocol):
    async def remember(
        self, user_id: str, position: tuple[float, float], accuracy_m: float | None
    ) -> None: ...

    async def recall(self, user_id: str) -> LastLocation | None: ...


class InMemoryLastLocationStore:
    """Process-local store — the dev/test fallback, same rule as the handle store's.

    The clock is injectable so age and expiry are testable without sleeping.
    """

    def __init__(
        self, ttl_seconds: float = 3 * 24 * 3600, clock: Callable[[], float] = time.time
    ) -> None:
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._table: dict[str, LastLocation] = {}

    async def remember(
        self, user_id: str, position: tuple[float, float], accuracy_m: float | None
    ) -> None:
        lat, lng = position
        self._table[user_id] = LastLocation(lat, lng, accuracy_m, self._clock())

    async def recall(self, user_id: str) -> LastLocation | None:
        found = self._table.get(user_id)
        if found is None:
            return None
        if self._clock() - found.at > self._ttl_seconds:
            del self._table[user_id]
            return None
        return found


class RedisLastLocationStore:
    """Redis-backed store: one key per user, ``concierge:lastloc:{user_id}``, a small JSON object.

    ``EXPIRE`` is set on every write, so the TTL slides with use. The value holds coordinates —
    personal data — so it is never logged and lives only as long as the TTL.
    """

    def __init__(
        self, redis_client: Any, ttl_seconds: int, clock: Callable[[], float] = time.time
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0 — a location must not be retained forever")
        self._redis = redis_client
        self._ttl_seconds = ttl_seconds
        self._clock = clock

    @staticmethod
    def _key(user_id: str) -> str:
        return f"concierge:lastloc:{user_id}"

    async def remember(
        self, user_id: str, position: tuple[float, float], accuracy_m: float | None
    ) -> None:
        lat, lng = position
        payload = json.dumps(
            {"lat": lat, "lng": lng, "accuracy_m": accuracy_m, "at": self._clock()}
        )
        await self._redis.set(self._key(user_id), payload, ex=self._ttl_seconds)

    async def recall(self, user_id: str) -> LastLocation | None:
        raw = await self._redis.get(self._key(user_id))
        if raw is None:
            return None
        try:
            data = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
            accuracy = data.get("accuracy_m")
            return LastLocation(
                float(data["lat"]),
                float(data["lng"]),
                float(accuracy) if accuracy is not None else None,
                float(data["at"]),
            )
        except (ValueError, TypeError, KeyError, AttributeError):
            # A value that does not parse is no location, never an error: the caller is asked.
            return None


_default_store: LastLocationStore | None = None


def get_last_location_store() -> LastLocationStore:
    """The process-wide store, built once — Redis when ``redis_url`` is set, in-process otherwise.

    Cached for the same reason ``get_handle_store`` is: a fresh in-memory store per call would
    forget every position it was just given, and a Redis client per call would be rebuilt per turn.
    """
    global _default_store
    if _default_store is not None:
        return _default_store

    from concierge.config import get_settings

    settings = get_settings()
    if not settings.redis_url:
        _default_store = InMemoryLastLocationStore(settings.last_location_ttl_seconds)
        return _default_store

    import redis.asyncio as redis_asyncio

    client = redis_asyncio.from_url(settings.redis_url)
    _default_store = RedisLastLocationStore(client, settings.last_location_ttl_seconds)
    return _default_store


def reset_last_location_store(store: LastLocationStore | None = None) -> None:
    """Replace (or clear) the process-wide store. For tests: it is module state."""
    global _default_store
    _default_store = store
