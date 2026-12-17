"""Per-principal rate limiting for the turn endpoint (F1).

Neither FastAPI app had any middleware at all, which on a service whose main cost centre is a
frontier model means one authenticated caller could drive unbounded Bedrock spend — a cost-DoS, not
just a throughput problem. The Go backend has a ``ratelimit`` package; the concierge had nothing.

A token bucket rather than a fixed window: a booking conversation is bursty (three quick turns while
the user narrows a slot, then nothing for a minute), and a fixed window either refuses that burst or
has to be set so loose it stops bounding anything. The bucket absorbs the burst and still holds the
long-run average.

**Scope: one process.** State is in-memory, so the effective cluster limit is this limit times the
task count. That is deliberate for now — it keeps the check off the Redis round trip in the hot path
of a latency-critical service, and this is defence in depth rather than the only limiter: ADR-0013
puts squoot_be in front as the single public door, where a shared limiter belongs. The
:class:`RateLimiter` protocol is the seam a Redis-backed implementation drops into when a global
limit is actually needed.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from concierge.config import get_settings

__all__ = [
    "RateLimitDecision",
    "RateLimiter",
    "TokenBucketLimiter",
    "build_chat_limiter",
]

ClockFn = Callable[[], float]

_IDLE_PRUNE_THRESHOLD = 10_000
"""Bucket count above which fully-refilled (idle) entries are dropped.

The map is keyed by verified user id, so it grows with the user base rather than with anything an
attacker picks — but "grows with the user base and never shrinks" is still a leak in a long-running
process. A full bucket carries no information (a new one is identical), so dropping it is free.
"""


@dataclass(frozen=True)
class RateLimitDecision:
    """Whether the call may proceed, and how long to wait if not."""

    allowed: bool
    retry_after_seconds: float = 0.0


class RateLimiter(Protocol):
    """The seam between "a caller made a request" and "the caller may make it".

    Same shape as the other seams in this service (``BookingBackend``, ``TokenVerifier``): one
    real implementation today, and a swap point for a shared/Redis-backed one that needs no caller
    change.
    """

    def check(self, key: str) -> RateLimitDecision:
        """Consume one unit of ``key``'s allowance, or report how long until one is free."""
        ...


@dataclass
class _Bucket:
    tokens: float
    updated_at: float


class TokenBucketLimiter:
    """An in-process token bucket per key.

    ``rate_per_minute`` is the sustained rate; ``burst`` is the depth, i.e. how many requests may
    arrive back-to-back after an idle period. A ``rate_per_minute`` of 0 disables the limiter
    entirely, so a deployment can turn it off without removing the wiring.
    """

    def __init__(
        self,
        *,
        rate_per_minute: float,
        burst: int,
        clock: ClockFn = time.monotonic,
    ) -> None:
        if burst < 1 and rate_per_minute > 0:
            raise ValueError("burst must be at least 1, or the limiter refuses every request")
        self._rate_per_second = rate_per_minute / 60.0
        self._burst = float(burst)
        self._clock = clock
        self._buckets: dict[str, _Bucket] = {}

    @property
    def enabled(self) -> bool:
        return self._rate_per_second > 0

    def check(self, key: str) -> RateLimitDecision:
        if not self.enabled:
            return RateLimitDecision(allowed=True)

        now = self._clock()
        bucket = self._buckets.get(key)
        if bucket is None:
            self._prune_if_crowded()
            # A first-time caller starts full, so the limiter never penalises an arrival it has
            # never seen — the burst depth is an allowance, not something to be earned first.
            bucket = _Bucket(tokens=self._burst, updated_at=now)
            self._buckets[key] = bucket

        elapsed = max(0.0, now - bucket.updated_at)
        bucket.tokens = min(self._burst, bucket.tokens + elapsed * self._rate_per_second)
        bucket.updated_at = now

        if bucket.tokens >= 1.0:
            bucket.tokens -= 1.0
            return RateLimitDecision(allowed=True)

        # Deliberately does NOT consume on refusal: charging for a rejected call would let a client
        # that ignores 429s hold its own bucket permanently empty and never recover.
        needed = 1.0 - bucket.tokens
        return RateLimitDecision(allowed=False, retry_after_seconds=needed / self._rate_per_second)

    def _prune_if_crowded(self) -> None:
        """Drop idle buckets once the map gets large. Only full ones — those carry no state."""
        if len(self._buckets) < _IDLE_PRUNE_THRESHOLD:
            return
        now = self._clock()
        self._buckets = {
            key: bucket
            for key, bucket in self._buckets.items()
            if min(self._burst, bucket.tokens + (now - bucket.updated_at) * self._rate_per_second)
            < self._burst
        }


def build_chat_limiter() -> TokenBucketLimiter:
    """The limiter for ``/v1/chat``, built from settings.

    Deliberately not a cached module singleton. It is built once per app in ``create_app`` and kept
    on ``app.state`` alongside the graph and the voice registry, which is this service's existing
    convention for per-process state — and it means two apps in one process (every test module that
    builds its own) get independent buckets rather than silently sharing one.
    """
    settings = get_settings()
    return TokenBucketLimiter(
        rate_per_minute=settings.chat_rate_limit_per_minute,
        burst=settings.chat_rate_limit_burst,
    )
