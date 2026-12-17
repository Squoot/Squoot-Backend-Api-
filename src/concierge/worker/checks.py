"""Pre-checks for a routine job: cheap, ordered, and before any model call (FR-021, FR-022, FR-032).

``PreChecks.run(job)`` returns ``Go`` (the job may run the brain) or ``Skip(reason)``. In order:

1. **worker disabled** — the kill switch (``worker_enabled``), read on every job (FR-033);
2. **in progress / already done** — the job's claim on ``concierge:job:{job_id}`` (below). The
   same job delivered twice, even concurrently, gets exactly one ``Go`` (FR-022);
3. **not opted in** — the user's ``concierge_suggestions`` preference, read per job and never
   cached (A6, FR-032: turning suggestions off stops the next job);
4. **quiet hours** — the user's local time inside ``routine_quiet_start``–``routine_quiet_end``.
   A user whose time zone cannot be read is treated as inside them: no push at an unknown hour;
5. **frequency cap** — suggestions already sent this local day / ISO week at or over the caps;
6. **trigger stale** — the trigger no longer applies (e.g. the slot was rebooked).

**The claim** keeps FR-022 (at most once) without breaking FR-023 (bounded retries):

- ``run`` claims the key as *running*, atomically (``SET NX``), for ``routine_claim_ttl_seconds``
  (240 s): longer than the 60 s function timeout, so a duplicate that arrives during a live run
  skips as ``IN_PROGRESS``; shorter than the 360 s SQS visibility timeout minus that 60 s, so a
  run killed holding it (the claim is taken up to one function timeout after the message was
  received) has let go before SQS shows the message again. The handler does not acknowledge an
  ``IN_PROGRESS`` skip: it reports the record failed, so SQS redelivers it later, by when the
  claim has lapsed or the job is done (FR-023);
- the handler, after the run: ``mark_done(go)`` on success, which keeps the key as *done* for
  7 days, so a later duplicate skips as ``ALREADY_DONE``; ``release(go)`` on failure, which frees
  it for the SQS retry. ``async with checks.claimed(go):`` does both. Release only deletes this
  run's own claim (a token in the value), never a later run's or a *done* key;
- a skip decided after the claim marks the job done: a skip is an outcome, not a failure;
- a dependency that fails during the checks (Redis, a Go read) releases the claim and raises, so
  the retry runs the checks again.

Every store is injected. ``InMemory*`` fakes serve tests and local runs; ``Redis*`` back them in a
deployment. Nothing here keeps per-user state outside a store keyed by user with an expiry (INV-004).
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from datetime import time as wall_time
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from concierge.config import DEFAULT_ROUTINE_CLAIM_TTL_SECONDS

if TYPE_CHECKING:
    from concierge.config import Settings
    from concierge.worker.jobs import Job

logger = logging.getLogger(__name__)

# How long a finished job id is remembered (references.md § "How one job runs" step 4).
JOB_DONE_TTL_SECONDS = 7 * 24 * 3600
# How long a running claim lives: past the function timeout, and lapsed before SQS redelivers a
# run that died holding it (config: ``DEFAULT_ROUTINE_CLAIM_TTL_SECONDS``, which says why).
# ``Settings.routine_claim_ttl_seconds`` overrides it.
JOB_RUNNING_TTL_SECONDS = DEFAULT_ROUTINE_CLAIM_TTL_SECONDS
_RUNNING = "running:"
_DONE = "done"
# Counter lifetimes: a day key outlives its local day, a week key its ISO week, by a margin.
_DAY_COUNTER_TTL_SECONDS = 2 * 24 * 3600
_WEEK_COUNTER_TTL_SECONDS = 8 * 24 * 3600


class SkipReason(StrEnum):
    """Why a job did not run the brain (FR-021). Recorded with the job (FR-034)."""

    WORKER_DISABLED = "worker_disabled"
    IN_PROGRESS = "in_progress"
    ALREADY_DONE = "already_done"
    NOT_OPTED_IN = "not_opted_in"
    QUIET_HOURS = "quiet_hours"
    FREQUENCY_CAP = "frequency_cap"
    TRIGGER_STALE = "trigger_stale"


@dataclass(frozen=True)
class Go:
    """Every check passed and this delivery holds the job's running claim. Hand it back to
    ``PreChecks.mark_done`` after the run, or ``PreChecks.release`` when the run failed."""

    job_id: str
    claim_key: str
    token: str


@dataclass(frozen=True)
class Skip:
    reason: SkipReason


CheckResult = Go | Skip


# --- injected seams -------------------------------------------------------------------------


class ClaimStore(Protocol):
    """Job claims with expiry: Redis ``SET NX EX`` / ``SET EX`` / compare-and-delete."""

    async def claim(self, key: str, value: str, ttl_seconds: int) -> str | None:
        """Set ``key`` to ``value`` only if absent, atomically. ``None`` when this caller set it,
        else the value already held."""
        ...

    async def put(self, key: str, value: str, ttl_seconds: int) -> None:
        """Set ``key`` to ``value``, replacing what is there."""
        ...

    async def delete_if(self, key: str, value: str) -> bool:
        """Delete ``key`` only while it still holds ``value``, atomically."""
        ...


class CounterStore(Protocol):
    """Per-key counters with expiry: Redis ``GET`` / ``INCR`` + ``EXPIRE``."""

    async def get(self, key: str) -> int:
        """The current count, 0 when absent."""
        ...

    async def incr(self, key: str, ttl_seconds: int) -> int:
        """Add one and return the new count; the key lives ``ttl_seconds`` from its first count."""
        ...

    async def decr(self, key: str) -> int:
        """Take one back (never below 0) and return the new count: undoes a reservation."""
        ...


class PreferencesReader(Protocol):
    """The user's suggestion opt-in, owned by Go (A6). The real endpoint comes with T5.x."""

    async def suggestions_opted_in(self, user_id: str) -> bool: ...


class TimezoneSource(Protocol):
    """The user's IANA time zone from Go, or ``None`` when not known."""

    async def timezone_of(self, user_id: str) -> str | None: ...


# ``True`` while the job's trigger still applies (e.g. the freed slot is still free).
TriggerPredicate = Callable[["Job"], Awaitable[bool]]


async def always_valid(job: Job) -> bool:
    """A trigger predicate that never finds a job stale. For tests and until routines land."""
    return True


# --- quiet hours ----------------------------------------------------------------------------


@dataclass(frozen=True)
class QuietHours:
    """A daily window in the user's own clock. ``start > end`` spans midnight; ``start == end``
    is no window at all."""

    start: wall_time
    end: wall_time

    @classmethod
    def parse(cls, start: str, end: str) -> QuietHours:
        """From ``HH:MM`` strings (``Settings`` has already coerced malformed ones away)."""
        return cls(_wall(start), _wall(end))

    def contains(self, local: wall_time) -> bool:
        moment = local.replace(second=0, microsecond=0, tzinfo=None)
        if self.start == self.end:
            return False
        if self.start < self.end:
            return self.start <= moment < self.end
        return moment >= self.start or moment < self.end

    def end_after(self, local: datetime) -> datetime:
        """``local`` (aware, in the user's zone) when it is outside the window, else the moment
        the window ends: no wake-up lands inside quiet hours (A3)."""
        if not self.contains(local.time()):
            return local
        end = local.replace(hour=self.end.hour, minute=self.end.minute, second=0, microsecond=0)
        return end if end > local else end + timedelta(days=1)


def _wall(text: str) -> wall_time:
    hours, minutes = text.split(":")
    return wall_time(int(hours), int(minutes))


def _zone(name: str | None) -> ZoneInfo | None:
    if not name:
        return None
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return None


# --- frequency cap --------------------------------------------------------------------------


def cap_keys(user_id: str, local: datetime) -> tuple[str, str]:
    """``(day key, week key)`` for ``user_id`` at the user-local moment ``local``."""
    year, week, _ = local.isocalendar()
    return (
        f"concierge:sugg:{user_id}:d:{local.date().isoformat()}",
        f"concierge:sugg:{user_id}:w:{year}-W{week:02d}",
    )


async def record_suggestion(counters: CounterStore, user_id: str, local: datetime) -> None:
    """Count one suggestion sent to ``user_id`` against both caps. Called when a push goes out."""
    day_key, week_key = cap_keys(user_id, local)
    await counters.incr(day_key, _DAY_COUNTER_TTL_SECONDS)
    await counters.incr(week_key, _WEEK_COUNTER_TTL_SECONDS)


async def reserve_suggestion(
    counters: CounterStore, user_id: str, local: datetime, daily_cap: int, weekly_cap: int
) -> bool:
    """Count one suggestion against both caps only if it fits under them (T2.16).

    Increment first, then check, then roll back: each ``incr`` is atomic in the store, so of two
    jobs for one user racing for the last place, exactly one sees a count within the cap. The
    loser takes its counts back and sends nothing. ``False`` means the cap is reached."""
    day_key, week_key = cap_keys(user_id, local)
    day = await counters.incr(day_key, _DAY_COUNTER_TTL_SECONDS)
    week = await counters.incr(week_key, _WEEK_COUNTER_TTL_SECONDS)
    if day > daily_cap or week > weekly_cap:
        await counters.decr(day_key)
        await counters.decr(week_key)
        return False
    return True


async def release_suggestion(counters: CounterStore, user_id: str, local: datetime) -> None:
    """Give back a reservation whose push did not go out."""
    day_key, week_key = cap_keys(user_id, local)
    await counters.decr(day_key)
    await counters.decr(week_key)


def job_claim_key(job_id: str) -> str:
    return f"concierge:job:{job_id}"


# --- the checks -----------------------------------------------------------------------------


@dataclass
class PreChecks:
    """The ordered pre-checks over injected seams. Holds shared clients only, nothing per user."""

    worker_enabled: Callable[[], bool]
    claims: ClaimStore
    preferences: PreferencesReader
    timezones: TimezoneSource
    counters: CounterStore
    trigger_valid: TriggerPredicate
    quiet_hours: QuietHours
    daily_cap: int
    weekly_cap: int
    clock: Callable[[], datetime] = field(default=lambda: datetime.now(UTC))
    running_ttl_seconds: int = JOB_RUNNING_TTL_SECONDS
    done_ttl_seconds: int = JOB_DONE_TTL_SECONDS

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        claims: ClaimStore,
        preferences: PreferencesReader,
        timezones: TimezoneSource,
        counters: CounterStore,
        trigger_valid: TriggerPredicate = always_valid,
        clock: Callable[[], datetime] | None = None,
    ) -> PreChecks:
        """Caps and quiet hours from ``settings``. The kill switch reads the live settings on
        every job (``get_settings``), not the instance passed here."""
        from concierge.config import get_settings

        return cls(
            worker_enabled=lambda: get_settings().worker_enabled,
            claims=claims,
            preferences=preferences,
            timezones=timezones,
            counters=counters,
            trigger_valid=trigger_valid,
            quiet_hours=QuietHours.parse(settings.routine_quiet_start, settings.routine_quiet_end),
            daily_cap=settings.routine_daily_cap,
            weekly_cap=settings.routine_weekly_cap,
            clock=clock or (lambda: datetime.now(UTC)),
            running_ttl_seconds=settings.routine_claim_ttl_seconds,
        )

    async def run(self, job: Job) -> CheckResult:
        """``Go`` or the first ``Skip`` in order. No model is called here or before here."""
        if not self.worker_enabled():
            return self._skip(job, SkipReason.WORKER_DISABLED)
        go = Go(job.job_id, job_claim_key(job.job_id), uuid.uuid4().hex)
        held = await self.claims.claim(go.claim_key, _RUNNING + go.token, self.running_ttl_seconds)
        if held is not None:
            done = held == _DONE
            return self._skip(job, SkipReason.ALREADY_DONE if done else SkipReason.IN_PROGRESS)
        try:
            reason = await self._after_claim(job)
        except BaseException:
            await self.release(go)
            raise
        if reason is not None:
            await self.mark_done(go)
            return self._skip(job, reason)
        logger.info("worker: pre-checks passed job_id=%s", job.job_id)
        return go

    async def mark_done(self, go: Go) -> None:
        """The run finished (with or without a suggestion): duplicates skip as ``ALREADY_DONE``
        for ``done_ttl_seconds``."""
        await self.claims.put(go.claim_key, _DONE, self.done_ttl_seconds)

    async def release(self, go: Go) -> None:
        """The run failed: free this run's claim so the SQS retry can take it. A key that is no
        longer this run's (lapsed and re-claimed, or done) is left alone."""
        await self.claims.delete_if(go.claim_key, _RUNNING + go.token)

    @asynccontextmanager
    async def claimed(self, go: Go) -> AsyncIterator[Go]:
        """``mark_done`` when the block completes, ``release`` (then re-raise) when it raises."""
        try:
            yield go
        except BaseException:
            await self.release(go)
            raise
        await self.mark_done(go)

    async def _after_claim(self, job: Job) -> SkipReason | None:
        if not await self.preferences.suggestions_opted_in(job.user_id):
            return SkipReason.NOT_OPTED_IN
        zone = _zone(await self.timezones.timezone_of(job.user_id))
        if zone is None:
            logger.info("worker: no readable time zone job_id=%s, treated as quiet", job.job_id)
            return SkipReason.QUIET_HOURS
        local = self.clock().astimezone(zone)
        if self.quiet_hours.contains(local.time()):
            return SkipReason.QUIET_HOURS
        day_key, week_key = cap_keys(job.user_id, local)
        if (
            await self.counters.get(day_key) >= self.daily_cap
            or await self.counters.get(week_key) >= self.weekly_cap
        ):
            return SkipReason.FREQUENCY_CAP
        if not await self.trigger_valid(job):
            return SkipReason.TRIGGER_STALE
        return None

    @staticmethod
    def _skip(job: Job, reason: SkipReason) -> Skip:
        logger.info(
            "worker: job skipped reason=%s job_id=%s routine=%s trigger=%s",
            reason.value,
            job.job_id,
            job.routine.value,
            job.trigger.value,
        )
        return Skip(reason)


# --- in-memory fakes ------------------------------------------------------------------------


class InMemoryClaimStore:
    """Process-local claims with expiry. Each check-and-set holds no ``await``, so it is atomic on
    one event loop, as ``SET NX`` and a compare-and-delete script are on Redis."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._entries: dict[str, tuple[str, float]] = {}

    def _live(self, key: str) -> str | None:
        entry = self._entries.get(key)
        if entry is None or entry[1] <= self._clock():
            return None
        return entry[0]

    async def claim(self, key: str, value: str, ttl_seconds: int) -> str | None:
        # Yield first, so concurrent callers really interleave before the atomic step.
        await asyncio.sleep(0)
        held = self._live(key)
        if held is not None:
            return held
        self._entries[key] = (value, self._clock() + ttl_seconds)
        return None

    async def put(self, key: str, value: str, ttl_seconds: int) -> None:
        self._entries[key] = (value, self._clock() + ttl_seconds)

    async def delete_if(self, key: str, value: str) -> bool:
        if self._live(key) != value:
            return False
        del self._entries[key]
        return True


class InMemoryCounterStore:
    """Process-local counters with expiry."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._counts: dict[str, tuple[int, float]] = {}

    async def get(self, key: str) -> int:
        entry = self._counts.get(key)
        if entry is None or entry[1] <= self._clock():
            return 0
        return entry[0]

    async def incr(self, key: str, ttl_seconds: int) -> int:
        now = self._clock()
        entry = self._counts.get(key)
        if entry is None or entry[1] <= now:
            entry = (0, now + ttl_seconds)
        count = entry[0] + 1
        self._counts[key] = (count, entry[1])
        return count

    async def decr(self, key: str) -> int:
        entry = self._counts.get(key)
        if entry is None or entry[1] <= self._clock():
            return 0
        count = max(entry[0] - 1, 0)
        self._counts[key] = (count, entry[1])
        return count


class StubPreferences:
    """Opt-in for exactly the users named. Everyone else is out: opt-in is never assumed."""

    def __init__(self, opted_in: set[str] | frozenset[str] = frozenset()) -> None:
        self._opted_in = frozenset(opted_in)

    async def suggestions_opted_in(self, user_id: str) -> bool:
        return user_id in self._opted_in


class StubTimezones:
    """A fixed zone per user, with an optional default for the rest."""

    def __init__(self, zones: dict[str, str] | None = None, default: str | None = None) -> None:
        self._zones = dict(zones or {})
        self._default = default

    async def timezone_of(self, user_id: str) -> str | None:
        return self._zones.get(user_id, self._default)


# --- Redis --------------------------------------------------------------------------------


# Take one back in one step, never below 0 and never creating a key that has lapsed.
_DECR_IF_POSITIVE_SCRIPT = (
    "local v = tonumber(redis.call('get', KEYS[1]) or '0') "
    "if v > 0 then return redis.call('decr', KEYS[1]) else return 0 end"
)

# Compare-and-delete in one step: delete KEYS[1] only while it holds ARGV[1].
_DELETE_IF_SCRIPT = (
    "if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('del', KEYS[1]) "
    "else return 0 end"
)


def _text(raw: Any) -> str:
    return raw.decode() if isinstance(raw, bytes) else str(raw)


class RedisClaimStore:
    """Job claims on Redis, atomic across every worker instance: ``SET NX EX`` to claim, ``SET EX``
    to mark done, a compare-and-delete script to release."""

    def __init__(self, redis_client: Any) -> None:
        self._redis = redis_client

    async def claim(self, key: str, value: str, ttl_seconds: int) -> str | None:
        for _ in range(2):
            if await self._redis.set(key, value, nx=True, ex=ttl_seconds):
                return None
            held = await self._redis.get(key)
            if held is not None:
                return _text(held)
            # It lapsed between the two calls: try once more.
        # Still contended: read as in progress, the side that never runs a job twice.
        return _RUNNING

    async def put(self, key: str, value: str, ttl_seconds: int) -> None:
        await self._redis.set(key, value, ex=ttl_seconds)

    async def delete_if(self, key: str, value: str) -> bool:
        return bool(await self._redis.eval(_DELETE_IF_SCRIPT, 1, key, value))


class RedisCounterStore:
    """``INCR`` then ``EXPIRE`` in one transaction. Each count renews the expiry; the keys name
    one day or one week, so they still lapse soon after it ends."""

    def __init__(self, redis_client: Any) -> None:
        self._redis = redis_client

    async def get(self, key: str) -> int:
        raw = await self._redis.get(key)
        # A value that is not a count raises: the job is retried rather than run uncapped.
        return 0 if raw is None else int(raw)

    async def incr(self, key: str, ttl_seconds: int) -> int:
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.incr(key)
            pipe.expire(key, ttl_seconds)
            count, _ = await pipe.execute()
        return int(count)

    async def decr(self, key: str) -> int:
        return int(await self._redis.eval(_DECR_IF_POSITIVE_SCRIPT, 1, key))


def redis_stores(redis_url: str) -> tuple[RedisClaimStore, RedisCounterStore]:
    """Both Redis-backed stores over one client, built once per process (never per job)."""
    import redis.asyncio as redis_asyncio

    client = redis_asyncio.from_url(redis_url)
    return RedisClaimStore(client), RedisCounterStore(client)
