"""Routine pre-checks and Phase 2 settings (concierge-agent-parity FR-021, FR-022, FR-032, A2;
TC-031, TC-032, TC-043)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, time
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from concierge.config import Settings
from concierge.worker.checks import (
    Go,
    InMemoryClaimStore,
    InMemoryCounterStore,
    PreChecks,
    QuietHours,
    RedisClaimStore,
    RedisCounterStore,
    Skip,
    SkipReason,
    StubPreferences,
    StubTimezones,
    always_valid,
    cap_keys,
    job_claim_key,
    record_suggestion,
)
from concierge.worker.jobs import Job, parse_job

USER = "user-1"
ZONE = "Australia/Brisbane"  # UTC+10, no DST
# 12:00 in Brisbane: outside the default 21:00-09:00 quiet hours.
NOON_BNE = datetime(2026, 12, 11, 2, 0, tzinfo=UTC)
# 22:30 in Brisbane: inside them.
LATE_BNE = datetime(2026, 12, 11, 12, 30, tzinfo=UTC)


def _job(job_id: str = "evt-1", user_id: str = USER) -> Job:
    job = parse_job(
        {
            "v": 1,
            "job_id": job_id,
            "user_id": user_id,
            "routine": "rebook_check",
            "trigger": "visit_completed",
            "facts": {"business_id": "biz_salon_1"},
            "emitted_at": "2026-12-11T01:00:00Z",
        }
    )
    assert isinstance(job, Job)
    return job


class _Spy:
    """Counts reads, so a test can show a later check was never reached."""

    def __init__(self, value: Any) -> None:
        self.value = value
        self.calls = 0

    async def __call__(self, *args: Any) -> Any:
        self.calls += 1
        return self.value


def _checks(
    *,
    enabled: bool = True,
    opted_in: bool = True,
    zone: str | None = ZONE,
    now: datetime = NOON_BNE,
    trigger_valid: Any = always_valid,
    claims: InMemoryClaimStore | None = None,
    counters: InMemoryCounterStore | None = None,
    daily_cap: int = 1,
    weekly_cap: int = 3,
) -> PreChecks:
    return PreChecks(
        worker_enabled=lambda: enabled,
        claims=claims or InMemoryClaimStore(),
        preferences=StubPreferences({USER} if opted_in else set()),
        timezones=StubTimezones({USER: zone} if zone else {}),
        counters=counters or InMemoryCounterStore(),
        trigger_valid=trigger_valid,
        quiet_hours=QuietHours.parse("21:00", "09:00"),
        daily_cap=daily_cap,
        weekly_cap=weekly_cap,
        clock=lambda: now,
    )


async def test_all_checks_pass_go() -> None:
    result = await _checks().run(_job())
    assert isinstance(result, Go)
    assert result.job_id == "evt-1"
    assert result.claim_key == job_claim_key("evt-1")


# --- TC-031: each skip reason, before any model call ---------------------------------------


async def _full_counters(day: int, week: int) -> InMemoryCounterStore:
    counters = InMemoryCounterStore()
    day_key, week_key = cap_keys(USER, NOON_BNE.astimezone(ZoneInfo(ZONE)))
    for _ in range(day):
        await counters.incr(day_key, 3600)
    for _ in range(week):
        await counters.incr(week_key, 3600)
    return counters


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"enabled": False}, SkipReason.WORKER_DISABLED),
        ({"opted_in": False}, SkipReason.NOT_OPTED_IN),
        ({"now": LATE_BNE}, SkipReason.QUIET_HOURS),
        ({"zone": None}, SkipReason.QUIET_HOURS),
        ({"zone": "Not/AZone"}, SkipReason.QUIET_HOURS),
        ({"daily_cap": 0}, SkipReason.FREQUENCY_CAP),
        ({"weekly_cap": 0}, SkipReason.FREQUENCY_CAP),
    ],
)
async def test_each_skip_reason(kwargs: dict[str, Any], reason: SkipReason) -> None:
    """TC-031: each failing check names its reason (no model is reachable from here)."""
    assert await _checks(**kwargs).run(_job()) == Skip(reason)


async def test_daily_cap_reached_skips() -> None:
    counters = await _full_counters(day=1, week=1)
    assert await _checks(counters=counters).run(_job()) == Skip(SkipReason.FREQUENCY_CAP)


async def test_weekly_cap_reached_skips() -> None:
    counters = await _full_counters(day=0, week=3)
    assert await _checks(counters=counters).run(_job()) == Skip(SkipReason.FREQUENCY_CAP)


async def test_under_both_caps_goes() -> None:
    counters = await _full_counters(day=0, week=2)
    assert isinstance(await _checks(counters=counters).run(_job()), Go)


async def test_trigger_stale_skips() -> None:
    stale = _Spy(False)
    assert await _checks(trigger_valid=stale).run(_job()) == Skip(SkipReason.TRIGGER_STALE)
    assert stale.calls == 1


# --- the claim: running -> done or released (FR-022 with FR-023) ----------------------------


async def test_duplicate_while_running_skips_in_progress() -> None:
    claims = InMemoryClaimStore()
    assert isinstance(await _checks(claims=claims).run(_job()), Go)
    assert await _checks(claims=claims).run(_job()) == Skip(SkipReason.IN_PROGRESS)


async def test_after_done_a_retry_is_skipped_already_done() -> None:
    claims = InMemoryClaimStore()
    checks = _checks(claims=claims)
    go = await checks.run(_job())
    assert isinstance(go, Go)
    await checks.mark_done(go)
    assert await checks.run(_job()) == Skip(SkipReason.ALREADY_DONE)


async def test_after_release_a_retry_goes() -> None:
    """FR-023: a failed run releases its claim, so the SQS retry runs."""
    claims = InMemoryClaimStore()
    checks = _checks(claims=claims)
    go = await checks.run(_job())
    assert isinstance(go, Go)
    await checks.release(go)
    assert isinstance(await checks.run(_job()), Go)


async def test_claimed_marks_done_on_success_and_releases_on_failure() -> None:
    claims = InMemoryClaimStore()
    checks = _checks(claims=claims)
    go = await checks.run(_job("evt-ok"))
    assert isinstance(go, Go)
    async with checks.claimed(go):
        pass
    assert await checks.run(_job("evt-ok")) == Skip(SkipReason.ALREADY_DONE)

    go = await checks.run(_job("evt-fail"))
    assert isinstance(go, Go)
    with pytest.raises(RuntimeError):
        async with checks.claimed(go):
            raise RuntimeError("model call failed")
    assert isinstance(await checks.run(_job("evt-fail")), Go)


async def test_a_running_claim_lapses_after_its_ttl() -> None:
    """A worker that died mid-run does not block the retry past the visibility timeout."""
    now = [0.0]
    claims = InMemoryClaimStore(clock=lambda: now[0])
    checks = _checks(claims=claims)
    assert checks.running_ttl_seconds == 240
    assert isinstance(await checks.run(_job()), Go)
    now[0] = 239.0
    assert await checks.run(_job()) == Skip(SkipReason.IN_PROGRESS)
    now[0] = 241.0
    assert isinstance(await checks.run(_job()), Go)


async def test_done_is_remembered_for_seven_days() -> None:
    now = [0.0]
    claims = InMemoryClaimStore(clock=lambda: now[0])
    checks = _checks(claims=claims)
    go = await checks.run(_job())
    assert isinstance(go, Go)
    await checks.mark_done(go)
    now[0] = 6 * 24 * 3600.0
    assert await checks.run(_job()) == Skip(SkipReason.ALREADY_DONE)


async def test_a_stale_release_never_frees_a_later_claim() -> None:
    """A run whose claim lapsed and was re-taken cannot release the new run's claim."""
    now = [0.0]
    claims = InMemoryClaimStore(clock=lambda: now[0])
    checks = _checks(claims=claims)
    first = await checks.run(_job())
    now[0] = 400.0
    second = await checks.run(_job())
    assert isinstance(first, Go) and isinstance(second, Go)
    await checks.release(first)
    assert await checks.run(_job()) == Skip(SkipReason.IN_PROGRESS)


async def test_release_after_done_keeps_done() -> None:
    claims = InMemoryClaimStore()
    checks = _checks(claims=claims)
    go = await checks.run(_job())
    assert isinstance(go, Go)
    await checks.mark_done(go)
    await checks.release(go)
    assert await checks.run(_job()) == Skip(SkipReason.ALREADY_DONE)


async def test_a_skip_after_the_claim_marks_the_job_done() -> None:
    """A skip is an outcome: a later duplicate of a skipped job is already done."""
    claims = InMemoryClaimStore()
    assert await _checks(claims=claims, opted_in=False).run(_job()) == Skip(SkipReason.NOT_OPTED_IN)
    assert await _checks(claims=claims).run(_job()) == Skip(SkipReason.ALREADY_DONE)


async def test_kill_switch_stops_before_any_store_is_touched() -> None:
    """Off means nothing at all: no claim taken, no Go read."""
    claims = InMemoryClaimStore()
    trigger = _Spy(True)
    checks = _checks(enabled=False, claims=claims, trigger_valid=trigger)
    assert await checks.run(_job()) == Skip(SkipReason.WORKER_DISABLED)
    assert trigger.calls == 0
    assert await claims.claim(job_claim_key("evt-1"), "x", 60) is None, "no claim was taken"


async def test_an_early_skip_never_reaches_later_checks() -> None:
    """Order is fixed: not opted in stops before quiet hours, caps and the trigger read."""
    trigger = _Spy(True)
    zones = StubTimezones()
    zones.timezone_of = _Spy(ZONE)  # type: ignore[method-assign]
    checks = _checks(opted_in=False, trigger_valid=trigger)
    checks.timezones = zones
    assert await checks.run(_job()) == Skip(SkipReason.NOT_OPTED_IN)
    assert trigger.calls == 0
    assert zones.timezone_of.calls == 0  # type: ignore[attr-defined]


async def test_kill_switch_is_read_on_every_job() -> None:
    """FR-033: flipping the switch takes effect on the next job, with no rebuild."""
    state = {"on": True}
    checks = _checks()
    checks.worker_enabled = lambda: state["on"]
    assert isinstance(await checks.run(_job("evt-a")), Go)
    state["on"] = False
    assert await checks.run(_job("evt-b")) == Skip(SkipReason.WORKER_DISABLED)


# --- TC-043: suggestions turned off -> the next job is skipped ------------------------------


async def test_user_who_turned_suggestions_off_is_skipped_on_the_next_job() -> None:
    """TC-043: opt-in is read per job, never cached: turning it off stops the next one."""

    class _Toggle:
        def __init__(self) -> None:
            self.on = True

        async def suggestions_opted_in(self, user_id: str) -> bool:
            return self.on

    prefs = _Toggle()
    checks = _checks()
    checks.preferences = prefs
    assert isinstance(await checks.run(_job("evt-a")), Go)
    prefs.on = False
    assert await checks.run(_job("evt-b")) == Skip(SkipReason.NOT_OPTED_IN)


# --- TC-032: the same job twice, concurrently -> exactly one Go ------------------------------


async def test_same_job_delivered_twice_concurrently_goes_once() -> None:
    """TC-032: the claim is atomic, so two concurrent deliveries yield one Go and one skip."""
    claims = InMemoryClaimStore()
    checks = _checks(claims=claims)
    results = await asyncio.gather(*(checks.run(_job()) for _ in range(2)))
    assert sum(isinstance(r, Go) for r in results) == 1
    assert Skip(SkipReason.IN_PROGRESS) in results


async def test_many_concurrent_deliveries_go_once() -> None:
    checks = _checks()
    results = await asyncio.gather(*(checks.run(_job()) for _ in range(25)))
    assert sum(isinstance(r, Go) for r in results) == 1


async def test_a_failed_dependency_releases_the_claim_for_the_retry() -> None:
    """FR-023: a Go read that fails raises out and frees the claim, so the retry is not a dup."""

    class _Down:
        async def suggestions_opted_in(self, user_id: str) -> bool:
            raise ConnectionError("go is down")

    claims = InMemoryClaimStore()
    checks = _checks(claims=claims)
    checks.preferences = _Down()
    with pytest.raises(ConnectionError):
        await checks.run(_job())
    checks.preferences = StubPreferences({USER})
    assert isinstance(await checks.run(_job()), Go)


async def test_in_memory_claim_store_semantics() -> None:
    now = [0.0]
    claims = InMemoryClaimStore(clock=lambda: now[0])
    assert await claims.claim("k", "a", 10) is None
    assert await claims.claim("k", "b", 10) == "a"
    assert not await claims.delete_if("k", "b")
    assert await claims.delete_if("k", "a")
    assert await claims.claim("k", "c", 10) is None
    now[0] = 11.0
    assert await claims.claim("k", "d", 10) is None
    await claims.put("k", "done", 100)
    assert await claims.claim("k", "e", 10) == "done"


# --- quiet hours and caps -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("start", "end", "at", "inside"),
    [
        ("21:00", "09:00", "21:00", True),
        ("21:00", "09:00", "23:59", True),
        ("21:00", "09:00", "00:00", True),
        ("21:00", "09:00", "08:59", True),
        ("21:00", "09:00", "09:00", False),
        ("21:00", "09:00", "20:59", False),
        ("13:00", "14:00", "13:30", True),
        ("13:00", "14:00", "14:00", False),
        ("10:00", "10:00", "10:00", False),
    ],
)
def test_quiet_hours(start: str, end: str, at: str, inside: bool) -> None:
    hours, minutes = (int(x) for x in at.split(":"))
    assert QuietHours.parse(start, end).contains(time(hours, minutes)) is inside


async def test_record_suggestion_counts_against_both_caps() -> None:
    counters = InMemoryCounterStore()
    local = NOON_BNE.astimezone(ZoneInfo(ZONE))
    await record_suggestion(counters, USER, local)
    day_key, week_key = cap_keys(USER, local)
    assert await counters.get(day_key) == 1
    assert await counters.get(week_key) == 1
    assert await _checks(counters=counters).run(_job()) == Skip(SkipReason.FREQUENCY_CAP)


def test_cap_keys_use_the_users_local_day() -> None:
    """23:30 UTC on the 10th is the 11th in Brisbane."""
    local = datetime(2026, 12, 10, 23, 30, tzinfo=UTC).astimezone(ZoneInfo(ZONE))
    day_key, week_key = cap_keys(USER, local)
    assert day_key.endswith(":d:2026-12-11")
    assert week_key.endswith(":w:2026-W50")


# --- Redis stores, over a minimal fake client ------------------------------------------------


class _FakeRedis:
    def __init__(self) -> None:
        self.data: dict[str, Any] = {}
        self.ttl: dict[str, int] = {}

    async def set(
        self, key: str, value: str, nx: bool = False, ex: int | None = None
    ) -> bool | None:
        if nx and key in self.data:
            return None
        self.data[key] = value
        if ex is not None:
            self.ttl[key] = ex
        return True

    async def delete(self, key: str) -> int:
        return 1 if self.data.pop(key, None) is not None else 0

    async def eval(self, script: str, numkeys: int, key: str, value: str) -> int:
        # The one script the claim store sends: compare-and-delete.
        assert "redis.call('del'" in script and numkeys == 1
        if self.data.get(key) == value:
            del self.data[key]
            return 1
        return 0

    async def get(self, key: str) -> Any:
        return self.data.get(key)

    def pipeline(self, transaction: bool = True) -> _FakePipe:
        return _FakePipe(self)


class _FakePipe:
    def __init__(self, redis: _FakeRedis) -> None:
        self._redis = redis
        self._ops: list[tuple[str, tuple[Any, ...]]] = []

    async def __aenter__(self) -> _FakePipe:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        return None

    def incr(self, key: str) -> None:
        self._ops.append(("incr", (key,)))

    def expire(self, key: str, ttl: int) -> None:
        self._ops.append(("expire", (key, ttl)))

    async def execute(self) -> list[Any]:
        out: list[Any] = []
        for op, args in self._ops:
            if op == "incr":
                value = int(self._redis.data.get(args[0], 0)) + 1
                self._redis.data[args[0]] = str(value).encode()
                out.append(value)
            else:
                self._redis.ttl[args[0]] = args[1]
                out.append(True)
        return out


async def test_redis_claim_store_claims_marks_done_and_releases() -> None:
    redis = _FakeRedis()
    store = RedisClaimStore(redis)
    key = "concierge:job:evt-1"
    assert await store.claim(key, "running:t1", 360) is None
    assert redis.ttl[key] == 360
    assert await store.claim(key, "running:t2", 360) == "running:t1"
    assert not await store.delete_if(key, "running:t2")
    assert await store.delete_if(key, "running:t1")
    assert await store.claim(key, "running:t3", 360) is None
    await store.put(key, "done", 604800)
    assert redis.ttl[key] == 604800
    redis.data[key] = b"done"  # a real client answers bytes
    assert await store.claim(key, "running:t4", 360) == "done"


async def test_prechecks_over_the_redis_store() -> None:
    """The whole lifecycle through the Redis-backed store: in progress, released, done."""
    checks = _checks()
    checks.claims = RedisClaimStore(_FakeRedis())
    go = await checks.run(_job())
    assert isinstance(go, Go)
    assert await checks.run(_job()) == Skip(SkipReason.IN_PROGRESS)
    await checks.release(go)
    go = await checks.run(_job())
    assert isinstance(go, Go)
    await checks.mark_done(go)
    assert await checks.run(_job()) == Skip(SkipReason.ALREADY_DONE)


async def test_redis_counter_store_counts_with_expiry() -> None:
    redis = _FakeRedis()
    store = RedisCounterStore(redis)
    assert await store.get("c") == 0
    assert await store.incr("c", 100) == 1
    assert await store.incr("c", 100) == 2
    assert await store.get("c") == 2
    assert redis.ttl["c"] == 100


# --- T2.11: settings, fail-safe -----------------------------------------------------------


def test_phase2_settings_defaults() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.worker_enabled is False
    assert settings.routine_daily_cap == 1
    assert settings.routine_weekly_cap == 3
    assert settings.routine_quiet_start == "21:00"
    assert settings.routine_quiet_end == "09:00"
    assert settings.routine_claim_ttl_seconds == 240
    assert settings.routine_brain_timeout_seconds == 40.0


# The Lambda bounds the claim must fit (references.md "Lambda configuration"; companions/iac.md).
SQS_VISIBILITY_SECONDS = 360
FUNCTION_TIMEOUT_SECONDS = 60


def test_the_claim_and_the_brain_fit_inside_the_function_and_the_visibility_timeout() -> None:
    """A1: a running claim outlives the run (no concurrent duplicate) and lapses before SQS
    redelivers a crashed run's message; the brain is cut off well before Lambda kills the run."""
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    ttl = settings.routine_claim_ttl_seconds
    assert FUNCTION_TIMEOUT_SECONDS < ttl < SQS_VISIBILITY_SECONDS - FUNCTION_TIMEOUT_SECONDS
    assert settings.routine_brain_timeout_seconds <= FUNCTION_TIMEOUT_SECONDS - 15


async def test_a_run_killed_at_the_function_timeout_is_run_again_by_the_sqs_redelivery() -> None:
    """A1 / FR-023: the run takes its claim as late as a cold start allows, then Lambda kills it
    at the function timeout with the claim held. SQS shows the message again one visibility
    timeout after it was received: that delivery must run the job, not skip it in progress."""
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    clock = [0.0]
    checks = PreChecks.from_settings(
        settings,
        claims=InMemoryClaimStore(clock=lambda: clock[0]),
        preferences=StubPreferences({USER}),
        timezones=StubTimezones({USER: ZONE}),
        counters=InMemoryCounterStore(),
        clock=lambda: NOON_BNE,
    )
    checks.worker_enabled = lambda: True
    clock[0] = FUNCTION_TIMEOUT_SECONDS  # received at 0, claimed after a slow cold start
    assert isinstance(await checks.run(_job("evt-crash")), Go)
    # Killed: no release, no done. A concurrent duplicate meanwhile still skips.
    clock[0] = FUNCTION_TIMEOUT_SECONDS + 1
    assert await checks.run(_job("evt-crash")) == Skip(SkipReason.IN_PROGRESS)
    clock[0] = SQS_VISIBILITY_SECONDS  # the redelivery
    assert isinstance(await checks.run(_job("evt-crash")), Go)


def test_phase2_settings_read_their_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONCIERGE_WORKER_ENABLED", "true")
    monkeypatch.setenv("CONCIERGE_ROUTINE_DAILY_CAP", "2")
    monkeypatch.setenv("CONCIERGE_ROUTINE_WEEKLY_CAP", "5")
    monkeypatch.setenv("CONCIERGE_ROUTINE_QUIET_START", "22:15")
    monkeypatch.setenv("CONCIERGE_ROUTINE_QUIET_END", "07:45")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.worker_enabled is True
    assert (settings.routine_daily_cap, settings.routine_weekly_cap) == (2, 5)
    assert (settings.routine_quiet_start, settings.routine_quiet_end) == ("22:15", "07:45")


@pytest.mark.parametrize(
    ("name", "raw", "field", "expected"),
    [
        ("CONCIERGE_WORKER_ENABLED", "maybe", "worker_enabled", False),
        ("CONCIERGE_WORKER_ENABLED", "", "worker_enabled", False),
        ("CONCIERGE_ROUTINE_DAILY_CAP", "lots", "routine_daily_cap", 1),
        ("CONCIERGE_ROUTINE_DAILY_CAP", "-4", "routine_daily_cap", 1),
        ("CONCIERGE_ROUTINE_DAILY_CAP", "0", "routine_daily_cap", 0),
        ("CONCIERGE_ROUTINE_WEEKLY_CAP", "3.5", "routine_weekly_cap", 3),
        ("CONCIERGE_ROUTINE_QUIET_START", "9pm", "routine_quiet_start", "21:00"),
        ("CONCIERGE_ROUTINE_QUIET_START", "24:00", "routine_quiet_start", "21:00"),
        ("CONCIERGE_ROUTINE_QUIET_END", "9:00", "routine_quiet_end", "09:00"),
        ("CONCIERGE_ROUTINE_QUIET_END", "", "routine_quiet_end", "09:00"),
        ("CONCIERGE_ROUTINE_CLAIM_TTL_SECONDS", "0", "routine_claim_ttl_seconds", 240),
        ("CONCIERGE_ROUTINE_CLAIM_TTL_SECONDS", "soon", "routine_claim_ttl_seconds", 240),
        ("CONCIERGE_ROUTINE_CLAIM_TTL_SECONDS", "200", "routine_claim_ttl_seconds", 200),
        # Not past the function timeout, or not lapsed before the redelivery: the default.
        ("CONCIERGE_ROUTINE_CLAIM_TTL_SECONDS", "60", "routine_claim_ttl_seconds", 240),
        ("CONCIERGE_ROUTINE_CLAIM_TTL_SECONDS", "360", "routine_claim_ttl_seconds", 240),
        ("CONCIERGE_ROUTINE_CLAIM_TTL_SECONDS", "900", "routine_claim_ttl_seconds", 240),
        ("CONCIERGE_ROUTINE_BRAIN_TIMEOUT_SECONDS", "25", "routine_brain_timeout_seconds", 25.0),
        ("CONCIERGE_ROUTINE_BRAIN_TIMEOUT_SECONDS", "slow", "routine_brain_timeout_seconds", 40.0),
        ("CONCIERGE_ROUTINE_BRAIN_TIMEOUT_SECONDS", "0", "routine_brain_timeout_seconds", 40.0),
        ("CONCIERGE_ROUTINE_BRAIN_TIMEOUT_SECONDS", "120", "routine_brain_timeout_seconds", 40.0),
    ],
)
def test_malformed_phase2_settings_fall_back_never_crash(
    monkeypatch: pytest.MonkeyPatch, name: str, raw: str, field: str, expected: Any
) -> None:
    """Safety-relevant coercions never raise: a malformed value reads as the protective default."""
    monkeypatch.setenv(name, raw)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert getattr(settings, field) == expected


def test_prechecks_from_settings_uses_caps_and_quiet_hours(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONCIERGE_ROUTINE_DAILY_CAP", "2")
    monkeypatch.setenv("CONCIERGE_ROUTINE_QUIET_START", "22:00")
    monkeypatch.setenv("CONCIERGE_ROUTINE_QUIET_END", "06:00")
    monkeypatch.setenv("CONCIERGE_ROUTINE_CLAIM_TTL_SECONDS", "280")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    checks = PreChecks.from_settings(
        settings,
        claims=InMemoryClaimStore(),
        preferences=StubPreferences(),
        timezones=StubTimezones(),
        counters=InMemoryCounterStore(),
    )
    assert checks.daily_cap == 2
    assert checks.weekly_cap == 3
    assert checks.quiet_hours == QuietHours.parse("22:00", "06:00")
    assert checks.running_ttl_seconds == 280
