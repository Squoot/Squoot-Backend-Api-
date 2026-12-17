"""The routine runner (concierge-agent-parity T2.5, T2.16; TC-035, TC-036, TC-045, TC-046,
TC-048, TC-049).

Every test drives ``process`` through the real assembly: pre-checks over in-memory stores, the
routine graph (``build_graph(..., initiator=ROUTINE)``) over a stub-backed history, and a scripted
model that reads its own instruction and the run's tool results. Call counts are asserted, so a
guard that "did not fail" is shown to have been reached.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from concierge import observability
from concierge.suggestions import PUSH_TYPE
from concierge.tools import ROUTINE_TOOLS
from concierge.tools import handles as handles_module
from concierge.tools.handles import InMemoryHandleStore
from concierge.worker.checks import InMemoryClaimStore, SkipReason, cap_keys, job_claim_key
from concierge.worker.jobs import Routine
from concierge.worker.outcome import Result, user_ref
from concierge.worker.push import PushFailed, PushResult, PushStatus, StubSuggestionPusher
from concierge.worker.runner import (
    BACKGROUND_TAG,
    RoutineTokenRefused,
    _suggestion_id,
    background_config,
    process,
)

from ._worker_fixtures import (
    BNE,
    NOW,
    QUICK,
    SHARP,
    Context,
    HistoryBackend,
    RoutineBrain,
    deps,
    first_slot_answer,
    job,
    regular,
    visit,
)

USER = "user-a"


def _pusher(d: Any) -> StubSuggestionPusher:
    assert isinstance(d.pusher, StubSuggestionPusher)
    return d.pusher


# --- TC-035: zero or one suggestion -----------------------------------------------------------


async def test_tc035_a_rebook_run_with_a_free_slot_pushes_exactly_one_suggestion() -> None:
    backend = HistoryBackend({USER: regular()})
    brain = RoutineBrain()
    d = deps(backend, brain, users={USER})

    outcome = await process(job(), d)

    assert outcome.result is Result.PUSHED and outcome.pushed
    assert brain.calls == 2, "one read pass, one answer"
    sent = _pusher(d).sent
    assert len(sent) == 1
    # INV-007: the phone gets the type and the suggestion id, nothing else.
    assert sent[0]["payload"] == {"type": PUSH_TYPE, "suggestion_id": outcome.suggestion_id}
    stored = await d.suggestions.get(outcome.suggestion_id or "")
    assert stored is not None
    assert stored.owner_user_id == USER and stored.routine == "rebook_check"
    option = stored.option
    # The option is the raw ids behind this run's handles, and the slot the tool listed.
    assert (option.business_id, option.location_id) == (SHARP[0], SHARP[1])
    assert option.business_name == SHARP[2] and option.service == "Men's Haircut"
    assert option.start_at.astimezone(BNE).isoformat() == "2026-12-14T09:00:00+10:00"
    assert option.price is not None and float(option.price) == 65.0 and option.currency == "AUD"
    assert option.staff_id is not None and not option.staff_id.startswith("h_")
    assert option.staff_name is None, "a masked name is no person"
    # A4: a rebook suggestion lives 24 hours.
    assert (stored.expires_at - stored.created_at).total_seconds() == 24 * 3600
    assert stored.message == sent[0]["message"]


async def test_tc035_with_nothing_free_there_is_no_suggestion() -> None:
    backend = HistoryBackend({USER: regular()}, no_slots=True)
    brain = RoutineBrain()
    d = deps(backend, brain, users={USER})

    outcome = await process(job(), d)

    assert outcome.result is Result.NO_SUGGESTION and outcome.suggestion_id is None
    assert brain.calls == 2
    assert _pusher(d).sent == []


async def test_a_slot_no_tool_listed_is_never_suggested() -> None:
    def invented(ctx: Context) -> str:
        answer = json.loads(first_slot_answer(ctx))
        answer["suggestion"]["start_at"] = "2026-12-14T08:15:00+10:00"
        answer["suggestion"]["message"] = "Your usual cut is free Monday. Want it?"
        return json.dumps(answer)

    d = deps(HistoryBackend({USER: regular()}), RoutineBrain(answer=invented), users={USER})
    outcome = await process(job(), d)
    assert outcome.result is Result.DROPPED_UNVERIFIED and outcome.notes == ("start_at",)
    assert _pusher(d).sent == []


async def test_a_price_no_pricing_result_gave_is_dropped() -> None:
    def overpriced(ctx: Context) -> str:
        answer = json.loads(first_slot_answer(ctx))
        answer["suggestion"]["price"] = 99
        return json.dumps(answer)

    d = deps(HistoryBackend({USER: regular()}), RoutineBrain(answer=overpriced), users={USER})
    outcome = await process(job(), d)
    assert outcome.result is Result.DROPPED_UNVERIFIED and outcome.notes == ("price",)
    assert _pusher(d).sent == []


@pytest.mark.parametrize(
    "reply",
    [
        "Sharp has Monday at nine. Want it?",
        '{"suggestion": {"message": "hi"}}',
        '{"suggestion": null, "also": 1}',
        "",
    ],
)
async def test_an_answer_that_is_not_the_json_asked_for_is_no_suggestion(reply: str) -> None:
    d = deps(HistoryBackend({USER: regular()}), RoutineBrain(answer=lambda _: reply), users={USER})
    outcome = await process(job(), d)
    assert outcome.result is Result.NO_SUGGESTION and outcome.notes == ("unparseable",)
    assert _pusher(d).sent == []


async def test_one_code_fence_around_the_json_is_read() -> None:
    d = deps(
        HistoryBackend({USER: regular()}),
        RoutineBrain(answer=lambda ctx: f"```json\n{first_slot_answer(ctx)}\n```"),
        users={USER},
    )
    assert (await process(job(), d)).result is Result.PUSHED


# --- TC-036: an unverified draft is dropped -------------------------------------------------


async def test_tc036_a_message_with_a_time_no_tool_returned_is_dropped_and_not_pushed() -> None:
    def wrong_time(ctx: Context) -> str:
        answer = json.loads(first_slot_answer(ctx))
        answer["suggestion"]["message"] = "Your usual cut is free Monday at 7:15 pm. Want it?"
        return json.dumps(answer)

    d = deps(HistoryBackend({USER: regular()}), RoutineBrain(answer=wrong_time), users={USER})
    outcome = await process(job(), d)

    assert outcome.result is Result.DROPPED_UNVERIFIED and outcome.notes == ("time",)
    assert outcome.suggestion_id is None and _pusher(d).sent == []
    # Nothing was counted against the cap either.
    day_key, _ = cap_keys(USER, NOW.astimezone(BNE))
    assert await d.prechecks.counters.get(day_key) == 0


async def test_a_message_over_the_length_limit_is_dropped() -> None:
    def long(ctx: Context) -> str:
        answer = json.loads(first_slot_answer(ctx))
        answer["suggestion"]["message"] = "Your usual cut is free. " * 10
        return json.dumps(answer)

    d = deps(HistoryBackend({USER: regular()}), RoutineBrain(answer=long), users={USER})
    outcome = await process(job(), d)
    assert outcome.result is Result.DROPPED_UNVERIFIED and outcome.notes == ("message_length",)


# --- TC-045: the record -----------------------------------------------------------------------


async def test_tc045_every_outcome_carries_a_complete_record_and_never_the_raw_user_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_user = "user-7f3a9c-private"
    backend = HistoryBackend({secret_user: regular()})
    d = deps(backend, RoutineBrain(), users={secret_user})
    caplog.set_level(logging.DEBUG)

    pushed = await process(job(secret_user, job_id="job-pushed"), d)
    skipped = await process(job(secret_user, job_id="job-pushed"), d)  # a duplicate delivery

    assert pushed.result is Result.PUSHED and pushed.suggestion_id and pushed.pushed
    assert skipped.result is Result.SKIPPED
    assert skipped.skip_reason == SkipReason.ALREADY_DONE.value and not skipped.pushed
    for outcome in (pushed, skipped):
        assert outcome.job_id == "job-pushed"
        assert outcome.trigger == "scheduled" and outcome.routine == "rebook_check"
        assert outcome.user_ref == user_ref(secret_user)
        assert outcome.duration_ms >= 0
        assert secret_user not in repr(outcome)
    assert secret_user not in caplog.text
    assert user_ref(secret_user) in caplog.text, "the record names the user by reference"
    ended = [r for r in caplog.records if "job ended" in r.getMessage()]
    assert len(ended) == 2


# --- TC-046: traced as background -----------------------------------------------------------


async def test_tc046_the_run_is_tagged_background_down_to_the_model_call() -> None:
    brain = RoutineBrain()
    d = deps(HistoryBackend({USER: regular()}), brain, users={USER})
    await process(job(), d)
    config = brain.configs[0]
    assert BACKGROUND_TAG in config["tags"] and "routine:rebook_check" in config["tags"]
    assert config["metadata"]["background"] is True
    assert config["metadata"]["user_ref"] == user_ref(USER)
    # Read tools only were ever shown (INV-001).
    assert all(set(c) <= ROUTINE_TOOLS for c in brain.catalogs)


def test_tc046_with_tracing_on_the_trace_is_tagged_and_names_no_user(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(observability, "tracing_enabled", lambda: True)
    from concierge.tools.principal import Principal

    config = background_config(job(), Principal(user_id=USER), "routine-t", [])
    metadata = config["metadata"]
    assert BACKGROUND_TAG in metadata["langfuse_tags"]
    assert metadata["langfuse_user_id"] == user_ref(USER)
    assert USER not in json.dumps(metadata)


# --- TC-048: consent is checked in the run ----------------------------------------------------


async def test_tc048_consent_revoked_between_jobs_reads_no_history_and_suggests_nothing() -> None:
    backend = HistoryBackend({USER: regular()})
    brain = RoutineBrain()
    d = deps(backend, brain, users={USER}, daily_cap=5, weekly_cap=5)

    first = await process(job(job_id="job-1"), d)
    assert first.result is Result.PUSHED
    reads, calls = len(backend.history_reads), brain.calls
    assert reads == 1

    backend.consent[USER] = False
    second = await process(job(job_id="job-2"), d)

    assert second.result is Result.NO_SUGGESTION and second.notes == ("no_consent",)
    assert len(backend.history_reads) == reads, "no history read without consent"
    assert brain.calls == calls, "no model call either"
    assert len(_pusher(d).sent) == 1


# --- TC-049: nothing carries from one job to the next -----------------------------------------


async def test_tc049_two_users_back_to_back_share_nothing() -> None:
    backend = HistoryBackend({"user-a": regular(SHARP), "user-b": regular(QUICK)})
    brain = RoutineBrain()
    d = deps(backend, brain, users={"user-a", "user-b"})

    a = await process(job("user-a", job_id="job-a"), d)
    seen_a = len(brain.seen)
    b = await process(job("user-b", job_id="job-b"), d)

    assert a.result is Result.PUSHED and b.result is Result.PUSHED
    second_run = brain.seen[seen_a:]
    thread_a = brain.configs[0]["configurable"]["thread_id"]
    thread_b = brain.configs[seen_a]["configurable"]["thread_id"]
    assert thread_a != thread_b
    for messages in second_run:
        text = "\n".join(str(m.content) for m in messages)
        assert SHARP[2] not in text, "user A's venue reached user B's run"
        assert len([m for m in messages if isinstance(m, HumanMessage)]) == 1
        # Only this run's own tool answers.
        assert all(
            m.tool_call_id.endswith(("-3", "-4")) for m in messages if isinstance(m, ToolMessage)
        )
    # Handles from user A's thread mean nothing in user B's.
    a_handles = {h for m in brain.seen[0] for h in re.findall(r"h_[0-9a-f]{24}", str(m.content))}
    assert a_handles and not any(h in str(m.content) for m in second_run[0] for h in a_handles)
    stored_b = await d.suggestions.get(b.suggestion_id or "")
    assert stored_b is not None and stored_b.owner_user_id == "user-b"
    assert stored_b.option.business_id == QUICK[0]


# --- T2.16: the cap is reserved atomically ----------------------------------------------------


async def test_two_concurrent_jobs_for_one_user_at_cap_one_push_exactly_once() -> None:
    brain = RoutineBrain()
    d = deps(HistoryBackend({USER: regular()}), brain, users={USER}, daily_cap=1)

    outcomes = await asyncio.gather(
        process(job(job_id="job-x"), d), process(job(job_id="job-y"), d)
    )

    results = sorted(o.result.value for o in outcomes)
    assert results == [Result.PUSHED.value, Result.SKIPPED.value]
    loser = next(o for o in outcomes if o.result is Result.SKIPPED)
    assert loser.skip_reason == SkipReason.FREQUENCY_CAP.value
    # Both passed the pre-checks and ran the brain: the reservation, not the read, stopped one.
    assert brain.calls == 4
    assert len(_pusher(d).sent) == 1
    day_key, week_key = cap_keys(USER, NOW.astimezone(BNE))
    assert await d.prechecks.counters.get(day_key) == 1
    assert await d.prechecks.counters.get(week_key) == 1


# --- failures ---------------------------------------------------------------------------------


class _RaisingPusher(StubSuggestionPusher):
    async def push(self, user_id: str, suggestion: Any) -> PushResult:
        raise RuntimeError("go down")


async def test_a_failure_is_failed_with_the_claim_and_the_cap_released() -> None:
    backend = HistoryBackend({USER: regular()})
    d = deps(backend, RoutineBrain(), users={USER})
    object.__setattr__(d, "pusher", _RaisingPusher())

    outcome = await process(job(job_id="job-f"), d)

    assert outcome.result is Result.FAILED and outcome.retry
    assert outcome.notes == ("RuntimeError",)
    claims = d.prechecks.claims
    assert await claims.claim(job_claim_key("job-f"), "probe", 10) is None, "claim released"
    day_key, _ = cap_keys(USER, NOW.astimezone(BNE))
    assert await d.prechecks.counters.get(day_key) == 0, "cap place given back"


async def test_a_model_failure_is_failed_and_the_retry_runs_again() -> None:
    brain = RoutineBrain(fail=True)
    d = deps(HistoryBackend({USER: regular()}), brain, users={USER})
    assert (await process(job(job_id="job-m"), d)).result is Result.FAILED
    brain.fail = False
    assert (await process(job(job_id="job-m"), d)).result is Result.PUSHED


async def test_a_skip_from_the_pre_checks_calls_no_model() -> None:
    brain = RoutineBrain()
    backend = HistoryBackend({USER: regular()})
    d = deps(backend, brain, users=set())  # not opted in
    outcome = await process(job(), d)
    assert outcome.result is Result.SKIPPED
    assert outcome.skip_reason == SkipReason.NOT_OPTED_IN.value
    assert brain.calls == 0 and backend.history_reads == []


async def test_a_refused_routine_token_is_a_skip_not_a_retry() -> None:
    class _Gone:
        async def principal_for(self, user_id: str, routine: Any, job_id: str) -> Any:
            raise RoutineTokenRefused("user_gone")

    backend = HistoryBackend({USER: regular()})
    d = deps(backend, RoutineBrain(), users={USER})
    object.__setattr__(d, "tokens", _Gone())
    outcome = await process(job(), d)
    assert outcome.result is Result.SKIPPED and outcome.skip_reason == "user_gone"
    assert not outcome.retry and backend.history_reads == []


async def test_a_token_for_another_user_is_never_used() -> None:
    from concierge.tools.principal import Principal

    class _Wrong:
        async def principal_for(self, user_id: str, routine: Any, job_id: str) -> Principal:
            return Principal(user_id="someone-else")

    backend = HistoryBackend({USER: regular(), "someone-else": regular(QUICK)})
    d = deps(backend, RoutineBrain(), users={USER})
    object.__setattr__(d, "tokens", _Wrong())
    outcome = await process(job(), d)
    assert outcome.result is Result.FAILED and backend.history_reads == []


async def test_a_push_go_skipped_gives_its_cap_place_back() -> None:
    d = deps(HistoryBackend({USER: regular()}), RoutineBrain(), users={USER})
    object.__setattr__(
        d, "pusher", StubSuggestionPusher(PushResult(PushStatus.SKIPPED, "preference_off"))
    )
    outcome = await process(job(), d)
    assert outcome.result is Result.SKIPPED and outcome.skip_reason == "push_preference_off"
    assert outcome.suggestion_id is not None
    day_key, _ = cap_keys(USER, NOW.astimezone(BNE))
    assert await d.prechecks.counters.get(day_key) == 0


async def test_a_suggestion_id_key_derives_the_same_id_for_the_same_job() -> None:
    from concierge.suggestions import is_suggestion_id

    ids = []
    for _ in range(2):
        d = deps(HistoryBackend({USER: regular()}), RoutineBrain(), users={USER})
        object.__setattr__(d, "suggestion_id_key", b"k" * 32)
        outcome = await process(job(job_id="job-same"), d)
        ids.append(outcome.suggestion_id)
    assert ids[0] == ids[1] and ids[0] is not None and ids[0].startswith("sg_")
    assert is_suggestion_id(ids[0])


async def test_with_caller_memory_on_the_graph_reads_no_card_of_its_own_in_a_routine_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-003/INV-004: the card comes from the runner's read under this run's consent, in the
    run's input; the graph's own per-user card cache is not used by a routine run."""
    from concierge.brain.caller_memory import HEADER
    from concierge.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("CONCIERGE_CALLER_MEMORY_ENABLED", "true")
    try:
        backend = HistoryBackend({USER: regular()})
        brain = RoutineBrain()
        d = deps(backend, brain, users={USER})
        assert (await process(job(), d)).result is Result.PUSHED
    finally:
        get_settings.cache_clear()
    system, human = brain.seen[0][0], brain.seen[0][1]
    assert HEADER not in str(system.content)
    assert isinstance(human, HumanMessage) and HEADER in str(human.content)
    assert backend.history_reads == [USER], "one history read, the runner's"


# --- the message names its own option (runner open question 4) --------------------------------


def _other_time_slot(ctx: Context) -> dict[str, Any]:
    """A slot this run listed whose clock time differs from the first one's."""
    first = ctx.slots[0]["start_at"][11:16]
    return next(s for s in ctx.slots if s["start_at"][11:16] != first)


async def test_a_message_naming_another_listed_slot_time_is_dropped_as_a_mismatch() -> None:
    def other_time(ctx: Context) -> str:
        answer = json.loads(first_slot_answer(ctx))
        # The option is the first slot; the message says another slot's time. Both are in
        # this run's tool results, so the grounding check alone passes it.
        answer["suggestion"]["message"] = (
            f"Your usual cut is free {_other_time_slot(ctx)['when']}. Want it?"
        )
        return json.dumps(answer)

    d = deps(HistoryBackend({USER: regular()}), RoutineBrain(answer=other_time), users={USER})
    outcome = await process(job(), d)

    assert outcome.result is Result.DROPPED_UNVERIFIED and outcome.notes == ("mismatch",)
    assert outcome.suggestion_id is None and _pusher(d).sent == []


async def test_a_message_naming_another_services_price_is_dropped_as_a_mismatch() -> None:
    def other_price(ctx: Context) -> str:
        answer = json.loads(first_slot_answer(ctx))
        other = next(p["price"] for p in ctx.prices if p["service"] != "Men's Haircut")
        answer["suggestion"]["message"] = (
            f"Your usual cut is free {ctx.slots[0]['when']} for ${other:g}. Want it?"
        )
        return json.dumps(answer)

    d = deps(HistoryBackend({USER: regular()}), RoutineBrain(answer=other_price), users={USER})
    outcome = await process(job(), d)
    assert outcome.result is Result.DROPPED_UNVERIFIED and outcome.notes == ("mismatch",)


async def test_a_message_stating_a_price_for_an_option_with_none_is_a_mismatch() -> None:
    def unpriced(ctx: Context) -> str:
        answer = json.loads(first_slot_answer(ctx))
        answer["suggestion"]["price"] = None  # the message still says $65
        return json.dumps(answer)

    d = deps(HistoryBackend({USER: regular()}), RoutineBrain(answer=unpriced), users={USER})
    outcome = await process(job(), d)
    assert outcome.result is Result.DROPPED_UNVERIFIED and outcome.notes == ("mismatch",)


async def test_the_options_time_said_in_the_venues_zone_passes_whatever_offset_start_at_has() -> (
    None
):
    def utc_start(ctx: Context) -> str:
        answer = json.loads(first_slot_answer(ctx))
        start = datetime.fromisoformat(answer["suggestion"]["start_at"])
        # The same instant in UTC: the message's "9:00 am" is its Brisbane reading.
        answer["suggestion"]["start_at"] = start.astimezone(UTC).isoformat()
        return json.dumps(answer)

    d = deps(HistoryBackend({USER: regular()}), RoutineBrain(answer=utc_start), users={USER})
    outcome = await process(job(), d)
    assert outcome.result is Result.PUSHED, outcome.notes


# --- handle-store growth (runner open question 2) ----------------------------------------------


async def test_each_runs_handles_are_dropped_so_a_warm_instance_does_not_grow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = InMemoryHandleStore()
    monkeypatch.setattr(handles_module, "_default_store", store)
    users = [f"user-{i}" for i in range(5)]
    backend = HistoryBackend({u: regular() for u in users} | {"broken": regular()})
    d = deps(backend, RoutineBrain(), users={*users, "broken"}, daily_cap=10, weekly_cap=10)

    for index, user in enumerate(users):
        outcome = await process(job(user, job_id=f"job-{index}"), d)
        assert outcome.result is Result.PUSHED
        assert store._table == {}, f"handles left behind after job {index}"
    # A run that fails mid-brain drops its handles too.
    failing = deps(backend, RoutineBrain(fail=True), users={"broken"})
    assert (await process(job("broken", job_id="job-x"), failing)).result is Result.FAILED
    assert store._table == {}


# --- A2: a retry re-sends the stored suggestion, it never re-plans ------------------------------


class _FlakyPusher(StubSuggestionPusher):
    """Go's push route answering 5xx (``PushFailed``) the first ``failures`` times, then queued."""

    def __init__(self, failures: int = 1) -> None:
        super().__init__()
        self.failures = failures

    async def push(self, user_id: str, suggestion: Any) -> PushResult:
        if self.failures:
            self.failures -= 1
            raise PushFailed("suggestion push answered 503")
        return await super().push(user_id, suggestion)


async def test_a_retry_after_a_failed_push_resends_the_stored_suggestion_without_the_brain() -> (
    None
):
    answers = iter(("Want it?", "Shall I hold it?"))

    def varying(ctx: Context) -> str:
        answer = json.loads(first_slot_answer(ctx))
        message = answer["suggestion"]["message"]
        answer["suggestion"]["message"] = message.replace("Want it?", next(answers))
        return json.dumps(answer)

    brain = RoutineBrain(answer=varying)
    d = deps(HistoryBackend({USER: regular()}), brain, users={USER}, daily_cap=3, weekly_cap=3)
    object.__setattr__(d, "suggestion_id_key", b"k" * 32)
    pusher = _FlakyPusher(failures=1)
    object.__setattr__(d, "pusher", pusher)

    first = await process(job(job_id="job-r"), d)

    assert first.result is Result.FAILED and first.suggestion_id is None
    sid = _suggestion_id(b"k" * 32, job(job_id="job-r"))
    stored = await d.suggestions.get(sid)
    assert stored is not None, "the first attempt stored it before the push failed"
    calls = brain.calls

    retry = await process(job(job_id="job-r"), d)

    assert retry.result is Result.PUSHED and retry.suggestion_id == sid
    assert brain.calls == calls, "the retry never ran the brain again"
    (sent,) = pusher.sent
    assert sent["message"] == stored.message and sent["payload"]["suggestion_id"] == sid
    assert await d.suggestions.get(sid) == stored, "same message, same option: not overwritten"
    day_key, week_key = cap_keys(USER, NOW.astimezone(BNE))
    assert await d.prechecks.counters.get(day_key) == 1
    assert await d.prechecks.counters.get(week_key) == 1


async def test_a_retry_after_a_push_that_went_out_does_not_count_it_twice() -> None:
    """The push was accepted, then the run failed (the done mark could not be written): the
    retry re-sends the same suggestion (Go dedupes it by id) and its cap place is not taken
    again."""
    brain = RoutineBrain()
    clock = [0.0]
    d = deps(
        HistoryBackend({USER: regular()}),
        brain,
        users={USER},
        daily_cap=3,
        weekly_cap=3,
        claims=InMemoryClaimStore(clock=lambda: clock[0]),
    )
    object.__setattr__(d, "suggestion_id_key", b"k" * 32)
    checks = d.prechecks
    real_mark_done = checks.mark_done
    broken = [True]

    async def mark_done(go: Any) -> None:
        if broken.pop() if broken else False:
            raise ConnectionError("redis gone")
        await real_mark_done(go)

    checks.mark_done = mark_done  # type: ignore[method-assign]

    first = await process(job(job_id="job-twice"), d)
    assert first.result is Result.FAILED
    # The running claim could not be released either: the redelivery meanwhile is in progress
    # (and redelivered again by the handler); the one after the claim lapsed runs.
    assert (await process(job(job_id="job-twice"), d)).skip_reason == "in_progress"
    clock[0] += checks.running_ttl_seconds + 1
    retry = await process(job(job_id="job-twice"), d)

    assert retry.result is Result.PUSHED and brain.calls == 2
    assert len(_pusher(d).sent) == 2  # the same id twice; Go keeps one
    day_key, week_key = cap_keys(USER, NOW.astimezone(BNE))
    assert await checks.counters.get(day_key) == 1
    assert await checks.counters.get(week_key) == 1


# --- A3: the rebook wake-up chain survives every skip --------------------------------------------


def _pending(d: Any) -> Any:
    entry = d.scheduler.pending.get((USER, Routine.REBOOK_CHECK))
    return None if entry is None else entry[0]


# 22:00 in Brisbane on Friday 11 Dec: inside the fixtures' 21:00-09:00 quiet hours.
LATE = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
# The end of those quiet hours, the next morning there.
NEXT_MORNING = datetime(2026, 12, 12, 9, 0, tzinfo=BNE)


async def test_a_due_user_skipped_in_quiet_hours_is_woken_when_they_end() -> None:
    brain = RoutineBrain()
    d = deps(HistoryBackend({USER: regular()}), brain, users={USER})
    d.prechecks.clock = lambda: LATE

    outcome = await process(job(), d)

    assert outcome.skip_reason == SkipReason.QUIET_HOURS.value and brain.calls == 0
    assert _pending(d) == NEXT_MORNING


async def test_a_due_user_at_the_cap_is_woken_the_next_local_morning() -> None:
    brain = RoutineBrain()
    d = deps(HistoryBackend({USER: regular()}), brain, users={USER}, daily_cap=1)
    day_key, week_key = cap_keys(USER, NOW.astimezone(BNE))
    await d.prechecks.counters.incr(day_key, 3600)

    outcome = await process(job(), d)

    assert outcome.skip_reason == SkipReason.FREQUENCY_CAP.value and brain.calls == 0
    assert _pending(d) == NEXT_MORNING


class _ReadsUnderCap:
    """Counters whose read says there is room (a race: another job took the place meanwhile),
    so the run's own reservation is what finds the cap reached."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    async def get(self, key: str) -> int:
        return 0

    async def incr(self, key: str, ttl_seconds: int) -> int:
        return int(await self.inner.incr(key, ttl_seconds))

    async def decr(self, key: str) -> int:
        return int(await self.inner.decr(key))


async def test_a_due_user_who_loses_the_last_cap_place_is_woken_the_next_morning() -> None:
    d = deps(HistoryBackend({USER: regular()}), RoutineBrain(), users={USER}, daily_cap=1)
    day_key, _ = cap_keys(USER, NOW.astimezone(BNE))
    await d.prechecks.counters.incr(day_key, 3600)
    d.prechecks.counters = _ReadsUnderCap(d.prechecks.counters)

    outcome = await process(job(), d)

    assert outcome.skip_reason == SkipReason.FREQUENCY_CAP.value
    assert _pending(d) == NEXT_MORNING, "not one rebook interval away"


@pytest.mark.parametrize("reason", ["not_opted_in", "no_consent", "token_refused"])
async def test_a_user_out_of_reach_for_now_is_rechecked_in_thirty_days(reason: str) -> None:
    backend = HistoryBackend({USER: regular()})
    d = deps(backend, RoutineBrain(), users=set() if reason == "not_opted_in" else {USER})
    if reason == "no_consent":
        backend.consent[USER] = False
    if reason == "token_refused":

        class _Refused:
            async def principal_for(self, user_id: str, routine: Any, job_id: str) -> Any:
                raise RoutineTokenRefused("token_refused")

        object.__setattr__(d, "tokens", _Refused())

    outcome = await process(job(), d)

    assert reason in (outcome.skip_reason, *outcome.notes)
    assert _pending(d) == NOW + timedelta(days=30)


async def test_a_user_who_is_gone_gets_no_more_wakeups() -> None:
    class _Gone:
        async def principal_for(self, user_id: str, routine: Any, job_id: str) -> Any:
            raise RoutineTokenRefused("user_gone")

    d = deps(HistoryBackend({USER: regular()}), RoutineBrain(), users={USER})
    object.__setattr__(d, "tokens", _Gone())
    assert (await process(job(), d)).skip_reason == "user_gone"
    assert _pending(d) is None


async def test_a_failed_run_keeps_its_plans_wakeup_and_a_duplicate_sets_none() -> None:
    """A run that fails after planning still sets the plan's wake-up (a fallback should every
    retry fail too); a duplicate delivery leaves the wake-up to the run that owns the job."""
    brain = RoutineBrain(fail=True)
    d = deps(HistoryBackend({USER: regular()}), brain, users={USER})
    assert (await process(job(), d)).result is Result.FAILED
    assert _pending(d) == NOW + timedelta(weeks=4)
    brain.fail = False
    assert (await process(job(), d)).result is Result.PUSHED
    d.scheduler.pending.clear()
    assert (await process(job(), d)).skip_reason == SkipReason.ALREADY_DONE.value
    assert _pending(d) is None


async def test_a_next_wakeup_that_falls_in_quiet_hours_moves_to_their_end() -> None:
    # Four visits four weeks apart at 22:00 Brisbane: due again at 22:00 tonight, inside quiet
    # hours there.
    history = [visit(27.5 + 28 * k) for k in range(4)]
    d = deps(HistoryBackend({USER: history}), RoutineBrain(), users={USER})

    outcome = await process(job(), d)

    assert outcome.notes == ("not_due",)
    assert _pending(d) == NEXT_MORNING
