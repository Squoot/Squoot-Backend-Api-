"""Routines, wake-ups, the push client and event expansion (concierge-agent-parity T2.6, T2.7,
T2.10, T2.14, T2.16; TC-037, TC-038, TC-039, TC-040 on the worker side; F10).

Pure functions first, then each through ``process``/``expand`` on the real routine graph.
"""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Any

import pytest

from concierge.suggestions import (
    InMemorySuggestionStore,
    Suggestion,
    SuggestionOption,
    new_suggestion_id,
)
from concierge.tools.contracts import BookingStatus
from concierge.worker.checks import (
    InMemoryCounterStore,
    cap_keys,
    release_suggestion,
    reserve_suggestion,
)
from concierge.worker.jobs import (
    MAX_AUDIENCE_PER_SLOT,
    DomainEvent,
    EventType,
    JobFacts,
    Routine,
    Trigger,
    parse_job,
)
from concierge.worker.outcome import Result
from concierge.worker.push import (
    SERVICE_SECRET_HEADER,
    HttpSuggestionPusher,
    PushFailed,
    PushNotConfigured,
    PushStatus,
    StubSuggestionPusher,
)
from concierge.worker.routines import (
    DEFAULT_REBOOK_INTERVAL,
    rebook_interval,
    rebook_plan,
    slot_fit,
    suggestion_expiry,
)
from concierge.worker.runner import StubAudienceReader, expand, process
from concierge.worker.wakeup import (
    EventBridgeWakeupScheduler,
    InMemoryWakeupScheduler,
    schedule_name,
)

from ._worker_fixtures import (
    BNE,
    NOW,
    QUICK,
    SHARP,
    SHARP_SLOT,
    HistoryBackend,
    RoutineBrain,
    deps,
    job,
    regular,
    visit,
)

# --- A3: the rebook interval ------------------------------------------------------------------


def test_fewer_than_three_visits_use_the_five_week_default() -> None:
    assert rebook_interval([]) == DEFAULT_REBOOK_INTERVAL == timedelta(weeks=5)
    assert rebook_interval([NOW, NOW - timedelta(days=10)]) == DEFAULT_REBOOK_INTERVAL


def test_three_or_more_visits_use_their_median_gap() -> None:
    starts = [NOW - timedelta(days=d) for d in (0, 20, 48, 100)]  # gaps 20, 28, 52
    assert rebook_interval(starts) == timedelta(days=28)


def test_the_usual_pair_is_the_most_visited_and_drives_the_plan() -> None:
    history = [*regular(SHARP), visit(3, QUICK)]
    plan = rebook_plan(history, JobFacts(), NOW)
    assert plan is not None
    assert (plan.business_id, plan.service, plan.visits) == (SHARP[0], "Men's Haircut", 4)
    assert plan.interval == timedelta(days=28) and plan.due(NOW)


def test_an_upcoming_booking_there_means_not_due_and_wakes_after_it() -> None:
    upcoming = visit(-6, SHARP, status=BookingStatus.CONFIRMED)
    plan = rebook_plan([*regular(), upcoming], JobFacts(), NOW)
    assert plan is not None and not plan.due(NOW)
    assert plan.next_wakeup(NOW) == upcoming.start_at + plan.interval


def test_no_completed_visit_is_no_plan() -> None:
    assert rebook_plan([visit(-3, status=BookingStatus.CONFIRMED)], JobFacts(), NOW) is None


# --- TC-037: rebook check suggests the usual venue and service --------------------------------


async def test_tc037_four_visits_four_weeks_apart_at_week_four_suggest_that_venue() -> None:
    d = deps(HistoryBackend({"user-a": regular(SHARP)}), RoutineBrain(), users={"user-a"})
    outcome = await process(job(), d)
    assert outcome.result is Result.PUSHED
    stored = await d.suggestions.get(outcome.suggestion_id or "")
    assert stored is not None
    assert stored.option.business_id == SHARP[0] and stored.option.service == "Men's Haircut"


async def test_a_user_not_yet_due_gets_no_model_call_and_a_wakeup_at_the_due_date() -> None:
    brain = RoutineBrain()
    d = deps(HistoryBackend({"user-a": regular(last_days_ago=7)}), brain, users={"user-a"})
    outcome = await process(job(trigger=Trigger.VISIT_COMPLETED), d)
    assert outcome.result is Result.NO_SUGGESTION and outcome.notes == ("not_due",)
    assert brain.calls == 0
    assert isinstance(d.scheduler, InMemoryWakeupScheduler)
    at, facts = d.scheduler.pending[("user-a", Routine.REBOOK_CHECK)]
    assert at == NOW + timedelta(days=21)
    assert facts is not None and facts.business_id == SHARP[0]


# --- TC-039: one pending wake-up per user and routine ---------------------------------------


async def test_tc039_a_finished_rebook_run_leaves_one_pending_wakeup_replaced_not_added() -> None:
    d = deps(
        HistoryBackend({"user-a": regular(last_days_ago=7)}),
        RoutineBrain(),
        users={"user-a"},
    )
    await process(job(job_id="job-1"), d)
    assert isinstance(d.scheduler, InMemoryWakeupScheduler)
    first = d.scheduler.pending[("user-a", Routine.REBOOK_CHECK)][0]
    # The user visited again: the next run re-plans from the new last visit.
    backend = d.backend
    assert isinstance(backend, HistoryBackend)
    backend.history["user-a"].append(visit(1))
    await process(job(job_id="job-2"), d)
    assert list(d.scheduler.pending) == [("user-a", Routine.REBOOK_CHECK)]
    assert d.scheduler.pending[("user-a", Routine.REBOOK_CHECK)][0] != first


class _NotFound(Exception):
    pass


class _FakeSchedulerClient:
    """boto3's ``scheduler`` client surface the scheduler uses: one table of schedules by name."""

    class exceptions:  # noqa: N801 — mirrors boto3's attribute
        ResourceNotFoundException = _NotFound

    def __init__(self) -> None:
        self.schedules: dict[str, dict[str, Any]] = {}
        self.calls: list[str] = []

    def update_schedule(self, **request: Any) -> None:
        self.calls.append("update")
        if request["Name"] not in self.schedules:
            raise _NotFound
        self.schedules[request["Name"]] = request

    def create_schedule(self, **request: Any) -> None:
        self.calls.append("create")
        self.schedules[request["Name"]] = request


async def test_tc039_eventbridge_upsert_keeps_one_schedule_per_user_and_routine() -> None:
    client = _FakeSchedulerClient()
    scheduler = EventBridgeWakeupScheduler(
        target_arn="arn:aws:sqs:us-east-1:000000000000:agent-jobs",
        role_arn="arn:aws:iam::000000000000:role/scheduler",
        group_name="dev-concierge-routines",
        client=client,
    )
    user = "3f0e6a52-6a1b-4b8e-9a51-2a8f9b3c1d77"
    facts = JobFacts(business_id=SHARP[0], location_id=SHARP[1])
    await scheduler.upsert(user, Routine.REBOOK_CHECK, NOW + timedelta(days=28), facts)
    await scheduler.upsert(user, Routine.REBOOK_CHECK, NOW + timedelta(days=35), facts)

    assert client.calls == ["update", "create", "update"]
    assert list(client.schedules) == [schedule_name(user, Routine.REBOOK_CHECK)]
    request = client.schedules[schedule_name(user, Routine.REBOOK_CHECK)]
    assert user not in request["Name"], "the schedule name never carries the raw user id"
    assert request["ScheduleExpression"] == "at(2027-01-15T00:00:00)"
    assert request["ActionAfterCompletion"] == "DELETE"
    assert request["GroupName"] == "dev-concierge-routines"
    assert request["FlexibleTimeWindow"] == {"Mode": "FLEXIBLE", "MaximumWindowInMinutes": 15}
    delivered = parse_job(request["Target"]["Input"])
    assert not hasattr(delivered, "reason"), delivered
    assert delivered.user_id == user and delivered.trigger is Trigger.SCHEDULED  # type: ignore[union-attr]
    assert user not in delivered.job_id  # type: ignore[union-attr]


# --- TC-038: slot opened, the right audience --------------------------------------------------


def test_a_scheduler_with_no_group_is_refused_never_the_default_group() -> None:
    """A8: an empty group must not silently become the AWS 'default' group."""
    with pytest.raises(ValueError, match="group"):
        EventBridgeWakeupScheduler(target_arn="arn:t", role_arn="arn:r", group_name="")


def _slot_facts() -> JobFacts:
    return JobFacts(business_id=SHARP[0], location_id=SHARP[1], start_at=SHARP_SLOT)


def test_a_freed_slot_fits_a_user_with_a_later_booking_there_and_not_a_stranger() -> None:
    later = visit(-10, SHARP, status=BookingStatus.CONFIRMED)  # after the freed Monday slot
    assert slot_fit([later], _slot_facts(), NOW) is not None
    assert slot_fit([visit(5, QUICK)], _slot_facts(), NOW) is None
    earlier = visit(-1, SHARP, status=BookingStatus.CONFIRMED)  # before the freed slot
    assert slot_fit([earlier], _slot_facts(), NOW) is None


def test_a_freed_slot_fits_a_regular_visitor_and_not_a_one_time_one() -> None:
    """A13 / FR-027: "a venue and service a user books regularly" is at least two completed
    visits there; one past visit is not a habit."""
    assert slot_fit([visit(30, SHARP)], _slot_facts(), NOW) is None
    assert slot_fit([visit(30, SHARP), visit(60, SHARP)], _slot_facts(), NOW) is not None
    # Two visits, but only one of them for the freed slot's service (when ids are known).
    cut = visit(30, SHARP).model_copy(update={"service_ids": ["svc_cut"]})
    colour = visit(60, SHARP).model_copy(update={"service_ids": ["svc_colour"]})
    facts = _slot_facts().model_copy(update={"service_id": "svc_cut"})
    assert slot_fit([cut, colour], facts, NOW) is None
    assert slot_fit([cut, cut.model_copy(update={"booking_ref": "b2"})], facts, NOW) is not None


async def test_tc038_slot_opened_goes_to_the_user_it_fits_and_not_to_one_who_never_books_there() -> (
    None
):
    later = visit(-10, SHARP, status=BookingStatus.CONFIRMED)
    backend = HistoryBackend({"regular": [later], "stranger": regular(QUICK)})
    brain = RoutineBrain()
    d = deps(backend, brain, users={"regular", "stranger"}, daily_cap=3)
    facts = _slot_facts()

    fits = await process(
        job(
            "regular",
            job_id="j-r",
            routine=Routine.SLOT_OPENED,
            trigger=Trigger.SLOT_FREED,
            facts=facts,
        ),
        d,
    )
    calls = brain.calls
    stranger = await process(
        job(
            "stranger",
            job_id="j-s",
            routine=Routine.SLOT_OPENED,
            trigger=Trigger.SLOT_FREED,
            facts=facts,
        ),
        d,
    )

    assert fits.result is Result.PUSHED
    stored = await d.suggestions.get(fits.suggestion_id or "")
    assert stored is not None and stored.option.start_at == SHARP_SLOT
    # A4: two hours for a slot opened, never past the slot itself.
    assert stored.expires_at == NOW + timedelta(hours=2)
    assert stranger.result is Result.NO_SUGGESTION and stranger.notes == ("no_fit",)
    assert brain.calls == calls, "no model call for a user the slot does not fit"


async def test_a_slot_held_for_the_waitlist_is_not_offered() -> None:
    async def held(facts: JobFacts) -> bool:
        return True

    brain = RoutineBrain()
    later = visit(-10, SHARP, status=BookingStatus.CONFIRMED)
    d = deps(HistoryBackend({"regular": [later]}), brain, users={"regular"}, slot_held=held)
    outcome = await process(
        job(
            "regular", routine=Routine.SLOT_OPENED, trigger=Trigger.SLOT_FREED, facts=_slot_facts()
        ),
        d,
    )
    assert outcome.result is Result.SKIPPED and outcome.skip_reason == "trigger_stale"
    assert outcome.notes == ("waitlist_hold",) and brain.calls == 0


def test_a_suggestion_never_outlives_its_slot() -> None:
    soon = NOW + timedelta(minutes=30)
    assert suggestion_expiry(Routine.SLOT_OPENED, NOW, soon) == soon
    assert suggestion_expiry(Routine.REBOOK_CHECK, NOW, NOW + timedelta(days=3)) == NOW + timedelta(
        hours=24
    )


# --- T2.14: events to per-user jobs ----------------------------------------------------------


def _freed() -> DomainEvent:
    return DomainEvent(
        v=1, event_id="evt-1", type=EventType.SLOT_FREED, facts=_slot_facts(), emitted_at=NOW
    )


async def test_a_freed_slot_expands_to_one_slot_opened_job_per_audience_user() -> None:
    users = [f"u{i}" for i in range(MAX_AUDIENCE_PER_SLOT + 5)]
    d = deps(HistoryBackend({}), RoutineBrain(), users=set(), audience=StubAudienceReader(users))
    jobs = await expand(_freed(), d)
    assert len(jobs) == MAX_AUDIENCE_PER_SLOT
    assert {j.routine for j in jobs} == {Routine.SLOT_OPENED}
    assert [j.user_id for j in jobs] == users[:MAX_AUDIENCE_PER_SLOT]
    assert all(j.facts == _slot_facts() for j in jobs)


async def test_a_freed_slot_held_for_the_waitlist_expands_to_nothing() -> None:
    async def held(facts: JobFacts) -> bool:
        return True

    d = deps(
        HistoryBackend({}),
        RoutineBrain(),
        users=set(),
        audience=StubAudienceReader(["u1"]),
        slot_held=held,
    )
    assert await expand(_freed(), d) == ()


async def test_a_per_user_event_expands_to_that_users_rebook_check() -> None:
    event = DomainEvent(
        v=1,
        event_id="evt-2",
        type=EventType.VISIT_COMPLETED,
        user_id="user-a",
        facts=JobFacts(business_id=SHARP[0]),
        emitted_at=NOW,
    )
    d = deps(HistoryBackend({}), RoutineBrain(), users=set())
    (only,) = await expand(event, d)
    assert only.user_id == "user-a" and only.routine is Routine.REBOOK_CHECK


# --- T2.16: the reservation itself ------------------------------------------------------------


async def test_reserve_counts_within_the_caps_and_rolls_back_past_them() -> None:
    counters = InMemoryCounterStore()
    local = NOW.astimezone(BNE)
    assert await reserve_suggestion(counters, "u", local, 1, 3)
    assert not await reserve_suggestion(counters, "u", local, 1, 3)
    day_key, week_key = cap_keys("u", local)
    assert await counters.get(day_key) == 1 and await counters.get(week_key) == 1
    await release_suggestion(counters, "u", local)
    assert await counters.get(day_key) == 0
    await release_suggestion(counters, "u", local)
    assert await counters.get(day_key) == 0, "never below zero"


# --- T2.10: the push client -------------------------------------------------------------------


def _suggestion() -> Suggestion:
    return Suggestion(
        suggestion_id=new_suggestion_id(),
        owner_user_id="user-a",
        routine="rebook_check",
        message="Your usual cut is free Monday at nine in the morning. Want it?",
        option=SuggestionOption(
            service="Men's Haircut",
            business_name=SHARP[2],
            start_at=SHARP_SLOT,
            price=65,
            currency="AUD",
            location_id=SHARP[1],
            business_id=SHARP[0],
            service_id="svc",
            staff_id="staff_1_1",
        ),
        created_at=NOW,
        expires_at=NOW + timedelta(hours=24),
    )


class _Transport:
    def __init__(self, status: int, body: dict[str, Any] | None = None) -> None:
        self.status, self.body = status, json.dumps(body or {}).encode()
        self.requests: list[dict[str, Any]] = []

    async def request(self, method: str, url: str, **kwargs: Any) -> tuple[int, bytes]:
        self.requests.append({"method": method, "url": url, **kwargs})
        return self.status, self.body


async def test_the_push_call_carries_the_message_and_the_suggestion_id_only() -> None:
    transport = _Transport(202, {"status": "queued", "devices": 2})
    pusher = HttpSuggestionPusher("http://be.internal/", "s" * 32, transport=transport)
    suggestion = _suggestion()

    result = await pusher.push("user-a", suggestion)

    assert result.status is PushStatus.QUEUED and result.sent
    (sent,) = transport.requests
    assert sent["method"] == "POST"
    assert sent["url"] == "http://be.internal/v1/concierge/suggestions/push"
    assert sent["headers"] == {SERVICE_SECRET_HEADER: "s" * 32}
    assert set(sent["json"]) == {"user_id", "suggestion_id", "message", "expires_at"}
    body = json.dumps(sent["json"])
    for detail in (SHARP[0], SHARP[1], "staff_1_1", "65", "svc"):
        assert detail not in body, detail


async def test_with_no_service_secret_the_pusher_sends_nothing() -> None:
    transport = _Transport(202)
    with pytest.raises(PushNotConfigured):
        await HttpSuggestionPusher("http://be", "", transport=transport).push(
            "user-a", _suggestion()
        )
    assert transport.requests == []


@pytest.mark.parametrize(
    ("status", "body", "expected", "reason"),
    [
        (200, {"status": "duplicate"}, PushStatus.DUPLICATE, None),
        (200, {"status": "skipped", "reason": "no_device"}, PushStatus.SKIPPED, "no_device"),
        (404, {}, PushStatus.USER_GONE, None),
        (400, {}, PushStatus.REJECTED, None),
    ],
)
async def test_gos_answers_map_to_push_results(
    status: int, body: dict[str, Any], expected: PushStatus, reason: str | None
) -> None:
    pusher = HttpSuggestionPusher("http://be", "secret", transport=_Transport(status, body))
    result = await pusher.push("user-a", _suggestion())
    assert (result.status, result.reason) == (expected, reason)


@pytest.mark.parametrize("status", [401, 403, 500, 503])
async def test_an_auth_error_or_server_fault_raises_so_the_job_retries(status: int) -> None:
    pusher = HttpSuggestionPusher("http://be", "secret", transport=_Transport(status))
    with pytest.raises(PushFailed):
        await pusher.push("user-a", _suggestion())


async def test_the_stub_pusher_records_the_payload_only_type_and_id() -> None:
    pusher = StubSuggestionPusher()
    suggestion = _suggestion()
    await pusher.push("user-a", suggestion)
    assert pusher.sent[0]["payload"] == {
        "type": "concierge_suggestion",
        "suggestion_id": suggestion.suggestion_id,
    }


async def test_from_settings_on_the_stub_backend_builds_stub_seams() -> None:
    from concierge.config import Settings
    from concierge.worker.runner import RunnerDeps

    backend = HistoryBackend({"user-a": regular()})
    brain = RoutineBrain()
    settings = Settings()
    built = RunnerDeps.from_settings(
        settings,
        prechecks=deps(backend, brain, users={"user-a"}).prechecks,
        backend=backend,
        model_factory=brain.factory,
        suggestions=InMemorySuggestionStore(),
    )
    assert isinstance(built.pusher, StubSuggestionPusher)
    assert (await process(job(), built)).result is Result.PUSHED


def test_from_settings_on_a_real_backend_needs_the_unbuilt_seams() -> None:
    from concierge.config import Settings
    from concierge.worker.runner import RunnerDeps

    settings = Settings(use_stub_tools=False, backend_base_url="http://be.internal")
    backend = HistoryBackend({})
    with pytest.raises(ValueError, match="tokens"):
        RunnerDeps.from_settings(
            settings,
            prechecks=deps(backend, RoutineBrain(), users=set()).prechecks,
            backend=backend,
            model_factory=RoutineBrain().factory,
        )


# --- D10: a freed slot earlier than their booking moves it -------------------------------------


async def test_a_slot_earlier_than_their_booking_suggests_moving_that_booking() -> None:
    later = visit(-10, SHARP, status=BookingStatus.CONFIRMED, ref="SQ_LATER")
    brain = RoutineBrain()
    d = deps(HistoryBackend({"regular": [later]}), brain, users={"regular"})
    outcome = await process(
        job(
            "regular", routine=Routine.SLOT_OPENED, trigger=Trigger.SLOT_FREED, facts=_slot_facts()
        ),
        d,
    )

    assert outcome.result is Result.PUSHED, outcome.notes
    stored = await d.suggestions.get(outcome.suggestion_id or "")
    assert stored is not None and stored.option.reschedule_of == "SQ_LATER"
    assert stored.option.start_at == SHARP_SLOT
    # The brain was told to move it, not to book again; the ref never reached the model.
    instruction = str(brain.seen[0][1].content)
    assert "MOVE that booking earlier" in instruction and "never a second booking" in instruction
    assert "SQ_LATER" not in json.dumps([str(m.content) for m in brain.seen[-1]])
    # INV-007: nothing about the booking in the push.
    assert isinstance(d.pusher, StubSuggestionPusher)
    (sent,) = d.pusher.sent
    assert "SQ_LATER" not in json.dumps(sent, default=str)


async def test_a_slot_that_fits_their_history_alone_stays_a_new_booking() -> None:
    brain = RoutineBrain()
    d = deps(HistoryBackend({"regular": regular()}), brain, users={"regular"})
    outcome = await process(
        job(
            "regular", routine=Routine.SLOT_OPENED, trigger=Trigger.SLOT_FREED, facts=_slot_facts()
        ),
        d,
    )
    assert outcome.result is Result.PUSHED, outcome.notes
    stored = await d.suggestions.get(outcome.suggestion_id or "")
    assert stored is not None and stored.option.reschedule_of is None
    assert "MOVE" not in str(brain.seen[0][1].content)


def test_slot_fit_names_the_booking_to_move_only_when_one_is_later() -> None:
    later = visit(-10, SHARP, status=BookingStatus.CONFIRMED, ref="SQ_LATER")
    fit = slot_fit([*regular(), later], _slot_facts(), NOW)
    assert fit is not None and fit.reschedule_of == "SQ_LATER"
    fit = slot_fit(regular(), _slot_facts(), NOW)
    assert fit is not None and fit.reschedule_of is None
