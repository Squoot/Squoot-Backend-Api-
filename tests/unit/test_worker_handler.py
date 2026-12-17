"""The Lambda worker's SQS handler (concierge-agent-parity T2.8; FR-023, FR-033, FR-034, INV-004;
TC-033 unit, TC-044 unit, TC-045, TC-049).

Driven through ``lambda_entry.handler`` — the function the ``worker-lambda`` image's CMD names —
with fake deps injected through the same factory seam the real runner will be wired into.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from concierge.config import Settings, get_settings
from concierge.suggestions import reset_suggestion_store
from concierge.tools import handles as handles_module
from concierge.tools.contracts import BookingStatus
from concierge.worker import handler as handler_module
from concierge.worker import lambda_entry
from concierge.worker.checks import (
    InMemoryClaimStore,
    RedisClaimStore,
    StubPreferences,
    StubTimezones,
)
from concierge.worker.enqueue import EnqueueError, SqsEnqueuer
from concierge.worker.handler import WorkerDeps
from concierge.worker.jobs import (
    AudienceNeeded,
    DomainEvent,
    Job,
    jobs_for_event,
    parse_job,
)
from concierge.worker.outcome import Outcome, Result, user_ref
from concierge.worker.push import HttpSuggestionPusher, StubSuggestionPusher
from concierge.worker.routine_token import HttpRoutineTokenSource
from concierge.worker.runner import StubAudienceReader, StubRoutineTokenSource
from concierge.worker.wakeup import EventBridgeWakeupScheduler, InMemoryWakeupScheduler

from ._worker_fixtures import (
    NOW,
    SHARP,
    SHARP_SLOT,
    HistoryBackend,
    RoutineBrain,
    regular,
    visit,
)

USER = "7d1c8a52-2f4e-4bb4-9a51-0c6f2f6d1e10"
OTHER_USER = "0b9e7a2d-5c8f-4e61-8d3a-1f2e3d4c5b6a"


def _job(job_id: str = "job-1", user_id: str = USER, **overrides: Any) -> dict[str, Any]:
    message: dict[str, Any] = {
        "v": 1,
        "job_id": job_id,
        "user_id": user_id,
        "routine": "rebook_check",
        "trigger": "scheduled",
        "facts": {"business_id": "biz_1", "service_id": "svc_9"},
        "emitted_at": "2026-12-11T01:00:00Z",
    }
    message.update(overrides)
    return message


def _event(event_id: str = "evt-1", user_id: str | None = USER) -> dict[str, Any]:
    message: dict[str, Any] = {
        "v": 1,
        "event_id": event_id,
        "type": "visit_completed",
        "facts": {"appointment_id": "appt_1", "business_id": "biz_1"},
        "emitted_at": "2026-12-11T01:00:00Z",
    }
    if user_id is not None:
        message["user_id"] = user_id
    return message


def _record(message_id: str, body: Any) -> dict[str, Any]:
    text = body if isinstance(body, str) else json.dumps(body)
    return {"messageId": message_id, "eventSource": "aws:sqs", "body": text}


def _sqs(*records: dict[str, Any]) -> dict[str, Any]:
    return {"Records": list(records)}


def _failed(response: dict[str, Any]) -> list[str]:
    return [item["itemIdentifier"] for item in response["batchItemFailures"]]


def _lines(caplog: pytest.LogCaptureFixture, record: str) -> list[dict[str, Any]]:
    out = []
    for entry in caplog.records:
        if entry.name != handler_module.__name__:
            continue
        try:
            data = json.loads(entry.getMessage())
        except ValueError:
            continue
        if data.get("record") == record:
            out.append(data)
    return out


class Fakes:
    """Fake deps that record what they saw. ``results`` maps job id -> Result or an exception."""

    def __init__(self) -> None:
        self.processed: list[Job] = []
        self.expanded: list[DomainEvent] = []
        self.enqueued: list[list[Job]] = []
        self.results: dict[str, Result | Exception] = {}
        self.skip_reasons: dict[str, str] = {}
        self.enqueue_error: Exception | None = None
        self.factory_calls = 0
        self.loops: list[asyncio.AbstractEventLoop] = []

    def factory(self, settings: Settings) -> WorkerDeps:
        self.factory_calls += 1
        self.loops.append(asyncio.get_running_loop())
        return WorkerDeps(process=self.process, expand=self.expand, enqueue=self.enqueue)

    async def process(self, job: Job) -> Outcome:
        self.processed.append(job)
        self.loops.append(asyncio.get_running_loop())
        result = self.results.get(job.job_id, Result.NO_SUGGESTION)
        if isinstance(result, Exception):
            raise result
        return Outcome(
            job_id=job.job_id,
            routine=job.routine.value,
            trigger=job.trigger.value,
            user_ref=user_ref(job.user_id),
            result=result,
            skip_reason=self.skip_reasons.get(job.job_id),
            suggestion_id="sugg-1" if result is Result.PUSHED else None,
            duration_ms=12,
        )

    async def expand(self, event: DomainEvent) -> tuple[Job, ...]:
        self.expanded.append(event)
        jobs = jobs_for_event(event)
        return () if isinstance(jobs, AudienceNeeded) else jobs

    async def enqueue(self, jobs: Sequence[Job]) -> None:
        if self.enqueue_error is not None:
            raise self.enqueue_error
        self.enqueued.append(list(jobs))


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> Iterator[Fakes]:
    monkeypatch.delenv("CONCIERGE_AGENTS_CONFIG_SECRET_ARN", raising=False)
    monkeypatch.setenv("CONCIERGE_WORKER_ENABLED", "true")
    lambda_entry.reset()
    monkeypatch.setattr(handler_module, "_envelope_warned", False)
    fake = Fakes()
    lambda_entry.configure(fake.factory)
    yield fake
    lambda_entry.reset()
    get_settings.cache_clear()


# --- TC-033 (unit): a failed job is reported so SQS retries it; the others are not -----------


def test_a_failed_or_raising_job_is_reported_and_only_that_one(fakes: Fakes) -> None:
    fakes.results = {"job-b": Result.FAILED, "job-c": RuntimeError("Go is down for " + USER)}
    response = lambda_entry.handler(
        _sqs(
            _record("m-a", _job("job-a")),
            _record("m-b", _job("job-b")),
            _record("m-c", _job("job-c")),
            _record("m-d", _job("job-d")),
        ),
        None,
    )
    assert _failed(response) == ["m-b", "m-c"]
    assert [job.job_id for job in fakes.processed] == ["job-a", "job-b", "job-c", "job-d"]


def test_an_in_progress_skip_is_not_acknowledged_so_sqs_redelivers_it(
    fakes: Fakes, caplog: pytest.LogCaptureFixture
) -> None:
    """A1 / FR-023: a delivery that finds the job claimed by a run still going (or one that died
    holding it) is not the job done. It is reported failed, so SQS shows it again later, when
    the claim has lapsed or the job is done. Every other skip is an outcome and acknowledged."""
    fakes.results = {"job-busy": Result.SKIPPED, "job-dup": Result.SKIPPED}
    fakes.skip_reasons = {"job-busy": "in_progress", "job-dup": "already_done"}
    caplog.set_level(logging.INFO)
    response = lambda_entry.handler(
        _sqs(_record("m-busy", _job("job-busy")), _record("m-dup", _job("job-dup"))), None
    )
    assert _failed(response) == ["m-busy"]
    busy, dup = _lines(caplog, "worker_outcome")
    assert (busy["skip_reason"], busy["retry"]) == ("in_progress", True)
    assert (dup["skip_reason"], dup["retry"]) == ("already_done", False)


def test_a_raising_job_still_leaves_a_failed_record(
    fakes: Fakes, caplog: pytest.LogCaptureFixture
) -> None:
    fakes.results = {"job-x": RuntimeError("boom " + USER)}
    caplog.set_level(logging.DEBUG)
    lambda_entry.handler(_sqs(_record("m-x", _job("job-x"))), None)
    (line,) = _lines(caplog, "worker_outcome")
    assert line["result"] == "failed"
    assert line["retry"] is True
    assert line["error"] == "RuntimeError"
    assert USER not in caplog.text  # the exception message carried the id; it is never logged


# --- a poison message is acknowledged, never retried ----------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        "not json at all",
        json.dumps([1, 2]),
        json.dumps(_job(extra_field="x")),
        json.dumps(_job(v=2)),
        json.dumps({"v": 1, "job_id": "j"}),
    ],
)
def test_a_poison_message_is_acknowledged_and_recorded(
    fakes: Fakes, caplog: pytest.LogCaptureFixture, body: str
) -> None:
    caplog.set_level(logging.INFO)
    response = lambda_entry.handler(_sqs(_record("m-poison", body)), None)
    assert _failed(response) == []
    assert fakes.processed == []
    (line,) = _lines(caplog, "worker_rejected")
    assert line["message_id"] == "m-poison"
    assert line["reason"]


def test_a_record_with_no_body_is_a_rejection_not_a_crash(fakes: Fakes) -> None:
    response = lambda_entry.handler(_sqs({"messageId": "m-empty"}), None)
    assert _failed(response) == []


# --- domain events fan out to per-user jobs on the queue -------------------------------------


def test_a_domain_event_is_expanded_and_its_jobs_enqueued(fakes: Fakes) -> None:
    response = lambda_entry.handler(_sqs(_record("m-evt", _event())), None)
    assert _failed(response) == []
    assert [event.event_id for event in fakes.expanded] == ["evt-1"]
    (sent,) = fakes.enqueued
    assert [(job.user_id, job.routine.value) for job in sent] == [(USER, "rebook_check")]
    assert fakes.processed == []  # an event is never run as a job in place


def test_an_event_whose_jobs_cannot_be_enqueued_is_retried(fakes: Fakes) -> None:
    fakes.enqueue_error = EnqueueError("SQS refused 1 of 1 jobs")
    response = lambda_entry.handler(
        _sqs(_record("m-evt", _event()), _record("m-job", _job("job-ok"))), None
    )
    assert _failed(response) == ["m-evt"]


def test_an_event_that_derives_no_jobs_enqueues_nothing(fakes: Fakes) -> None:
    slot_freed = _event(user_id=None) | {"type": "slot_freed"}
    response = lambda_entry.handler(_sqs(_record("m-slot", slot_freed)), None)
    assert _failed(response) == []
    assert fakes.enqueued == []


# --- SNS envelope -----------------------------------------------------------------------------


def test_an_sns_envelope_is_unwrapped_and_warned_once(
    fakes: Fakes, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)

    def envelope(message: dict[str, Any]) -> dict[str, Any]:
        return {"Type": "Notification", "MessageId": "sns-1", "Message": json.dumps(message)}

    response = lambda_entry.handler(
        _sqs(_record("m-1", envelope(_job("job-1"))), _record("m-2", envelope(_job("job-2")))),
        None,
    )
    assert _failed(response) == []
    assert [job.job_id for job in fakes.processed] == ["job-1", "job-2"]
    warnings = [r for r in caplog.records if "SNS envelope" in r.getMessage()]
    assert len(warnings) == 1


def test_an_envelope_that_is_not_a_notification_is_rejected(fakes: Fakes) -> None:
    body = {"Type": "SubscriptionConfirmation", "Message": json.dumps(_job())}
    response = lambda_entry.handler(_sqs(_record("m-1", body)), None)
    assert _failed(response) == []
    assert fakes.processed == []


# --- TC-044 (unit): the kill switch stops every run, re-read on each invocation --------------


def test_the_kill_switch_acknowledges_every_record_and_runs_nothing(
    fakes: Fakes, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Every record but a rebook check (kept on the queue, below) is acknowledged unrun."""
    monkeypatch.setenv("CONCIERGE_WORKER_ENABLED", "false")
    caplog.set_level(logging.INFO)
    response = lambda_entry.handler(
        _sqs(_record("m-job", _slot_job("job-1")), _record("m-evt", _event())), None
    )
    assert _failed(response) == []
    assert fakes.factory_calls == 0  # not even the shared clients are built
    assert fakes.processed == [] and fakes.expanded == [] and fakes.enqueued == []
    (outcome,) = _lines(caplog, "worker_outcome")
    assert (outcome["result"], outcome["skip_reason"]) == ("skipped", "worker_disabled")
    (event,) = _lines(caplog, "worker_event")
    assert (event["result"], event["skip_reason"]) == ("skipped", "worker_disabled")


def test_the_kill_switch_keeps_rebook_checks_on_the_queue_and_drops_the_rest(
    fakes: Fakes, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A3: a rebook check is the link that sets a user's next wake-up; acknowledging it unrun
    would end their chain for good. Off, it is reported failed: SQS keeps it (redelivered, then
    the DLQ after maxReceiveCount, from where it can be redriven) and nothing runs or is built.
    A freed slot's job is good for two hours at most, so it is acknowledged as before."""
    monkeypatch.setenv("CONCIERGE_WORKER_ENABLED", "false")
    caplog.set_level(logging.INFO)
    slot = _job(
        "job-slot",
        routine="slot_opened",
        trigger="slot_freed",
        facts={"business_id": "biz_1", "start_at": "2026-12-14T09:00:00+10:00"},
    )
    response = lambda_entry.handler(
        _sqs(
            _record("m-rebook", _job("job-rebook")),
            _record("m-visit", _job("job-visit", trigger="visit_completed")),
            _record("m-slot", slot),
        ),
        None,
    )
    assert _failed(response) == ["m-rebook", "m-visit"]
    assert fakes.factory_calls == 0 and fakes.processed == []
    lines = _lines(caplog, "worker_outcome")
    assert [(line["job_id"], line["skip_reason"], line["retry"]) for line in lines] == [
        ("job-rebook", "worker_disabled", True),
        ("job-visit", "worker_disabled", True),
        ("job-slot", "worker_disabled", False),
    ]


def test_a_rebook_check_the_runner_skips_as_disabled_stays_on_the_queue(fakes: Fakes) -> None:
    """The runner reads the switch per job too: a rebook check it skips as disabled is kept."""
    fakes.results = {"job-rebook": Result.SKIPPED}
    fakes.skip_reasons = {"job-rebook": "worker_disabled"}
    response = lambda_entry.handler(_sqs(_record("m-1", _job("job-rebook"))), None)
    assert _failed(response) == ["m-1"]


def test_the_kill_switch_is_read_on_every_invocation_of_a_warm_instance(
    fakes: Fakes, monkeypatch: pytest.MonkeyPatch
) -> None:
    lambda_entry.handler(_sqs(_record("m-1", _job("job-1"))), None)
    monkeypatch.setenv("CONCIERGE_WORKER_ENABLED", "false")
    lambda_entry.handler(_sqs(_record("m-2", _job("job-2"))), None)
    assert [job.job_id for job in fakes.processed] == ["job-1"]


def test_the_worker_is_off_by_default(fakes: Fakes, monkeypatch: pytest.MonkeyPatch) -> None:
    """INV-005: with no flag set, nothing runs."""
    monkeypatch.delenv("CONCIERGE_WORKER_ENABLED")
    lambda_entry.handler(_sqs(_record("m-1", _job())), None)
    assert fakes.processed == [] and fakes.factory_calls == 0


# --- TC-045: every job leaves one record with the Outcome fields, no raw user id ------------


def test_every_job_leaves_one_record_with_the_outcome_fields(
    fakes: Fakes, caplog: pytest.LogCaptureFixture
) -> None:
    fakes.results = {"job-p": Result.PUSHED}
    caplog.set_level(logging.DEBUG)
    lambda_entry.handler(_sqs(_record("m-p", _job("job-p"))), None)
    (line,) = _lines(caplog, "worker_outcome")
    assert line == {
        "record": "worker_outcome",
        "message_id": "m-p",
        "job_id": "job-p",
        "routine": "rebook_check",
        "trigger": "scheduled",
        "user_ref": user_ref(USER),
        "result": "pushed",
        "skip_reason": None,
        "suggestion_id": "sugg-1",
        "duration_ms": 12,
        "notes": [],
        "pushed": True,
        "retry": False,
    }
    assert USER not in caplog.text


def test_a_raw_user_id_in_an_outcome_never_reaches_the_record(
    fakes: Fakes, caplog: pytest.LogCaptureFixture
) -> None:
    async def leaky(job: Job) -> Outcome:
        return Outcome(job.job_id, "rebook_check", "scheduled", job.user_id, Result.NO_SUGGESTION)

    lambda_entry.configure(lambda settings: WorkerDeps(leaky, fakes.expand, fakes.enqueue))
    caplog.set_level(logging.DEBUG)
    lambda_entry.handler(_sqs(_record("m-1", _job())), None)
    (line,) = _lines(caplog, "worker_outcome")
    assert line["user_ref"] == user_ref(USER)
    assert USER not in caplog.text


def test_no_record_ever_carries_a_raw_user_id(
    fakes: Fakes, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    fakes.results = {"job-f": Result.FAILED}
    lambda_entry.handler(
        _sqs(
            _record("m-1", _job("job-ok")),
            _record("m-2", _job("job-f")),
            _record("m-3", _event()),
            _record("m-4", _job(extra=USER)),  # rejected: its body names the user
        ),
        None,
    )
    assert USER not in caplog.text
    assert _lines(caplog, "worker_event")[0]["user_ref"] == user_ref(USER)


# --- TC-049: one warm instance, two users, nothing carried over ------------------------------


def test_two_users_on_one_warm_instance_see_nothing_of_each_other(fakes: Fakes) -> None:
    lambda_entry.handler(
        _sqs(_record("m-1", _job("job-1", USER)), _record("m-2", _job("job-2", OTHER_USER))),
        None,
    )
    lambda_entry.handler(_sqs(_record("m-3", _job("job-3", OTHER_USER))), None)
    seen = [(job.job_id, job.user_id) for job in fakes.processed]
    assert seen == [("job-1", USER), ("job-2", OTHER_USER), ("job-3", OTHER_USER)]
    for job in fakes.processed:  # each run got exactly its own job, no merged facts or users
        assert job.user_id not in json.dumps(job.facts.model_dump(mode="json"))
    assert fakes.factory_calls == 1  # shared clients built once per instance, not per job
    # Nothing the instance keeps names a user: only the loop, the shared deps and a flag.
    instance_state = {k: v for k, v in vars(lambda_entry._instance).items() if k != "deps"}
    module_state = {
        name: value
        for module in (lambda_entry, handler_module)
        for name, value in vars(module).items()
        if not name.startswith("__") and isinstance(value, str | bytes | dict | list | set)
    }
    for user in (USER, OTHER_USER):
        assert user not in repr(instance_state)
        assert user not in repr(module_state)


def test_the_event_loop_and_shared_clients_survive_warm_invocations(fakes: Fakes) -> None:
    """One loop per instance: deps built on the first invocation's loop are still on the running
    loop at the second. ``asyncio.run`` per invocation would hand them a closed one."""
    lambda_entry.handler(_sqs(_record("m-1", _job("job-1"))), None)
    lambda_entry.handler(_sqs(_record("m-2", _job("job-2"))), None)
    assert fakes.factory_calls == 1
    assert len(set(map(id, fakes.loops))) == 1
    assert not fakes.loops[0].is_closed()


def test_a_closed_loop_rebuilds_the_deps_on_the_new_one(fakes: Fakes) -> None:
    lambda_entry.handler(_sqs(_record("m-1", _job("job-1"))), None)
    assert lambda_entry._instance.loop is not None
    lambda_entry._instance.loop.close()
    lambda_entry.handler(_sqs(_record("m-2", _job("job-2"))), None)
    assert fakes.factory_calls == 2
    assert fakes.loops[0] is not fakes.loops[-1]


# --- the production factory (T2.8 wiring) ----------------------------------------------------


@pytest.fixture
def production(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    """An enabled worker on the stub backend with the production factory, cold. The process-wide
    suggestion and handle stores are fresh and dropped after: a build with ``redis_url`` set
    would otherwise leave a Redis-backed store cached for every later test."""
    monkeypatch.delenv("CONCIERGE_AGENTS_CONFIG_SECRET_ARN", raising=False)
    monkeypatch.delenv("CONCIERGE_REDIS_URL", raising=False)
    monkeypatch.setenv("CONCIERGE_WORKER_ENABLED", "true")
    monkeypatch.setattr(handles_module, "_default_store", None)
    reset_suggestion_store()
    lambda_entry.reset()
    yield monkeypatch
    lambda_entry.reset()
    reset_suggestion_store()
    get_settings.cache_clear()


def _production(**seams: Any) -> lambda_entry.DepsFactory:
    """``build_deps`` itself, with the fixtures' clock (the stub's grid and quiet hours depend on
    it) and any other injection seam."""
    return functools.partial(lambda_entry.build_deps, clock=lambda: NOW, **seams)


def test_the_production_factory_runs_a_job_to_a_push_on_the_stub_backend(
    production: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    backend = HistoryBackend({USER: regular()})
    brain = RoutineBrain()
    lambda_entry.configure(_production(model_factory=brain.factory, backend=backend))
    caplog.set_level(logging.INFO)

    response = lambda_entry.handler(_sqs(_record("m-1", _job("job-e2e", facts={}))), None)

    assert _failed(response) == []
    (line,) = _lines(caplog, "worker_outcome")
    assert line["result"] == "pushed" and line["pushed"] is True, line
    assert brain.calls == 2 and backend.history_reads == [USER]
    deps = lambda_entry._instance.deps
    assert deps is not None
    runner_deps = deps.process.keywords["deps"]  # type: ignore[attr-defined]
    assert isinstance(runner_deps.pusher, StubSuggestionPusher)
    (sent,) = runner_deps.pusher.sent
    assert sent["payload"]["suggestion_id"] == line["suggestion_id"]
    # Every stub seam, and in-process stores with no Redis configured.
    assert isinstance(runner_deps.tokens, StubRoutineTokenSource)
    assert isinstance(runner_deps.scheduler, InMemoryWakeupScheduler)
    assert isinstance(runner_deps.prechecks.claims, InMemoryClaimStore)


def test_with_no_injection_the_stub_backend_reads_no_history_without_consent(
    production: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    lambda_entry.configure(_production())
    caplog.set_level(logging.INFO)
    response = lambda_entry.handler(_sqs(_record("m-1", _job())), None)
    assert _failed(response) == []
    (line,) = _lines(caplog, "worker_outcome")
    assert line["result"] == "no_suggestion" and line["notes"] == ["no_consent"], line


def test_the_production_factory_expands_a_freed_slot_and_enqueues_its_jobs(
    production: pytest.MonkeyPatch,
) -> None:
    sqs = FakeSqs()
    production.setenv("CONCIERGE_WORKER_QUEUE_URL", "https://sqs.example/agent-jobs")
    production.setattr(SqsEnqueuer, "_sqs", lambda self: sqs)
    lambda_entry.configure(_production(audience=StubAudienceReader([USER, OTHER_USER])))
    freed = {
        "v": 1,
        "event_id": "evt-freed",
        "type": "slot_freed",
        "facts": {
            "business_id": "biz_salon_1",
            "location_id": "loc_bne_valley",
            "start_at": "2026-12-14T09:00:00+10:00",
        },
        "emitted_at": "2026-12-11T01:00:00Z",
    }

    response = lambda_entry.handler(_sqs(_record("m-freed", freed)), None)

    assert _failed(response) == []
    (call,) = sqs.calls
    jobs = [parse_job(entry["MessageBody"]) for entry in call["Entries"]]
    assert [j.user_id for j in jobs] == [USER, OTHER_USER]  # type: ignore[union-attr]
    assert {j.routine.value for j in jobs} == {"slot_opened"}  # type: ignore[union-attr]


# --- A5: a stale trigger is skipped before any model call, from the runner's own reads -------


def _slot_job(job_id: str = "job-slot") -> dict[str, Any]:
    return _job(
        job_id,
        routine="slot_opened",
        trigger="slot_freed",
        facts={
            "business_id": SHARP[0],
            "location_id": SHARP[1],
            "start_at": SHARP_SLOT.isoformat(),
        },
    )


def test_a_rebook_check_for_a_user_already_rebooked_there_is_stale_with_no_model_call(
    production: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    upcoming = visit(-3, SHARP, status=BookingStatus.CONFIRMED)
    backend = HistoryBackend({USER: [*regular(), upcoming]})
    brain = RoutineBrain()
    lambda_entry.configure(_production(model_factory=brain.factory, backend=backend))
    caplog.set_level(logging.INFO)
    facts = {"business_id": SHARP[0], "location_id": SHARP[1]}

    response = lambda_entry.handler(_sqs(_record("m-1", _job("job-booked", facts=facts))), None)

    assert _failed(response) == []
    (line,) = _lines(caplog, "worker_outcome")
    assert (line["result"], line["skip_reason"]) == ("skipped", "trigger_stale"), line
    assert brain.calls == 0


def test_a_freed_slot_that_is_no_longer_free_is_stale_with_no_model_call(
    production: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    backend = HistoryBackend({USER: regular()}, no_slots=True)
    brain = RoutineBrain()
    lambda_entry.configure(_production(model_factory=brain.factory, backend=backend))
    caplog.set_level(logging.INFO)

    response = lambda_entry.handler(_sqs(_record("m-1", _slot_job())), None)

    assert _failed(response) == []
    (line,) = _lines(caplog, "worker_outcome")
    assert (line["result"], line["skip_reason"]) == ("skipped", "trigger_stale"), line
    assert brain.calls == 0


def test_a_freed_slot_still_free_goes_on_to_the_brain(
    production: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    backend = HistoryBackend({USER: regular()})
    brain = RoutineBrain()
    lambda_entry.configure(_production(model_factory=brain.factory, backend=backend))
    caplog.set_level(logging.INFO)

    lambda_entry.handler(_sqs(_record("m-1", _slot_job())), None)

    (line,) = _lines(caplog, "worker_outcome")
    assert line["result"] == "pushed", line
    assert brain.calls == 2


def test_the_trigger_check_reads_no_history_without_consent(
    production: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """INV-003: the stale check reads bookings only under the consent read in this run."""
    backend = HistoryBackend({USER: regular()})
    backend.consent[USER] = False
    lambda_entry.configure(_production(model_factory=RoutineBrain().factory, backend=backend))
    caplog.set_level(logging.INFO)

    lambda_entry.handler(_sqs(_record("m-1", _slot_job())), None)

    (line,) = _lines(caplog, "worker_outcome")
    assert line["result"] == "no_suggestion" and line["notes"] == ["no_consent"], line
    assert backend.history_reads == []


_REAL = {
    "CONCIERGE_USE_STUB_TOOLS": "false",
    "CONCIERGE_BACKEND_BASE_URL": "https://be.example",
    "CONCIERGE_REDIS_URL": "redis://localhost:6379/0",
    "CONCIERGE_ROUTINE_SERVICE_SECRET": "s" * 32,
    "CONCIERGE_ROUTINE_SCHEDULER_TARGET_ARN": "arn:aws:sqs:us-east-1:000000000000:agent-jobs",
    "CONCIERGE_ROUTINE_SCHEDULER_ROLE_ARN": "arn:aws:iam::000000000000:role/scheduler",
    "CONCIERGE_ROUTINE_SUGGESTION_ID_KEY": "k" * 32,
    "CONCIERGE_ROUTINE_SCHEDULER_GROUP": "dev-concierge-routines",
}


async def _held_by_go(facts: Any) -> bool:
    """A stand-in for a real waitlist-held read: any injected predicate counts as one."""
    return False


def test_a_real_backend_worker_refuses_at_cold_start_naming_every_gap(
    production: pytest.MonkeyPatch,
) -> None:
    production.setenv("CONCIERGE_USE_STUB_TOOLS", "false")
    with pytest.raises(lambda_entry.WorkerNotConfigured) as refused:
        lambda_entry.handler(_sqs(_record("m-1", _job())), None)
    message = str(refused.value)
    for gap in (
        "CONCIERGE_BACKEND_BASE_URL",
        "CONCIERGE_REDIS_URL",
        "CONCIERGE_ROUTINE_SERVICE_SECRET",
        "CONCIERGE_ROUTINE_SCHEDULER_TARGET_ARN",
        "opt-in reader",
        "time zone reader",
        "audience reader",
        "CONCIERGE_ROUTINE_SUGGESTION_ID_KEY",
        "CONCIERGE_ROUTINE_SCHEDULER_GROUP",
        "waitlist-held slot predicate",
    ):
        assert gap in message, (gap, message)
    # Nothing cached: the next invocation tries the cold start again.
    assert lambda_entry._instance.deps is None


@pytest.mark.parametrize("unset", sorted(set(_REAL) - {"CONCIERGE_USE_STUB_TOOLS"}))
def test_each_missing_setting_alone_refuses_a_real_backend_worker(
    production: pytest.MonkeyPatch, unset: str
) -> None:
    for name, value in _REAL.items():
        production.setenv(name, value)
    production.delenv(unset)
    get_settings.cache_clear()
    with pytest.raises(lambda_entry.WorkerNotConfigured, match=unset):
        lambda_entry.build_deps(
            get_settings(),
            preferences=StubPreferences(),
            timezones=StubTimezones(),
            audience=StubAudienceReader(),
            slot_held=_held_by_go,
        )


def test_a_fully_configured_real_backend_worker_wires_the_real_seams(
    production: pytest.MonkeyPatch,
) -> None:
    for name, value in _REAL.items():
        production.setenv(name, value)
    get_settings.cache_clear()
    deps = lambda_entry.build_deps(
        get_settings(),
        preferences=StubPreferences(),
        timezones=StubTimezones(),
        audience=StubAudienceReader(),
        slot_held=_held_by_go,
    )
    runner_deps = deps.process.keywords["deps"]  # type: ignore[attr-defined]
    assert deps.expand.keywords["deps"] is runner_deps  # type: ignore[attr-defined]
    assert isinstance(runner_deps.tokens, HttpRoutineTokenSource) and runner_deps.tokens.configured
    assert isinstance(runner_deps.scheduler, EventBridgeWakeupScheduler)
    assert runner_deps.scheduler._group == "dev-concierge-routines"
    assert runner_deps.scheduler._target_arn == _REAL["CONCIERGE_ROUTINE_SCHEDULER_TARGET_ARN"]
    assert isinstance(runner_deps.pusher, HttpSuggestionPusher)
    assert isinstance(runner_deps.prechecks.claims, RedisClaimStore)
    assert runner_deps.slot_held is _held_by_go
    assert runner_deps.suggestion_id_key == b"k" * 32


def test_a_real_backend_worker_without_a_waitlist_held_predicate_refuses(
    production: pytest.MonkeyPatch,
) -> None:
    """F10: with ``never_held`` a slot Go holds for the waitlist would be offered to others."""
    for name, value in _REAL.items():
        production.setenv(name, value)
    get_settings.cache_clear()
    with pytest.raises(lambda_entry.WorkerNotConfigured, match="waitlist-held") as refused:
        lambda_entry.build_deps(
            get_settings(),
            preferences=StubPreferences(),
            timezones=StubTimezones(),
            audience=StubAudienceReader(),
        )
    assert "CONCIERGE_ROUTINE_SUGGESTION_ID_KEY" not in str(refused.value), "that gap alone"


def _rebook_push(production: pytest.MonkeyPatch, job_id: str) -> str:
    """One cold instance, one rebook job through the production factory: the suggestion id its
    push carried."""
    lambda_entry.reset()
    get_settings.cache_clear()
    backend = HistoryBackend({USER: regular()})
    lambda_entry.configure(_production(model_factory=RoutineBrain().factory, backend=backend))
    response = lambda_entry.handler(_sqs(_record("m-1", _job(job_id, facts={}))), None)
    assert _failed(response) == []
    deps = lambda_entry._instance.deps
    assert deps is not None
    (sent,) = deps.process.keywords["deps"].pusher.sent  # type: ignore[attr-defined]
    return str(sent["payload"]["suggestion_id"])


def test_with_a_suggestion_id_key_a_retried_job_derives_the_same_id(
    production: pytest.MonkeyPatch,
) -> None:
    production.setenv("CONCIERGE_ROUTINE_SUGGESTION_ID_KEY", "k" * 32)
    first = _rebook_push(production, "job-retry")
    again = _rebook_push(production, "job-retry")  # a new instance: the retry after a push
    other = _rebook_push(production, "job-other")
    assert first.startswith("sg_") and first == again
    assert other != first


def test_with_no_suggestion_id_key_the_stub_worker_makes_a_random_id(
    production: pytest.MonkeyPatch,
) -> None:
    production.delenv("CONCIERGE_ROUTINE_SUGGESTION_ID_KEY", raising=False)
    first = _rebook_push(production, "job-retry")
    again = _rebook_push(production, "job-retry")
    assert first != again and not first.startswith("sg_")


def test_a_non_sqs_event_is_refused(fakes: Fakes) -> None:
    with pytest.raises(ValueError, match="Records"):
        lambda_entry.handler({"detail": {}}, None)


# --- SQS enqueuer -----------------------------------------------------------------------------


class FakeSqs:
    def __init__(self, failed: list[dict[str, Any]] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.failed = failed or []

    def send_message_batch(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return {"Successful": [], "Failed": self.failed}


def _jobs(count: int) -> list[Job]:
    jobs = []
    for index in range(count):
        parsed = parse_job(json.dumps(_job(f"job:{index}.x", f"user-{index}")))
        assert isinstance(parsed, Job)
        jobs.append(parsed)
    return jobs


async def test_the_enqueuer_sends_job_bodies_that_parse_back_in_batches_of_ten() -> None:
    client = FakeSqs()
    jobs = _jobs(12)
    await SqsEnqueuer("https://sqs.example/agent-jobs", client=client)(jobs)
    assert [len(call["Entries"]) for call in client.calls] == [10, 2]
    assert {call["QueueUrl"] for call in client.calls} == {"https://sqs.example/agent-jobs"}
    bodies = [entry["MessageBody"] for call in client.calls for entry in call["Entries"]]
    assert [parse_job(body) for body in bodies] == jobs
    assert [entry["Id"] for entry in client.calls[0]["Entries"]] == [str(i) for i in range(10)]


async def test_the_enqueuer_raises_when_sqs_refuses_an_entry() -> None:
    client = FakeSqs(failed=[{"Id": "0", "Code": "InternalError", "SenderFault": False}])
    with pytest.raises(EnqueueError, match="InternalError"):
        await SqsEnqueuer("https://sqs.example/q", client=client)(_jobs(1))


async def test_the_enqueuer_needs_a_queue_but_not_for_nothing() -> None:
    client = FakeSqs()
    await SqsEnqueuer("", client=client)([])
    with pytest.raises(EnqueueError, match="CONCIERGE_WORKER_QUEUE_URL"):
        await SqsEnqueuer("", client=client)(_jobs(1))
    assert client.calls == []


def test_the_queue_url_is_a_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONCIERGE_WORKER_QUEUE_URL", "https://sqs.example/agent-jobs")
    assert Settings().worker_queue_url == "https://sqs.example/agent-jobs"
    monkeypatch.delenv("CONCIERGE_WORKER_QUEUE_URL")
    assert Settings().worker_queue_url == ""


# --- local smoke run --------------------------------------------------------------------------


def test_the_local_entry_runs_one_event_through_the_handler(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("CONCIERGE_AGENTS_CONFIG_SECRET_ARN", raising=False)
    monkeypatch.setenv("CONCIERGE_WORKER_ENABLED", "true")
    event_file = tmp_path / "event.json"
    event_file.write_text(
        json.dumps(_sqs(_record("m-1", _job()), _record("m-2", _event()), _record("m-3", "x")))
    )
    lambda_entry.reset()
    try:
        assert lambda_entry.main(["--event", str(event_file)]) == 0
    finally:
        lambda_entry.reset()
        get_settings.cache_clear()
    assert json.loads(capsys.readouterr().out) == {"batchItemFailures": []}
