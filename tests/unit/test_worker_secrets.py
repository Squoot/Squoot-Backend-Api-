"""The Lambda worker's cold-start secrets loader (concierge-agent-parity T2.13, finding F15).

Lambda has no ECS ``secrets[]``: the worker exports the agents-config secret into the environment
itself, before ``Settings`` is first built, and never logs a value.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator

import pytest

from concierge.config import get_settings
from concierge.config import secrets as secrets_module
from concierge.config.secrets import (
    SECRET_ARN_ENV,
    SecretsLoadError,
    load_secrets_into_env,
)
from concierge.worker import lambda_entry
from concierge.worker.handler import WorkerDeps
from concierge.worker.jobs import Job
from concierge.worker.outcome import Outcome, Result, user_ref

ARN = "arn:aws:secretsmanager:us-east-1:000000000000:secret:squoot-dev-agents-config-AbCdEf"
SECRET_VALUE = "sk-very-secret-value-0123456789"


class Fetcher:
    def __init__(self, payload: str | Exception) -> None:
        self.payload = payload
        self.calls: list[str] = []

    def __call__(self, arn: str) -> str:
        self.calls.append(arn)
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


@pytest.fixture(autouse=True)
def _fresh_settings() -> Iterator[None]:
    yield
    get_settings.cache_clear()


def test_no_arn_is_a_no_op() -> None:
    fetch = Fetcher(json.dumps({"CONCIERGE_X": "y"}))
    env: dict[str, str] = {}
    assert load_secrets_into_env(fetch=fetch, environ=env) == ()
    assert env == {} and fetch.calls == []
    env = {SECRET_ARN_ENV: "  "}
    assert load_secrets_into_env(fetch=fetch, environ=env) == ()
    assert fetch.calls == []


def test_the_secret_is_exported_with_svc_agents_key_names() -> None:
    fetch = Fetcher(
        json.dumps(
            {
                "DEEPSEEK_API_KEY": SECRET_VALUE,
                "CONCIERGE_MODEL_PROVIDER_FAST": "deepseek",
                "LANGFUSE_PUBLIC_KEY": "pk-1",
            }
        )
    )
    env = {SECRET_ARN_ENV: ARN}
    exported = load_secrets_into_env(fetch=fetch, environ=env)
    assert fetch.calls == [ARN]
    assert env["CONCIERGE_DEEPSEEK_API_KEY"] == SECRET_VALUE  # the svc_agents rename
    assert "DEEPSEEK_API_KEY" not in env
    assert env["CONCIERGE_MODEL_PROVIDER_FAST"] == "deepseek"
    assert env["LANGFUSE_PUBLIC_KEY"] == "pk-1"
    assert set(exported) == {
        "CONCIERGE_DEEPSEEK_API_KEY",
        "CONCIERGE_MODEL_PROVIDER_FAST",
        "LANGFUSE_PUBLIC_KEY",
    }


def test_the_functions_own_environment_wins_over_the_blob() -> None:
    fetch = Fetcher(json.dumps({"CONCIERGE_WORKER_ENABLED": "true", "CONCIERGE_A": "from-blob"}))
    env = {SECRET_ARN_ENV: ARN, "CONCIERGE_WORKER_ENABLED": "false", "CONCIERGE_A": ""}
    assert load_secrets_into_env(fetch=fetch, environ=env) == ("CONCIERGE_A",)
    assert env["CONCIERGE_WORKER_ENABLED"] == "false"
    assert env["CONCIERGE_A"] == "from-blob"  # empty counts as unset


def test_exported_values_reach_settings_built_afterwards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SECRET_ARN_ENV, ARN)
    monkeypatch.setenv("CONCIERGE_WORKER_QUEUE_URL", "")  # restored by monkeypatch afterwards
    get_settings()  # built too early: the loader must still win
    load_secrets_into_env(fetch=Fetcher(json.dumps({"CONCIERGE_WORKER_QUEUE_URL": "https://q"})))
    assert get_settings().worker_queue_url == "https://q"


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        (RuntimeError(f"AccessDenied for {SECRET_VALUE}"), "RuntimeError"),
        (f"not json {SECRET_VALUE}", "not JSON"),
        (json.dumps([SECRET_VALUE]), "not a JSON object"),
        (json.dumps({"CONCIERGE_OK": "fine", "CONCIERGE_N": 5}), "not a string"),
        (json.dumps({"BAD NAME": SECRET_VALUE}), "not a valid env var name"),
    ],
)
def test_a_named_secret_that_cannot_be_used_fails_fast_without_its_value(
    payload: str | Exception, match: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    env = {SECRET_ARN_ENV: ARN}
    with pytest.raises(SecretsLoadError, match=match) as raised:
        load_secrets_into_env(fetch=Fetcher(payload), environ=env)
    assert env == {SECRET_ARN_ENV: ARN}  # nothing half-loaded
    assert SECRET_VALUE not in str(raised.value)
    assert SECRET_VALUE not in caplog.text
    if not isinstance(payload, Exception):
        assert raised.value.__cause__ is None  # a bad document is never chained into the error


def test_values_are_never_logged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    env = {SECRET_ARN_ENV: ARN}
    load_secrets_into_env(
        fetch=Fetcher(json.dumps({"DEEPSEEK_API_KEY": SECRET_VALUE})), environ=env
    )
    assert "CONCIERGE_DEEPSEEK_API_KEY" in caplog.text  # names are logged ...
    assert SECRET_VALUE not in caplog.text  # ... values never


# --- wired into the Lambda cold start ---------------------------------------------------------


@pytest.fixture
def cold_instance(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[Job]]:
    processed: list[Job] = []

    async def process(job: Job) -> Outcome:
        processed.append(job)
        return Outcome(
            job.job_id, "rebook_check", "scheduled", user_ref(job.user_id), Result.SKIPPED
        )

    async def expand(event: object) -> tuple[Job, ...]:
        return ()

    async def enqueue(jobs: object) -> None:
        return None

    lambda_entry.reset()
    lambda_entry.configure(lambda settings: WorkerDeps(process, expand, enqueue))  # type: ignore[arg-type]
    yield processed
    lambda_entry.reset()


def _batch() -> dict[str, object]:
    job = {
        "v": 1,
        "job_id": "job-1",
        "user_id": "user-1",
        "routine": "rebook_check",
        "trigger": "scheduled",
        "facts": {},
        "emitted_at": "2026-12-11T01:00:00Z",
    }
    return {"Records": [{"messageId": "m-1", "body": json.dumps(job)}]}


def test_the_cold_start_loads_secrets_once_before_settings(
    monkeypatch: pytest.MonkeyPatch, cold_instance: list[Job]
) -> None:
    """The kill switch is read from Settings; Settings sees the secret's value, so the load ran
    first. A warm invocation does not fetch again."""
    fetch = Fetcher(json.dumps({"CONCIERGE_WORKER_ENABLED": "true"}))
    monkeypatch.setattr(secrets_module, "secretsmanager_fetcher", lambda: fetch)
    monkeypatch.setenv(SECRET_ARN_ENV, ARN)
    monkeypatch.setenv("CONCIERGE_WORKER_ENABLED", "")
    lambda_entry.handler(_batch(), None)
    lambda_entry.handler(_batch(), None)
    assert fetch.calls == [ARN]
    assert len(cold_instance) == 2


def test_a_failed_cold_start_raises_and_is_retried_next_invocation(
    monkeypatch: pytest.MonkeyPatch, cold_instance: list[Job]
) -> None:
    fetch = Fetcher(RuntimeError("throttled"))
    monkeypatch.setattr(secrets_module, "secretsmanager_fetcher", lambda: fetch)
    monkeypatch.setenv(SECRET_ARN_ENV, ARN)
    for _ in range(2):
        with pytest.raises(SecretsLoadError):
            lambda_entry.handler(_batch(), None)
    assert len(fetch.calls) == 2
    assert cold_instance == []


def test_no_arn_means_the_cold_start_never_touches_secrets_manager(
    monkeypatch: pytest.MonkeyPatch, cold_instance: list[Job]
) -> None:
    def boom() -> object:
        raise AssertionError("Secrets Manager must not be reached without an ARN")

    monkeypatch.setattr(secrets_module, "secretsmanager_fetcher", boom)
    monkeypatch.delenv(SECRET_ARN_ENV, raising=False)
    monkeypatch.setenv("CONCIERGE_WORKER_ENABLED", "true")
    response = lambda_entry.handler(_batch(), None)
    assert response == {"batchItemFailures": []}
    assert len(cold_instance) == 1
