"""The routine token client (concierge-agent-parity INV-002, A7; companions/contracts.md §5, §7).

Over a fake socket (the ``Transport`` seam): the request Go gets, and each answer's outcome.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from concierge.config import Settings
from concierge.tools.principal import PrincipalMode
from concierge.worker.jobs import Routine
from concierge.worker.push import SERVICE_SECRET_HEADER
from concierge.worker.routine_token import (
    HttpRoutineTokenSource,
    RoutineTokenFailed,
    RoutineTokenNotConfigured,
)
from concierge.worker.runner import ROUTINE_SCOPES, RoutineTokenRefused

USER = "3f0e6a52-6a1b-4b8e-9a51-2a8f9b3c1d77"
SECRET = "s" * 32


class _Transport:
    def __init__(self, status: int = 200, body: Any = None, *, error: bool = False) -> None:
        self.status = status
        self.body = body if isinstance(body, bytes) else json.dumps(body or {}).encode()
        self.error = error
        self.requests: list[dict[str, Any]] = []

    async def request(self, method: str, url: str, **kwargs: Any) -> tuple[int, bytes]:
        self.requests.append({"method": method, "url": url, **kwargs})
        if self.error:
            raise TimeoutError("no answer")
        return self.status, self.body


def _source(transport: _Transport, secret: str = SECRET) -> HttpRoutineTokenSource:
    return HttpRoutineTokenSource("http://be.internal/", secret, transport=transport)


async def test_a_token_becomes_a_read_only_principal_for_exactly_that_user() -> None:
    transport = _Transport(
        200, {"access_token": "jwt-1", "token_type": "Bearer", "expires_at": "2026-12-11T11:17Z"}
    )
    principal = await _source(transport).principal_for(USER, Routine.REBOOK_CHECK, "job-1")

    assert principal.user_id == USER and principal.access_token == "jwt-1"
    assert principal.mode is PrincipalMode.CLIENT and principal.businesses == ()
    assert principal.scopes == ROUTINE_SCOPES
    (sent,) = transport.requests
    assert sent["method"] == "POST"
    assert sent["url"] == "http://be.internal/v1/concierge/routine-token"
    assert sent["headers"] == {SERVICE_SECRET_HEADER: SECRET}
    assert sent["json"] == {"user_id": USER, "routine": "rebook_check", "job_id": "job-1"}


@pytest.mark.parametrize(("status", "reason"), [(404, "user_gone"), (403, "token_refused")])
async def test_a_gone_user_or_a_refusal_is_a_skip_reason(status: int, reason: str) -> None:
    with pytest.raises(RoutineTokenRefused) as refused:
        await _source(_Transport(status)).principal_for(USER, Routine.SLOT_OPENED, "job-1")
    assert refused.value.reason == reason


@pytest.mark.parametrize(
    "transport",
    [
        _Transport(401),
        _Transport(500),
        _Transport(202, {"access_token": "jwt"}),
        _Transport(200, {"token_type": "Bearer"}),
        _Transport(200, b"not json"),
        _Transport(error=True),
    ],
    ids=["401", "500", "202", "no-token", "not-json", "no-answer"],
)
async def test_an_auth_fault_a_server_fault_or_nonsense_raises_so_the_job_retries(
    transport: _Transport,
) -> None:
    with pytest.raises(RoutineTokenFailed):
        await _source(transport).principal_for(USER, Routine.REBOOK_CHECK, "job-1")


async def test_with_no_secret_nothing_is_asked_for() -> None:
    transport = _Transport(200, {"access_token": "jwt"})
    source = _source(transport, secret="")
    assert not source.configured
    with pytest.raises(RoutineTokenNotConfigured):
        await source.principal_for(USER, Routine.REBOOK_CHECK, "job-1")
    assert transport.requests == []


def test_it_is_built_from_the_backend_url_and_the_routine_service_secret() -> None:
    settings = Settings(backend_base_url="https://be.example", routine_service_secret=SECRET)
    assert HttpRoutineTokenSource.from_settings(settings, transport=_Transport()).configured
    assert not HttpRoutineTokenSource.from_settings(
        Settings(backend_base_url="https://be.example", routine_service_secret=""),
        transport=_Transport(),
    ).configured
