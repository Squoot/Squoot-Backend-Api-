"""A refused turn is not an outage (audit 2026-10-14, bug C).

The bridge folded every HTTP failure into ``StreamDropped``, and the delegation spoke one line for
all of them: "I'm having trouble reaching the booking system". A caller whose sign-in had lapsed
heard that the system was down and would try again forever; one throttled for a moment heard the
same. Now a 401/403 (or a credential already dead before the turn) asks the caller to reopen or
sign back in to the app, a 429 says the concierge is busy, and only a network failure or a 5xx is
spoken as an outage.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest

from concierge.transport.bridge import BrainBridge, BrainBusy, BrainUnauthorized, StreamDropped
from concierge.transport.delegation import (
    DEFAULT_DELEGATION_RECOVERY_MESSAGE,
    DELEGATION_BUSY_MESSAGE,
    DELEGATION_SIGN_IN_MESSAGE,
    _build_ask_the_concierge_handler,
)
from tests.unit._helpers import binding_for_tests
from tests.unit.test_interrupt_safety import _Call


def _answering(status: int) -> httpx.MockTransport:
    return httpx.MockTransport(lambda request: httpx.Response(status, json={"detail": "refused"}))


def _unreachable() -> httpx.MockTransport:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    return httpx.MockTransport(refuse)


@asynccontextmanager
async def _bridge(transport: httpx.MockTransport) -> AsyncIterator[BrainBridge]:
    async with httpx.AsyncClient(transport=transport, base_url="http://brain.test") as client:
        yield BrainBridge("http://brain.test", client=client)


async def _turn(transport: httpx.MockTransport) -> None:
    async with _bridge(transport) as bridge:
        async for _ in bridge.iter_turn("s1", bearer_token="t", message="find me a dentist"):
            pass


async def _spoken(transport: httpx.MockTransport, **credential: Any) -> str:
    async with _bridge(transport) as bridge:
        handler = _build_ask_the_concierge_handler(
            bridge=bridge,
            session_id="s1",
            credential=binding_for_tests(**credential),
            user_location=None,
            caller_timezone=None,
            timeout_seconds=5.0,
        )
        call = _Call(request="find me a dentist")
        await handler(call)
    (spoken,) = call.results
    return spoken


@pytest.mark.parametrize("status", [401, 403])
async def test_an_auth_refusal_is_its_own_failure_not_a_drop_alone(status: int) -> None:
    with pytest.raises(BrainUnauthorized) as refused:
        await _turn(_answering(status))
    assert refused.value.status == status
    # Still a drop to a caller that only knows drops (the gate-answer handler): the spoken turn
    # ends gracefully there as before.
    assert isinstance(refused.value, StreamDropped)


async def test_a_throttled_turn_is_busy_not_down() -> None:
    with pytest.raises(BrainBusy) as busy:
        await _turn(_answering(429))
    assert isinstance(busy.value, StreamDropped)


@pytest.mark.parametrize("transport", [_answering(500), _answering(503), _unreachable()])
async def test_an_outage_is_still_a_plain_drop(transport: httpx.MockTransport) -> None:
    with pytest.raises(StreamDropped) as dropped:
        await _turn(transport)
    assert not isinstance(dropped.value, BrainUnauthorized | BrainBusy)


@pytest.mark.parametrize("status", [401, 403])
async def test_a_caller_whose_sign_in_was_refused_is_told_to_sign_back_in(status: int) -> None:
    assert await _spoken(_answering(status)) == DELEGATION_SIGN_IN_MESSAGE


async def test_a_credential_dead_before_the_turn_asks_for_a_sign_in_too() -> None:
    assert await _spoken(_answering(200), expires_at=1.0, now=5.0) == DELEGATION_SIGN_IN_MESSAGE


async def test_a_throttled_caller_hears_busy_try_again() -> None:
    assert await _spoken(_answering(429)) == DELEGATION_BUSY_MESSAGE


@pytest.mark.parametrize("transport", [_answering(500), _answering(503), _unreachable()])
async def test_an_outage_still_speaks_the_outage_line(transport: httpx.MockTransport) -> None:
    assert await _spoken(transport) == DEFAULT_DELEGATION_RECOVERY_MESSAGE


def test_the_three_lines_say_three_different_things() -> None:
    lines = {
        DELEGATION_SIGN_IN_MESSAGE,
        DELEGATION_BUSY_MESSAGE,
        DEFAULT_DELEGATION_RECOVERY_MESSAGE,
    }
    assert len(lines) == 3
    assert "app" in DELEGATION_SIGN_IN_MESSAGE and "sign" in DELEGATION_SIGN_IN_MESSAGE.lower()
    assert "booking system" not in DELEGATION_SIGN_IN_MESSAGE
    assert "booking system" not in DELEGATION_BUSY_MESSAGE
    assert "moment" in DELEGATION_BUSY_MESSAGE
