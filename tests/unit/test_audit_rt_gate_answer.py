"""Gate-answer audit (2026-10-14), R11: a refused answer is not an outage.

``submit_gate_answer`` spoke one line for every failed turn: "I'm having trouble reaching the
booking system". The bridge now tells a refused credential (401/403) and a throttle (429) apart
from a drop, and ``ask_the_concierge`` speaks a line for each (``test_audit_brain_refusals``); the
caller answering a confirmation question hears the same two lines, and only a network failure or a
5xx is spoken as an outage.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest

from concierge.transport.bridge import BrainBridge
from concierge.transport.delegation import DELEGATION_BUSY_MESSAGE, DELEGATION_SIGN_IN_MESSAGE
from concierge.transport.gate_answer import (
    DEFAULT_GATE_ANSWER_RECOVERY_MESSAGE,
    VerbatimTranscriptTracker,
    _build_gate_answer_handler,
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


async def _spoken(transport: httpx.MockTransport, **credential: Any) -> str:
    """What the caller hears after answering "yes" to a confirmation question."""
    tracker = VerbatimTranscriptTracker()
    tracker.record("yes")
    async with _bridge(transport) as bridge:
        handler = _build_gate_answer_handler(
            bridge=bridge,
            session_id="s1",
            credential=binding_for_tests(**credential),
            tracker=tracker,
            user_location=None,
        )
        call = _Call(answer="yes")
        await handler(call)
    (spoken,) = call.results
    return spoken


@pytest.mark.parametrize("status", [401, 403])
async def test_r11_a_gate_answer_whose_sign_in_was_refused_asks_for_a_sign_in(status: int) -> None:
    assert await _spoken(_answering(status)) == DELEGATION_SIGN_IN_MESSAGE


async def test_r11_a_gate_answer_with_a_credential_already_dead_asks_for_a_sign_in() -> None:
    assert await _spoken(_answering(200), expires_at=1.0, now=5.0) == DELEGATION_SIGN_IN_MESSAGE


async def test_r11_a_throttled_gate_answer_hears_busy_try_again() -> None:
    assert await _spoken(_answering(429)) == DELEGATION_BUSY_MESSAGE


@pytest.mark.parametrize("transport", [_answering(500), _answering(503), _unreachable()])
async def test_r11_an_outage_still_speaks_the_gate_recovery_line(
    transport: httpx.MockTransport,
) -> None:
    assert await _spoken(transport) == DEFAULT_GATE_ANSWER_RECOVERY_MESSAGE
