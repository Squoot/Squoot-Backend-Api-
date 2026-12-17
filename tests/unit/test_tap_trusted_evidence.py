"""A tapped suggestion's re-checked time and price count as support for the reply verifier
(concierge-agent-parity T2.15), so a correct restatement is not re-drafted.

Driven through the real API and graph (``/v1/chat`` with ``suggestion_id``), with the grounding
check on. The control turn drops the trusted facts and shows the verifier does flag the price,
so the pass is the evidence at work, not a check that never ran.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from concierge.api import suggestion_tap
from concierge.brain.grounding import ungrounded_claims
from concierge.config import get_settings

from .test_suggestion_tap import START, _client, _events, _SpyStore, _suggestion

RESTATEMENT = "Your Men's Haircut at QuickClips is Saturday at 10am for $30. Shall I hold it?"


@pytest.fixture
def grounded_taps(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    get_settings.cache_clear()
    monkeypatch.setenv("CONCIERGE_SUGGESTION_TAPS_ENABLED", "true")
    monkeypatch.setenv("CONCIERGE_REPLY_GROUNDING_ENABLED", "true")
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


class _Restater:
    """Restates the suggestion in words on every call (no tool call), counting the calls."""

    def __init__(self) -> None:
        self.seen: list[list[Any]] = []

    def factory(self, tier: Any, tools: Any) -> Any:
        outer = self

        class _Model:
            async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
                outer.seen.append(list(messages))
                return AIMessage(content=RESTATEMENT)

        return _Model()


async def _tap(model: _Restater) -> list[tuple[str, dict]]:
    store = _SpyStore()
    suggestion = _suggestion()
    await store.put(suggestion)
    client = _client(model, store)  # type: ignore[arg-type]
    return _events(
        client, {"session_id": "s-trust", "message": "", "suggestion_id": suggestion.suggestion_id}
    )


async def test_a_correct_restatement_of_a_live_tap_is_not_redrafted(
    grounded_taps: pytest.MonkeyPatch,
) -> None:
    model = _Restater()
    await _tap(model)
    assert len(model.seen) == 1, "no corrective pass: the time and price are trusted facts"


async def test_without_the_trusted_facts_the_same_price_is_flagged(
    grounded_taps: pytest.MonkeyPatch,
) -> None:
    grounded_taps.setattr(suggestion_tap, "_trusted_facts", lambda suggestion: "{}")
    model = _Restater()
    await _tap(model)
    assert len(model.seen) == 2, "the verifier flagged the price and asked again"


def test_the_trusted_facts_are_the_rechecked_time_and_price_only() -> None:
    facts = json.loads(suggestion_tap._trusted_facts(_suggestion()))
    assert facts == {"start_at": START.isoformat(), "price": 30.0, "currency": "AUD"}


def test_extra_evidence_supports_a_time_and_price_nothing_else_did() -> None:
    thread = [HumanMessage(content="hi"), ToolMessage(content="[]", tool_call_id="t")]
    reply = "Saturday at 10am for $30."
    assert [c.text for c in ungrounded_claims(reply, thread)] == ["10am", "$30"]
    trusted = (json.dumps({"start_at": START.isoformat(), "price": 30.0}),)
    assert ungrounded_claims(reply, thread, trusted) == []
    # It supports only what it says.
    assert [c.text for c in ungrounded_claims("Saturday at 11am for $35.", thread, trusted)] == [
        "11am",
        "$35",
    ]
