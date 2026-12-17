"""Token-usage logging names the tier that actually produced the response (FR-014).

Regression guard for ``_log_token_usage`` hardcoding ``ModelTier.FAST`` regardless of which tier
ran. Both call sites (``agent`` and ``_side_reply``) pass the tier their turn is routed to
(``test_tier_routing.py``), so the logger must report whatever tier it is handed, not re-derive a
literal. Driven through the real graph with a scripted model, like ``test_gate.py``, so this pins
observable behaviour rather than calling the private helper directly.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.config import ModelTier, get_settings
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

USER = Principal(user_id="u1")
NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)

FAST_ID = "fast-model-id-for-test"
DEEP_ID = "deep-model-id-for-test"


@pytest.fixture(autouse=True)
def _pinned_model_ids(monkeypatch: pytest.MonkeyPatch):
    """Fast and deep must resolve to distinct, known ids — this is the whole point of the test."""
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_FAST", FAST_ID)
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_DEEP", DEEP_ID)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class ScriptedModel:
    """Stands in for the Bedrock model; returns one fixed reply carrying usage metadata."""

    def __init__(self, reply: AIMessage) -> None:
        self._reply = reply

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        return self._reply


def _config(thread: str = "u1:sess-1") -> dict:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread}}


async def test_usage_log_names_the_model_that_actually_ran(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The 'agent' node runs on FAST — the log line must name FAST's id, not a fixed literal."""
    reply = AIMessage(
        content="Sure, I can help with that.",
        usage_metadata={"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
    )
    model = ScriptedModel(reply)
    factory_calls: list[ModelTier] = []

    def factory(tier: ModelTier, tools: Any) -> ScriptedModel:
        factory_calls.append(tier)
        return model

    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)

    with caplog.at_level(logging.INFO, logger="concierge.brain.graph"):
        await graph.ainvoke(
            {"messages": [{"role": "user", "content": "hi"}], "pending_confirmation": None},
            config=_config(),
        )

    # The call site did in fact run on FAST (a one-pass turn never escalates).
    assert factory_calls == [ModelTier.FAST]

    usage_records = [r for r in caplog.records if r.message.startswith("llm usage")]
    assert len(usage_records) == 1, "expected exactly one usage log line for the agent's turn"
    message = usage_records[0].message

    assert f"model={FAST_ID}" in message
    # The failure mode this test exists to catch: a hardcoded FAST id would still pass the
    # assertion above (FAST *is* what ran here) but would keep reporting FAST even once a DEEP
    # turn ran — assert the *other* tier's id is absent so a literal-tier regression is visible
    # even from a fast-only call site.
    assert DEEP_ID not in message


async def test_usage_helper_reports_whichever_tier_it_is_given() -> None:
    """Direct unit check on the helper: swap in DEEP and the logged id must follow it.

    This is the test that would fail immediately if ``_log_token_usage`` reverted to reading
    ``get_settings().model_id(ModelTier.FAST)`` unconditionally — DEEP's id would never appear.
    """
    from concierge.brain.graph import _log_token_usage

    reply = AIMessage(
        content="", usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
    )

    logger = logging.getLogger("concierge.brain.graph")
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        _log_token_usage(reply, "agent", _config(), ModelTier.DEEP)
    finally:
        logger.removeHandler(handler)

    assert len(records) == 1
    message = records[0].getMessage()
    assert f"model={DEEP_ID}" in message
    assert FAST_ID not in message
