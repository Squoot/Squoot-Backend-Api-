"""The brain's usage log names the model that ran, on a keyed provider too (audit 2026-10-14).

Every ``llm usage node=agent model= ...`` line in dev had an empty model: the log read the tier's
Bedrock id (``Settings.model_id``), and dev runs the tier on a keyed provider (DeepSeek), whose
model id lives in that provider's own settings (``provider_credentials``). Driven through the real
graph with a scripted model, as ``test_token_usage_attribution`` is.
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

PROVIDER_MODEL = "deepseek-v4-flash"
USAGE = {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18}


@pytest.fixture(autouse=True)
def _dev_provider(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Dev's shape: the fast tier on DeepSeek, no Bedrock model configured at all."""
    for name, value in {
        "CONCIERGE_MODEL_PROVIDER_FAST": "deepseek",
        "CONCIERGE_DEEPSEEK_API_KEY": "sk-test-key",
        "CONCIERGE_DEEPSEEK_BASE_URL": "https://api.deepseek.com",
        "CONCIERGE_DEEPSEEK_MODEL_FAST": PROVIDER_MODEL,
        "CONCIERGE_BEDROCK_MODEL_FAST": "",
    }.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class _Scripted:
    def __init__(self, reply: AIMessage) -> None:
        self._reply = reply

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        return self._reply


async def _logged_model(reply: AIMessage, caplog: pytest.LogCaptureFixture) -> str:
    graph = build_graph(
        StubBackend(now=datetime(2026, 7, 17, 12, 0, tzinfo=UTC)),
        checkpointer=InMemorySaver(),
        model_factory=lambda tier, tools: _Scripted(reply),
    )
    with caplog.at_level(logging.INFO, logger="concierge.brain.graph"):
        await graph.ainvoke(
            {"messages": [{"role": "user", "content": "hi"}], "pending_confirmation": None},
            config={
                "configurable": {
                    PRINCIPAL_CONFIG_KEY: Principal(user_id="u1"),
                    "thread_id": "u1:sess-1",
                }
            },
        )
    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("llm usage")]
    return line.split(" model=", 1)[1].split(" ", 1)[0]


async def test_a_keyed_provider_logs_its_own_model_id(caplog: pytest.LogCaptureFixture) -> None:
    assert get_settings().model_id(ModelTier.FAST) == "", "precondition: no Bedrock id"
    reply = AIMessage(content="Sure.", usage_metadata=USAGE)

    assert await _logged_model(reply, caplog) == PROVIDER_MODEL


async def test_the_model_the_provider_reports_is_the_one_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """What answered, as the provider named it, over what was asked for."""
    reply = AIMessage(
        content="Sure.",
        usage_metadata=USAGE,
        response_metadata={"model_name": "deepseek-v4-flash-0901"},
    )

    assert await _logged_model(reply, caplog) == "deepseek-v4-flash-0901"
