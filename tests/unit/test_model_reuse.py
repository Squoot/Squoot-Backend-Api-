"""Each tier's tool-bound model is built once per process and reused, and reuse changes nothing a
pass sends (``brain-voice-warm-path`` FR-005-FR-007, INV-004, EC-017; TC-007-TC-009, TC-030,
TC-039).

Through the production builder (``build_graph`` with no ``model_factory``), with the model's own
HTTP client dialling a loopback provider (``_fake_http``), so what is compared in TC-009 is the
bytes each pass actually sent.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain import model as model_module
from concierge.brain.graph import build_graph
from concierge.brain.model import build_model
from concierge.config import MODALITY_CONFIG_KEY, ModelTier, get_settings
from concierge.tools import SIDE_EFFECTING_TOOLS, build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from ._fake_http import FakeHttpServer, text_reply, tool_call_reply
from ._warm_path import deepseek_env, mantle_env, openai_env, reset_model_state

NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
HOLD_ARGS = {
    "business_id": "biz_salon_1",
    "service": "Men's Haircut",
    "staff_name": "Geoffrey",
    "start_at": (NOW + timedelta(hours=3)).isoformat(),
    "location_id": "loc_bne_valley",
}
# Three passes, the third escalated to deep on a typed turn: two reads, then the hold.
THREE_PASSES = [
    tool_call_reply("list_categories", {}, "call_read_1"),
    tool_call_reply("list_categories", {}, "call_read_2"),
    tool_call_reply("hold_create_booking", HOLD_ARGS, "call_hold_1"),
]


@pytest.fixture(autouse=True)
def _fresh() -> Iterator[None]:
    reset_model_state()
    yield
    reset_model_state()


@pytest.fixture
def provider() -> Iterator[FakeHttpServer]:
    with FakeHttpServer() as server:
        yield server


@pytest.fixture
def bindings(monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    """How many times a tool catalog was bound, per model id: one bind is one model build."""
    from langchain_openai import ChatOpenAI

    counted: Counter[str] = Counter()
    original = ChatOpenAI.bind_tools

    def counting(self: Any, tools: Any, **kwargs: Any) -> Any:
        counted[self.model_name] += 1
        return original(self, tools, **kwargs)

    monkeypatch.setattr(ChatOpenAI, "bind_tools", counting)
    return counted


def _config(thread: str = "u1:s1", modality: str = "text") -> dict[str, Any]:
    return {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: Principal(user_id="u1"),
            "thread_id": thread,
            MODALITY_CONFIG_KEY: modality,
        }
    }


def _model_of(body: dict[str, Any]) -> str:
    return str(body["model"])


# --- TC-007 ---------------------------------------------------------------------------------------


async def test_each_tier_is_built_once_per_process_across_passes_and_turns(
    monkeypatch: pytest.MonkeyPatch, provider: FakeHttpServer, bindings: Counter[str]
) -> None:
    """FR-005: a typed turn of three passes (fast, fast, then deep), a question at the gate it
    arms, and a second turn: fast is built once, deep once, when it is first escalated to."""
    openai_env(monkeypatch, provider.url, fast="fake-fast", deep="fake-deep")
    provider.replies = [*THREE_PASSES, text_reply("About thirty minutes. Shall I book it?")]
    graph = build_graph(StubBackend(now=NOW), checkpointer=InMemorySaver())
    config = _config()

    first = await graph.ainvoke({"messages": [HumanMessage("book a haircut at three")]}, config)
    assert first["__interrupt__"], "precondition: the hold armed the gate"
    assert bindings == {"fake-fast": 1, "fake-deep": 1}

    await graph.ainvoke(Command(resume="how long does it take?"), config)
    await graph.ainvoke({"messages": [HumanMessage("thanks")]}, _config("u1:s2", "voice"))

    models = [_model_of(r.json()) for r in provider.chat_requests()]
    assert models.count("fake-fast") >= 3 and models.count("fake-deep") >= 2, models
    # The question at the gate is answered with the reads catalog (golden round 5, FX-10): one
    # more bind of deep's one client, for that catalog, cached like the main one.
    assert bindings == {"fake-fast": 1, "fake-deep": 2}
    assert model_module._openai_chat_model.cache_info().misses == 2


# --- TC-008 ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("surface", ["runtime", "mantle", "openai", "deepseek"])
def test_no_surface_builds_a_client_per_pass(monkeypatch: pytest.MonkeyPatch, surface: str) -> None:
    """FR-006: the per-pass call the graph makes (``build_model(tier, tools)``) builds the tier's
    client once on every surface, and hands back the same tool-bound model each pass."""
    import langchain_aws

    built: list[Any] = []
    if surface == "runtime":

        class _CountingConverse(langchain_aws.ChatBedrockConverse):
            def __init__(self, **kwargs: Any) -> None:
                super().__init__(**kwargs)
                built.append(self)

        monkeypatch.setattr(langchain_aws, "ChatBedrockConverse", _CountingConverse)
        monkeypatch.setenv("CONCIERGE_BEDROCK_ENDPOINT", "runtime")
        monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_FAST", "us.anthropic.claude-haiku-4-5")
        monkeypatch.setenv("CONCIERGE_MODEL_PROVIDER_FAST", "")
        reset_model_state()
    else:
        {"mantle": mantle_env, "openai": openai_env, "deepseek": deepseek_env}[surface](
            monkeypatch, "http://provider.test"
        )
    tools = build_tools(StubBackend(now=NOW))

    passes = [build_model(ModelTier.FAST, tools) for _ in range(3)]

    assert passes[0] is passes[1] is passes[2]
    if surface == "runtime":
        assert len(built) == 1
    else:
        caches = (model_module._mantle_chat_model, model_module._openai_chat_model)
        assert sum(cache.cache_info().misses for cache in caches) == 1


# --- TC-009 ---------------------------------------------------------------------------------------


def _fresh_every_pass(tier: ModelTier, tools: list[Any]) -> Any:
    """The behaviour before this feature: a new client and a new binding on every pass."""
    model_module._openai_chat_model.cache_clear()
    with model_module._BUILD_LOCK:
        model_module._BOUND.clear()
    return build_model(tier, tools)


async def _sent(monkeypatch: pytest.MonkeyPatch, factory: Any, modality: str) -> list[bytes]:
    with FakeHttpServer(replies=[*THREE_PASSES]) as provider:
        openai_env(monkeypatch, provider.url, fast="fake-fast", deep="fake-deep")
        graph = build_graph(
            StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=factory
        )
        await graph.ainvoke(
            {"messages": [HumanMessage("book a haircut at three")]}, _config(modality=modality)
        )
        return [r.body for r in provider.chat_requests()]


@pytest.mark.parametrize("modality", ["text", "voice"])
async def test_a_reused_model_sends_exactly_what_a_fresh_one_would(
    monkeypatch: pytest.MonkeyPatch, modality: str
) -> None:
    """FR-007: the same scripted turn, once with the production builder's reuse and once with a
    fresh build per pass, sends byte-identical requests: the same system prompt for the modality,
    the same tools and the same model per pass. A typed turn escalates on its third pass, a voice
    turn stays on fast."""
    reused = await _sent(monkeypatch, None, modality)
    fresh = await _sent(monkeypatch, _fresh_every_pass, modality)

    assert len(reused) == 3
    assert reused == fresh
    import json

    models = [json.loads(body)["model"] for body in reused]
    expected = ["fake-fast"] * 3 if modality == "voice" else ["fake-fast", "fake-fast", "fake-deep"]
    assert models == expected


# --- TC-030 ---------------------------------------------------------------------------------------


def test_a_reused_model_is_bound_to_the_one_catalog_with_no_committing_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-004: the model each tier hands back on every pass is bound to the one catalog, which
    holds no tool that commits: every side-effecting tool only holds."""
    openai_env(monkeypatch, "http://provider.test", fast="fake-fast", deep="fake-deep")
    tools = build_tools(StubBackend(now=NOW))
    catalog = [t.name for t in tools]

    for tier in (ModelTier.FAST, ModelTier.DEEP):
        bound: Any = build_model(tier, tools)
        assert build_model(tier, tools) is bound, "reused"
        names = [spec["function"]["name"] for spec in bound.kwargs["tools"]]
        assert names == catalog
        assert not [n for n in names if n.startswith(("create_", "confirm_", "reschedule_"))]
        assert all(n.startswith("hold_") for n in set(names) & SIDE_EFFECTING_TOOLS)


# --- TC-039 ---------------------------------------------------------------------------------------


async def test_a_configuration_reload_never_serves_a_model_built_from_stale_settings(
    monkeypatch: pytest.MonkeyPatch, provider: FakeHttpServer
) -> None:
    """EC-017: settings are read once per process. When they are read again (the cache cleared, as
    a new process would), the next pass is served by a model built from the new ones, not the
    model kept from before."""
    openai_env(monkeypatch, provider.url, fast="model-a")
    graph = build_graph(StubBackend(now=NOW), checkpointer=InMemorySaver())

    await graph.ainvoke({"messages": [HumanMessage("hi")]}, _config(modality="voice"))
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_FAST", "model-b")
    get_settings.cache_clear()
    await graph.ainvoke({"messages": [HumanMessage("hi again")]}, _config(modality="voice"))

    assert [_model_of(r.json()) for r in provider.chat_requests()] == ["model-a", "model-b"]
