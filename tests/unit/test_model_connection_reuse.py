"""The brain's connections to the model provider are kept and reused (``brain-voice-warm-path``
FR-001, FR-003, FR-004, FR-006; TC-001-TC-003, TC-005, TC-006).

Asserted on a real socket: every client here is the one ``build_model`` builds, and it dials a real
loopback server (``_fake_http``) that counts the TCP connections it accepts. An idle gap is made by
moving only the connection pool's clock (``ShiftedClock``), never by sleeping 30 s.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import httpcore
import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.brain.model import build_model
from concierge.config import MODALITY_CONFIG_KEY, ModelTier, Settings
from concierge.observability import connections
from concierge.tools.backend import StubBackend
from concierge.tools.backend_http import HttpBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from ._fake_http import FakeHttpServer, text_reply, tool_call_reply
from ._warm_path import (
    CONNECTIONS_LOGGER,
    ShiftedClock,
    deepseek_env,
    keepalive_of,
    lines,
    mantle_env,
    openai_env,
    reset_model_state,
)

NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)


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
def clock(monkeypatch: pytest.MonkeyPatch) -> ShiftedClock:
    shifted = ShiftedClock()
    monkeypatch.setattr(httpcore._async.http11, "time", shifted)
    return shifted


@pytest.fixture
def no_mint(monkeypatch: pytest.MonkeyPatch) -> None:
    from concierge.brain.model import _BedrockBearerAuth

    monkeypatch.setattr(_BedrockBearerAuth, "_mint", lambda self: "bedrock-bearer")


def _surface(name: str, monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    {"mantle": mantle_env, "openai": openai_env, "deepseek": deepseek_env}[name](monkeypatch, url)


# --- TC-001 ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("surface", ["mantle", "openai", "deepseek"])
def test_every_openai_compatible_model_client_keeps_idle_connections_for_the_configured_lifetime(
    monkeypatch: pytest.MonkeyPatch, surface: str
) -> None:
    """FR-001, A1: 90 s by default, the configured value otherwise, on every OpenAI-compatible
    surface. And the SDK really sends through these clients: a pool set on a client the SDK
    ignores would keep nothing."""
    _surface(surface, monkeypatch, "http://provider.test")
    model: Any = build_model(ModelTier.FAST)

    assert keepalive_of(model.http_async_client) == 90.0
    assert keepalive_of(model.http_client) == 90.0
    assert model.root_async_client._client is model.http_async_client
    assert model.root_client._client is model.http_client

    monkeypatch.setenv("CONCIERGE_OUTBOUND_KEEPALIVE_SECONDS", "75")
    reset_model_state()
    assert keepalive_of(build_model(ModelTier.FAST).http_async_client) == 75.0  # type: ignore[attr-defined]


@pytest.mark.parametrize("value", ["59", "121", "5"])
def test_an_idle_lifetime_outside_60_to_120_seconds_is_refused_at_startup(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("CONCIERGE_OUTBOUND_KEEPALIVE_SECONDS", value)
    with pytest.raises(ValueError, match="outbound_keepalive_seconds"):
        Settings()


# --- TC-002 ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("surface", ["mantle", "openai", "deepseek"])
@pytest.mark.usefixtures("no_mint")
async def test_two_model_requests_30_seconds_apart_share_one_connection(
    monkeypatch: pytest.MonkeyPatch, provider: FakeHttpServer, clock: ShiftedClock, surface: str
) -> None:
    """FR-001: a press 30 s after the last finds the connection the last one used. Streamed
    replies, as every turn's are: the reply has to be read to its end for its connection to go
    back to the pool (``connections._DrainOnClose``)."""
    _surface(surface, monkeypatch, provider.url)
    model = build_model(ModelTier.FAST)

    await model.ainvoke("hi")
    clock.advance(30)
    await model.ainvoke("hi again")

    assert len(provider.chat_requests()) == 2
    assert provider.connections == 1


@pytest.mark.usefixtures("no_mint")
async def test_control_past_the_idle_lifetime_the_next_request_connects_again(
    monkeypatch: pytest.MonkeyPatch, provider: FakeHttpServer, clock: ShiftedClock
) -> None:
    """Positive control for the test above: the shifted clock does reach the pool. Idle for longer
    than the lifetime, the connection is gone."""
    openai_env(monkeypatch, provider.url)
    model = build_model(ModelTier.FAST)

    await model.ainvoke("hi")
    clock.advance(91)
    await model.ainvoke("hi again")

    assert provider.connections == 2


async def test_control_a_streamed_reply_left_unfinished_loses_its_connection(
    monkeypatch: pytest.MonkeyPatch, provider: FakeHttpServer
) -> None:
    """Positive control for the drain: the same SDK on a client with the long pool but without the
    drain opens a connection per reply, because it stops reading at ``[DONE]``. The idle lifetime
    alone would not have kept a single connection."""
    from langchain_openai import ChatOpenAI
    from pydantic import SecretStr

    model = ChatOpenAI(
        model="m",
        base_url=f"{provider.url}/v1",
        api_key=SecretStr("sk"),
        streaming=True,
        http_async_client=httpx.AsyncClient(limits=connections.connection_limits(90.0)),
        http_client=httpx.Client(),
        http_socket_options=(),
    )

    await model.ainvoke("hi")
    await model.ainvoke("hi again")

    assert provider.connections == 2


# --- TC-003 ---------------------------------------------------------------------------------------


def _converse_class(script: list[AIMessage], built: list[Any]) -> type:
    from langchain_aws import ChatBedrockConverse

    class _ScriptedConverse(ChatBedrockConverse):
        """The real class, built the real way (boto3 clients and all), answering from a script
        instead of AWS: what is counted is construction, not the wire."""

        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            built.append(self)

        def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **_: Any):  # type: ignore[no-untyped-def]
            reply = script.pop(0) if script else AIMessage(content="Anything else?")
            return ChatResult(generations=[ChatGeneration(message=reply)])

    return _ScriptedConverse


def _read(n: int) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": "list_categories", "args": {}, "id": f"c{n}", "type": "tool_call"}],
    )


async def test_the_runtime_surface_builds_one_client_per_tier_not_per_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-006, A2: through the production builder, a voice turn of three agent passes is served by
    one ``ChatBedrockConverse`` (and so one boto3 client and one urllib3 pool), and the next turn
    by the same one. It was a new client, and a new pool, on every pass."""
    import langchain_aws

    monkeypatch.setenv("CONCIERGE_BEDROCK_ENDPOINT", "runtime")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_FAST", "us.anthropic.claude-haiku-4-5")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_DEEP", "us.anthropic.claude-sonnet-4-5")
    monkeypatch.setenv("CONCIERGE_MODEL_PROVIDER_FAST", "")
    monkeypatch.setenv("CONCIERGE_MODEL_PROVIDER_DEEP", "")
    reset_model_state()
    built: list[Any] = []
    script = [_read(1), _read(2), AIMessage(content="Here are the categories."), _read(3)]
    monkeypatch.setattr(langchain_aws, "ChatBedrockConverse", _converse_class(script, built))
    graph = build_graph(StubBackend(now=NOW), checkpointer=InMemorySaver())
    config = {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: Principal(user_id="u1"),
            "thread_id": "u1:s1",
            MODALITY_CONFIG_KEY: "voice",
        }
    }

    first = await graph.ainvoke({"messages": [HumanMessage("what can I book?")]}, config)
    assert first["messages"][-1].content == "Here are the categories."
    assert len(built) == 1, "three passes, one client"
    client = built[0].client

    await graph.ainvoke({"messages": [HumanMessage("and nails?")]}, config)
    assert len(built) == 1, "the next turn reuses it too"
    assert built[0].client is client


# --- TC-005 ---------------------------------------------------------------------------------------


async def test_a_connection_the_far_end_closed_is_replaced_not_failed(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """FR-003, EC-001: a provider that closes an idle connection sooner than the brain's lifetime
    costs a new connection, never a failed call. The new connection is recorded (FR-022)."""
    import asyncio

    caplog.set_level("INFO", logger=CONNECTIONS_LOGGER)
    with FakeHttpServer(idle_close_after=0.3) as provider:
        openai_env(monkeypatch, provider.url)
        model = build_model(ModelTier.FAST)

        await model.ainvoke("hi")
        await asyncio.sleep(0.8)
        second = await model.ainvoke("hi again")

    assert second.content == text_reply()["content"]
    assert provider.connections == 2
    assert (
        lines(caplog, CONNECTIONS_LOGGER).count("outbound connection opened destination=model") == 2
    )


# --- TC-006 ---------------------------------------------------------------------------------------


async def test_turns_of_different_callers_share_the_process_pool(
    monkeypatch: pytest.MonkeyPatch, provider: FakeHttpServer
) -> None:
    """FR-004: one pool per destination per process. Two callers' turns, each a model request,
    a backend read and a model request, go over one connection to the provider and one to
    squoot_be: the second caller's turn reuses the first caller's connections."""
    openai_env(monkeypatch, provider.url)
    with FakeHttpServer(json_routes={"/v1/me/appointments": []}) as squoot_be:
        backend = HttpBackend(base_url=squoot_be.url)
        graph = build_graph(backend, checkpointer=InMemorySaver())
        bookings = tool_call_reply("my_bookings", {}, "call_bookings")
        provider.replies = [bookings, text_reply("Nothing booked."), bookings, text_reply("None.")]

        for caller in ("caller-a", "caller-b"):
            config = {
                "configurable": {
                    PRINCIPAL_CONFIG_KEY: Principal(user_id=caller, access_token=f"tok-{caller}"),
                    "thread_id": f"{caller}:s1",
                    MODALITY_CONFIG_KEY: "voice",
                }
            }
            result = await graph.ainvoke({"messages": [HumanMessage("what have I got?")]}, config)
            assert result["messages"][-1].content in {"Nothing booked.", "None."}

        assert len(provider.chat_requests()) == 4
        assert len([r for r in squoot_be.requests if r.path.startswith("/v1/me/appointments")]) == 2
        assert provider.connections == 1
        assert squoot_be.connections == 1
