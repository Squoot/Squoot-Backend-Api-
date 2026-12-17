"""The API process warms the turn path before its first request, within a bound, and never fails to
start because of it (``brain-voice-warm-path`` FR-008-FR-012, FR-024, INV-003, INV-006; TC-010-
TC-014, TC-025, TC-029, TC-032, TC-034, TC-035).

Through ``api.lifespan``, the function uvicorn runs, with the production model builder dialling a
loopback provider (``_fake_http``). The mantle bearer mint is the one stand-in: it would otherwise
read AWS credentials.
"""

from __future__ import annotations

import asyncio
import importlib.abc
import json
import logging
import sys
import threading
import time
from collections import Counter
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

import concierge.api as api
from concierge.api import warm_up as warm_up_module
from concierge.api.warm_up import warm_up
from concierge.brain import model as model_module
from concierge.brain.model import _BedrockBearerAuth
from concierge.config import ModelTier
from concierge.observability import connections
from concierge.tools import build_tools
from concierge.tools.backend_http import HttpBackend

from ._fake_http import FakeHttpServer, text_reply, tool_call_reply
from ._warm_path import (
    CONNECTIONS_LOGGER,
    WARM_UP_LOGGER,
    jwt,
    lines,
    mantle_env,
    openai_env,
    records,
    reset_model_state,
)

TRACING_MODULE = "langfuse.langchain"


@pytest.fixture(autouse=True)
def _fresh(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    caplog.set_level(logging.INFO)
    reset_model_state()
    yield
    reset_model_state()


@pytest.fixture
def provider() -> Iterator[FakeHttpServer]:
    with FakeHttpServer() as server:
        yield server


@pytest.fixture
def bindings(monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    """Tool-catalog binds per model id: one bind is one tool-bound model built."""
    from langchain_openai import ChatOpenAI

    counted: Counter[str] = Counter()
    original = ChatOpenAI.bind_tools

    def counting(self: Any, tools: Any, **kwargs: Any) -> Any:
        counted[self.model_name] += 1
        return original(self, tools, **kwargs)

    monkeypatch.setattr(ChatOpenAI, "bind_tools", counting)
    return counted


class _Mint:
    """The bearer mint, slowed to 0.3 s and recorded: when it ran, and on which thread."""

    def __init__(self, *, seconds: float = 0.3, fail_first: bool = False) -> None:
        self.seconds = seconds
        self.fail_first = fail_first
        self.calls: list[tuple[float, float, str]] = []

    def __call__(self, *_auth: Any) -> str:
        started = time.monotonic()
        time.sleep(self.seconds)
        self.calls.append((started, time.monotonic(), threading.current_thread().name))
        if self.fail_first and len(self.calls) == 1:
            raise RuntimeError("no AWS credentials")
        return "bedrock-bearer"


class _TracingClient:
    """Stands in for the configured Langfuse client: tracing is on, nothing is exported."""

    def flush(self) -> None:
        pass


@pytest.fixture
def tracing_on(monkeypatch: pytest.MonkeyPatch) -> None:
    from concierge import observability

    monkeypatch.setattr(observability, "_client", _TracingClient())
    # Loaded fresh by whatever loads it first in the test; put back afterwards.
    monkeypatch.delitem(sys.modules, TRACING_MODULE, raising=False)


class _ImportWatch(importlib.abc.MetaPathFinder):
    """Records every module the import system goes looking for: a module already loaded is never
    looked for, so an empty record means nothing was imported."""

    def __init__(self) -> None:
        self.sought: list[str] = []

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> None:
        self.sought.append(fullname)
        return None


def _outcomes(caplog: pytest.LogCaptureFixture) -> dict[tuple[str, str], str]:
    """``(step, tier) -> outcome`` from the warm-up's step lines."""
    found: dict[tuple[str, str], str] = {}
    for line in lines(caplog, WARM_UP_LOGGER):
        if not line.startswith("warm-up step="):
            continue
        fields = dict(part.split("=", 1) for part in line.removeprefix("warm-up ").split())
        found[(fields["step"], fields["tier"])] = fields["outcome"]
    return found


def _sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    name = None
    for line in body.splitlines():
        if line.startswith("event:"):
            name = line.split(":", 1)[1].strip()
        elif line.startswith("data:") and name:
            events.append((name, json.loads(line.split(":", 1)[1].strip())))
            name = None
    return events


async def _voice_turn(app: Any, message: str = "hi", session: str = "s1") -> list[Any]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://brain.test"
    ) as client:
        response = await client.post(
            "/v1/chat",
            headers={"Authorization": f"Bearer {jwt('u1')}", "X-Modality": "voice"},
            json={"session_id": session, "message": message},
        )
    assert response.status_code == 200
    return _sse(response.text)


# --- TC-010 ---------------------------------------------------------------------------------------


@pytest.mark.usefixtures("tracing_on")
async def test_startup_warms_models_bearer_connection_and_tracing_before_serving(
    monkeypatch: pytest.MonkeyPatch, provider: FakeHttpServer, bindings: Counter[str]
) -> None:
    """FR-008: before the first request, the fast tier's tool-bound model is built, the mantle
    bearer minted off the event loop (a ticker keeps advancing all through the mint), one
    connection to the provider opened, and the tracing callback code loaded."""
    mantle_env(monkeypatch, provider.url)
    mint = _Mint()
    monkeypatch.setattr(_BedrockBearerAuth, "_mint", mint)
    ticks: list[float] = []

    async def ticker() -> None:
        while True:
            ticks.append(time.monotonic())
            await asyncio.sleep(0.01)

    ticking = asyncio.create_task(ticker())
    app = api.create_app()
    try:
        async with api.lifespan(app):
            assert bindings == {"qwen.fast": 1}
            assert len(mint.calls) == 1
            started, ended, thread = mint.calls[0]
            assert thread != threading.current_thread().name, "minted off the event loop"
            assert len([t for t in ticks if started < t < ended]) >= 10, "the loop kept running"
            assert provider.connections == 1
            [listing] = provider.requests
            assert (listing.method, listing.path) == ("GET", "/v1/models")
            assert listing.headers["authorization"] == "Bearer bedrock-bearer"
            assert TRACING_MODULE in sys.modules
    finally:
        ticking.cancel()


# --- TC-011 / TC-029 ------------------------------------------------------------------------------


async def test_warm_up_generates_nothing_and_acts_as_no_caller(
    monkeypatch: pytest.MonkeyPatch, provider: FakeHttpServer
) -> None:
    """FR-009, INV-003: warm-up asks no model to generate and sends no content, reads nothing from
    squoot_be, calls no tool and constructs no principal."""
    from langchain_core.tools import BaseTool

    from concierge.tools.principal import Principal

    openai_env(monkeypatch, provider.url, fast="fake-fast", deep="fake-deep")
    principals: list[Any] = []
    tool_calls: list[Any] = []
    original_init = Principal.__init__

    def recording_init(self: Any, *args: Any, **kwargs: Any) -> None:
        principals.append(kwargs)
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(Principal, "__init__", recording_init)
    monkeypatch.setattr(BaseTool, "arun", lambda *a, **k: tool_calls.append(a))
    monkeypatch.setattr(BaseTool, "run", lambda *a, **k: tool_calls.append(a))

    with FakeHttpServer() as squoot_be:
        outcomes = await warm_up(build_tools(HttpBackend(base_url=squoot_be.url)))

        assert squoot_be.requests == []
    assert {(o.step, o.outcome) for o in outcomes if o.tier == "fast"} == {
        ("model", "done"),
        ("bearer", "not_applicable"),
        ("connection", "done"),
    }
    assert [(r.method, r.path, r.body) for r in provider.requests] == [
        ("GET", "/v1/models", b""),
        ("GET", "/v1/models", b""),
    ]
    assert provider.chat_requests() == []
    assert principals == [] and tool_calls == []


# --- TC-012 ---------------------------------------------------------------------------------------


def _failing_first_build(monkeypatch: pytest.MonkeyPatch) -> None:
    original = model_module._chat_model
    calls: list[int] = []

    def flaky(settings: Any, tier: ModelTier) -> Any:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("model unusable at startup")
        return original(settings, tier)

    monkeypatch.setattr(model_module, "_chat_model", flaky)


@pytest.mark.parametrize(
    ("failure", "step"),
    [
        ("provider_unreachable", "connection"),
        ("mint_raises", "bearer"),
        ("model_unusable", "model"),
        ("tracing_import_fails", "tracing"),
    ],
)
def test_a_failed_warm_up_step_never_stops_startup(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, failure: str, step: str
) -> None:
    """FR-010, EC-002, EC-003: each step failing in turn. The app starts, is healthy, and a first
    turn completes, doing the failed step's work itself, as every first turn did before."""
    with FakeHttpServer(drop_models=failure == "provider_unreachable") as provider:
        if failure == "mint_raises":
            mantle_env(monkeypatch, provider.url)
            monkeypatch.setattr(_BedrockBearerAuth, "_mint", _Mint(seconds=0, fail_first=True))
        else:
            openai_env(monkeypatch, provider.url)
        if failure == "model_unusable":
            _failing_first_build(monkeypatch)
        if failure == "tracing_import_fails":
            from concierge import observability

            monkeypatch.setattr(observability, "_client", _TracingClient())
            # The import fails at startup only: put back before the first turn.
            monkeypatch.setitem(sys.modules, TRACING_MODULE, None)

        with TestClient(api.create_app()) as client:
            outcome = _outcomes(caplog)[(step, "-" if step == "tracing" else "fast")]
            assert outcome == "failed"
            if failure == "tracing_import_fails":
                del sys.modules[TRACING_MODULE]
            assert client.get("/healthz").status_code == 200
            with client.stream(
                "POST",
                "/v1/chat",
                headers={"Authorization": f"Bearer {jwt('u1')}", "X-Modality": "voice"},
                json={"session_id": "s1", "message": "hi"},
            ) as response:
                events = _sse(response.read().decode())

    assert events[-1][0] == "done", events
    assert ("token", {"text": "Hi, Hello there."}) in events


# --- TC-013 ---------------------------------------------------------------------------------------


async def test_a_hung_provider_cannot_hold_startup_past_the_bound(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """FR-011: a provider that never answers the warm-up's request holds startup no longer than
    the bound, and the step is logged as timed out."""
    import langchain_openai  # noqa: F401 - loaded first, so only the stalled provider takes time

    monkeypatch.setattr(warm_up_module, "WARM_UP_BOUND_SECONDS", 1.0)
    with FakeHttpServer(stall_models=True) as provider:
        openai_env(monkeypatch, provider.url)
        app = api.create_app()
        started = time.monotonic()
        async with api.lifespan(app):
            took = time.monotonic() - started

    assert 1.0 <= took < 1.0 + 1.0
    assert _outcomes(caplog)[("connection", "fast")] == "timed_out"


# --- TC-014 ---------------------------------------------------------------------------------------


@pytest.mark.usefixtures("tracing_on")
async def test_the_first_voice_turn_after_warm_up_does_no_setup(
    monkeypatch: pytest.MonkeyPatch,
    provider: FakeHttpServer,
    bindings: Counter[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """FR-012: warm-up succeeded, so the first voice turn builds no model, mints no bearer, imports
    no tracing code and opens no connection to the provider. Its record says it reused one."""
    mantle_env(monkeypatch, provider.url)
    mint = _Mint(seconds=0)
    monkeypatch.setattr(_BedrockBearerAuth, "_mint", mint)
    app = api.create_app()

    async with api.lifespan(app):
        before = (
            dict(bindings),
            model_module._mantle_chat_model.cache_info().misses,
            len(mint.calls),
            provider.connections,
        )
        watch = _ImportWatch()
        sys.meta_path.insert(0, watch)
        try:
            events = await _voice_turn(app)
        finally:
            sys.meta_path.remove(watch)
        after = (
            dict(bindings),
            model_module._mantle_chat_model.cache_info().misses,
            len(mint.calls),
            provider.connections,
        )

    assert events[-1][0] == "done"
    assert len(provider.chat_requests()) == 1, "precondition: the turn reached the provider"
    assert after == before == ({"qwen.fast": 1}, 1, 1, 1)
    assert [m for m in watch.sought if m.startswith("langfuse")] == []
    [record] = [x for x in lines(caplog, CONNECTIONS_LOGGER) if x.startswith("turn pre-model")]
    assert record.endswith("first_model_connection=reused")


# --- TC-025 ---------------------------------------------------------------------------------------


async def test_warm_up_logs_one_outcome_per_step_and_its_duration(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """FR-024: one line per step, with its outcome (done, failed with a reason class, timed out,
    not applicable), and one line with the total duration and the counts."""
    import langchain_openai  # noqa: F401 - loaded first, so only the stalled provider takes time

    from concierge import observability

    monkeypatch.setattr(observability, "_client", _TracingClient())
    monkeypatch.setitem(sys.modules, TRACING_MODULE, None)
    with FakeHttpServer(stall_models=True) as provider:
        openai_env(monkeypatch, provider.url)
        await warm_up(build_tools(api._build_backend()), bound=1.0)

    steps = [line for line in lines(caplog, WARM_UP_LOGGER) if line.startswith("warm-up step=")]
    assert sorted(steps) == sorted(
        [
            "warm-up step=model tier=fast outcome=done reason=-",
            "warm-up step=bearer tier=fast outcome=not_applicable reason=-",
            "warm-up step=connection tier=fast outcome=timed_out reason=-",
            "warm-up step=model tier=deep outcome=not_applicable reason=-",
            "warm-up step=bearer tier=deep outcome=not_applicable reason=-",
            "warm-up step=connection tier=deep outcome=not_applicable reason=-",
            "warm-up step=tracing tier=- outcome=failed reason=ModuleNotFoundError",
        ]
    )
    [total] = [
        line for line in lines(caplog, WARM_UP_LOGGER) if line.startswith("warm-up finished")
    ]
    assert total.startswith("warm-up finished duration_ms=")
    assert total.endswith("done=1 failed=1 timed_out=1 not_applicable=4")


# --- TC-032 ---------------------------------------------------------------------------------------


def _production(monkeypatch: pytest.MonkeyPatch, provider: FakeHttpServer) -> None:
    openai_env(monkeypatch, provider.url, fast="fake-fast", deep="fake-deep")
    monkeypatch.setenv("CONCIERGE_ENV", "production")
    monkeypatch.setenv("CONCIERGE_REDIS_URL", "redis://redis.invalid:6379")
    reset_model_state()

    @asynccontextmanager
    async def in_memory() -> AsyncIterator[Any]:
        yield InMemorySaver()

    monkeypatch.setattr(api, "checkpointer", in_memory)


async def test_warm_up_neither_adds_nor_removes_a_startup_refusal(
    monkeypatch: pytest.MonkeyPatch, provider: FakeHttpServer, caplog: pytest.LogCaptureFixture
) -> None:
    """INV-006: a production-like start with unverified auth is refused even with every warm-up
    step able to succeed; a valid one starts even with every warm-up step failing."""
    from concierge.api.auth import UnverifiedAuthInProductionError

    _production(monkeypatch, provider)
    monkeypatch.delenv("CONCIERGE_DELEGATION_TOKEN_SECRET", raising=False)
    with pytest.raises(UnverifiedAuthInProductionError):
        async with api.lifespan(api.create_app()):
            pass

    monkeypatch.setenv("CONCIERGE_DELEGATION_TOKEN_SECRET", "a-shared-secret-of-at-least-32-bytes")
    reset_model_state()

    def unusable(tier: ModelTier, tools: Any = None) -> Any:
        raise RuntimeError("model unusable")

    monkeypatch.setattr(model_module, "build_model", unusable)
    from concierge import observability

    monkeypatch.setattr(observability, "_client", _TracingClient())
    monkeypatch.setitem(sys.modules, TRACING_MODULE, None)
    app = api.create_app()
    async with api.lifespan(app):
        assert app.state.graph is not None
    found = _outcomes(caplog)
    assert {found[("model", "fast")], found[("model", "deep")], found[("tracing", "-")]} == {
        "failed"
    }


# --- TC-034 ---------------------------------------------------------------------------------------


async def test_an_unconfigured_deep_tier_is_not_applicable_not_failed(
    monkeypatch: pytest.MonkeyPatch, provider: FakeHttpServer, caplog: pytest.LogCaptureFixture
) -> None:
    """EC-004: with no deep model, fast is built and connected, and deep is not applicable: no
    warning or error line names it."""
    openai_env(monkeypatch, provider.url, fast="fake-fast", deep="")
    async with api.lifespan(api.create_app()):
        pass

    found = _outcomes(caplog)
    assert (found[("model", "fast")], found[("connection", "fast")]) == ("done", "done")
    assert {v for (_, tier), v in found.items() if tier == "deep"} == {"not_applicable"}
    loud = [r for r in records(caplog, WARM_UP_LOGGER) if r.levelno >= logging.WARNING]
    assert not [r for r in loud if "tier=deep" in r.getMessage()]


# --- TC-035 ---------------------------------------------------------------------------------------


async def test_two_tiers_on_one_model_warm_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    provider: FakeHttpServer,
    bindings: Counter[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """EC-005: both tiers on one model and provider share one client. Warm-up neither fails nor
    opens a second connection, and the first turn on each tier does no setup."""
    openai_env(monkeypatch, provider.url, fast="fake-same", deep="fake-same")
    app = api.create_app()
    async with api.lifespan(app):
        assert provider.connections == 1
        assert bindings == {"fake-same": 2}, "one tool-bound model per tier"
        await _voice_turn(app, session="voice")
        # A typed turn that escalates: two reads on fast, then a reply on deep.
        provider.replies = [
            tool_call_reply("list_categories", {}, "call_1"),
            tool_call_reply("list_categories", {}, "call_2"),
            text_reply("Hair, nails and massage."),
        ]
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://brain.test"
        ) as client:
            response = await client.post(
                "/v1/chat",
                headers={"Authorization": f"Bearer {jwt('u1')}"},
                json={"session_id": "text", "message": "what can I book?"},
            )
        assert _sse(response.text)[-1][0] == "done"

    assert len(provider.chat_requests()) == 4
    assert provider.connections == 1
    assert bindings == {"fake-same": 2}
    found = _outcomes(caplog)
    assert found[("connection", "fast")] == found[("connection", "deep")] == "done"
    assert set(found.values()) <= {"done", "not_applicable"}


def test_the_bound_and_the_drain_are_the_specified_values() -> None:
    """A4: warm-up is bounded at 10 s. The drain (``connections._DRAIN_SECONDS``) stays far below
    any turn's budget."""
    assert warm_up_module.WARM_UP_BOUND_SECONDS == 10.0
    assert connections._DRAIN_SECONDS <= 0.1
