"""The brain's connections to squoot_be are kept, replaced when the backend closes them, and never
carry one caller's credential into another's request (``brain-voice-warm-path`` FR-002, FR-003,
INV-002; TC-004, TC-005, TC-028).

The client is the real ``HttpBackend`` over its real default transport, dialling a real loopback
server (``_fake_http``) that counts connections and records each request's headers.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator

import pytest

from concierge.api import _build_backend
from concierge.brain.model import build_model
from concierge.config import ModelTier
from concierge.tools.backend_http import HttpBackend
from concierge.tools.principal import Principal

from ._fake_http import FakeHttpServer
from ._warm_path import CONNECTIONS_LOGGER, keepalive_of, lines, openai_env, reset_model_state


@pytest.fixture(autouse=True)
def _fresh() -> Iterator[None]:
    reset_model_state()
    yield
    reset_model_state()


def test_the_default_backend_session_keeps_idle_connections_for_the_configured_lifetime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-002: the backend the API builds (``_build_backend``) keeps an idle connection for the
    configured lifetime, 90 s by default, and builds its session once (FR-016)."""
    monkeypatch.setenv("CONCIERGE_USE_STUB_TOOLS", "false")
    monkeypatch.setenv("CONCIERGE_BACKEND_BASE_URL", "http://squoot-be.squoot.local:8080")
    reset_model_state()

    transport = _build_backend()._transport
    session = transport._ensure_session()
    assert keepalive_of(session) == 90.0
    assert transport._ensure_session() is session, "one session per process"

    monkeypatch.setenv("CONCIERGE_OUTBOUND_KEEPALIVE_SECONDS", "120")
    reset_model_state()
    assert keepalive_of(_build_backend()._transport._ensure_session()) == 120.0


async def test_a_backend_connection_the_server_closed_is_replaced_not_failed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """FR-003, EC-001: the backend client has no retry, so this is the pool's own check of an idle
    connection doing the work. A connection the server closed while idle is replaced, and the read
    answers. Each connection is one ``squoot_be`` record (FR-022)."""
    caplog.set_level("INFO", logger=CONNECTIONS_LOGGER)
    caller = Principal(user_id="u1", access_token="tok-u1")
    with FakeHttpServer(idle_close_after=0.3) as squoot_be:
        backend = HttpBackend(base_url=squoot_be.url)

        first = await backend.caller_profile(caller)
        await asyncio.sleep(0.8)
        second = await backend.caller_profile(caller)

    assert first.given_name == second.given_name == "Ann"
    assert squoot_be.connections == 2
    assert lines(caplog, CONNECTIONS_LOGGER) == [
        "outbound connection opened destination=squoot_be",
        "outbound connection opened destination=squoot_be",
    ]


async def test_a_pooled_connection_never_carries_another_callers_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-002: two callers' reads over one pooled connection, with a model request between them
    on the model's own pool. Each backend request carries its own caller's token and nobody
    else's; the model request carries the provider's key and no caller's; and the pooled session
    holds no credential of its own between requests."""
    with FakeHttpServer() as squoot_be, FakeHttpServer() as provider:
        openai_env(monkeypatch, provider.url)
        backend = HttpBackend(base_url=squoot_be.url)
        model = build_model(ModelTier.FAST)

        await backend.caller_profile(Principal(user_id="a", access_token="tok-caller-a"))
        await model.ainvoke("hi")
        await backend.caller_profile(Principal(user_id="b", access_token="tok-caller-b"))

        session = backend._transport._ensure_session()

    assert squoot_be.connections == 1, "precondition: both reads shared one connection"
    assert [r.headers.get("authorization") for r in squoot_be.requests] == [
        "Bearer tok-caller-a",
        "Bearer tok-caller-b",
    ]
    model_auth = provider.chat_requests()[0].headers.get("authorization")
    assert model_auth == "Bearer sk-provider-key"
    assert "authorization" not in {k.lower() for k in session.headers}
