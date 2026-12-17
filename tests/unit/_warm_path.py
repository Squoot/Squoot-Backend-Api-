"""Shared set-up for the ``brain-voice-warm-path`` tests: settings for each model surface, pointed at
a :class:`~tests.unit._fake_http.FakeHttpServer`, and a reset of every process-wide cache the model
factory keeps.
"""

from __future__ import annotations

import base64
import json
import logging
import time
from typing import Any

import pytest

from concierge.api.verifier import get_verifier
from concierge.brain import model as model_module
from concierge.config import get_settings

CONNECTIONS_LOGGER = "concierge.observability.connections"
WARM_UP_LOGGER = "concierge.api.warm_up"


def reset_model_state() -> None:
    """Forget every model, client and setting the process has built, as a new process would."""
    get_settings.cache_clear()
    get_verifier.cache_clear()
    model_module._mantle_chat_model.cache_clear()
    model_module._openai_chat_model.cache_clear()
    model_module._runtime_chat_model.cache_clear()
    with model_module._BUILD_LOCK:
        model_module._BOUND.clear()


def openai_env(
    monkeypatch: pytest.MonkeyPatch, url: str, *, fast: str = "fake-fast", deep: str = ""
) -> None:
    """The generic OpenAI-compatible surface (local dev's), at ``url``."""
    monkeypatch.setenv("CONCIERGE_BEDROCK_ENDPOINT", "openai")
    monkeypatch.setenv("CONCIERGE_OPENAI_BASE_URL", f"{url}/v1")
    monkeypatch.setenv("CONCIERGE_OPENAI_API_KEY", "sk-provider-key")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_FAST", fast)
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_DEEP", deep)
    monkeypatch.setenv("CONCIERGE_MODEL_PROVIDER_FAST", "")
    monkeypatch.setenv("CONCIERGE_MODEL_PROVIDER_DEEP", "")
    reset_model_state()


def mantle_env(
    monkeypatch: pytest.MonkeyPatch, url: str, *, fast: str = "qwen.fast", deep: str = ""
) -> None:
    """The bedrock-mantle surface (dev's), at ``url``. The bearer mint is the test's to stub."""
    monkeypatch.setenv("CONCIERGE_BEDROCK_ENDPOINT", "mantle")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MANTLE_BASE_URL", f"{url}/v1")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_FAST", fast)
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_DEEP", deep)
    monkeypatch.setenv("CONCIERGE_MODEL_PROVIDER_FAST", "")
    monkeypatch.setenv("CONCIERGE_MODEL_PROVIDER_DEEP", "")
    reset_model_state()


def deepseek_env(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    """A keyed provider (DeepSeek, as dev routes it) serving the fast tier, at ``url``."""
    monkeypatch.setenv("CONCIERGE_BEDROCK_ENDPOINT", "runtime")
    monkeypatch.setenv("CONCIERGE_DEEPSEEK_API_KEY", "sk-deepseek-key")
    monkeypatch.setenv("CONCIERGE_DEEPSEEK_BASE_URL", url)
    monkeypatch.setenv("CONCIERGE_MODEL_PROVIDER_FAST", "deepseek")
    monkeypatch.setenv("CONCIERGE_MODEL_PROVIDER_DEEP", "")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_DEEP", "")
    reset_model_state()


def keepalive_of(client: Any) -> float | None:
    """The idle expiry of an httpx client's connection pool."""
    return client._transport._pool._keepalive_expiry  # type: ignore[no-any-return]


class ShiftedClock:
    """``time`` for httpcore's HTTP/1.1 connections, ``offset`` seconds ahead: how a test lets a
    pooled connection sit idle for 30 s without waiting 30 s. Only the pool's idea of time moves."""

    def __init__(self) -> None:
        self.offset = 0.0

    def monotonic(self) -> float:
        return time.monotonic() + self.offset

    def advance(self, seconds: float) -> None:
        self.offset += seconds


def jwt(sub: str = "u1", **claims: Any) -> str:
    """An unsigned dev JWT, as the dev verifier accepts it."""

    def b64(d: dict[str, Any]) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    return f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': sub, **claims})}.sig"


def lines(caplog: pytest.LogCaptureFixture, logger: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == logger]


def records(caplog: pytest.LogCaptureFixture, logger: str) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == logger]
