"""A production-like voice service running only the text channel refuses to start without the two
locations typing needs; the API process's start is unchanged (``brain-voice-warm-path`` FR-019,
A11, EC-013, EC-014; TC-020).

Through each service's real ``lifespan``. The guard lives in the voice service's startup, not in the
``Settings`` validator the two services share: there it would make the API process demand a brain
URL it never uses (``test_voice_config.py::test_voice_disabled_in_production_does_not_require_voice_
keys`` pins that the validator still does not).
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from concierge.transport import runner
from concierge.transport.runner import TextOnlyServiceMisconfigured

from ._warm_path import reset_model_state

SECRET = "a-shared-delegation-secret-of-32-bytes"


@pytest.fixture(autouse=True)
def _fresh() -> Iterator[None]:
    reset_model_state()
    yield
    reset_model_state()


def _production_text_only(monkeypatch: pytest.MonkeyPatch, **env: str) -> None:
    """A production-like voice service with voice off and the text channel on, and none of the
    voice-only settings: no realtime key, no permission secret."""
    for name in (
        "CONCIERGE_REALTIME_API_KEY",
        "CONCIERGE_VOICE_PERMISSION_SECRET",
        "CONCIERGE_BACKEND_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in {
        "CONCIERGE_ENV": "production",
        "CONCIERGE_BEDROCK_MODEL_FAST": "us.anthropic.claude-x",
        "CONCIERGE_BEDROCK_MODEL_DEEP": "us.anthropic.claude-x",
        "CONCIERGE_REDIS_URL": "redis://redis.invalid:6379",
        "CONCIERGE_DELEGATION_TOKEN_SECRET": SECRET,
        "CONCIERGE_VOICE_ENABLED": "false",
        "CONCIERGE_TEXT_CHANNEL_ENABLED": "true",
        "CONCIERGE_BRAIN_BASE_URL": "http://svc-agents.squoot.local:8080",
        "CONCIERGE_VOICE_CAPACITY_RELEASE_URL": "http://squoot-be.squoot.local:8080",
        **env,
    }.items():
        monkeypatch.setenv(name, value)
    reset_model_state()


async def _start_voice_service() -> Any:
    app = runner.create_app(lifespan_=runner.lifespan)
    async with runner.lifespan(app):
        return app


@pytest.mark.parametrize(
    ("unset", "named"),
    [
        ("CONCIERGE_BRAIN_BASE_URL", "CONCIERGE_BRAIN_BASE_URL"),
        ("CONCIERGE_VOICE_CAPACITY_RELEASE_URL", "CONCIERGE_VOICE_CAPACITY_RELEASE_URL"),
    ],
)
async def test_a_text_only_voice_service_needs_the_brain_and_backend_locations(
    monkeypatch: pytest.MonkeyPatch, unset: str, named: str
) -> None:
    """(a), (b): without the brain's location, or squoot_be's for the caller check, it refuses to
    start, naming the setting. Before, it started and refused every typed message."""
    _production_text_only(monkeypatch, **{unset: ""})

    with pytest.raises(TextOnlyServiceMisconfigured, match=named):
        await _start_voice_service()


async def test_a_text_only_voice_service_does_not_ask_for_the_voice_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """(c): both locations set, and no realtime key or permission secret: it starts, healthy and
    marked voice-disabled."""
    from fastapi.testclient import TestClient

    _production_text_only(monkeypatch)

    with TestClient(runner.create_app(lifespan_=runner.lifespan)) as client:
        response = client.get("/healthz")
        assert response.status_code == 200
        assert response.json() == {"status": "ok", "voice": "disabled"}
        assert client.post("/webrtc/offer", json={"sdp": "v=0", "type": "offer"}).status_code == 503


async def test_the_backend_url_also_serves_as_the_text_channels_squoot_be_location(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller check reads squoot_be at ``history_backend_url``, which falls back to the tools'
    backend URL: either one satisfies the guard."""
    _production_text_only(
        monkeypatch,
        CONCIERGE_VOICE_CAPACITY_RELEASE_URL="",
        CONCIERGE_BACKEND_BASE_URL="http://squoot-be.squoot.local:8080",
    )

    app = await _start_voice_service()
    assert app.state.text_bearer_validator is not None


async def test_in_dev_a_text_only_voice_service_starts_without_its_brain_location(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-013: dev stays permissive. It starts, and a typed message fails as it does today."""
    _production_text_only(monkeypatch, CONCIERGE_ENV="dev", CONCIERGE_BRAIN_BASE_URL="")

    await _start_voice_service()


async def test_the_api_process_starts_without_a_brain_location(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-014: the API process runs no text channel, and shares the settings (with the text channel
    on by default). It starts in a production-like environment with no brain location, as before."""
    import concierge.api as api
    from concierge.api import warm_up as warm_up_module

    _production_text_only(monkeypatch, CONCIERGE_BRAIN_BASE_URL="")

    @asynccontextmanager
    async def in_memory() -> AsyncIterator[Any]:
        yield InMemorySaver()

    async def no_warm_up(*_a: Any, **_k: Any) -> list[Any]:
        return []

    monkeypatch.setattr(api, "checkpointer", in_memory)
    monkeypatch.setattr(warm_up_module, "warm_up", no_warm_up)

    app = api.create_app()
    async with api.lifespan(app):
        assert app.state.graph is not None
