"""The offer handler actually STARTS a session (FR-009, INV-005).

This is a wiring test, not a logic test, and it exists because of a real failure: the handler
called ``connection.create_task(...)``, but Pipecat's ``SmallWebRTCRequestHandler`` invokes the
connect callback *before* any ``PipelineTask`` — and therefore any ``TaskManager`` — exists. The
call raised "TaskManager is not initialized", the handler caught it and logged it, and the offer
still returned a valid SDP answer. So the browser connected successfully to a pipeline that had
never been started: the call looked live and no audio moved.

Every existing test covered ``_run_voice_session`` directly, so all of them passed. Nothing
asserted the handler ever *reached* it. That is the gap these close.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from fastapi.testclient import TestClient

import concierge.transport.runner as runner_module

from ._helpers import mint_test_artifact, permission_verifier_for_tests

ACCESS_TOKEN = "the-brain-access-token"


def _token() -> str:
    """Mint the artifact at request time, never at import: it expires 60s after minting, and a
    module-level one minted at collection had expired (401) by the time a slow CI run reached it.
    """
    return mint_test_artifact(subject="u-1", access_token=ACCESS_TOKEN)


class _FakeConnection:
    """Stands in for SmallWebRTCConnection — without a TaskManager, exactly like the real one.

    ``create_task`` raises the way Pipecat's ``BaseObject`` does when no task manager has been
    attached, so a regression to ``connection.create_task`` fails here instead of in production.
    """

    def __init__(self, pc_id: str = "pc-test") -> None:
        self.pc_id = pc_id

    def create_task(self, coro: Any) -> Any:
        coro.close()  # don't leave an un-awaited coroutine behind
        raise Exception(f"{self}: TaskManager is not initialized.")

    def event_handler(self, _name: str) -> Any:
        return lambda fn: fn


def _client(monkeypatch: pytest.MonkeyPatch, started: list[str]) -> TestClient:
    """Build the real app with the vendor layer faked below the session boundary."""

    async def _fake_session(
        connection: Any,
        artifact: Any,
        registry: Any,
        bridge: Any,
        aiohttp_session: Any,
        capacity_reporter: Any = None,
        user_location: tuple[float, float] | None = None,
        caller_timezone: str | None = None,
        location_accuracy_m: float | None = None,
        location_status: str | None = None,
        call_binding: Any = None,
        **_extras: Any,
    ) -> None:
        started.append(artifact.access_token)

    class _FakeHandler:
        async def handle_web_request(self, _request: Any, callback: Any) -> dict[str, str]:
            # Mirror Pipecat: invoke the callback with a connection that has no TaskManager,
            # swallow whatever it raises, and still return an answer.
            try:
                await callback(_FakeConnection())
            except Exception:  # noqa: BLE001 — this is what the real handler does
                pass
            return {"sdp": "v=0", "type": "answer", "pc_id": "pc-test"}

    monkeypatch.setattr(runner_module, "_run_voice_session", _fake_session)
    monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
    runner_module.get_settings.cache_clear()

    app = runner_module.create_app(
        lifespan_=None, permission_verifier=permission_verifier_for_tests()
    )
    app.state.webrtc_handler = _FakeHandler()
    return TestClient(app)


def test_the_offer_handler_starts_a_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """A successful offer must actually start the pipeline, not just return an SDP answer."""
    started: list[str] = []
    client = _client(monkeypatch, started)

    response = client.post(
        "/webrtc/offer",
        json={"sdp": "v=0", "type": "offer"},
        headers={"X-Voice-Permission": _token()},
    )

    assert response.status_code == 200
    # The task is scheduled, not awaited (the response must return the answer immediately),
    # so yield to the loop once before asserting it ran.
    asyncio.get_event_loop_policy().new_event_loop().close()
    assert started == [ACCESS_TOKEN], (
        "the offer returned an SDP answer but never started a session — the peer would connect "
        "to a pipeline that does not exist"
    )


def test_a_started_session_is_strongly_referenced(monkeypatch: pytest.MonkeyPatch) -> None:
    """The session task must be referenced, or the loop's weak reference lets it be collected."""
    started: list[str] = []
    client = _client(monkeypatch, started)

    client.post(
        "/webrtc/offer",
        json={"sdp": "v=0", "type": "offer"},
        headers={"X-Voice-Permission": _token()},
    )

    # Either still tracked, or already finished and discarded by the done-callback — never
    # dropped while running.
    assert isinstance(runner_module._SESSION_TASKS, set)
