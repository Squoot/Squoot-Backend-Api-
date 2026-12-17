"""A voice call never asks its caller to renegotiate.

dev 2026-10-14: every iOS call dropped about a second after its media came up. Pipecat's
``connect()`` asked the phone to renegotiate (its offer carries a video transceiver), the phone
offered again with its ``pc_id`` and no ``restart_pc``, this endpoint refused that 400 ``bad_offer``
(T-3, #187), and the SDK tore the call down. The fix: the server never asks.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

import concierge.transport.runner as runner_module

from ._helpers import mint_test_artifact, permission_verifier_for_tests


def _recording_connection() -> tuple[SmallWebRTCConnection, list[Any]]:
    """A real Pipecat connection whose outgoing app messages are recorded, not sent."""
    connection = SmallWebRTCConnection()
    sent: list[Any] = []

    def _record(message: Any) -> None:
        sent.append(message)

    connection.send_app_message = _record  # type: ignore[method-assign]
    return connection, sent


def test_stock_pipecat_asks_the_caller_to_renegotiate() -> None:
    """Pins the vendor behaviour the fix suppresses, so this file fails if the guard is vacuous."""
    connection, sent = _recording_connection()

    connection.ask_to_renegotiate()

    assert sent and sent[0]["message"]["type"] == "renegotiate"


def test_a_guarded_connection_never_asks() -> None:
    connection, sent = _recording_connection()

    runner_module._never_ask_to_renegotiate(connection)
    connection.ask_to_renegotiate()

    assert sent == []


def test_every_first_offer_guards_its_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    connection, sent = _recording_connection()
    started: list[Any] = []

    async def _fake_session(connection: Any, *_args: Any, **_kwargs: Any) -> None:
        started.append(connection)

    class _Handler:
        async def handle_web_request(self, _request: Any, callback: Any) -> dict[str, str]:
            await callback(connection)
            return {"sdp": "v=0", "type": "answer", "pc_id": connection.pc_id}

    monkeypatch.setattr(runner_module, "_run_voice_session", _fake_session)
    monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
    runner_module.get_settings.cache_clear()
    app = runner_module.create_app(
        lifespan_=None, permission_verifier=permission_verifier_for_tests()
    )
    app.state.webrtc_handler = _Handler()

    response = TestClient(app).post(
        "/webrtc/offer",
        json={"sdp": "v=0", "type": "offer"},
        headers={"X-Voice-Permission": mint_test_artifact(subject="u-1")},
    )
    connection.ask_to_renegotiate()

    assert response.status_code == 200
    assert sent == [], "a voice call asked for a renegotiate this endpoint refuses (400)"
