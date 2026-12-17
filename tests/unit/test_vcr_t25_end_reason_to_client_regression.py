"""T-25 (#209) regression guard: a restart offer is refused by the kill switch like every offer.

Already true before T-25 (the kill switch is checked first in the offer route), kept as an unlocked
guard so the restart routing other tasks add cannot slip in ahead of it. Runs through the voice
service's real app, its real offer route and real ``Settings``; only Pipecat's connection is a
double, to count that none is ever built. Nothing reaches the network.
"""

from __future__ import annotations

import itertools
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from concierge.config import get_settings
from concierge.transport.capacity import HeartbeatOutcome, SessionEndReport
from concierge.transport.runner import create_app
from concierge.transport.session import VoiceSessionRegistry

from ._helpers import mint_test_artifact, permission_verifier_for_tests

_CALLER = "caller-1"
_LEASE = "lease-1"


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> Any:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@asynccontextmanager
async def _noop_lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield


_PEER_NUMBERS = itertools.count(1)


def _pipecat_pc_id() -> str:
    """The shape Pipecat mints: ``f"{self.name}-{uuid4().hex}"``, its name carrying a ``#``."""
    return f"SmallWebRTCConnection#{next(_PEER_NUMBERS)}-{uuid.uuid4().hex}"


def _permission() -> dict[str, str]:
    return {
        "X-Voice-Permission": mint_test_artifact(subject=_CALLER, sid=_LEASE, jti=uuid.uuid4().hex)
    }


class _Reporter:
    def __init__(self) -> None:
        self.reports: list[SessionEndReport] = []

    async def report_ended(self, report: SessionEndReport) -> None:
        self.reports.append(report)

    async def report_heartbeat(self, session_id: str) -> HeartbeatOutcome:
        return HeartbeatOutcome.RENEWED


class _KillSwitchApp:
    """The voice app built with the kill switch on (``CONCIERGE_VOICE_ENABLED=false``)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.connections_built = 0
        self.sessions_run = 0
        self.reporter = _Reporter()
        harness = self

        def _peer(**_kwargs: Any) -> Any:
            harness.connections_built += 1
            raise AssertionError("no connection may be built while the kill switch is on")

        async def _run_voice_session(*_args: Any, **_kwargs: Any) -> None:
            harness.sessions_run += 1

        monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "false")
        get_settings.cache_clear()
        monkeypatch.setattr(
            "pipecat.transports.smallwebrtc.request_handler.SmallWebRTCConnection", _peer
        )
        monkeypatch.setattr("concierge.transport.runner._run_voice_session", _run_voice_session)
        self.app = create_app(
            lifespan_=_noop_lifespan,
            permission_verifier=permission_verifier_for_tests(),
            capacity_reporter=self.reporter,
        )
        self.registry: VoiceSessionRegistry = self.app.state.voice_sessions
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://voice.test"
        )

    async def offer(self, body: dict[str, Any], headers: dict[str, str]) -> httpx.Response:
        return await self.client.post("/webrtc/offer", json=body, headers=headers)

    def refused_total(self) -> int:
        return self.registry._refused_total  # noqa: SLF001 — the published refusal counter

    def assert_no_call_started(self) -> None:
        assert self.connections_built == 0, "a connection was built"
        assert self.sessions_run == 0, "a call was started"
        assert self.registry.active_session_ids() == []
        assert self.registry.active_session_count() == 0


def _restart_body() -> dict[str, Any]:
    return {"sdp": "offer-sdp", "type": "offer", "pc_id": _pipecat_pc_id(), "restart_pc": True}


async def test_tc079a_a_restart_offer_is_refused_voice_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EC-007 (TC-079): with the kill switch on, a restart offer with a valid permission is refused
    503 ``voice disabled``, the refusal is counted, and no call is started."""
    app = _KillSwitchApp(monkeypatch)
    try:
        response = await app.offer(_restart_body(), _permission())

        assert response.status_code == 503, response.text
        assert response.json() == {"detail": "voice disabled"}
        assert app.refused_total() == 1, "the kill-switch refusal must be recorded"
        app.assert_no_call_started()
    finally:
        await app.client.aclose()


async def test_tc079b_refused_like_every_offer(monkeypatch: pytest.MonkeyPatch) -> None:
    """EC-007 (TC-079): the restart offer's refusal is exactly a first offer's — the same status
    and body, with or without a permission — and neither starts a call."""
    app = _KillSwitchApp(monkeypatch)
    try:
        first = await app.offer({"sdp": "offer-sdp", "type": "offer"}, _permission())
        restart = await app.offer(_restart_body(), _permission())
        restart_unsigned = await app.offer(_restart_body(), {})

        for response in (first, restart, restart_unsigned):
            assert response.status_code == 503, response.text
            assert response.json() == {"detail": "voice disabled"}
        assert app.refused_total() == 3
        app.assert_no_call_started()
    finally:
        await app.client.aclose()
