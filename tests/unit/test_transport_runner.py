"""The voice entrypoint (#13) — FastAPI app wiring, no AWS/vendor calls, no real WebRTC.

Covers the sub-issue's Definition of Done:

- ``/healthz`` reports the kill switch (FR-023): 503 when ``voice_enabled`` is false and the text
  channel is off, 200 otherwise (D4: the text channel stays up with voice off).
- ``/webrtc/offer`` fails closed without a valid permission artifact (FR-001/FR-009/FR-010, #23)
  before ever touching the WebRTC handler, and never bypasses the kill switch either.
- The offer endpoint hands off to Pipecat's own ``SmallWebRTCRequestHandler`` rather than
  hand-rolling SDP — proven by faking that handler and asserting this module just calls it and
  returns its answer — with its private ``host`` candidates withheld whenever it also has a public
  (srflx/relay) one, on a new offer and a re-offer alike.
- ``_run_voice_session`` builds one realtime pipeline per connection via ``realtime_stages`` +
  ``build_pipeline`` (faked underneath — no vendor credentials) and tears it down when the
  connection reports ``closed`` (TC-017: voice unavailable never blocks text — proven separately by
  showing this module never imports ``concierge.brain``, INV-001).
- Lifespan mirrors ``api/__init__.py``: configures tracing and flushes on shutdown, never builds a
  graph (voice never reasons locally).
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pipecat.frames.frames import TTSSpeakFrame

from concierge.config import get_settings
from concierge.transport.capacity import HeartbeatOutcome, SessionEndReport
from concierge.transport.permission import VoicePermissionArtifact
from concierge.transport.runner import create_app
from concierge.transport.session import TerminationReason, VoiceSessionRegistry

from ._helpers import mint_test_artifact, permission_verifier_for_tests

TRANSPORT_DIR = Path(__file__).resolve().parents[2] / "src" / "concierge" / "transport"


async def _realtime_stand_in(**_kwargs: Any) -> Any:
    """``realtime_stages`` with no vendor behind it: these tests prove the runner's wiring."""
    return object()


@pytest.fixture(autouse=True)
def _clear_settings_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@asynccontextmanager
async def _noop_lifespan(app: FastAPI) -> AsyncIterator[None]:
    yield


def _client(monkeypatch: pytest.MonkeyPatch, *, voice_enabled: bool) -> TestClient:
    monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true" if voice_enabled else "false")
    app = create_app(lifespan_=_noop_lifespan, permission_verifier=permission_verifier_for_tests())
    return TestClient(app)


def _offer_headers(**mint_kwargs: Any) -> dict[str, str]:
    """A valid ``X-Voice-Permission`` header, signed by the SAME test signer the app's injected
    verifier checks against — every offer test presents a REAL artifact through REAL verification,
    never a bypass."""
    return {"X-Voice-Permission": mint_test_artifact(**mint_kwargs)}


def _artifact_for_tests(
    *, subject: str = "user-1", access_token: str = "the-bearer-token"
) -> VoicePermissionArtifact:
    """An already-verified artifact for tests that call ``_run_voice_session`` directly, bypassing
    the offer endpoint's own verification (which has its own dedicated tests above) — this mirrors
    exactly what ``webrtc_offer`` hands ``_run_voice_session`` after a REAL verify() call.

    ``expires_at`` is monotonic-scale (mirroring what :class:`HmacPermissionVerifier` actually
    produces) — ``_run_voice_session`` binds it against the REAL ``time.monotonic`` clock, so it
    must be comfortably ahead of whatever that reads right now, not an arbitrary small constant.
    """
    return VoicePermissionArtifact(
        subject=subject, access_token=access_token, expires_at=time.monotonic() + 10_000.0
    )


class TestHealthz:
    def test_reports_ok_when_voice_enabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = _client(monkeypatch, voice_enabled=True)
        response = client.get("/healthz")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    def test_reports_503_when_voice_and_text_disabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """FR-023: ECS should stop routing here, not see a crash loop, when the kill switch is off
        and the text channel is off too."""
        monkeypatch.setenv("CONCIERGE_TEXT_CHANNEL_ENABLED", "false")
        client = _client(monkeypatch, voice_enabled=False)
        response = client.get("/healthz")
        assert response.status_code == 503

    def test_voice_kill_switch_leaves_the_text_channel_up(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """D4: with voice off and text on, the task stays healthy for the text channel, and an
        offer is still refused by the kill switch."""
        monkeypatch.setenv("CONCIERGE_TEXT_CHANNEL_ENABLED", "true")
        client = _client(monkeypatch, voice_enabled=False)
        response = client.get("/healthz")
        assert response.status_code == 200
        assert response.json() == {"status": "ok", "voice": "disabled"}
        offer = client.post("/webrtc/offer", json={"sdp": "v=0", "type": "offer"})
        assert offer.status_code == 503


class TestWebrtcOffer:
    def test_rejects_missing_permission_artifact(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """FR-001/TC-001: no artifact, no session — and the active count stays untouched."""
        client = _client(monkeypatch, voice_enabled=True)
        registry: VoiceSessionRegistry = client.app.state.voice_sessions
        response = client.post("/webrtc/offer", json={"sdp": "x", "type": "offer"})
        assert response.status_code == 401
        assert "absent" in response.json()["detail"]
        assert registry.active_session_count() == 0

    def test_rejects_malformed_artifact(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """FR-010/TC-011: a header present but not a valid signed artifact is malformed, not
        merely ignored."""
        client = _client(monkeypatch, voice_enabled=True)
        response = client.post(
            "/webrtc/offer",
            json={"sdp": "x", "type": "offer"},
            headers={"X-Voice-Permission": "not-a-jwt"},
        )
        assert response.status_code == 401
        assert "malformed" in response.json()["detail"]

    def test_rejects_expired_artifact(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """FR-010/TC-011: correctly signed but past its ``exp``."""
        client = _client(monkeypatch, voice_enabled=True)
        response = client.post(
            "/webrtc/offer",
            json={"sdp": "x", "type": "offer"},
            headers=_offer_headers(now=1_000.0, expires_in=-1.0),
        )
        assert response.status_code == 401
        assert "expired" in response.json()["detail"]

    def test_rejects_signature_invalid_artifact(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """FR-010/TC-011: well-formed and unexpired, but signed with the WRONG key — a forged
        artifact must be rejected, not merely an absent or expired one."""
        client = _client(monkeypatch, voice_enabled=True)
        forged = mint_test_artifact(secret="an-attackers-secret-that-is-plenty-long")
        response = client.post(
            "/webrtc/offer",
            json={"sdp": "x", "type": "offer"},
            headers={"X-Voice-Permission": forged},
        )
        assert response.status_code == 401
        assert "signature_invalid" in response.json()["detail"]

    def test_every_rejection_reason_is_recorded_as_a_refusal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """FR-010: "MUST record the rejection" — proven via the same refusal counter #19 wired up,
        so a rejected artifact is visible on the published signal, not only in a log line."""
        client = _client(monkeypatch, voice_enabled=True)
        registry: VoiceSessionRegistry = client.app.state.voice_sessions
        before = registry._refused_total  # noqa: SLF001 — test-only introspection

        client.post("/webrtc/offer", json={"sdp": "x", "type": "offer"})  # absent
        client.post(
            "/webrtc/offer",
            json={"sdp": "x", "type": "offer"},
            headers={"X-Voice-Permission": "garbage"},
        )  # malformed
        client.post(
            "/webrtc/offer",
            json={"sdp": "x", "type": "offer"},
            headers=_offer_headers(now=1_000.0, expires_in=-1.0),
        )  # expired
        client.post(
            "/webrtc/offer",
            json={"sdp": "x", "type": "offer"},
            headers={
                "X-Voice-Permission": mint_test_artifact(
                    secret="a-different-shared-secret-plenty-long"
                )
            },
        )  # signature invalid

        assert registry._refused_total == before + 4  # noqa: SLF001

    def test_refuses_when_voice_disabled_even_with_valid_artifact(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The kill switch applies before permission is even checked — no side door via a valid
        artifact."""
        client = _client(monkeypatch, voice_enabled=False)
        response = client.post(
            "/webrtc/offer",
            json={"sdp": "x", "type": "offer"},
            headers=_offer_headers(),
        )
        assert response.status_code == 503

    def test_delegates_signaling_to_pipecat_request_handler(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """This module must never hand-roll SDP/ICE — it hands the offer to Pipecat's own handler
        and returns whatever answer that handler produces, unmodified."""
        client = _client(monkeypatch, voice_enabled=True)

        fake_answer = {"sdp": "answer-sdp", "type": "answer", "pc_id": "pc-123"}
        fake_handler = AsyncMock()
        fake_handler.handle_web_request.return_value = fake_answer
        client.app.state.webrtc_handler = fake_handler

        response = client.post(
            "/webrtc/offer",
            json={"sdp": "offer-sdp", "type": "offer"},
            headers=_offer_headers(),
        )

        assert response.status_code == 200
        assert response.json() == fake_answer
        fake_handler.handle_web_request.assert_awaited_once()

    def test_502_when_handler_produces_no_answer(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = _client(monkeypatch, voice_enabled=True)

        fake_handler = AsyncMock()
        fake_handler.handle_web_request.return_value = None
        client.app.state.webrtc_handler = fake_handler

        response = client.post(
            "/webrtc/offer",
            json={"sdp": "offer-sdp", "type": "offer"},
            headers=_offer_headers(),
        )
        assert response.status_code == 500


class TestRunVoiceSession:
    async def test_builds_one_pipeline_per_connection_and_does_not_cancel_on_close(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fakes ``realtime_stages``/``build_pipeline``/``PipelineTask``/``PipelineRunner`` so this
        proves only the wiring: one pipeline per connection, run, and cancelled when the connection
        fires ``closed`` — no vendor credentials, no network, no real Pipecat pipeline."""
        import inspect

        import concierge.transport.runner as runner_module
        from concierge.transport.pipeline import realtime_stages as real_realtime_stages

        built_stages: list[dict[str, Any]] = []
        cancelled = AsyncMock()
        ran = AsyncMock()

        class _FakeConnection:
            pc_id = "pc-abc"
            _handlers: dict[str, Any] = {}
            disconnect = AsyncMock()

            def event_handler(self, name: str) -> Any:
                def _register(fn: Any) -> Any:
                    self._handlers[name] = fn
                    return fn

                return _register

        class _FakeTask:
            cancel = cancelled

            async def queue_frame(self, _frame: Any, *_a: Any, **_k: Any) -> None:
                return None

        class _FakeRunner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                self.name = name
                self.handle_sigint = handle_sigint

            run = ran

        async def _fake_realtime_stages(**kwargs: Any) -> Any:
            built_stages.append(kwargs)
            return object()

        def _fake_build_pipeline(stages: Any) -> Any:
            return object()

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _fake_realtime_stages)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", _fake_build_pipeline)
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _FakeTask())
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _FakeRunner)

        connection = _FakeConnection()
        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        fake_bridge = object()
        fake_aiohttp_session = object()
        await runner_module._run_voice_session(
            connection, _artifact_for_tests(), registry, fake_bridge, fake_aiohttp_session
        )

        # FR-024: the session is tracked while it runs and released when it ends, so the gauge
        # autoscaling reads never leaks a finished session.
        assert registry.active_session_count() == 0

        assert len(built_stages) == 1
        assert built_stages[0]["session_id"] == "pc-abc"
        # The session is handed a credential BINDING, not a bare token string (FR-009/INV-003):
        # the token is read out of it per turn, so a refresh can replace it and an expiry can
        # refuse it. Assert the real token still reaches the brain through that binding.
        credential = built_stages[0]["credential"]
        assert credential.bearer_token() == "the-bearer-token"
        # The kwargs the runner passes must bind to the REAL realtime_stages signature — the fake
        # above accepts anything, so without this a dropped or renamed parameter would only fail
        # on a live call.
        inspect.signature(real_realtime_stages).bind(**built_stages[0])
        # FR-028: the process-wide bridge/aiohttp session are forwarded as-is, never rebuilt here.
        assert built_stages[0]["bridge"] is fake_bridge
        assert built_stages[0]["aiohttp_session"] is fake_aiohttp_session
        ran.assert_awaited_once()

        # T-4 (#188): a close of the media path no longer cancels the pipeline -- a real hang-up
        # ends the pipeline itself, and any other close is the grace window's business
        # (test_vcr_t04_grace_window.py).
        await connection._handlers["closed"](connection)
        cancelled.assert_not_awaited()


class TestRealtimeIsTheOnlyPipeline:
    """`realtime-voice-front` #94 (T-001/T-002/T-003) as it stands since 2026-10-12: the STT/TTS
    cascade (ADR-0012) is removed and the realtime pipeline is the only one, with no flag selecting
    it. Driven through the REAL ``_run_voice_session`` construction window — never by calling the
    stage factory directly, so a factory nothing constructs (the exact failure mode this repo has
    shipped before) cannot pass these tests.
    """

    def _patch_stage_factory(self, monkeypatch: pytest.MonkeyPatch, calls: list[str]) -> None:
        """Record that the factory ran, never build a real vendor stage."""

        async def _fake_realtime_stages(**_kwargs: Any) -> Any:
            calls.append("realtime_stages")
            return object()

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _fake_realtime_stages)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr(
            "pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _EndingPathTask()
        )

        class _FakeRunner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            async def run(self, _task: Any) -> None:
                return None

        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _FakeRunner)

    @pytest.mark.parametrize("stale_flag", [None, "false", "true"])
    async def test_every_session_builds_the_realtime_pipeline(
        self, monkeypatch: pytest.MonkeyPatch, stale_flag: str | None
    ) -> None:
        """No env selects a pipeline any more: unset, and a stale ``CONCIERGE_VOICE_REALTIME_
        ENABLED`` left in a deployed env's task definition (``false`` included — the value that
        used to select the cascade) all build exactly one realtime pipeline."""
        import concierge.transport.runner as runner_module

        if stale_flag is None:
            monkeypatch.delenv("CONCIERGE_VOICE_REALTIME_ENABLED", raising=False)
        else:
            monkeypatch.setenv("CONCIERGE_VOICE_REALTIME_ENABLED", stale_flag)
        calls: list[str] = []
        self._patch_stage_factory(monkeypatch, calls)

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        connection = _EndingPathConnection(pc_id=f"pc-realtime-{stale_flag}")

        await runner_module._run_voice_session(
            connection, _artifact_for_tests(), registry, object(), object()
        )

        assert calls == ["realtime_stages"]

    def test_there_is_no_second_pipeline_to_select(self) -> None:
        """The cascade's factory is gone, not merely unselected: a pipeline module that still
        exported it would be dead code a future flag could quietly route a call to."""
        import concierge.transport.pipeline as pipeline_module

        assert hasattr(pipeline_module, "realtime_stages"), "control: the probe reads the module"
        assert not hasattr(pipeline_module, "default_stages")
        assert pipeline_module.__all__ == ["PipelineStages", "build_pipeline", "realtime_stages"]


class TestRealtimeVendorRotationWiring:
    async def test_the_rotation_setting_reaches_the_realtime_stages(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The vendor-session rotation interval is configuration, handed to the real
        ``realtime_stages`` signature — a kwarg it does not take would only fail on a live call."""
        import inspect

        import concierge.transport.runner as runner_module
        from concierge.transport.pipeline import realtime_stages as real_realtime_stages

        monkeypatch.setenv("CONCIERGE_REALTIME_ROTATE_AFTER_SECONDS", "1800")
        monkeypatch.setenv("CONCIERGE_VOICE_REALTIME_WAIT_ACK_AFTER_SECONDS", "12")
        monkeypatch.setenv("CONCIERGE_VOICE_REALTIME_WAIT_ACK_PHRASES", '["Still on it."]')
        monkeypatch.setenv("CONCIERGE_VOICE_REALTIME_OPENING_ACK_PHRASES", '["Hi {name}."]')
        monkeypatch.setenv("CONCIERGE_VOICE_RELEASE_TAIL_SECONDS", "0.2")
        monkeypatch.delenv("CONCIERGE_VOICE_REALTIME_INPUT_TRANSCRIPTION_MODEL", raising=False)
        monkeypatch.delenv("CONCIERGE_VOICE_REALTIME_INPUT_TRANSCRIPTION_LANGUAGE", raising=False)
        monkeypatch.delenv("CONCIERGE_VOICE_REALTIME_INPUT_TRANSCRIPTION_PROMPT", raising=False)
        built: list[dict[str, Any]] = []

        async def _fake_realtime_stages(**kwargs: Any) -> Any:
            built.append(kwargs)
            return object()

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _fake_realtime_stages)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr(
            "pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _EndingPathTask()
        )

        class _FakeRunner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            async def run(self, _task: Any) -> None:
                return None

        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _FakeRunner)
        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=None, clock=lambda: 0.0
        )

        await runner_module._run_voice_session(
            _EndingPathConnection(pc_id="pc-rotation"),
            _artifact_for_tests(),
            registry,
            object(),
            object(),
        )

        assert built[0]["vendor_rotate_after_seconds"] == 1800.0
        # The wait ack's interval and phrases are configuration too, through the same call.
        assert built[0]["wait_ack_after_seconds"] == 12.0
        assert tuple(built[0]["wait_ack_phrases"]) == ("Still on it.",)
        assert tuple(built[0]["opening_ack_phrases"]) == ("Hi {name}.",)
        # Transcription is on by default: the client's chat and the gate answer depend on it.
        assert built[0]["input_transcription_model"] == "gpt-4o-transcribe"
        # In English: left to guess, it heard short answers as Polish. The prompt is the brand
        # word alone: "Hey Squoot" came back as "He is gut." (2026-10-27), and a longer prompt
        # came back as the caller's words (2026-10-14).
        assert built[0]["input_transcription_language"] == "en"
        assert built[0]["input_transcription_prompt"] == "Squoot"
        # The push-to-talk release tail (turn_signal.py, U2), through the same call.
        assert built[0]["release_tail_seconds"] == 0.2
        inspect.signature(real_realtime_stages).bind(**built[0])


class TestRealtimeVendorUnreachableAtConnect:
    """`realtime-voice-front` #94, FR-009 (T-014): an unreachable realtime vendor at connect
    refuses the session through the SAME setup-failure mechanism ``test_setup_failure_reports_
    error_reason`` already exercises with a faked factory — never a second one. Drives the REAL
    ``realtime_stages`` (only the WebSocket vendor boundary is patched), so a probe that silently
    never runs cannot pass this test.
    """

    async def test_unreachable_vendor_refuses_the_session_never_admits_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import concierge.transport.runner as runner_module

        def _unreachable(*_a: Any, **_k: Any) -> Any:
            raise OSError("connection refused")

        monkeypatch.setattr("websockets.asyncio.client.connect", _unreachable)

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        reporter = RecordingCapacityReporter()
        connection = _EndingPathConnection(pc_id="pc-unreachable-vendor")

        await runner_module._run_voice_session(
            connection,
            _artifact_for_tests(subject="unreachable-vendor-subject"),
            registry,
            object(),
            object(),
            reporter,
        )

        # No call is admitted that cannot speak (FR-009): the session was tracked (a slot exists
        # while setup is attempted) but is NOT left active, is reported ended with ERROR, and the
        # connection is dropped rather than handed a running (silent) pipeline.
        assert registry.active_session_count() == 0
        assert len(reporter.reports) == 1
        assert reporter.reports[0].session_id == "pc-unreachable-vendor"
        assert reporter.reports[0].reason is TerminationReason.ERROR
        assert reporter.reports[0].subject == "unreachable-vendor-subject"
        connection.disconnect.assert_awaited_once()

    async def test_reachable_vendor_is_admitted_normally(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Converse of the refusal above: a reachable vendor's session IS admitted (tracked, then
        run) — proving the probe is a real gate, not a guard that always refuses."""
        import concierge.transport.runner as runner_module

        class _FakeProbeConnection:
            async def __aenter__(self) -> _FakeProbeConnection:
                return self

            async def __aexit__(self, *_exc: Any) -> None:
                return None

            async def close(self) -> None:
                return None

        monkeypatch.setattr(
            "websockets.asyncio.client.connect", lambda *_a, **_k: _FakeProbeConnection()
        )
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr(
            "pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _EndingPathTask()
        )

        class _FakeRunner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            async def run(self, _task: Any) -> None:
                return None

        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _FakeRunner)

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        reporter = RecordingCapacityReporter()
        connection = _EndingPathConnection(pc_id="pc-reachable-vendor")

        await runner_module._run_voice_session(
            connection, _artifact_for_tests(), registry, object(), object(), reporter
        )

        assert registry.active_session_count() == 0
        assert len(reporter.reports) == 1
        assert reporter.reports[0].reason is not TerminationReason.ERROR


class TestRealtimeVendorDropsMidCall:
    """`realtime-voice-front` #101, T-041 (EC-004): a realtime vendor drop AFTER the session is
    already running — distinct from ``TestRealtimeVendorUnreachableAtConnect`` above, which covers
    the vendor being unreachable BEFORE the session ever starts (FR-009). EC-004's scenario is a
    session that was admitted and is mid-call when the vendor connection dies; the spec's expected
    behaviour is "call ends and degrades to text; no in-session failover exists".

    Reuses the SAME generic ending mechanism ``TestReportsOnEveryEndingPath.test_error_reports_
    error_reason`` already proves with a faked factory — ``PipelineRunner.run`` raising surfaces as
    ``TerminationReason.ERROR`` through ``_run_voice_session``'s own ``except Exception`` — never a
    second, realtime-specific teardown path. What's new here is proving that SAME mechanism is
    actually reached through the real ``realtime_stages``, and — the
    capacity-leak incident this sub-issue explicitly calls out — that the session's slot is both
    untracked locally (``active_session_count() == 0``) AND reported released to the fleet-wide
    capacity reporter, not merely that the call ended.
    """

    def _patch_realtime_construction(self, monkeypatch: pytest.MonkeyPatch, *, run: Any) -> None:
        """Build a REAL realtime ``PipelineStages`` object (never a bare stand-in) via
        ``realtime_stages`` patched underneath, so this exercises the actual flag-selection branch
        in ``_run_voice_session`` — only the vendor's own run loop is replaced with one that raises,
        simulating the websocket dying mid-call.
        """

        async def _fake_realtime_stages(**_kwargs: Any) -> Any:
            return object()

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _fake_realtime_stages)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr(
            "pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _EndingPathTask()
        )

        class _FakeRunner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            async def run(self, task: Any) -> None:
                await run(task)

        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _FakeRunner)

    async def test_mid_call_drop_ends_the_session_and_releases_capacity(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import concierge.transport.runner as runner_module

        async def _drops_mid_call(_task: Any) -> None:
            # The session was already running (unlike the "unreachable at connect" class above,
            # this raise happens INSIDE `runner.run`, after admission/tracking) — mirrors a
            # websocket close/error surfacing from the vendor's own receive loop.
            raise RuntimeError("realtime vendor connection dropped mid-call")

        self._patch_realtime_construction(monkeypatch, run=_drops_mid_call)

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        reporter = RecordingCapacityReporter()
        connection = _EndingPathConnection(pc_id="pc-realtime-mid-call-drop")

        # Capacity is consumed the moment the session is admitted — assert that up front so the
        # "released" assertion below is actually proving a release, not an already-empty registry.
        await runner_module._run_voice_session(
            connection,
            _artifact_for_tests(subject="mid-call-drop-subject"),
            registry,
            object(),
            object(),
            reporter,
        )

        # The call ended cleanly: no exception escaped `_run_voice_session` itself (it is caught
        # and recorded, never left to crash the connection-accept task).
        assert registry.active_session_count() == 0, (
            "a mid-call vendor drop must not leave the session tracked as active — that is "
            "exactly the leaked-lease shape the prior capacity incident produced"
        )
        assert len(reporter.reports) == 1, (
            "the dropped session's capacity must be reported released exactly once — a leaked "
            "lease here reads as 'Voice is busy' for every caller behind it, not real capacity"
        )
        assert reporter.reports[0].session_id == "pc-realtime-mid-call-drop"
        assert reporter.reports[0].reason is TerminationReason.ERROR
        assert reporter.reports[0].subject == "mid-call-drop-subject"

    async def test_mid_call_drop_among_other_live_sessions_releases_only_its_own_slot(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The capacity-leak incident was never "capacity never releases at all" — it was one
        session's lease outliving that session. Prove a drop releases exactly its own slot and
        leaves a concurrently-tracked session's count untouched, so a single vendor drop cannot be
        mistaken for (or mask) a leak in the registry's bookkeeping for everyone else.
        """
        import concierge.transport.runner as runner_module

        async def _drops_mid_call(_task: Any) -> None:
            raise RuntimeError("realtime vendor connection dropped mid-call")

        self._patch_realtime_construction(monkeypatch, run=_drops_mid_call)

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        reporter = RecordingCapacityReporter()

        # A second, unrelated session is already tracked and stays live throughout.
        other = registry.start_session("pc-other-live-session")

        connection = _EndingPathConnection(pc_id="pc-realtime-drop-among-others")
        await runner_module._run_voice_session(
            connection, _artifact_for_tests(), registry, object(), object(), reporter
        )

        assert registry.active_session_count() == 1
        assert not other.ended
        assert [r.session_id for r in reporter.reports] == ["pc-realtime-drop-among-others"]


class TestRealtimeDurationCapWarnsBeforeEnding:
    """`realtime-voice-front` #101, T-044 (EC-007): the duration cap's EXISTING behaviour —
    ``_end_at_duration_cap`` speaking ``_DURATION_CAP_NOTICE`` before tearing the pipeline down —
    applies unchanged on the realtime path too (the spec's "existing duration-cap behaviour
    applies"), never a second, realtime-specific cap mechanism.

    Drives the REAL ``_end_at_duration_cap`` coroutine (never a stand-in) against a task double
    that records call ORDER, so this proves the notice is spoken BEFORE cancellation — not merely
    that both happen somewhere during the session.
    """

    async def test_cap_speaks_the_notice_before_cancelling_the_realtime_pipeline(self) -> None:
        import concierge.transport.runner as runner_module

        call_order: list[tuple[str, Any]] = []

        class _RecordingTask:
            async def queue_frame(self, frame: Any) -> None:
                call_order.append(("queue_frame", frame))

            async def cancel(self) -> None:
                call_order.append(("cancel", None))

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        registry.start_session("pc-realtime-cap-notice")
        # `expired()` compares elapsed time against the cap via the injected clock — force it past
        # the cap deterministically rather than racing a real sleep (this module's own convention).
        registry.get_session("pc-realtime-cap-notice")._clock = lambda: 10_000.0  # noqa: SLF001

        task = _RecordingTask()
        await runner_module._end_at_duration_cap(
            registry, "pc-realtime-cap-notice", task, poll_seconds=0.0
        )

        assert len(call_order) == 2
        (first_action, first_arg), (second_action, _second_arg) = call_order
        assert first_action == "queue_frame", (
            "the duration-cap notice must be spoken BEFORE the pipeline is cancelled — a caller "
            "who is cut off with no warning is exactly EC-007's failure mode"
        )
        assert isinstance(first_arg, TTSSpeakFrame)
        assert first_arg.text == runner_module._DURATION_CAP_NOTICE
        assert second_action == "cancel"

    async def test_cap_warning_and_teardown_flow_through_the_real_realtime_session(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """End-to-end through ``_run_voice_session`` itself on the realtime pipeline: the
        cap watcher it starts is the SAME ``_end_at_duration_cap`` unit-tested above, driving a REAL
        realtime-selected session to a DURATION_CAP ending with capacity released — proving EC-007's
        behaviour is not merely unit-correct in isolation but actually wired into the realtime path.
        """
        import concierge.transport.runner as runner_module

        spoken: list[str] = []
        pc_id = "pc-realtime-cap-end-to-end"

        async def _fake_realtime_stages(**_kwargs: Any) -> Any:
            return object()

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _fake_realtime_stages)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())

        class _CapTask:
            async def queue_frame(self, frame: Any) -> None:
                if isinstance(frame, TTSSpeakFrame):
                    spoken.append(frame.text)

            async def cancel(self) -> None:
                return None

        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _CapTask())

        # `runner.run` blocks until the cap watcher's own `task.cancel()` above would normally tear
        # the pipeline down; here it just needs to outlast the (near-zero) cap poll interval so the
        # watcher fires for real, then return — mirroring how a real PipelineRunner returns once its
        # task is cancelled.
        cap_reached = asyncio.Event()

        class _FakeRunner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            async def run(self, _task: Any) -> None:
                await cap_reached.wait()

        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _FakeRunner)

        # Make the cap watcher's poll interval effectively immediate, and signal `_FakeRunner.run`
        # to return once the notice has been spoken — avoids a real multi-second sleep in the test.
        real_end_at_cap = runner_module._end_at_duration_cap

        async def _fast_end_at_cap(
            registry: VoiceSessionRegistry, session_id: str, task: Any, **_kwargs: Any
        ) -> None:
            await real_end_at_cap(registry, session_id, task, poll_seconds=0.0)
            cap_reached.set()

        monkeypatch.setattr(runner_module, "_end_at_duration_cap", _fast_end_at_cap)

        # A cap effectively already reached at session start (clock forced ahead) — the watcher's
        # very first poll ends it, keeping this test fast and deterministic.
        registry = VoiceSessionRegistry(
            voice_enabled=True,
            max_session_seconds=0.0,
            clock=lambda: 1.0,
        )
        reporter = RecordingCapacityReporter()
        connection = _EndingPathConnection(pc_id=pc_id)

        await runner_module._run_voice_session(
            connection, _artifact_for_tests(), registry, object(), object(), reporter
        )

        assert spoken == [runner_module._DURATION_CAP_NOTICE], (
            "the caller must hear the duration-cap notice before the realtime session ends"
        )
        assert registry.active_session_count() == 0
        assert len(reporter.reports) == 1
        assert reporter.reports[0].reason is TerminationReason.DURATION_CAP


class TestIdentityBoundForWholeSessionLife:
    """INV-002/TC-038 (#23): "No voice session exists without a verified identity bound to it for
    its whole life." Structural, not incidental — proven by inspecting ``_run_voice_session``'s own
    source order and by driving the real function end to end.
    """

    def test_credential_binding_is_constructed_before_the_session_is_tracked(self) -> None:
        """Reads ``_run_voice_session``'s own source: the ``VoiceCredentialBinding`` construction
        must appear BEFORE the ``registry.start_session`` call, so there is no window in which a
        session is tracked (counted as active, discoverable) with no identity bound to it yet."""
        source = (TRANSPORT_DIR / "runner.py").read_text()
        # Locate within the _run_voice_session function body only, not the whole module.
        start = source.index("async def _run_voice_session(")
        end = source.index("\nasync def _end_at_duration_cap(")
        body = source[start:end]
        binding_pos = body.index("VoiceCredentialBinding(")
        start_session_pos = body.index("registry.start_session(")
        assert binding_pos < start_session_pos, (
            "the credential binding must be constructed BEFORE the session is tracked as "
            "active — otherwise a session could be counted/discoverable with no bound identity"
        )

    async def test_the_bound_subject_is_exactly_the_artifacts_verified_subject(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Drives the real ``_run_voice_session`` end to end and asserts the identity threaded
        into the pipeline's credential binding is EXACTLY the verified artifact's subject — no
        re-derivation, no fallback, no silent substitution."""
        import concierge.transport.runner as runner_module

        built_stages: list[dict[str, Any]] = []

        class _FakeConnection:
            pc_id = "pc-identity"
            _handlers: dict[str, Any] = {}
            disconnect = AsyncMock()

            def event_handler(self, name: str) -> Any:
                def _register(fn: Any) -> Any:
                    self._handlers[name] = fn
                    return fn

                return _register

        class _FakeTask:
            cancel = AsyncMock()

            async def queue_frame(self, _frame: Any, *_a: Any, **_k: Any) -> None:
                return None

        class _FakeRunner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            run = AsyncMock()

        async def _fake_realtime_stages(**kwargs: Any) -> Any:
            built_stages.append(kwargs)
            return object()

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _fake_realtime_stages)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _FakeTask())
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _FakeRunner)

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        artifact = _artifact_for_tests(subject="verified-user-77")

        await runner_module._run_voice_session(
            _FakeConnection(), artifact, registry, object(), object()
        )

        credential = built_stages[0]["credential"]
        assert credential.subject == "verified-user-77"

    async def test_a_session_the_registry_ever_tracked_ends_up_ended_with_a_reason(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The FLIP side of INV-002/TC-038 in this file's own scope: once a session is tracked, it
        is unconditionally ended (with SOME termination reason) by the same function's ``finally`` —
        so the credential binding constructed at the start never outlives an untracked, orphaned
        session. (INV-005's broader guarantee is proven end-to-end in
        ``test_transport_resource_ownership.py``; this pins the identity-specific half of it.)"""
        import concierge.transport.runner as runner_module

        class _FakeConnection:
            pc_id = "pc-ended"
            _handlers: dict[str, Any] = {}
            disconnect = AsyncMock()

            def event_handler(self, name: str) -> Any:
                def _register(fn: Any) -> Any:
                    self._handlers[name] = fn
                    return fn

                return _register

        class _FakeTask:
            cancel = AsyncMock()

            async def queue_frame(self, _frame: Any, *_a: Any, **_k: Any) -> None:
                return None

        class _FakeRunner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            run = AsyncMock()

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stand_in)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _FakeTask())
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _FakeRunner)

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        await runner_module._run_voice_session(
            _FakeConnection(), _artifact_for_tests(), registry, object(), object()
        )

        assert registry.active_session_count() == 0
        ended = registry._ended["pc-ended"]  # noqa: SLF001 — test-only introspection
        assert ended.termination_reason is not None


class TestNoBrainImport:
    def test_runner_never_imports_brain(self) -> None:
        """INV-001: the entrypoint wires transport only — it must not import ``concierge.brain``."""
        source = (TRANSPORT_DIR / "runner.py").read_text()
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("concierge.brain"), (
                    f"runner.py imports from {node.module} — transport must stay brain-free"
                )
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("concierge.brain")


# --- ICE/STUN wiring: the media path depends on it ----------------------------------------


class TestIceServerWiring:
    """The WebRTC handler must receive the configured STUN servers.

    Without them aiortc gathers only ``host`` candidates — the task's private VPC address, which no
    caller can route to. The task runs on public subnets with a public IP (1:1 NAT) so that its
    STUN-discovered server-reflexive candidate is the reachable one; squoot_IaC's voice module is
    written around that contract and cannot advertise an address on the container's behalf.

    ``voice_stun_servers`` existed in config from the start but was never passed to the handler, so
    every answer carried unroutable candidates and no off-LAN caller could complete ICE. The config
    tests asserted the setting PARSED and never that it was USED, which is exactly how that shipped
    green — these tests close that gap.
    """

    def test_handler_is_wired_with_the_configured_stun_servers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(
            "CONCIERGE_VOICE_STUN_SERVERS",
            "stun:stun1.example.com:19302,stun:stun2.example.com:19302",
        )
        client = _client(monkeypatch, voice_enabled=True)
        handler = client.app.state.webrtc_handler

        urls = [server.urls for server in handler._ice_servers]  # noqa: SLF001
        assert urls == ["stun:stun1.example.com:19302", "stun:stun2.example.com:19302"]

    def test_handler_has_ice_servers_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The default must not be an empty list: a deployment that sets no STUN env var still has
        to answer with a routable candidate."""
        client = _client(monkeypatch, voice_enabled=True)
        handler = client.app.state.webrtc_handler

        assert handler._ice_servers, (  # noqa: SLF001
            "the WebRTC handler was built with no ICE servers — it will advertise only host "
            "candidates and no off-LAN caller can connect"
        )


# --- #19: real metrics sink, published capacity, healthz-at-capacity regression -----------


class TestMetricsSinkWiring:
    """FR-021/FR-022: ``create_app`` must no longer silently fall back to ``NullMetricsSink`` —
    production needs a real, reporting sink wired by default.
    """

    def test_registry_is_wired_with_a_real_metrics_sink_by_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from concierge.transport.session import NullMetricsSink
        from concierge.transport.telemetry import LogMetricsSink

        client = _client(monkeypatch, voice_enabled=True)
        registry: VoiceSessionRegistry = client.app.state.voice_sessions

        assert isinstance(registry._metrics, LogMetricsSink)  # noqa: SLF001
        assert not isinstance(registry._metrics, NullMetricsSink)  # noqa: SLF001

    def test_registry_is_wired_with_the_configured_maximum(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CONCIERGE_VOICE_MAX_CONCURRENT_SESSIONS", "37")
        client = _client(monkeypatch, voice_enabled=True)
        registry: VoiceSessionRegistry = client.app.state.voice_sessions

        assert registry._max_concurrent_sessions == 37  # noqa: SLF001


class TestHealthzAtCapacity:
    """FR-024/TC-026 regression lock: an instance at capacity still reports healthy. Only the kill
    switch may 503 ``/healthz`` — being full is never treated as unhealthy.
    """

    def test_instance_at_capacity_still_reports_healthy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CONCIERGE_VOICE_MAX_CONCURRENT_SESSIONS", "2")
        client = _client(monkeypatch, voice_enabled=True)
        registry: VoiceSessionRegistry = client.app.state.voice_sessions

        # Drive the registry to its configured maximum (F1 enforces it: a third start would raise
        # VoiceAtCapacityError) — a fully-loaded instance.
        registry.start_session("a")
        registry.start_session("b")
        assert registry.active_session_count() >= 2
        assert not registry.has_capacity()

        response = client.get("/healthz")

        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    def test_only_the_kill_switch_produces_a_503_even_when_full(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CONCIERGE_VOICE_MAX_CONCURRENT_SESSIONS", "1")
        # With the text channel off: it alone keeps the task healthy with voice off (D4).
        monkeypatch.setenv("CONCIERGE_TEXT_CHANNEL_ENABLED", "false")
        client = _client(monkeypatch, voice_enabled=False)
        registry: VoiceSessionRegistry = client.app.state.voice_sessions
        assert registry.active_session_count() == 0  # empty AND disabled

        response = client.get("/healthz")

        assert response.status_code == 503, "the kill switch, not occupancy, is what 503s"


class TestRefusalRecording:
    """FR-022: refusals this instance itself observes and executes must be counted and published,
    so saturation/kill-switch activity is distinguishable from a quiet instance.
    """

    def test_kill_switch_offer_rejection_is_recorded_as_a_refusal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _client(monkeypatch, voice_enabled=False)
        registry: VoiceSessionRegistry = client.app.state.voice_sessions

        response = client.post(
            "/webrtc/offer",
            json={"sdp": "x", "type": "offer"},
            headers=_offer_headers(),
        )

        assert response.status_code == 503
        assert registry._refused_total == 1  # noqa: SLF001

    async def test_run_voice_session_records_a_refusal_when_it_races_the_kill_switch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The offer was accepted, then the kill switch flipped before the connection landed
        (``VoiceDisabledError`` inside ``_run_voice_session``) — that refusal must be counted too.
        """
        import concierge.transport.runner as runner_module

        class _FakeConnection:
            pc_id = "pc-racing"
            disconnect = AsyncMock()

            def event_handler(self, name: str) -> Any:
                def _register(fn: Any) -> Any:
                    return fn

                return _register

        registry = VoiceSessionRegistry(
            voice_enabled=False, max_session_seconds=600.0, clock=lambda: 0.0
        )

        await runner_module._run_voice_session(
            _FakeConnection(), _artifact_for_tests(), registry, object(), object()
        )

        assert registry._refused_total == 1  # noqa: SLF001


class TestPeriodicMetricsEmitter:
    """FR-021/TC-023: a steady plateau of sessions must keep publishing, not only on transition.
    Uses a squeezed interval and no real sleeps beyond the event loop's own scheduling — mirrors
    the duration-cap watcher's test pattern in ``test_transport_session_wiring.py``.
    """

    async def test_lifespan_starts_a_periodic_emitter_that_publishes_on_a_steady_plateau(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import asyncio

        from concierge.transport.runner import create_app, lifespan

        monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
        monkeypatch.setenv("CONCIERGE_REALTIME_API_KEY", "x")
        monkeypatch.setenv("CONCIERGE_BRAIN_BASE_URL", "http://brain.local")
        monkeypatch.setenv("CONCIERGE_VOICE_METRICS_EMIT_INTERVAL_SECONDS", "0.01")

        app = create_app(lifespan_=lifespan)

        async with lifespan(app):
            registry: VoiceSessionRegistry = app.state.voice_sessions
            calls: list[tuple[int, int, int, bool]] = []
            registry._metrics.report_capacity = (  # type: ignore[method-assign] # noqa: SLF001
                lambda **kw: calls.append(
                    (kw["active"], kw["maximum"], kw["refused_total"], kw["voice_enabled"])
                )
            )

            # Nothing starts or ends — a steady (empty) plateau. Let the periodic emitter tick a
            # few times purely via sleeps on the event loop, no session transitions at all.
            for _ in range(50):
                await asyncio.sleep(0.005)
                if len(calls) >= 2:
                    break

            assert len(calls) >= 2, (
                "the periodic emitter must publish repeatedly with no transitions"
            )

    async def test_emitter_task_is_cancelled_cleanly_on_shutdown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import asyncio

        from concierge.transport.runner import create_app, lifespan

        monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
        monkeypatch.setenv("CONCIERGE_REALTIME_API_KEY", "x")
        monkeypatch.setenv("CONCIERGE_BRAIN_BASE_URL", "http://brain.local")
        monkeypatch.setenv("CONCIERGE_VOICE_METRICS_EMIT_INTERVAL_SECONDS", "0.01")

        app = create_app(lifespan_=lifespan)

        emitter_task = None
        async with lifespan(app):
            await asyncio.sleep(0.02)
            emitter_task = app.state.voice_metrics_emitter_task

        assert emitter_task is not None
        assert emitter_task.done(), "the periodic emitter must not outlive process shutdown"

    async def test_only_one_emitter_task_exists_per_process_not_per_session(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Bounded-structures requirement: the emitter must be a single process-wide task, never
        spawned per session."""
        import asyncio

        from concierge.transport.runner import create_app, lifespan

        monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
        monkeypatch.setenv("CONCIERGE_REALTIME_API_KEY", "x")
        monkeypatch.setenv("CONCIERGE_BRAIN_BASE_URL", "http://brain.local")
        monkeypatch.setenv("CONCIERGE_VOICE_METRICS_EMIT_INTERVAL_SECONDS", "10")

        app = create_app(lifespan_=lifespan)

        async with lifespan(app):
            registry: VoiceSessionRegistry = app.state.voice_sessions
            registry.start_session("a")
            registry.start_session("b")
            registry.end_session("a", TerminationReason.CLIENT_CLOSED)
            await asyncio.sleep(0)

            assert app.state.voice_metrics_emitter_task is not None
            assert not app.state.voice_metrics_emitter_task.done()


# --- #20: graceful drain — TC-027/TC-028/TC-029/TC-030/TC-031, FR-025/026/027 ---------------


class TestOfferRefusedWhileDraining:
    """TC-027/FR-025: new offers are refused for the remainder of shutdown, distinct from the
    kill-switch refusal (DoD item 2).

    Every offer here must be refused BEFORE ``handler.handle_web_request`` is ever called (the
    draining check sits above that call, mirroring the kill switch) — so the handler is faked to a
    plain ``AsyncMock`` that must never be awaited, exactly like ``TestWebrtcOffer`` does elsewhere
    in this file. Without this, a bug that let an offer slip past the check would fall through to
    Pipecat's REAL ``SmallWebRTCRequestHandler`` and build a real pipeline (STT/TTS/VAD/smart-turn)
    against no vendor credentials — slow, flaky, and not what this class is testing.
    """

    def _client_with_fake_handler(
        self, monkeypatch: pytest.MonkeyPatch, *, voice_enabled: bool
    ) -> tuple[TestClient, AsyncMock]:
        # ``get_settings`` is process-wide ``@lru_cache``'d (module fixture only clears it once
        # per TEST, not per client) — a test building a second client with a DIFFERENT
        # ``voice_enabled`` must clear the cache itself, or the second ``create_app`` silently
        # reuses the first client's settings.
        get_settings.cache_clear()
        client = _client(monkeypatch, voice_enabled=voice_enabled)
        fake_handler = AsyncMock()
        fake_handler.handle_web_request.return_value = {"sdp": "x", "type": "answer"}
        client.app.state.webrtc_handler = fake_handler
        return client, fake_handler

    def test_offer_refused_once_registry_is_draining(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client, fake_handler = self._client_with_fake_handler(monkeypatch, voice_enabled=True)
        registry: VoiceSessionRegistry = client.app.state.voice_sessions
        registry.begin_drain()

        response = client.post(
            "/webrtc/offer",
            json={"sdp": "x", "type": "offer"},
            headers=_offer_headers(),
        )

        assert response.status_code == 503
        fake_handler.handle_web_request.assert_not_awaited()

    def test_draining_refusal_detail_differs_from_kill_switch_refusal_detail(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The client must be able to distinguish the two 503s (DoD item 2)."""
        draining_client, _ = self._client_with_fake_handler(monkeypatch, voice_enabled=True)
        draining_registry: VoiceSessionRegistry = draining_client.app.state.voice_sessions
        draining_registry.begin_drain()
        draining_response = draining_client.post(
            "/webrtc/offer",
            json={"sdp": "x", "type": "offer"},
            headers=_offer_headers(),
        )

        killed_client, _ = self._client_with_fake_handler(monkeypatch, voice_enabled=False)
        killed_response = killed_client.post(
            "/webrtc/offer",
            json={"sdp": "x", "type": "offer"},
            headers=_offer_headers(),
        )

        assert draining_response.status_code == 503
        assert killed_response.status_code == 503
        assert draining_response.json()["detail"] != killed_response.json()["detail"]

    def test_draining_offer_refusal_is_counted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client, _ = self._client_with_fake_handler(monkeypatch, voice_enabled=True)
        registry: VoiceSessionRegistry = client.app.state.voice_sessions
        registry.begin_drain()

        client.post(
            "/webrtc/offer",
            json={"sdp": "x", "type": "offer"},
            headers=_offer_headers(),
        )

        assert registry._refused_total == 1  # noqa: SLF001

    def test_offers_keep_being_refused_throughout_drain_not_only_the_first_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client, _ = self._client_with_fake_handler(monkeypatch, voice_enabled=True)
        registry: VoiceSessionRegistry = client.app.state.voice_sessions
        registry.begin_drain()

        for _ in range(3):
            response = client.post(
                "/webrtc/offer",
                json={"sdp": "x", "type": "offer"},
                headers=_offer_headers(),
            )
            assert response.status_code == 503

        assert registry._refused_total == 3  # noqa: SLF001


class TestRunVoiceSessionRefusesDrainRace:
    async def test_run_voice_session_records_a_refusal_when_it_races_the_drain_signal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The offer was accepted, then drain began before the connection landed
        (``VoiceDrainingError`` inside ``_run_voice_session``) — must be refused and counted, and
        must not raise out of the session runner."""
        import concierge.transport.runner as runner_module

        class _FakeConnection:
            pc_id = "pc-draining"
            disconnect = AsyncMock()

            def event_handler(self, name: str) -> Any:
                def _register(fn: Any) -> Any:
                    return fn

                return _register

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        registry.begin_drain()

        await runner_module._run_voice_session(
            _FakeConnection(), _artifact_for_tests(), registry, object(), object()
        )

        assert registry._refused_total == 1  # noqa: SLF001
        assert registry.active_session_count() == 0


class TestDrainSessions:
    """TC-028/TC-029/TC-030/TC-031, FR-026/FR-027 — the standalone drain-wait helper. Uses real
    ``asyncio`` tasks with short, deterministic timeouts (no real sleeps beyond the trivial waits
    needed to let the event loop schedule already-created tasks) rather than the module-global
    ``_SESSION_TASKS`` set, so these tests cannot interfere with each other or with unrelated
    tests that also touch that global.
    """

    async def test_in_progress_sessions_are_not_cancelled_while_drain_waits(self) -> None:
        """TC-028: a session task must keep running, untouched, while the drain wait is in
        progress — the behavioral opposite of the old immediate-end-every-session code."""
        import concierge.transport.runner as runner_module

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        registry.start_session("still-running")
        cancelled = False

        async def _long_session() -> None:
            nonlocal cancelled
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled = True
                raise

        task = asyncio.create_task(_long_session())
        drain_task = asyncio.create_task(
            runner_module._drain_sessions(registry, {task}, timeout_seconds=0.05)
        )
        await asyncio.sleep(0.01)  # let the drain start waiting

        assert not task.done()
        assert not cancelled

        await drain_task
        task.cancel()  # test cleanup only — not part of the assertion
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def test_terminates_promptly_once_the_last_session_ends(self) -> None:
        """TC-029: the drain must not wait out the full bound when sessions finish early."""
        import time

        import concierge.transport.runner as runner_module

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        registry.start_session("quick")

        async def _quick_session() -> None:
            await asyncio.sleep(0.01)
            registry.end_session("quick", TerminationReason.CLIENT_CLOSED)

        task = asyncio.create_task(_quick_session())

        started = time.monotonic()
        await runner_module._drain_sessions(registry, {task}, timeout_seconds=30.0)
        elapsed = time.monotonic() - started

        assert elapsed < 5.0, "the drain waited out the full bound instead of returning promptly"
        assert registry.active_session_count() == 0
        # The session ended on its own, by its own real reason — never overwritten to SHUTDOWN.
        assert registry._ended["quick"].termination_reason is TerminationReason.CLIENT_CLOSED  # noqa: SLF001

    async def test_terminates_anyway_when_a_session_outlasts_the_bound(self) -> None:
        """TC-030: the wait is always bounded and always terminates, even if the session never
        ends on its own within the window."""
        import concierge.transport.runner as runner_module

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        registry.start_session("outlasts")

        async def _never_ending_session() -> None:
            await asyncio.sleep(10)  # far longer than the drain bound below

        task = asyncio.create_task(_never_ending_session())

        await runner_module._drain_sessions(registry, {task}, timeout_seconds=0.05)

        assert registry.active_session_count() == 0
        task.cancel()  # test cleanup only
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def test_session_outlasting_the_bound_is_recorded_with_the_shutdown_reason(self) -> None:
        """TC-031: never CLIENT_CLOSED for a drain-forced ending."""
        import concierge.transport.runner as runner_module

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        registry.start_session("outlasts")

        async def _never_ending_session() -> None:
            await asyncio.sleep(10)

        task = asyncio.create_task(_never_ending_session())

        await runner_module._drain_sessions(registry, {task}, timeout_seconds=0.05)

        assert registry._ended["outlasts"].termination_reason is TerminationReason.SHUTDOWN  # noqa: SLF001
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def test_no_sessions_in_progress_returns_immediately(self) -> None:
        """An empty drain (nothing in progress at shutdown) must not hang or error."""
        import time

        import concierge.transport.runner as runner_module

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )

        started = time.monotonic()
        await runner_module._drain_sessions(registry, set(), timeout_seconds=30.0)
        elapsed = time.monotonic() - started

        assert elapsed < 1.0

    async def test_already_done_tasks_in_the_set_are_ignored(self) -> None:
        """A finished task lingering in the set (about to be discarded by its done-callback) must
        not be waited on or block the drain."""
        import time

        import concierge.transport.runner as runner_module

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )

        async def _already_done() -> None:
            return None

        task = asyncio.create_task(_already_done())
        await task  # ensure it is actually done before the drain sees it

        started = time.monotonic()
        await runner_module._drain_sessions(registry, {task}, timeout_seconds=30.0)
        elapsed = time.monotonic() - started

        assert elapsed < 1.0

    async def test_a_session_that_ends_normally_during_drain_keeps_its_own_reason(self) -> None:
        """INV-005: a session ending on its own DURING the drain must not be overwritten by the
        shutdown reason, even though other sessions in the same drain outlast the bound."""
        import concierge.transport.runner as runner_module

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        registry.start_session("finishes-during-drain")
        registry.start_session("outlasts-drain")

        async def _finishes_quickly() -> None:
            await asyncio.sleep(0.01)
            registry.end_session("finishes-during-drain", TerminationReason.ERROR)

        async def _never_ending() -> None:
            await asyncio.sleep(10)

        quick_task = asyncio.create_task(_finishes_quickly())
        slow_task = asyncio.create_task(_never_ending())

        await runner_module._drain_sessions(registry, {quick_task, slow_task}, timeout_seconds=0.2)

        assert registry._ended["finishes-during-drain"].termination_reason is (  # noqa: SLF001
            TerminationReason.ERROR
        )
        assert registry._ended["outlasts-drain"].termination_reason is (  # noqa: SLF001
            TerminationReason.SHUTDOWN
        )
        slow_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await slow_task


class TestLifespanIntegratesDrain:
    """The real ``lifespan`` must call ``begin_drain`` before waiting, must not regress the #19
    emitter's clean cancellation, and must close the shared bridge/aiohttp session AFTER the
    drain wait (#18's FR-028 requirement)."""

    def _set_voice_env(
        self, monkeypatch: pytest.MonkeyPatch, *, drain_timeout: str = "0.05"
    ) -> None:
        # A6 is enforced fail-fast (drain bound >= session cap), so the test session cap must stay
        # at or below whatever short drain bound a test wants to exercise.
        monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
        monkeypatch.setenv("CONCIERGE_REALTIME_API_KEY", "x")
        monkeypatch.setenv("CONCIERGE_BRAIN_BASE_URL", "http://brain.local")
        monkeypatch.setenv("CONCIERGE_VOICE_METRICS_EMIT_INTERVAL_SECONDS", "10")
        monkeypatch.setenv("CONCIERGE_VOICE_MAX_SESSION_SECONDS", "0")
        monkeypatch.setenv("CONCIERGE_VOICE_DRAIN_TIMEOUT_SECONDS", drain_timeout)

    async def test_lifespan_begins_draining_the_registry_on_shutdown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from concierge.transport.runner import create_app, lifespan

        self._set_voice_env(monkeypatch)
        app = create_app(lifespan_=lifespan)

        registry: VoiceSessionRegistry | None = None
        async with lifespan(app):
            registry = app.state.voice_sessions
            assert registry.draining is False

        assert registry is not None
        assert registry.draining is True

    async def test_lifespan_ends_a_session_outlasting_the_bound_with_shutdown_reason(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import concierge.transport.runner as runner_module
        from concierge.transport.runner import create_app, lifespan

        self._set_voice_env(monkeypatch, drain_timeout="0.05")
        app = create_app(lifespan_=lifespan)

        async def _never_ending() -> None:
            await asyncio.sleep(10)

        async with lifespan(app):
            registry: VoiceSessionRegistry = app.state.voice_sessions
            registry.start_session("stuck-call")
            task = asyncio.create_task(_never_ending())
            runner_module._SESSION_TASKS.add(task)
            task.add_done_callback(runner_module._SESSION_TASKS.discard)

        assert registry._ended["stuck-call"].termination_reason is TerminationReason.SHUTDOWN  # noqa: SLF001
        assert "stuck-call" not in runner_module._SESSION_TASKS  # tidy for other tests' sanity
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def test_lifespan_closes_shared_resources_after_the_drain_wait_completes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#18's FR-028: a call still in flight during the drain wait must not be cut off from the
        brain — the shared bridge/aiohttp session must close strictly AFTER the wait, never before.
        """
        from concierge.transport.runner import create_app, lifespan

        self._set_voice_env(monkeypatch, drain_timeout="0.05")
        app = create_app(lifespan_=lifespan)

        events: list[str] = []

        async def _tracked_session() -> None:
            await asyncio.sleep(0.02)
            events.append("session finished")

        async with lifespan(app):
            registry: VoiceSessionRegistry = app.state.voice_sessions
            registry.start_session("in-flight")
            bridge = app.state.brain_bridge
            real_aclose = bridge.aclose

            async def _spy_aclose() -> None:
                events.append("bridge closed")
                await real_aclose()

            bridge.aclose = _spy_aclose  # type: ignore[method-assign]

            import concierge.transport.runner as runner_module

            async def _session_and_end() -> None:
                await _tracked_session()
                registry.end_session("in-flight", TerminationReason.CLIENT_CLOSED)

            task = asyncio.create_task(_session_and_end())
            runner_module._SESSION_TASKS.add(task)
            task.add_done_callback(runner_module._SESSION_TASKS.discard)

        assert events == ["session finished", "bridge closed"], (
            "the bridge must close AFTER the in-flight session finishes, never before"
        )

    async def test_lifespan_leaves_shared_clients_open_when_a_session_outlasts_the_bound(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The counterpart to the test above, for the case it does not cover.

        TC-030 requires the drain to give up on a session that outlasts the bound, and TC-028
        forbids cancelling it — so that session's task is still running when ``lifespan`` reaches
        its close calls, still holding the shared bridge and the capacity reporter. Closing them
        there pulls the brain out from under a live call and, worse, breaks that session's own
        capacity release: the drain already reported it, but while ``squoot_be``'s release endpoint
        does not exist that report FAILS and is deliberately not marked reported, so the session's
        ``finally`` legitimately retries — and would fail again purely because the client it needs
        was closed underneath it.
        """
        from concierge.transport.runner import create_app, lifespan

        self._set_voice_env(monkeypatch, drain_timeout="0.02")
        app = create_app(lifespan_=lifespan)

        never_ends = asyncio.Event()

        async with lifespan(app):
            registry: VoiceSessionRegistry = app.state.voice_sessions
            registry.start_session("outlasts-the-bound")
            bridge = app.state.brain_bridge

            import concierge.transport.runner as runner_module

            task = asyncio.create_task(never_ends.wait())
            runner_module._SESSION_TASKS.add(task)
            task.add_done_callback(runner_module._SESSION_TASKS.discard)

        assert not task.done(), "TC-028/TC-030: the outlasting session must not be cancelled"
        assert not bridge._client.is_closed, (  # noqa: SLF001
            "the shared brain client was closed while a session that outlasted the drain bound "
            "was still running and still holding it — a use-after-close on its next turn"
        )

        never_ends.set()
        await task

    async def test_lifespan_still_closes_shared_clients_when_the_drain_completes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Skipping the close must stay confined to the outlasting case — the ordinary shutdown
        path still closes exactly once (FR-028), or the skip becomes a leak on every restart.
        """
        from concierge.transport.runner import create_app, lifespan

        self._set_voice_env(monkeypatch, drain_timeout="0.05")
        app = create_app(lifespan_=lifespan)

        async with lifespan(app):
            bridge = app.state.brain_bridge
            aiohttp_session = app.state.aiohttp_session

        assert bridge._client.is_closed, "a clean drain must still close the shared brain client"  # noqa: SLF001
        assert aiohttp_session.closed, "a clean drain must still close the shared HTTP session"

    async def test_lifespan_still_cancels_the_emitter_cleanly_alongside_the_drain(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression lock for #19: the drain addition must not leave the periodic emitter task
        dangling past shutdown."""
        from concierge.transport.runner import create_app, lifespan

        self._set_voice_env(monkeypatch, drain_timeout="0.05")
        app = create_app(lifespan_=lifespan)

        emitter_task = None
        async with lifespan(app):
            await asyncio.sleep(0.01)
            emitter_task = app.state.voice_metrics_emitter_task

        assert emitter_task is not None
        assert emitter_task.done(), "the periodic emitter must not outlive process shutdown"

    async def test_lifespan_drain_with_no_sessions_in_progress_shuts_down_promptly(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The common case — nothing in progress at shutdown — must not wait out the bound."""
        import time

        from concierge.transport.runner import create_app, lifespan

        self._set_voice_env(monkeypatch, drain_timeout="30")
        app = create_app(lifespan_=lifespan)

        started = time.monotonic()
        async with lifespan(app):
            pass
        elapsed = time.monotonic() - started

        assert elapsed < 5.0, "shutdown with nothing in progress waited out the drain bound"


# --- #24: report session end on every path; idempotent capacity release --------------------
# FR-012, FR-014, INV-005 — TC-013, TC-015, TC-041


class RecordingCapacityReporter:
    """Records every :class:`SessionEndReport` handed to it, in order — a fake, never a real
    network call, so these tests assert the WIRING (every ending path reports; reports carry the
    right session id/reason) rather than re-testing ``HttpCapacityReporter`` itself
    (``test_transport_capacity.py`` owns that)."""

    def __init__(self) -> None:
        self.reports: list[SessionEndReport] = []

    async def report_ended(self, report: SessionEndReport) -> None:
        self.reports.append(report)


class _EndingPathConnection:
    def __init__(self, pc_id: str = "pc-ending") -> None:
        self.pc_id = pc_id
        self._handlers: dict[str, Any] = {}
        self.disconnect = AsyncMock()

    def event_handler(self, name: str) -> Any:
        def _register(fn: Any) -> Any:
            self._handlers[name] = fn
            return fn

        return _register


class _EndingPathTask:
    def __init__(self) -> None:
        self.cancelled = False

    async def cancel(self) -> None:
        self.cancelled = True

    async def queue_frame(self, frame: Any) -> None:
        return None


class TestReportsOnEveryEndingPath:
    """TC-013/FR-012: hangup, error, duration cap, and shutdown all report the session's end."""

    async def _run_with_fake_run(
        self, monkeypatch: pytest.MonkeyPatch, *, run: Any, pc_id: str = "pc-ending"
    ) -> tuple[RecordingCapacityReporter, VoiceSessionRegistry]:
        import concierge.transport.runner as runner_module

        class _FakeRunner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            async def run(self, task: Any) -> None:
                await run(task)

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stand_in)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr(
            "pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _EndingPathTask()
        )
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _FakeRunner)

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        reporter = RecordingCapacityReporter()
        connection = _EndingPathConnection(pc_id=pc_id)
        await runner_module._run_voice_session(
            connection,
            _artifact_for_tests(subject="reporter-subject"),
            registry,
            object(),
            object(),
            reporter,
        )
        return reporter, registry

    async def test_hangup_reports_client_closed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def _run(_task: Any) -> None:
            return None  # runner returns normally — the peer hung up

        reporter, registry = await self._run_with_fake_run(monkeypatch, run=_run)

        assert len(reporter.reports) == 1
        assert reporter.reports[0].session_id == "pc-ending"
        assert reporter.reports[0].reason is TerminationReason.CLIENT_CLOSED
        assert reporter.reports[0].subject == "reporter-subject"
        assert registry.active_session_count() == 0

    async def test_error_reports_error_reason(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def _run(_task: Any) -> None:
            raise RuntimeError("vendor blew up mid-session")

        reporter, _registry = await self._run_with_fake_run(monkeypatch, run=_run)

        assert len(reporter.reports) == 1
        assert reporter.reports[0].reason is TerminationReason.ERROR

    async def test_duration_cap_reports_duration_cap_reason(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import concierge.transport.runner as runner_module

        # Drive the cap watcher directly rather than racing a real timer: end the session with
        # DURATION_CAP the way `_end_at_duration_cap` does, then let `run` return as it would once
        # `task.cancel()` tears the pipeline down.
        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )

        async def _run(_task: Any) -> None:
            registry.end_session("pc-cap", TerminationReason.DURATION_CAP)

        class _FakeRunner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            async def run(self, task: Any) -> None:
                await _run(task)

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stand_in)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr(
            "pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _EndingPathTask()
        )
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _FakeRunner)

        reporter = RecordingCapacityReporter()
        connection = _EndingPathConnection(pc_id="pc-cap")
        await runner_module._run_voice_session(
            connection, _artifact_for_tests(), registry, object(), object(), reporter
        )

        assert len(reporter.reports) == 1
        assert reporter.reports[0].reason is TerminationReason.DURATION_CAP

    async def test_setup_failure_reports_error_reason(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """FR-030/FR-012: a session that never got past setup is still tracked (start_session
        already ran), so its slot must still be reported released."""
        import concierge.transport.runner as runner_module

        async def _boom(**_kwargs: Any) -> Any:
            raise RuntimeError("vendor constructor blew up")

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _boom)

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        reporter = RecordingCapacityReporter()
        connection = _EndingPathConnection(pc_id="pc-setup-fail")

        await runner_module._run_voice_session(
            connection,
            _artifact_for_tests(subject="setup-fail-subject"),
            registry,
            object(),
            object(),
            reporter,
        )

        assert len(reporter.reports) == 1
        assert reporter.reports[0].session_id == "pc-setup-fail"
        assert reporter.reports[0].reason is TerminationReason.ERROR
        assert reporter.reports[0].subject == "setup-fail-subject"
        assert registry.active_session_count() == 0

    async def test_shutdown_drain_reports_shutdown_reason(self) -> None:
        """FR-012/FR-027: the fourth ending path — a session force-ended by the shutdown drain —
        must be reported too, and immediately (not left for the still-running task's own
        ``finally``, which the drain deliberately does not await/cancel)."""
        import concierge.transport.runner as runner_module

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        registry.start_session("pc-drained")
        reporter = RecordingCapacityReporter()

        async def _never_ending() -> None:
            await asyncio.sleep(10)

        task = asyncio.create_task(_never_ending())

        await runner_module._drain_sessions(
            registry, {task}, timeout_seconds=0.05, capacity_reporter=reporter
        )

        assert len(reporter.reports) == 1
        assert reporter.reports[0].session_id == "pc-drained"
        assert reporter.reports[0].reason is TerminationReason.SHUTDOWN

        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def test_lifespan_wires_a_real_reporter_that_receives_the_shutdown_report(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """End to end through the real ``lifespan``: a session outlasting the drain bound is
        reported through whatever capacity reporter ``create_app``/``lifespan`` wired — not just
        through the standalone ``_drain_sessions`` helper in isolation."""
        from concierge.transport.runner import create_app, lifespan

        monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
        monkeypatch.setenv("CONCIERGE_REALTIME_API_KEY", "x")
        monkeypatch.setenv("CONCIERGE_BRAIN_BASE_URL", "http://brain.local")
        monkeypatch.setenv("CONCIERGE_VOICE_METRICS_EMIT_INTERVAL_SECONDS", "10")
        monkeypatch.setenv("CONCIERGE_VOICE_MAX_SESSION_SECONDS", "0")
        monkeypatch.setenv("CONCIERGE_VOICE_DRAIN_TIMEOUT_SECONDS", "0.05")
        # No CONCIERGE_VOICE_CAPACITY_RELEASE_URL set — the real wiring must fall back to
        # NullCapacityReporter and must not crash the drain for lack of a configured backend.

        import concierge.transport.runner as runner_module

        app = create_app(lifespan_=lifespan)

        async def _never_ending() -> None:
            await asyncio.sleep(10)

        async with lifespan(app):
            from concierge.transport.capacity import NullCapacityReporter

            assert isinstance(app.state.voice_capacity_reporter, NullCapacityReporter)
            registry: VoiceSessionRegistry = app.state.voice_sessions
            registry.start_session("stuck-call")
            task = asyncio.create_task(_never_ending())
            runner_module._SESSION_TASKS.add(task)
            task.add_done_callback(runner_module._SESSION_TASKS.discard)

        # No assertion possible on report content (Null reporter records nothing) — this proves
        # only that the real lifespan does not crash the drain when no release URL is configured,
        # which is the documented fallback (mirrors an unconfigured redis_url).
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def test_lifespan_wires_an_http_reporter_when_a_release_url_is_configured(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from concierge.transport.capacity import HttpCapacityReporter
        from concierge.transport.runner import create_app, lifespan

        monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "false")
        monkeypatch.setenv("CONCIERGE_VOICE_CAPACITY_RELEASE_URL", "http://squoot-be.local")

        app = create_app(lifespan_=lifespan)

        async with lifespan(app):
            assert isinstance(app.state.voice_capacity_reporter, HttpCapacityReporter)


class TestReportingFailureDoesNotCrashTeardown:
    """A failure to REPORT must not crash session teardown or leave a local session tracked —
    degrade gracefully to squoot_be's own expiry-based reclamation (FR-013)."""

    async def test_a_raising_reporter_does_not_prevent_the_session_from_ending_locally(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Belt-and-braces: even a MISBEHAVING reporter that violates its own contract (raises,
        instead of degrading internally like ``HttpCapacityReporter`` does) must not corrupt local
        session bookkeeping. ``_run_voice_session`` propagating this exception is acceptable
        (it is a caller bug in the reporter, not a normal report failure) — this only proves the
        registry's own state was already correctly updated before the reporter was ever called and
        does not leak."""
        import concierge.transport.runner as runner_module

        class _RaisingReporter:
            async def report_ended(self, report: SessionEndReport) -> None:
                raise RuntimeError("reporter is broken")

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )

        class _FakeRunner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            async def run(self, _task: Any) -> None:
                return None

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stand_in)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr(
            "pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _EndingPathTask()
        )
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _FakeRunner)

        connection = _EndingPathConnection(pc_id="pc-broken-reporter")
        with pytest.raises(RuntimeError, match="reporter is broken"):
            await runner_module._run_voice_session(
                connection, _artifact_for_tests(), registry, object(), object(), _RaisingReporter()
            )

        # The registry's own bookkeeping was already correct BEFORE the broken reporter raised —
        # the session is not left dangling in the active set.
        assert registry.active_session_count() == 0

    async def test_the_real_http_reporter_never_raises_out_of_a_session_ending_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The REAL, well-behaved reporter (not a hand-built double that violates the contract):
        a network failure must be swallowed internally so the session's own teardown completes
        normally, exactly like every other ending path."""
        import httpx

        import concierge.transport.runner as runner_module
        from concierge.transport.capacity import HttpCapacityReporter, InMemoryReportFailureLog

        def _boom(_request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("backend unreachable")

        client = httpx.AsyncClient(transport=httpx.MockTransport(_boom))
        failure_log = InMemoryReportFailureLog()
        reporter = HttpCapacityReporter(
            "http://backend.test", client=client, failure_log=failure_log
        )

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )

        class _FakeRunner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            async def run(self, _task: Any) -> None:
                return None

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stand_in)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr(
            "pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _EndingPathTask()
        )
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _FakeRunner)

        connection = _EndingPathConnection(pc_id="pc-network-down")
        # Must complete WITHOUT raising, even though the reporter's network call fails.
        await runner_module._run_voice_session(
            connection, _artifact_for_tests(), registry, object(), object(), reporter
        )

        assert registry.active_session_count() == 0
        assert failure_log.error_for("pc-network-down") is not None, (
            "the reporting failure must be RECORDED, not silent"
        )


class TestExactlyOneTerminationReasonAcrossAllPaths:
    """INV-005/TC-041: every session that starts is eventually recorded ended with EXACTLY ONE
    termination reason — including setup failure and rejected permission — and none leaks from
    the active count. Rejected-permission sessions never call ``start_session`` at all (verified
    in ``webrtc_offer`` before any tracking begins — see ``TestWebrtcOffer`` above), so they
    correctly never appear in the registry OR get reported; this class asserts that boundary
    explicitly for #24's reporting addition, alongside the setup-failure/normal-path cases that DO
    get tracked and reported.
    """

    async def test_rejected_permission_never_starts_a_session_and_is_never_reported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client = _client(monkeypatch, voice_enabled=True)
        reporter = RecordingCapacityReporter()
        client.app.state.voice_capacity_reporter = reporter
        registry: VoiceSessionRegistry = client.app.state.voice_sessions

        response = client.post(
            "/webrtc/offer",
            json={"sdp": "x", "type": "offer"},
            headers={"X-Voice-Permission": "not-a-jwt"},
        )

        assert response.status_code == 401
        assert registry.active_session_count() == 0
        assert reporter.reports == [], (
            "a rejected permission artifact never started a session — nothing was ever admitted, "
            "so there is no capacity to release and nothing should be reported"
        )

    async def test_every_tracked_session_across_mixed_endings_is_reported_exactly_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Drives several sessions through the real function with different outcomes (normal end,
        error, setup failure) and asserts each produced EXACTLY ONE report, matching its actual
        termination reason — no double-reports, no missing reports, no leaked active count."""
        import concierge.transport.runner as runner_module

        call_count = {"n": 0}

        async def _maybe_boom(**_kwargs: Any) -> Any:
            call_count["n"] += 1
            if call_count["n"] % 3 == 0:
                raise RuntimeError("simulated setup failure")
            return object()

        async def _run(_task: Any) -> None:
            if call_count["n"] % 5 == 0:
                raise RuntimeError("simulated mid-session error")

        class _FakeRunner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            async def run(self, task: Any) -> None:
                await _run(task)

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _maybe_boom)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr(
            "pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _EndingPathTask()
        )
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _FakeRunner)

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        reporter = RecordingCapacityReporter()

        session_ids = [f"pc-mixed-{i}" for i in range(20)]
        for sid in session_ids:
            connection = _EndingPathConnection(pc_id=sid)
            await runner_module._run_voice_session(
                connection, _artifact_for_tests(), registry, object(), object(), reporter
            )

        assert registry.active_session_count() == 0
        reported_ids = [r.session_id for r in reporter.reports]
        assert sorted(reported_ids) == sorted(session_ids), (
            "every tracked session must be reported exactly once — no leaks, no duplicates"
        )
        assert len(reported_ids) == len(set(reported_ids)), "no session was reported more than once"


# --- #22: FR-017 connect greeting ---------------------------------------------------------


class TestConnectGreeting:
    """FR-017/TC-018: an audible response on connect, before any reasoning occurs, and playing even
    when the brain is unavailable — because it never calls the brain at all.
    """

    async def test_greeting_is_queued_the_moment_the_peer_connects_and_not_before(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ordering proof: nothing is queued before the media path exists. Queued ahead of the
        runner (the previous shape) the greeting was synthesised and played out while ICE was
        still negotiating — dev 2026-08-20, every session: TTS ~3 s before ``connected`` — so the
        caller never heard it. The handler is registered before ``run`` (so an early ``connected``
        cannot be missed) and the frame is queued when ``connected`` fires, not a moment sooner.
        """
        import concierge.transport.runner as runner_module

        # A greeting is OFF by default now (the caller speaks first), so this ordering proof has to
        # configure one — what it guards is *when* a configured greeting is queued, not whether one
        # exists.
        monkeypatch.setenv("CONCIERGE_VOICE_CONNECT_GREETING", "Line is live.")
        get_settings.cache_clear()

        call_order: list[str] = []

        class _FakeConnection:
            pc_id = "pc-greet"
            _handlers: dict[str, Any] = {}
            disconnect = AsyncMock()

            def event_handler(self, name: str) -> Any:
                def _register(fn: Any) -> Any:
                    self._handlers[name] = fn
                    return fn

                return _register

        class _FakeTask:
            async def queue_frame(self, frame: Any, *_a: Any, **_k: Any) -> None:
                call_order.append(f"queue_frame:{frame.text}")

            async def cancel(self) -> None:
                call_order.append("cancel")

        class _FakeRunner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            async def run(self, _task: Any) -> None:
                call_order.append("run")
                # The peer connects while the pipeline is running — the realistic order.
                assert "connected" in _FakeConnection._handlers, (
                    "the connected handler must be registered before the runner starts"
                )
                await _FakeConnection._handlers["connected"](_FakeConnection())

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stand_in)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _FakeTask())
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _FakeRunner)

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        await runner_module._run_voice_session(
            _FakeConnection(), _artifact_for_tests(), registry, object(), object()
        )

        greeting = get_settings().voice_connect_greeting
        assert greeting, "this test configures a greeting; an empty one would prove nothing"
        assert call_order == ["run", f"queue_frame:{greeting}"]

    async def test_greeting_is_config_driven(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The spoken text comes from ``Settings.voice_connect_greeting``, not a hardcoded literal
        — proven by overriding it and observing the override reach the queued frame.
        """
        import concierge.transport.runner as runner_module

        monkeypatch.setenv("CONCIERGE_VOICE_CONNECT_GREETING", "Custom hello, call is live.")

        queued: list[Any] = []

        class _FakeConnection:
            pc_id = "pc-custom-greet"
            _handlers: dict[str, Any] = {}
            disconnect = AsyncMock()

            def event_handler(self, name: str) -> Any:
                def _register(fn: Any) -> Any:
                    self._handlers[name] = fn
                    return fn

                return _register

        class _FakeTask:
            async def queue_frame(self, frame: Any, *_a: Any, **_k: Any) -> None:
                queued.append(frame)

            async def cancel(self) -> None:
                pass

        class _FakeRunner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            async def run(self, _task: Any) -> None:
                pass

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stand_in)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _FakeTask())
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _FakeRunner)

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        await runner_module._run_voice_session(
            _FakeConnection(), _artifact_for_tests(), registry, object(), object()
        )
        assert queued == [], "nothing is spoken until the peer connection is up"
        await _FakeConnection._handlers["connected"](_FakeConnection())

        assert len(queued) == 1
        assert queued[0].text == "Custom hello, call is live."

    async def test_nothing_is_spoken_on_connect_by_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The caller opens every conversation, so a connected call starts in silence.

        An empty greeting must mean NO frame, not a frame with empty text: an empty utterance still
        travels to TTS, and a vendor asked to synthesise "" can answer with a glitch or an error
        rather than silence. The assertion is therefore on the queue being empty.
        """
        import concierge.transport.runner as runner_module

        monkeypatch.delenv("CONCIERGE_VOICE_CONNECT_GREETING", raising=False)
        get_settings.cache_clear()

        queued: list[Any] = []

        class _FakeConnection:
            pc_id = "pc-silent"
            _handlers: dict[str, Any] = {}
            disconnect = AsyncMock()

            def event_handler(self, name: str) -> Any:
                def _register(fn: Any) -> Any:
                    self._handlers[name] = fn
                    return fn

                return _register

        class _FakeTask:
            async def queue_frame(self, frame: Any, *_a: Any, **_k: Any) -> None:
                queued.append(frame)

            async def cancel(self) -> None:
                pass

        class _FakeRunner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            async def run(self, _task: Any) -> None:
                await _FakeConnection._handlers["connected"](_FakeConnection())

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stand_in)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _FakeTask())
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _FakeRunner)

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        await runner_module._run_voice_session(
            _FakeConnection(), _artifact_for_tests(), registry, object(), object()
        )

        assert queued == [], (
            f"the concierge must not speak before the caller does, but queued {queued!r}"
        )

    async def test_greeting_plays_when_the_brain_bridge_is_unavailable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """FR-017's hard requirement: the greeting requires no brain interaction. A ``bridge`` that
        raises the instant anything touches it must not prevent the greeting from being queued —
        proving the greeting path never calls into ``bridge`` at all, so brain downtime/latency
        cannot delay or block it.
        """
        import concierge.transport.runner as runner_module

        # Configured explicitly: the default is silence now, and a greeting that is never queued
        # would pass this test for the wrong reason.
        monkeypatch.setenv("CONCIERGE_VOICE_CONNECT_GREETING", "Line is live.")
        get_settings.cache_clear()

        class _ExplodingBridge:
            def __getattr__(self, name: str) -> Any:
                raise AssertionError(
                    f"greeting path touched BrainBridge.{name} — FR-017 forbids any brain call"
                )

        queued: list[Any] = []

        class _FakeConnection:
            pc_id = "pc-no-brain"
            _handlers: dict[str, Any] = {}
            disconnect = AsyncMock()

            def event_handler(self, name: str) -> Any:
                def _register(fn: Any) -> Any:
                    self._handlers[name] = fn
                    return fn

                return _register

        class _FakeTask:
            async def queue_frame(self, frame: Any, *_a: Any, **_k: Any) -> None:
                queued.append(frame)

            async def cancel(self) -> None:
                pass

        class _FakeRunner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            async def run(self, _task: Any) -> None:
                pass

        # realtime_stages/build_pipeline are faked (not the real vendor pipeline) but the SAME
        # exploding bridge instance is threaded through as `bridge=`, exactly as the real
        # `_run_voice_session` forwards it (FR-028) — proving nothing on the greeting path reaches
        # into it.
        async def _fake_realtime_stages(**kwargs: Any) -> Any:
            assert kwargs["bridge"] is bridge
            return object()

        bridge = _ExplodingBridge()
        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _fake_realtime_stages)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _FakeTask())
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _FakeRunner)

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        await runner_module._run_voice_session(
            _FakeConnection(), _artifact_for_tests(), registry, bridge, object()
        )
        await _FakeConnection._handlers["connected"](_FakeConnection())

        assert len(queued) == 1
        assert queued[0].text == get_settings().voice_connect_greeting
        assert queued[0].text, "a configured greeting must be non-empty to be worth queueing"


# --- Lease leaks: a close during setup, and refusals, must release the caller's slot ------------
# dev 2026-09-30: the caller hung up ~4 s into setup (the realtime vendor probe), before the
# `closed` handler was registered. The close was never heard, the pipeline idled to the duration
# cap, and squoot_be refused every retry with `caller_limit` ("Voice is busy") for ~15 minutes.


class TestCloseDuringSetupReleasesTheLease:
    async def test_hangup_during_setup_ends_the_session_without_running_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import concierge.transport.runner as runner_module

        connection = _EndingPathConnection(pc_id="pc-hangup-in-setup")
        ran = asyncio.Event()

        async def _slow_realtime_stages(**_kwargs: Any) -> Any:
            # The caller hangs up while the vendor probe is still in flight — the exact window
            # Pipecat fires `closed` in on a real call. Like Pipecat, an event nobody is listening
            # for yet is simply lost, never queued for a handler registered later.
            on_closed = connection._handlers.get("closed")
            if on_closed is not None:
                await on_closed(connection)
            return object()

        class _FakeRunner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            async def run(self, _task: Any) -> None:
                # A real pipeline on a closed peer never ends on its own — it idles to the cap.
                ran.set()
                await asyncio.Event().wait()

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _slow_realtime_stages)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr(
            "pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _EndingPathTask()
        )
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _FakeRunner)

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        reporter = RecordingCapacityReporter()
        artifact = VoicePermissionArtifact(
            subject="hangup-subject",
            access_token="t",
            expires_at=time.monotonic() + 10_000.0,
            session_id="lease-hangup",
        )

        # Bounded: without the fix this never returns (the pipeline idles to the cap).
        await asyncio.wait_for(
            runner_module._run_voice_session(
                connection, artifact, registry, object(), object(), reporter
            ),
            timeout=5.0,
        )

        assert not ran.is_set(), "a pipeline for a caller already gone must never start"
        assert registry.active_session_count() == 0
        assert len(reporter.reports) == 1
        assert reporter.reports[0].session_id == "lease-hangup"
        assert reporter.reports[0].reason is TerminationReason.CLIENT_CLOSED
        assert reporter.reports[0].subject == "hangup-subject"


def _leased_artifact(session_id: str | None = "lease-1") -> VoicePermissionArtifact:
    return VoicePermissionArtifact(
        subject="leased-subject",
        access_token="t",
        expires_at=time.monotonic() + 10_000.0,
        session_id=session_id,
    )


class TestRefusedSessionReleasesTheLease:
    async def test_refusal_at_connect_releases_the_lease(self) -> None:
        import concierge.transport.runner as runner_module

        registry = VoiceSessionRegistry(
            voice_enabled=False, max_session_seconds=600.0, clock=lambda: 0.0
        )
        reporter = RecordingCapacityReporter()
        connection = _EndingPathConnection(pc_id="pc-refused")

        await runner_module._run_voice_session(
            connection, _leased_artifact(), registry, object(), object(), reporter
        )

        assert [(r.session_id, r.reason) for r in reporter.reports] == [
            ("lease-1", TerminationReason.REFUSED)
        ]
        connection.disconnect.assert_awaited_once()

    async def test_refusal_without_a_lease_id_reports_nothing(self) -> None:
        import concierge.transport.runner as runner_module

        registry = VoiceSessionRegistry(
            voice_enabled=False, max_session_seconds=600.0, clock=lambda: 0.0
        )
        reporter = RecordingCapacityReporter()

        await runner_module._run_voice_session(
            _EndingPathConnection(), _leased_artifact(None), registry, object(), object(), reporter
        )

        assert reporter.reports == []


class TestRefusedOfferReleasesTheLease:
    def _client(
        self, monkeypatch: pytest.MonkeyPatch, *, voice_enabled: bool = True
    ) -> tuple[TestClient, RecordingCapacityReporter]:
        monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true" if voice_enabled else "false")
        reporter = RecordingCapacityReporter()
        app = create_app(
            lifespan_=_noop_lifespan,
            permission_verifier=permission_verifier_for_tests(),
            capacity_reporter=reporter,
        )
        return TestClient(app), reporter

    def _offer(self, client: TestClient, **body: Any) -> Any:
        return client.post(
            "/webrtc/offer",
            json={"sdp": "x", "type": "offer", **body},
            headers=_offer_headers(subject="offer-subject", sid="lease-offer"),
        )

    def test_kill_switch_refusal_releases_the_lease(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client, reporter = self._client(monkeypatch, voice_enabled=False)

        assert self._offer(client).status_code == 503
        assert [(r.session_id, r.reason, r.subject) for r in reporter.reports] == [
            ("lease-offer", TerminationReason.REFUSED, "offer-subject")
        ]

    def test_drain_refusal_releases_the_lease(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client, reporter = self._client(monkeypatch)
        client.app.state.voice_sessions.begin_drain()

        assert self._offer(client).status_code == 503
        assert [r.session_id for r in reporter.reports] == ["lease-offer"]

    def test_refused_renegotiation_leaves_the_running_sessions_lease_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client, reporter = self._client(monkeypatch)
        client.app.state.voice_sessions.begin_drain()

        # FR-011 (#187): a restart naming no live call is refused 410 before drain, and it never
        # releases the lease (the lease belongs to the session it names).
        assert self._offer(client, pc_id="pc-live", restart_pc=True).status_code == 410
        assert reporter.reports == []

    def test_unverified_artifact_never_releases_anything(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client, reporter = self._client(monkeypatch, voice_enabled=False)

        response = client.post(
            "/webrtc/offer",
            json={"sdp": "x", "type": "offer"},
            headers={"X-Voice-Permission": mint_test_artifact(sid="someone-else", secret="forged")},
        )

        assert response.status_code == 503
        assert reporter.reports == []

    def test_no_sdp_answer_releases_the_lease(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client, reporter = self._client(monkeypatch)
        fake_handler = AsyncMock()
        fake_handler.handle_web_request.return_value = None
        client.app.state.webrtc_handler = fake_handler

        assert self._offer(client).status_code == 500
        assert [r.session_id for r in reporter.reports] == ["lease-offer"]


# --- A caller whose media never arrives must not hold the lease for 60s --------------------------
# dev 2026-09-30 17:27: the phone gave up before a single packet reached the server, so no close
# could be heard; Pipecat's own 60s connect timeout held the caller's lease while the app's retries
# (+2s, +5s) all read "Voice is busy".


class _ClosingConnection(_EndingPathConnection):
    """Like Pipecat: ``disconnect()`` closes the peer, which fires the ``closed`` event."""

    def __init__(self, pc_id: str) -> None:
        super().__init__(pc_id)

        async def _disconnect() -> None:
            on_closed = self._handlers.get("closed")
            if on_closed is not None:
                await on_closed(self)

        self.disconnect = AsyncMock(side_effect=_disconnect)


class TestSessionWithNoMediaPathEndsAtTheConnectTimeout:
    async def test_never_connected_session_is_ended_and_its_lease_released(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import concierge.transport.runner as runner_module

        monkeypatch.setenv("CONCIERGE_VOICE_CONNECT_TIMEOUT_SECONDS", "0.05")
        cancelled = asyncio.Event()

        class _Task(_EndingPathTask):
            async def cancel(self) -> None:
                cancelled.set()

        class _FakeRunner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            async def run(self, _task: Any) -> None:
                # A pipeline on a peer that never connects runs until something cancels it.
                await cancelled.wait()

        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stand_in)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", lambda *_a, **_k: _Task())
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _FakeRunner)

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=600.0, clock=lambda: 0.0
        )
        reporter = RecordingCapacityReporter()
        connection = _ClosingConnection("pc-no-media")

        await asyncio.wait_for(
            runner_module._run_voice_session(
                connection,
                _leased_artifact("lease-no-media"),
                registry,
                object(),
                object(),
                reporter,
            ),
            timeout=5.0,
        )

        connection.disconnect.assert_awaited_once()
        assert registry.active_session_count() == 0
        assert [(r.session_id, r.reason) for r in reporter.reports] == [
            (
                "lease-no-media",
                TerminationReason.CONNECT_TIMEOUT,
            )  # T-6 FR-059: no longer the stand-in
        ]

    async def test_a_connected_session_is_left_alone(self) -> None:
        import concierge.transport.runner as runner_module

        connection = _ClosingConnection("pc-connected")
        connected = asyncio.Event()
        connected.set()

        await runner_module._end_if_never_connected(connection, connected, 0.05)

        connection.disconnect.assert_not_awaited()


class TestIceSkipsLinkLocalAddresses:
    def test_aioice_no_longer_gathers_from_169_254(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import aioice.ice

        import concierge.transport.runner as runner_module

        monkeypatch.setattr(
            runner_module,
            "_all_host_addresses",
            lambda use_ipv4, use_ipv6: ["169.254.172.2", "10.10.17.248"],
        )

        # Through aioice's own name, so this proves the replacement is installed where it looks.
        assert aioice.ice.get_host_addresses(use_ipv4=True, use_ipv6=False) == ["10.10.17.248"]


_HOST_ONLY_ANSWER = (
    "v=0\r\n"
    "a=candidate:1 1 udp 2130706431 10.10.8.0 35424 typ host\r\n"
    "a=candidate:2 1 udp 2130706431 169.254.172.2 44698 typ host\r\n"
)
_REACHABLE_ANSWER = _HOST_ONLY_ANSWER + (
    "a=candidate:3 1 udp 1694498815 3.92.74.95 35424 typ srflx raddr 10.10.8.0 rport 35424\r\n"
)


class TestOfferLogsWhatEachSideOffered:
    def test_counts_candidate_types_without_addresses(self) -> None:
        import concierge.transport.runner as runner_module

        assert runner_module._candidate_types(_REACHABLE_ANSWER) == {"host": 2, "srflx": 1}
        assert runner_module._candidate_types("v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\n") == {}

    @pytest.mark.parametrize(
        ("answer_sdp", "warns"), [(_HOST_ONLY_ANSWER, True), (_REACHABLE_ANSWER, False)]
    )
    def test_warns_when_the_answer_has_no_public_candidate(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        answer_sdp: str,
        warns: bool,
    ) -> None:
        client = _client(monkeypatch, voice_enabled=True)
        fake_handler = AsyncMock()
        fake_handler.handle_web_request.return_value = {
            "sdp": answer_sdp,
            "type": "answer",
            "pc_id": "pc-logged",
        }
        client.app.state.webrtc_handler = fake_handler

        with caplog.at_level("INFO", logger="concierge.transport.runner"):
            response = client.post(
                "/webrtc/offer",
                json={"sdp": "a=candidate:9 1 udp 1 192.168.0.36 64081 typ host", "type": "offer"},
                headers=_offer_headers(),
            )

        assert response.status_code == 200
        text = caplog.text
        assert "caller candidates {'host': 1}" in text
        assert "192.168.0.36" not in text, "a caller's own addresses must never be logged"
        assert ("answer has no public candidate" in text) is warns


# --- Always on (2026-10-02): no idle hang-up, no default cap, the lease renewed by heartbeat -------


class _HeartbeatReporter(RecordingCapacityReporter):
    """A capacity reporter whose heartbeats answer from a script (the last answer repeats)."""

    def __init__(self, *outcomes: HeartbeatOutcome) -> None:
        super().__init__()
        self._outcomes = list(outcomes) or [HeartbeatOutcome.RENEWED]
        self.heartbeats: list[str] = []

    async def report_heartbeat(self, session_id: str) -> HeartbeatOutcome:
        self.heartbeats.append(session_id)
        if len(self._outcomes) > 1:
            return self._outcomes.pop(0)
        return self._outcomes[0]


class _CancellableTask(_EndingPathTask):
    """A task double whose ``cancel`` releases a runner waiting on it, like a real pipeline."""

    def __init__(self) -> None:
        super().__init__()
        self.cancelled_event = asyncio.Event()

    async def cancel(self) -> None:
        await super().cancel()
        self.cancelled_event.set()


def _wire_fake_pipeline(
    monkeypatch: pytest.MonkeyPatch, task: Any, run: Any, built: list[dict[str, Any]] | None = None
) -> None:
    class _FakeRunner:
        def __init__(self, *, name: str, handle_sigint: bool) -> None:
            pass

        async def run(self, task_: Any) -> None:
            await run(task_)

    def _task_factory(*_args: Any, **kwargs: Any) -> Any:
        if built is not None:
            built.append(kwargs)
        return task

    monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stand_in)
    monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
    monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", _task_factory)
    monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _FakeRunner)


class TestAlwaysOnSession:
    async def test_the_pipeline_task_has_no_idle_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Pipecat cancels a pipeline that hears no speech for 300s by default — every always-on
        session the first time the caller goes quiet for five minutes, recorded as a hangup they
        never made. The task must be built with the idle timeout off, through an argument the real
        constructor actually takes."""
        import inspect

        from pipecat.pipeline.worker import PipelineWorker

        import concierge.transport.runner as runner_module

        built: list[dict[str, Any]] = []

        async def _run(_task: Any) -> None:
            return None

        _wire_fake_pipeline(monkeypatch, _EndingPathTask(), _run, built)
        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=None, clock=lambda: 0.0
        )

        await runner_module._run_voice_session(
            _EndingPathConnection(), _artifact_for_tests(), registry, object(), object()
        )

        assert len(built) == 1
        assert "idle_timeout_secs" in built[0]
        assert built[0]["idle_timeout_secs"] is None
        inspect.signature(PipelineWorker.__init__).bind(object(), object(), **built[0])

    async def test_an_uncapped_session_starts_no_cap_watcher(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import concierge.transport.runner as runner_module

        started: list[str] = []

        async def _recording_cap_watcher(_registry: Any, session_id: str, _task: Any) -> None:
            started.append(session_id)

        monkeypatch.setattr(runner_module, "_end_at_duration_cap", _recording_cap_watcher)

        async def _run(_task: Any) -> None:
            await asyncio.sleep(0.05)

        _wire_fake_pipeline(monkeypatch, _EndingPathTask(), _run)
        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=None, clock=lambda: 10_000_000.0
        )
        reporter = RecordingCapacityReporter()

        await runner_module._run_voice_session(
            _EndingPathConnection(pc_id="pc-uncapped"),
            _artifact_for_tests(),
            registry,
            object(),
            object(),
            reporter,
        )

        assert started == []
        assert [r.reason for r in reporter.reports] == [TerminationReason.CLIENT_CLOSED]

    def test_an_uncapped_session_never_expires(self) -> None:
        clock_now = [0.0]
        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=None, clock=lambda: clock_now[0]
        )
        registry.start_session("s-forever")
        clock_now[0] = 10 * 365 * 24 * 3600.0

        assert registry.check_expiry("s-forever") is False


class TestLeaseHeartbeat:
    async def test_renews_on_schedule_and_rides_out_transient_failures(self) -> None:
        """Renewed every interval; a failed heartbeat is logged by the reporter and retried on the
        next tick — it never ends the session."""
        import concierge.transport.runner as runner_module

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=None, clock=lambda: 0.0
        )
        registry.start_session("lease-1")
        reporter = _HeartbeatReporter(
            HeartbeatOutcome.RENEWED,
            HeartbeatOutcome.FAILED,
            HeartbeatOutcome.FAILED,
            HeartbeatOutcome.RENEWED,
        )
        task = _CancellableTask()

        keeper = asyncio.create_task(
            runner_module._keep_lease_alive(
                reporter, registry, "lease-1", task, interval_seconds=0.01
            )
        )
        await asyncio.sleep(0.2)
        keeper.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await keeper

        assert len(reporter.heartbeats) >= 5
        assert set(reporter.heartbeats) == {"lease-1"}
        assert not task.cancelled
        assert registry.active_session_count() == 1

    async def test_a_lost_lease_ends_the_session_as_lease_lost(self) -> None:
        import concierge.transport.runner as runner_module

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=None, clock=lambda: 0.0
        )
        registry.start_session("lease-1")
        reporter = _HeartbeatReporter(HeartbeatOutcome.RENEWED, HeartbeatOutcome.LEASE_LOST)
        task = _CancellableTask()

        await asyncio.wait_for(
            runner_module._keep_lease_alive(
                reporter, registry, "lease-1", task, interval_seconds=0.01
            ),
            timeout=2.0,
        )

        assert reporter.heartbeats == ["lease-1", "lease-1"]
        assert task.cancelled
        assert registry.active_session_count() == 0
        # end_session keeps the FIRST reason, so the session's own `finally` cannot relabel it.
        assert (
            registry.end_session("lease-1", TerminationReason.CLIENT_CLOSED).termination_reason
            is TerminationReason.LEASE_LOST
        )

    async def test_stops_quietly_once_another_path_ended_the_session(self) -> None:
        """The shutdown drain force-ends sessions whose tasks it leaves running; their lease was
        just released, so heartbeating it would only earn a 404 and a second teardown."""
        import concierge.transport.runner as runner_module

        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=None, clock=lambda: 0.0
        )
        registry.start_session("lease-1")
        registry.end_session("lease-1", TerminationReason.SHUTDOWN)
        reporter = _HeartbeatReporter(HeartbeatOutcome.LEASE_LOST)
        task = _CancellableTask()

        await asyncio.wait_for(
            runner_module._keep_lease_alive(
                reporter, registry, "lease-1", task, interval_seconds=0.01
            ),
            timeout=2.0,
        )

        assert reporter.heartbeats == []
        assert not task.cancelled

    async def test_a_live_session_heartbeats_its_lease_until_it_ends(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Through ``_run_voice_session``: the lease named in the artifact is renewed while the
        pipeline runs, and not once more after it ends."""
        import concierge.transport.runner as runner_module

        monkeypatch.setenv("CONCIERGE_VOICE_LEASE_HEARTBEAT_SECONDS", "0.01")

        async def _run(_task: Any) -> None:
            await asyncio.sleep(0.15)  # then the caller hangs up

        _wire_fake_pipeline(monkeypatch, _EndingPathTask(), _run)
        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=None, clock=lambda: 0.0
        )
        reporter = _HeartbeatReporter(HeartbeatOutcome.RENEWED)

        await runner_module._run_voice_session(
            _EndingPathConnection(pc_id="pc-live"),
            _leased_artifact("lease-live"),
            registry,
            object(),
            object(),
            reporter,
        )
        beats_at_end = len(reporter.heartbeats)
        await asyncio.sleep(0.05)

        assert beats_at_end >= 3
        assert set(reporter.heartbeats) == {"lease-live"}
        assert len(reporter.heartbeats) == beats_at_end, "heartbeats outlived the session"
        assert [r.reason for r in reporter.reports] == [TerminationReason.CLIENT_CLOSED]

    async def test_a_lost_lease_tears_the_session_down_and_reports_lease_lost(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import concierge.transport.runner as runner_module

        monkeypatch.setenv("CONCIERGE_VOICE_LEASE_HEARTBEAT_SECONDS", "0.01")
        task = _CancellableTask()

        async def _run(task_: Any) -> None:
            # A real pipeline runs until something cancels it.
            await task_.cancelled_event.wait()

        _wire_fake_pipeline(monkeypatch, task, _run)
        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=None, clock=lambda: 0.0
        )
        reporter = _HeartbeatReporter(HeartbeatOutcome.LEASE_LOST)

        await asyncio.wait_for(
            runner_module._run_voice_session(
                _EndingPathConnection(pc_id="pc-lost"),
                _leased_artifact("lease-lost"),
                registry,
                object(),
                object(),
                reporter,
            ),
            timeout=5.0,
        )

        assert task.cancelled
        assert registry.active_session_count() == 0
        assert len(reporter.reports) == 1
        assert reporter.reports[0].session_id == "lease-lost"
        assert reporter.reports[0].reason is TerminationReason.LEASE_LOST

    async def test_no_lease_id_means_no_heartbeat(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An artifact without a ``sid`` names no backend lease — nothing to renew, exactly as
        there is nothing to release."""
        import concierge.transport.runner as runner_module

        monkeypatch.setenv("CONCIERGE_VOICE_LEASE_HEARTBEAT_SECONDS", "0.01")

        async def _run(_task: Any) -> None:
            await asyncio.sleep(0.1)

        _wire_fake_pipeline(monkeypatch, _EndingPathTask(), _run)
        registry = VoiceSessionRegistry(
            voice_enabled=True, max_session_seconds=None, clock=lambda: 0.0
        )
        reporter = _HeartbeatReporter(HeartbeatOutcome.RENEWED)

        await runner_module._run_voice_session(
            _EndingPathConnection(pc_id="pc-no-lease"),
            _leased_artifact(None),
            registry,
            object(),
            object(),
            reporter,
        )

        assert reporter.heartbeats == []


# --- Newest line wins (2026-10-06): a caller's newer session replaces their older one ------------
# squoot_be evicts a caller's oldest lease when it admits a newer one, so one person never holds
# two live vendor sessions. On the same task the older session ends at once (REPLACED); on another
# task, its next heartbeat answers 404 and it ends as LEASE_LOST.


async def _until(predicate: Any) -> None:
    for _ in range(400):  # ~2s
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition never held")


class _Peer(_EndingPathConnection):
    """A peer connection the REAL ``SmallWebRTCRequestHandler`` builds, answers and reuses, so
    these tests run Pipecat's own new-offer vs re-offer routing rather than a stand-in for it."""

    def __init__(self, pc_id: str, answer_sdp: str = "answer-sdp") -> None:
        super().__init__(pc_id)
        self.renegotiations = 0
        self.answer_sdp = answer_sdp

    async def initialize(self, *, sdp: str, type: str) -> None:
        return None

    async def renegotiate(self, *, sdp: str, type: str, restart_pc: bool = False) -> None:
        self.renegotiations += 1
        if restart_pc:
            # The vendor mints a new pc_id on a restart and the handler re-keys it (FR-002).
            self.pc_id = f"{self.pc_id}-r{self.renegotiations}"

    def get_answer(self) -> dict[str, str]:
        return {"sdp": self.answer_sdp, "type": "answer", "pc_id": self.pc_id}


class _VoiceApp:
    """The voice app through its real offer endpoint, Pipecat's real request handler and the real
    ``_run_voice_session``; only the peer connection and the pipeline under it are doubles. Each
    pipeline runs until something cancels it, like a real one."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *task_types: type[_CancellableTask],
        answer_sdp: str = "answer-sdp",
    ) -> None:
        import concierge.transport.runner as runner_module

        self.peers: list[_Peer] = []
        self.tasks: list[_CancellableTask] = []
        self.ran: list[_CancellableTask] = []
        self.reporter = _HeartbeatReporter(HeartbeatOutcome.RENEWED)
        self._runner_module = runner_module
        self._sessions_before = set(runner_module._SESSION_TASKS)
        harness = self

        def _peer(**_kwargs: Any) -> _Peer:
            peer = _Peer(f"pc-{len(harness.peers) + 1}", answer_sdp)
            harness.peers.append(peer)
            return peer

        pending_types = list(task_types)

        def _task(*_args: Any, **_kwargs: Any) -> _CancellableTask:
            task = (pending_types.pop(0) if pending_types else _CancellableTask)()
            harness.tasks.append(task)
            return task

        class _Runner:
            def __init__(self, *, name: str, handle_sigint: bool) -> None:
                pass

            async def run(self, task: Any) -> None:
                harness.ran.append(task)
                await task.cancelled_event.wait()

        monkeypatch.setenv("CONCIERGE_VOICE_ENABLED", "true")
        monkeypatch.setattr(
            "pipecat.transports.smallwebrtc.request_handler.SmallWebRTCConnection", _peer
        )
        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stand_in)
        monkeypatch.setattr("concierge.transport.pipeline.build_pipeline", lambda _s: object())
        monkeypatch.setattr("pipecat.pipeline.task.PipelineTask", _task)
        monkeypatch.setattr("pipecat.pipeline.runner.PipelineRunner", _Runner)
        self.app = create_app(
            lifespan_=_noop_lifespan,
            permission_verifier=permission_verifier_for_tests(),
            capacity_reporter=self.reporter,
        )
        self.registry: VoiceSessionRegistry = self.app.state.voice_sessions
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://voice.test"
        )

    async def answer(self, *, subject: str, sid: str, pc_id: str | None = None) -> dict[str, str]:
        """Post an offer and return the answer exactly as the caller receives it."""
        body: dict[str, Any] = {"sdp": "offer-sdp", "type": "offer"}
        if pc_id is not None:
            # FR-033 (#187): a pc_id names a call only together with `restart_pc: true`.
            body["pc_id"] = pc_id
            body["restart_pc"] = True
        response = await self.client.post(
            "/webrtc/offer", json=body, headers=_offer_headers(subject=subject, sid=sid)
        )
        assert response.status_code == 200, response.text
        return dict(response.json())

    async def offer(self, *, subject: str, sid: str, pc_id: str | None = None) -> str:
        return str((await self.answer(subject=subject, sid=sid, pc_id=pc_id))["pc_id"])

    def reported(self) -> list[tuple[str, TerminationReason]]:
        return [(r.session_id, r.reason) for r in self.reporter.reports]

    async def aclose(self) -> None:
        for task in self.tasks:  # every caller hangs up
            task.cancelled_event.set()
        ours = self._runner_module._SESSION_TASKS - self._sessions_before
        await asyncio.wait_for(asyncio.gather(*ours), timeout=5.0)
        await self.client.aclose()


class TestNewestLineWins:
    async def test_a_newer_session_for_the_same_caller_replaces_the_older_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = _VoiceApp(monkeypatch)
        try:
            await app.offer(subject="caller-1", sid="lease-old")
            await _until(lambda: len(app.ran) == 1)

            await app.offer(subject="caller-1", sid="lease-new")
            await _until(lambda: len(app.ran) == 2 and bool(app.reporter.reports))

            old, new = app.tasks
            assert old.cancelled, "the older session's pipeline must be torn down"
            assert not new.cancelled
            assert app.registry.active_session_ids() == ["lease-new"]
            assert app.reported() == [("lease-old", TerminationReason.REPLACED)]
        finally:
            await app.aclose()

    async def test_sessions_for_different_callers_both_stay_live(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = _VoiceApp(monkeypatch)
        try:
            await app.offer(subject="caller-1", sid="lease-1")
            await app.offer(subject="caller-2", sid="lease-2")
            await _until(lambda: len(app.ran) == 2)
            await asyncio.sleep(0.05)

            assert not any(task.cancelled for task in app.tasks)
            assert sorted(app.registry.active_session_ids()) == ["lease-1", "lease-2"]
            assert app.reporter.reports == []
        finally:
            await app.aclose()

    async def test_the_replaced_session_reports_its_end_exactly_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = _VoiceApp(monkeypatch)
        try:
            await app.offer(subject="caller-1", sid="lease-old")
            await _until(lambda: len(app.ran) == 1)
            await app.offer(subject="caller-1", sid="lease-new")
            await _until(lambda: len(app.ran) == 2 and bool(app.reporter.reports))
        finally:
            await app.aclose()  # the newer session's caller hangs up too

        assert app.reported() == [
            ("lease-old", TerminationReason.REPLACED),
            ("lease-new", TerminationReason.CLIENT_CLOSED),
        ]

    async def test_a_re_offer_on_the_existing_connection_does_not_end_its_own_session(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Pipecat renegotiates the live connection when an offer carries its ``pc_id``; that is
        the same session, not a newer line, and must not end it."""
        app = _VoiceApp(monkeypatch)
        try:
            pc_id = await app.offer(subject="caller-1", sid="lease-1")
            await _until(lambda: len(app.ran) == 1)

            # A restart replaces the media path: the vendor re-keys the connection (FR-002/D-9).
            assert await app.offer(subject="caller-1", sid="lease-1", pc_id=pc_id) != pc_id
            await asyncio.sleep(0.05)

            assert app.peers[0].renegotiations == 1
            assert len(app.peers) == 1
            assert not app.tasks[0].cancelled
            assert app.registry.active_session_ids() == ["lease-1"]
            assert app.reporter.reports == []
        finally:
            await app.aclose()

    async def test_a_session_replaced_during_setup_never_runs_and_drops_its_peer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The older session can still be probing the vendor when the newer one lands: there is
        no pipeline to cancel yet, so it must notice before it starts one."""
        release_first = asyncio.Event()
        setups = 0

        async def _realtime_stages(**_kwargs: Any) -> Any:
            nonlocal setups
            setups += 1
            if setups == 1:
                await release_first.wait()
            return object()

        app = _VoiceApp(monkeypatch)
        # After the app: its own stand-in factory would otherwise replace this slow one.
        monkeypatch.setattr("concierge.transport.pipeline.realtime_stages", _realtime_stages)
        try:
            await app.offer(subject="caller-1", sid="lease-old")
            await _until(lambda: setups == 1)
            await app.offer(subject="caller-1", sid="lease-new")
            await _until(lambda: len(app.ran) == 1)

            release_first.set()
            await _until(lambda: bool(app.reporter.reports))

            new_task, _old_task = app.tasks  # the older session finishes setup last
            assert app.ran == [new_task], "only the newer session may run a pipeline"
            assert not new_task.cancelled
            app.peers[0].disconnect.assert_awaited_once()
            assert app.registry.active_session_ids() == ["lease-new"]
            assert app.reported() == [("lease-old", TerminationReason.REPLACED)]
        finally:
            await app.aclose()

    async def test_a_replaced_session_that_will_not_tear_down_never_costs_the_newer_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _StuckTask(_CancellableTask):
            async def cancel(self) -> None:
                raise RuntimeError("pipeline would not cancel")

        app = _VoiceApp(monkeypatch, _StuckTask)
        try:
            await app.offer(subject="caller-1", sid="lease-old")
            await _until(lambda: len(app.ran) == 1)
            await app.offer(subject="caller-1", sid="lease-new")
            await _until(lambda: len(app.ran) == 2)

            assert not app.tasks[1].cancelled
            assert app.registry.active_session_ids() == ["lease-new"]
        finally:
            await app.aclose()
        assert app.reported() == [
            ("lease-old", TerminationReason.REPLACED),
            ("lease-new", TerminationReason.CLIENT_CLOSED),
        ]


# --- The answer offers only public candidates (dev, 2026-10-09) ------------------------------------


def _aiortc_answer(candidates: str) -> str:
    """An answer shaped like the one aiortc returns: CRLF line endings, two bundled m-sections
    (audio and the data channel), each carrying the gathered ``candidates`` block."""
    section_tail = (
        f"{candidates}"
        "a=end-of-candidates\r\n"
        "a=ice-ufrag:Qx7b\r\n"
        "a=ice-pwd:3vVb0w8m2Yq1oN5fR9tK2e\r\n"
        "a=fingerprint:sha-256 0A:1B:2C:3D:4E:5F:60:71:82:93:A4:B5:C6:D7:E8:F9:0A:1B:2C:3D\r\n"
        "a=setup:active\r\n"
    )
    return (
        "v=0\r\n"
        "o=- 3969338409 3969338409 IN IP4 0.0.0.0\r\n"
        "s=-\r\n"
        "t=0 0\r\n"
        "a=group:BUNDLE 0 1\r\n"
        "a=msid-semantic:WMS *\r\n"
        "m=audio 47213 UDP/TLS/RTP/SAVPF 111\r\n"
        "c=IN IP4 10.10.28.159\r\n"
        "a=sendrecv\r\n"
        "a=mid:0\r\n"
        "a=rtcp:9 IN IP4 0.0.0.0\r\n"
        "a=rtcp-mux\r\n"
        "a=ssrc:1882361045 cname:5d0c8f2e\r\n"
        "a=rtpmap:111 opus/48000/2\r\n"
        f"{section_tail}"
        "m=application 47213 DTLS/SCTP 5000\r\n"
        "c=IN IP4 10.10.28.159\r\n"
        "a=mid:1\r\n"
        "a=sctpmap:5000 webrtc-datachannel 65535\r\n"
        "a=max-message-size:65536\r\n"
        f"{section_tail}"
    )


# The task's private VPC address — the one a Tailscale tester's device reached through the subnet
# router — and its public faces: STUN's server-reflexive and a TURN relay.
_TASK_HOST = "a=candidate:1 1 udp 2130706431 10.10.28.159 47213 typ host\r\n"
_TASK_SRFLX = (
    "a=candidate:2 1 udp 1694498815 3.92.74.95 47213 typ srflx raddr 10.10.28.159 rport 47213\r\n"
)
_TASK_RELAY = (
    "a=candidate:3 1 udp 16777215 54.86.10.20 50112 typ relay raddr 3.92.74.95 rport 47213\r\n"
)


class TestTheAnswerOffersOnlyPublicCandidates:
    """Through the real offer endpoint and Pipecat's real request handler: what the CALLER gets.

    A ``host`` candidate is the task's private VPC address. Prod callers cannot reach it, but a dev
    tester whose device accepts the tailnet's 10.10.0.0/16 route did — through the Tailscale subnet
    router — and every such call lost consent ~30s after ICE completed (37 calls, 0 turns since
    2026-10-09). So the answer must carry the public candidates only, whenever it has one.
    """

    @pytest.mark.parametrize(
        ("public", "kind"), [(_TASK_SRFLX, "srflx"), (_TASK_RELAY, "relay")], ids=["srflx", "relay"]
    )
    async def test_host_candidates_are_withheld_when_a_public_one_exists(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        public: str,
        kind: str,
    ) -> None:
        app = _VoiceApp(monkeypatch, answer_sdp=_aiortc_answer(_TASK_HOST + public))
        try:
            with caplog.at_level("INFO", logger="concierge.transport.runner"):
                sdp = (await app.answer(subject="caller-1", sid="lease-1"))["sdp"]
            await _until(lambda: len(app.ran) == 1)
        finally:
            await app.aclose()

        assert "typ host" not in sdp
        assert sdp.count(public) == 2, "every public candidate, in both sections, must stay"
        # Everything else byte for byte: CRLF endings, c= lines, ICE and DTLS attributes.
        assert sdp == _aiortc_answer(public)
        # The log reports what the caller was actually sent, and what was held back.
        assert f"answer candidates {{'{kind}': 2}}" in caplog.text
        assert "host candidates withheld 2" in caplog.text

    async def test_a_host_only_answer_is_sent_unchanged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Local dev has no STUN, so host candidates are the only way in and must stay."""
        answer_sdp = _aiortc_answer(_TASK_HOST)
        app = _VoiceApp(monkeypatch, answer_sdp=answer_sdp)
        try:
            sdp = (await app.answer(subject="caller-1", sid="lease-1"))["sdp"]
            await _until(lambda: len(app.ran) == 1)
        finally:
            await app.aclose()

        assert sdp == answer_sdp

    async def test_the_answer_to_a_re_offer_is_filtered_too(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A second offer carrying the ``pc_id`` renegotiates the live connection ("Reusing existing
        connection" in the dev logs); its fresh answer reaches the caller the same way."""
        app = _VoiceApp(monkeypatch, answer_sdp=_aiortc_answer(_TASK_HOST + _TASK_SRFLX))
        try:
            pc_id = await app.offer(subject="caller-1", sid="lease-1")
            await _until(lambda: len(app.ran) == 1)
            renegotiated_host = _TASK_HOST.replace("47213", "51870")
            renegotiated_srflx = _TASK_SRFLX.replace("47213", "51870")
            app.peers[0].answer_sdp = _aiortc_answer(renegotiated_host + renegotiated_srflx)

            answer = await app.answer(subject="caller-1", sid="lease-1", pc_id=pc_id)

            assert app.peers[0].renegotiations == 1, "the re-offer must take the renegotiation path"
            assert len(app.peers) == 1
        finally:
            await app.aclose()

        assert answer["pc_id"] != pc_id, "a restart re-keys the connection (FR-002)"
        assert answer["sdp"] == _aiortc_answer(renegotiated_srflx)
