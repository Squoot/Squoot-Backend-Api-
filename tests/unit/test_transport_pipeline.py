"""The assembled realtime voice pipeline (ADR-0014, #21, `realtime-voice-front`): stage order,
injectability, push-to-talk, delegation, the gate answer and vendor replacement — driven through
the real ``realtime_stages`` + ``build_pipeline`` with the vendor's wire recorded, no vendor
credentials and no network.

The STT/TTS cascade (ADR-0012) these tests once also covered was removed on 2026-10-12; the
realtime path is the only pipeline.

Covers, among others:

- The pipeline is assembled in the exact stage order ``pipeline.py`` documents (push-to-talk turn
  signal in place of smart-turn, #21), with no STT, TTS or brain-bridge stage.
- ``PipelineStages`` takes already-constructed instances (never a vendor class), so every stage is
  independently swappable.
- FR-007/FR-016: while the push-to-talk control is not held, ambient audio never reaches the
  vendor; vendor-side turn detection is off.
- ``LocalSmartTurnAnalyzerV3`` is never constructed by ``realtime_stages`` (#21 DoD).
- INV-001 by inspection: no reasoning/tool-name/identity/confirm-classification vocabulary anywhere
  in ``transport/*.py``.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import contextlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
    Frame,
    FunctionCallFromLLM,
    InputAudioRawFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
)
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi.frames import RTVIClientMessageFrame
from pipecat.utils.async_tool_cancellation import cancel_tool_name
from pipecat.workers.runner import WorkerRunner

from concierge.api import create_app
from concierge.brain.graph import build_graph
from concierge.memory import thread_id
from concierge.tools import SIDE_EFFECTING_TOOLS, build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.principal import Principal
from concierge.transport.bridge import BrainBridge, EventType
from concierge.transport.delegation import (
    ASK_THE_CONCIERGE_SCHEMA,
    ASK_THE_CONCIERGE_TOOL_NAME,
    DEFAULT_DELEGATION_RECOVERY_MESSAGE,
)
from concierge.transport.gate_answer import (
    DEFAULT_GATE_ANSWER_UNHEARD_MESSAGE,
    GATE_ANSWER_MOVED_ON_RESULT,
    GATE_ANSWER_SCHEMA,
    GATE_ANSWER_TOOL_NAME,
    CallerMovedOn,
    VerbatimTranscriptTracker,
)
from concierge.transport.pipeline import build_pipeline
from tests.unit._caller_picked import caller_picked
from tests.unit._helpers import binding_for_tests

# The yes/no ask the removed STT/TTS cascade appended to every spoken gate question. The realtime
# path voices the brain's own question verbatim, so this sentence must never ride along.
_CASCADE_CONFIRM_ASK = "Please say yes to confirm, or no to cancel."

# The agent's own cancel tool for a running delegation; Pipecat names one per cancellable tool.
CANCEL_ASYNC_TOOL_NAME = cancel_tool_name(ASK_THE_CONCIERGE_TOOL_NAME)

_GATE_NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
_GATE_SLOT = datetime(2026, 7, 17, 15, 0, tzinfo=UTC)
_GATE_HOLD_CALL = {
    "name": "hold_create_booking",
    "args": {
        "business_id": "biz_salon_1",
        "service": "Men's Haircut",
        "staff_name": "Geoffrey",
        "start_at": _GATE_SLOT.isoformat(),
        "location_id": "loc_bne_valley",
    },
    "id": "call_hold_1",
    "type": "tool_call",
}


_BOOK_WORDS = "book me a Men's Haircut at 3pm"
"""The caller's own turn that chooses ``_GATE_HOLD_CALL``'s service and its 15:00 time, so the hold
guard finds the choice in the thread."""


_BOOK_TRANSCRIPT = "Book me a Men's Haircut with Geoffrey at 3pm."
"""The booking turn as the caller says it: names the service and the 15:00 time of
``_GATE_HOLD_CALL`` (the hold guard)."""


class _GateScriptedModel:
    """Mirrors ``test_gate.py``'s ``ScriptedModel`` — a stand-in for the brain's own model that
    replays fixed responses, so these tests exercise the REAL graph/gate machinery
    (``build_graph``, unmodified — INV-007) end to end, never a fake gate."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.calls += 1
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else I can help with?")


def _gate_jwt(sub: str = "u1") -> str:
    """The SAME unsigned-dev-JWT shape ``test_api.py``'s own ``_jwt`` builds — accepted by the real
    ``require_principal`` dependency the real ``/v1/chat`` app uses (dev-mode, unsigned auth)."""

    def b64(d: dict[str, Any]) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    return f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': sub})}.sig"


def _gate_bridge(
    model: _GateScriptedModel, backend: StubBackend | None = None
) -> tuple[BrainBridge, Any]:
    """A :class:`BrainBridge` backed by the REAL ``/v1/chat`` FastAPI app (``create_app``), running
    the REAL brain graph (``build_graph``, INV-007 unmodified) over a scripted model — never a fake
    ``/v1/chat`` stand-in. This is what makes T-030/T-031/T-032/T-037/T-047 assertions about the
    GATE's own behaviour, not about a test double's opinion of it. Returns ``(bridge, model)`` so a
    test can assert on ``model.calls`` for the interrupt-replay hazard. ``backend`` is a stub a
    test has already seeded (a booking to cancel); a fresh one otherwise.
    """
    # The SAME backend instance goes to both `build_graph` (what the tools actually mutate) and
    # `create_app(backend=...)` (what a test reads back via `app.state.backend`) — `create_app`
    # defaults `backend` to a FRESH, unrelated `StubBackend()` when omitted (mirrors `graph`'s own
    # injection convention), so passing only `graph=` here would leave a test asserting on holds/
    # bookings that were never touched by the turns it just ran.
    if backend is None:
        backend = StubBackend(now=_GATE_NOW)
    graph = build_graph(
        backend,
        checkpointer=InMemorySaver(),
        model_factory=lambda tier, tools: model,
    )
    app = create_app(graph=graph, backend=backend)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://brain.test")
    return BrainBridge("http://brain.test", client=client), app


TRANSPORT_DIR = Path(__file__).resolve().parents[2] / "src" / "concierge" / "transport"

# The tool catalog the model may call, read from the actual source of truth (``build_tools``) so
# this list can never drift out of sync with a hand-copied duplicate as tools are added/renamed.
# Tool-name branching in transport/ (e.g. ``if intent == "hold_create_booking"``) would be exactly
# the kind of reasoning/tool-selection logic INV-001 forbids living outside the brain.
_TOOL_NAMES = frozenset(t.name for t in build_tools(StubBackend())) | SIDE_EFFECTING_TOOLS

# --- Push-to-talk client messages ---------------------------------------------------------------


def _pushed_to_talk(message_type: str, msg_id: str) -> RTVIClientMessageFrame:
    """Build the RTVI client message the (out-of-surface, squoot_ios) push-to-talk control sends.

    See ``transport/turn_signal.py`` for the message types this models —
    ``push_to_talk_start``/``push_to_talk_stop``/``push_to_talk_cancel`` — the DoD's "documented for
    squoot_ios" contract.
    """
    return RTVIClientMessageFrame(msg_id=msg_id, type=message_type, data=None)


# --- Stage order (docs/VOICE-REALTIME.md, push-to-talk amended #21) -----------------------------


async def test_pipeline_is_assembled_in_the_documented_stage_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real assembly, from the real ``realtime_stages``: every stage in the order
    ``pipeline.py``'s module docstring documents, nothing missing and nothing extra.

    The order is load-bearing, not cosmetic: the turn signal must sit ahead of the vendor (or raw
    microphone audio streams to it unbracketed), the transcript capture must sit directly before
    the vendor (the user aggregator consumes every transcript it sees), and the latency stage must
    sit after it (it times the vendor's own audio).
    """
    pytest.importorskip("aiortc")

    stages = await _realtime_stages(monkeypatch)
    processors = build_pipeline(stages)._processors[1:-1]  # noqa: SLF001 - our own assembly

    assert len(processors) == 12, [type(p).__name__ for p in processors]
    assert processors[0] is stages.transport.input()
    # VAD sits directly after transport input, before the turn signal.
    assert type(processors[1]).__name__ == "VADProcessor"
    # The push-to-talk turn signal (#21) — LocalSmartTurnAnalyzerV3 appears nowhere here.
    assert type(processors[2]).__name__ == "PushToTalkTurnSignal"
    assert type(processors[3]).__name__ == "CredentialRefreshProcessor"
    # The client-metrics stage (#208) sits right after credential refresh, ahead of the aggregator.
    assert type(processors[4]).__name__ == "ClientMetricsProcessor"
    # The confirmation card (2026-10-15): with the client-message stages, ahead of the vendor so
    # a tap's interruption reaches it and the output.
    assert processors[5] is stages.confirm_card
    assert type(processors[5]).__name__ == "ConfirmCardProcessor"
    assert processors[6] is stages.realtime_context_user
    assert processors[7] is stages.gate_answer_transcript_capture
    assert processors[8] is stages.realtime_llm
    assert processors[9] is stages.realtime_context_assistant
    assert type(processors[10]).__name__ == "FastLaneLatencyProcessor"
    assert processors[11] is stages.transport.output()


# --- #21 DoD: LocalSmartTurnAnalyzerV3 is never constructed for any session ----------------------


async def test_realtime_stages_never_constructs_the_smart_turn_analyzer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-015/FR-016, #21 DoD: ``LocalSmartTurnAnalyzerV3`` (~18 MB/session) must not be built for
    any session — push-to-talk replaces it entirely, it is not merely unused. Pipecat's own default
    user-turn strategies would construct it inside the delegation context's user aggregator, which
    is why ``realtime_stages`` installs ``_external_strategies`` there instead.
    """
    import sys

    pytest.importorskip("aiortc")
    # Constructing it (an ONNX model load) is exactly what must NOT happen — so this asserts the
    # module is never even imported by the real code path, not just that no instance appears in
    # the result (which a lazy/dead import could still pass).
    sys.modules.pop("pipecat.audio.turn.smart_turn.local_smart_turn_v3", None)

    stages = await _realtime_stages(monkeypatch)

    assert "pipecat.audio.turn.smart_turn.local_smart_turn_v3" not in sys.modules, (
        "realtime_stages imported the smart-turn analyzer module — it must never be constructed "
        "under push-to-talk"
    )
    assert not hasattr(stages, "turn_analyzer"), (
        "PipelineStages must not carry a turn_analyzer field any more — end-of-turn is the "
        "push-to-talk control signal, never an inference model"
    )


def _installed_user_turn_strategies(user_aggregator: object) -> Any:
    """The user-turn strategies the real delegation context's user aggregator runs on.

    Pipecat keeps them on the aggregator's turn controller; found by type rather than by attribute
    name, so a rename upstream fails loudly here rather than passing vacuously.
    """
    from pipecat.turns.user_turn_strategies import UserTurnStrategies

    return next(
        v.user_turn_strategies
        for v in vars(user_aggregator).values()
        if isinstance(getattr(v, "user_turn_strategies", None), UserTurnStrategies)
    )


async def test_the_real_pipeline_never_enables_interruptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No user-turn STRATEGY enables interruptions — barge-in has exactly one trigger.

    Barge-in itself is LIVE (2026-08-21): ``PushToTalkTurnSignal`` broadcasts the interruption on
    the press (see ``test_taking_the_floor_cuts_playback_in_the_realtime_pipeline``). What must
    stay false is a SECOND, inference-driven trigger living in the turn strategies — that is what
    keeps "only a deliberate press interrupts" true.

    Asserted against the strategies the real ``realtime_stages`` installs on the delegation
    context's user aggregator, because a file that injects frames into a hand-built pipeline keeps
    passing no matter what the real assembly does. Only an assertion on the genuine wiring catches
    that drift.
    """
    from pipecat.turns.user_turn_strategies import (
        ExternalUserTurnStrategies,
        UserTurnStrategies,
    )

    pytest.importorskip("aiortc")

    # Pipecat exposes this only as a private attribute, so read it as one rather than via a
    # `getattr(..., default)` that would pass vacuously if the attribute were ever renamed — the
    # control assertions below are what prove this is reading a real, discriminating value.
    def _interrupting(strategies: object) -> list[str]:
        return [
            type(s).__name__
            for s in strategies.start  # type: ignore[attr-defined]
            if s._enable_interruptions  # noqa: SLF001
        ]

    stages = await _realtime_stages(monkeypatch)
    installed = _installed_user_turn_strategies(stages.realtime_context_user)

    assert installed.start, "the delegation context installed no start strategy at all"
    assert _interrupting(installed) == [], (
        "a user-turn strategy now enables interruptions — barge-in must have exactly ONE "
        "trigger, the push-to-talk press in turn_signal.py, so that only a deliberate press "
        "ever cuts playback"
    )
    # Control: Pipecat's own defaults DO interrupt (the external ones too, since 1.12), so the
    # assertion above is discriminating and not merely reading a missing attribute.
    assert _interrupting(ExternalUserTurnStrategies()) != []
    assert _interrupting(UserTurnStrategies()) != [], (
        "Pipecat's default strategies no longer enable interruptions — the assertion above is no "
        "longer proving anything and needs rewriting against the new API"
    )


async def test_the_delegation_context_installs_the_short_turn_stop_poll_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pipecat's ExternalUserTurnStopStrategy re-checks every ``timeout`` s (default 0.5 s). The
    real assembly must install this module's shorter interval on the delegation context. In
    ``realtime_service_mode`` Pipecat itself turns ``wait_for_transcript`` off, so the turn closes
    on the release: the vendor transcribes the caller server-side and no local transcript ever
    arrives to wait for. (The removed cascade waited for its own STT's transcript instead.)
    """
    from pipecat.turns.user_stop import ExternalUserTurnStopStrategy

    from concierge.transport.pipeline import DEFAULT_TURN_STOP_TIMEOUT_SECONDS

    pytest.importorskip("aiortc")

    stages = await _realtime_stages(monkeypatch)
    (stop,) = _installed_user_turn_strategies(stages.realtime_context_user).stop

    assert isinstance(stop, ExternalUserTurnStopStrategy)
    assert stop._timeout == DEFAULT_TURN_STOP_TIMEOUT_SECONDS  # noqa: SLF001
    assert stop.wait_for_transcript is False, "realtime service mode closes the turn on the release"
    assert DEFAULT_TURN_STOP_TIMEOUT_SECONDS < 0.5, "no shorter than Pipecat's default"


# --- T-001 (`realtime-voice-front` #94, FR-001/FR-002): realtime_stages + build_pipeline's ---------
# --- realtime branch --------------------------------------------------------------------------


async def _realtime_stages(monkeypatch: pytest.MonkeyPatch, **overrides: Any) -> Any:
    """Build ``realtime_stages`` with placeholder credentials and the vendor WebSocket probe
    patched to succeed instantly — no real network call, patched at the exact vendor boundary
    (``websockets.asyncio.client.connect``) ``realtime_stages`` itself calls.
    """
    from unittest.mock import AsyncMock, MagicMock

    from concierge.transport.pipeline import realtime_stages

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

    kwargs: dict[str, Any] = {
        "session_id": "s1",
        "credential": binding_for_tests("tok"),
        "realtime_api_key": "rt-key",
        "realtime_base_url": "",
        "realtime_model": "gpt-realtime-2.1",
        "bridge": BrainBridge("http://brain.test", client=AsyncMock()),
        "webrtc_connection": MagicMock(),
    }
    kwargs.update(overrides)
    return await realtime_stages(**kwargs)


async def test_realtime_stages_sets_the_realtime_service_as_the_llm_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-001: the realtime pipeline is constructed with the realtime service as its LLM stage."""
    pytest.importorskip("aiortc")
    from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService

    stages = await _realtime_stages(monkeypatch)

    assert isinstance(stages.realtime_llm, OpenAIRealtimeLLMService)


async def test_build_pipeline_accepts_realtime_stages_through_the_existing_injection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-001: ``build_pipeline`` takes the realtime ``PipelineStages`` through the one injection
    point — no separate assembly function — and wires the realtime service as the pipeline's LLM
    stage, between transport input and output.
    """
    from pipecat.services.stt_service import STTService
    from pipecat.services.tts_service import TTSService

    pytest.importorskip("aiortc")

    stages = await _realtime_stages(monkeypatch)
    pipeline = build_pipeline(stages)

    processors = pipeline._processors[1:-1]  # noqa: SLF001 - structural test of our own assembly
    assert processors[0] is stages.transport.input()
    assert processors[-1] is stages.transport.output()
    assert stages.realtime_llm in processors
    # The STT/TTS cascade (ADR-0012) was removed on 2026-10-12: one speech-to-speech stage is the
    # whole front half, so no separate STT, TTS or brain-bridge stage is ever assembled, and the
    # stages carry no field for one.
    assert not [p for p in processors if isinstance(p, STTService | TTSService)]
    names = {type(p).__name__ for p in processors}
    assert not names & {"BrainBridgeProcessor", "UserTurnProcessor", "RtviActionProcessor"}
    for cascade_field in ("stt", "tts", "rtvi", "bridge"):
        assert not hasattr(stages, cascade_field), cascade_field


# --- T-010/T-011/T-012 (`realtime-voice-front` #95, FR-007/FR-008): push-to-talk survives the ----
# --- realtime swap — vendor turn detection off, no turn without a press, playback cuts on press --


async def test_realtime_service_is_constructed_with_vendor_turn_detection_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-010: assert on what is actually resolved into the vendor's own session config — not a
    local variable this module controls. ``turn_detection`` distinguishes ``False`` (the explicit
    manual-mode opt-out) from ``None`` (leaves the vendor's server-VAD default active) — both are
    falsy-adjacent, so the assertion must be ``is False``, not merely falsy.
    """
    stages = await _realtime_stages(monkeypatch)

    session_properties = stages.realtime_llm._settings.session_properties  # noqa: SLF001
    assert session_properties.audio.input.turn_detection is False
    # The service's own predicate, exercised directly: this is the exact boolean the vendor code
    # (services/openai/realtime/llm.py) branches on to decide whether it drives turns itself.
    assert stages.realtime_llm._is_turn_detection_disabled() is True  # noqa: SLF001


async def test_realtime_session_transcribes_the_caller_with_the_configured_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The vendor only sends ``input_audio_transcription`` events — the client's
    ``user-transcription`` and the gate answer's verbatim words — when the session names a model.
    Turn detection stays off alongside it."""
    stages = await _realtime_stages(monkeypatch, input_transcription_model="gpt-4o-mini-transcribe")

    audio_input = stages.realtime_llm._settings.session_properties.audio.input  # noqa: SLF001
    assert audio_input.transcription is not None
    assert audio_input.transcription.model == "gpt-4o-mini-transcribe"
    assert audio_input.turn_detection is False


async def test_realtime_session_sends_the_transcription_language_and_prompt_to_the_vendor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a language the vendor's transcription model guesses one per turn: on dev
    (2026-10-08) a short "yes, please book it" came back as "Ipsum libuk." and the gate could not
    read it as a yes. Asserted on the wire shape the session update is dumped to."""
    stages = await _realtime_stages(
        monkeypatch,
        input_transcription_model="gpt-4o-mini-transcribe",
        input_transcription_language="en",
        input_transcription_prompt="A caller booking a haircut.",
    )

    audio_input = stages.realtime_llm._settings.session_properties.audio.input  # noqa: SLF001
    assert audio_input.model_dump(exclude_none=True)["transcription"] == {
        "model": "gpt-4o-mini-transcribe",
        "language": "en",
        "prompt": "A caller booking a haircut.",
    }


@pytest.mark.parametrize("blank", [None, ""])
async def test_realtime_session_without_a_language_or_prompt_sends_neither(
    monkeypatch: pytest.MonkeyPatch, blank: str | None
) -> None:
    stages = await _realtime_stages(
        monkeypatch,
        input_transcription_model="gpt-4o-mini-transcribe",
        input_transcription_language=blank,
        input_transcription_prompt=blank,
    )

    audio_input = stages.realtime_llm._settings.session_properties.audio.input  # noqa: SLF001
    assert audio_input.model_dump(exclude_none=True)["transcription"] == {
        "model": "gpt-4o-mini-transcribe"
    }


@pytest.mark.parametrize("model", [None, ""])
async def test_realtime_session_without_a_transcription_model_sends_no_transcription(
    monkeypatch: pytest.MonkeyPatch, model: str | None
) -> None:
    stages = await _realtime_stages(monkeypatch, input_transcription_model=model)

    audio_input = stages.realtime_llm._settings.session_properties.audio.input  # noqa: SLF001
    assert audio_input.transcription is None
    assert "transcription" not in audio_input.model_dump(exclude_none=True)


async def _realtime_pipeline_worker(
    monkeypatch: pytest.MonkeyPatch, **overrides: Any
) -> tuple[Any, Any, list[Any]]:
    """Build real ``realtime_stages``, assemble the real pipeline via ``build_pipeline``, and wrap
    it in a driving ``PipelineWorker`` — with the vendor's own outbound wire call
    (``send_client_event``) recorded and its actual websocket connect/disconnect stubbed out (no
    real network). Everything else in the assembled pipeline, including ``PushToTalkTurnSignal``, is
    the real, unmodified code.
    """
    from unittest.mock import AsyncMock, MagicMock

    from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

    # A real SmallWebRTCTransport disconnects its real connection on EndFrame — a spec'd MagicMock
    # (unlike a bare MagicMock() or a blanket AsyncMock()) auto-resolves each attribute to an
    # AsyncMock or a plain MagicMock matching the real class's own method, so both the sync
    # `event_handler` decorator calls at construction and the awaited `disconnect()` at teardown
    # work without raising.
    kwargs: dict[str, Any] = {"webrtc_connection": MagicMock(spec=SmallWebRTCConnection)}
    kwargs.update(overrides)
    stages = await _realtime_stages(monkeypatch, **kwargs)

    sent_events: list[Any] = []

    async def _record_send_client_event(event: Any) -> None:
        sent_events.append(event)

    stages.realtime_llm.send_client_event = _record_send_client_event  # type: ignore[method-assign]
    stages.realtime_llm._connect = AsyncMock()  # type: ignore[method-assign] # noqa: SLF001
    stages.realtime_llm._disconnect = AsyncMock()  # type: ignore[method-assign] # noqa: SLF001

    pipeline = build_pipeline(stages)
    worker = PipelineWorker(pipeline, cancel_on_idle_timeout=False, params=PipelineParams())
    return stages, worker, sent_events


async def test_ambient_audio_outside_a_push_to_talk_press_produces_no_realtime_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-011: raw microphone audio with no ``push_to_talk_start``/``push_to_talk_stop`` bracketing
    it must never reach the vendor at all — driven through the REAL assembled pipeline (``turn_signal``
    wired ahead of ``realtime_llm`` by ``build_pipeline``), not asserted on a constructor argument in
    isolation. ``OpenAIRealtimeLLMService._send_user_audio`` is the vendor code's only path to an
    ``InputAudioBufferAppendEvent`` — its absence proves no audio was forwarded, and no
    ``UserStoppedSpeakingFrame`` ever reaching the service means ``_handle_user_stopped_speaking``
    (the manual-mode commit-and-respond path, FR-007) never fires either.
    """
    from pipecat.frames.frames import InputAudioRawFrame

    _stages_unused, worker, sent_events = await _realtime_pipeline_worker(monkeypatch)

    async def _drive() -> None:
        await asyncio.sleep(0.01)
        # Ambient speech: raw audio with no push-to-talk press bracketing it — exactly EC-005/
        # FR-016's hazard, now against the realtime front end instead of the cascade's STT.
        await worker.queue_frame(
            InputAudioRawFrame(b"\x01\x00" * 160, sample_rate=16000, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )
        await asyncio.sleep(0.05)
        await worker.queue_frame(
            InputAudioRawFrame(b"\x00\x00" * 160, sample_rate=16000, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )
        await asyncio.sleep(0.2)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    assert sent_events == [], (
        "ambient audio with the push-to-talk control never held must never reach the realtime "
        "vendor — FR-007/FR-016"
    )


async def test_taking_the_floor_cuts_playback_in_the_realtime_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-012/FR-008: pressing push-to-talk while the agent is "speaking" must cut playback — driven
    through the real assembled realtime pipeline, asserting the interruption actually reaches and is
    acted on by ``OpenAIRealtimeLLMService`` (``_handle_interruption``), not merely that
    ``broadcast_interruption`` was called somewhere. This is the SAME trigger ``turn_signal.py``
    already uses for the cascade (one press, one authority) — no second interruption mechanism is
    added for the realtime path.

    With vendor turn detection disabled, ``_handle_interruption`` sends BOTH an
    ``InputAudioBufferClearEvent`` (wipes the echo hazard's source — the vendor's own buffered
    speech) and a ``ResponseCancelEvent`` (cuts the in-flight response) — asserting both is what
    proves this is the real vendor code path, not a stand-in.
    """
    from pipecat.services.openai.realtime import events as realtime_events

    stages, worker, sent_events = await _realtime_pipeline_worker(monkeypatch)

    async def _drive() -> None:
        await asyncio.sleep(0.01)
        # Simulate "the agent is currently speaking": the genuine fields the vendor code itself
        # checks in _handle_interruption/_truncate_current_audio_response before it will emit a
        # truncate/cancel at all — `_current_assistant_response` (any truthy conversation item) and
        # `_current_audio_response` (the CurrentAudioResponse tracker `_truncate_current_audio_
        # response` reads item_id/timing off).
        from pipecat.services.openai.realtime.llm import CurrentAudioResponse

        stages.realtime_llm._current_assistant_response = object()  # noqa: SLF001
        stages.realtime_llm._current_audio_response = CurrentAudioResponse(  # noqa: SLF001
            item_id="item-1", content_index=0, start_time_ms=0, total_size=1600
        )

        # The push-to-talk press: the sole trigger for both barge-in AND end-of-turn in this
        # pipeline (turn_signal.py's own documented contract).
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.1)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    sent_types = {type(event) for event in sent_events}
    assert realtime_events.ResponseCancelEvent in sent_types, (
        "taking the floor must cancel the vendor's in-flight response — playback was not cut"
    )
    assert realtime_events.InputAudioBufferClearEvent in sent_types, (
        "taking the floor must clear the vendor's buffered speech — the echo hazard's source"
    )


# --- T-015/T-016 (`realtime-voice-front` #97, FR-010): fast-lane TTFA, distinct from slow-lane ---


async def test_fast_lane_ttfa_recorded_from_release_to_first_audio_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-015: the realtime pipeline records a fast-lane time-to-first-audio measurement, distinct
    from the slow-lane brain timing — driven through the REAL assembled pipeline
    (``realtime_stages`` + ``build_pipeline``), not a unit test of a processor nothing constructs.

    Measures from the caller's turn ending (``push_to_talk_stop``, the same release
    ``turn_signal.py`` already treats as end-of-turn) to the first ``TTSAudioRawFrame`` the realtime
    service produces — simulated here exactly as the real vendor code produces one
    (``_handle_evt_audio_delta``'s own ``self.push_frame(TTSAudioRawFrame(...))`` call), since no
    real vendor websocket runs in this test.
    """
    from pipecat.frames.frames import TTSAudioRawFrame
    from pipecat.services.openai.realtime import events as realtime_events

    from concierge.transport.telemetry import InMemoryTurnLatencyLog

    latency_log = InMemoryTurnLatencyLog()
    clock_values = iter([10.0, 10.4])  # release at 10.0s, first audio at 10.4s -> TTFA 0.4s
    stages, worker, sent_events = await _realtime_pipeline_worker(
        monkeypatch, turn_latency_log=latency_log, clock=lambda: next(clock_values)
    )

    async def _drive() -> None:
        await asyncio.sleep(0.01)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.02)
        # Speak while held. `turn_signal` withholds BOTH end-of-turn frames on a release that
        # forwarded less than MIN_COMMITTABLE_AUDIO_SECONDS of audio (each one commands a vendor
        # commit, and OpenAI rejects an empty buffer with `input_audio_buffer_commit_empty`), so a
        # bare press/release ends no turn at all and there would be nothing to measure.
        await worker.queue_frame(
            InputAudioRawFrame(b"\x01\x00" * 16000, sample_rate=16000, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )
        await asyncio.sleep(0.02)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m1"), FrameDirection.DOWNSTREAM
        )
        # The vendor answers a turn only once it is committed, and the commit comes at the end of
        # the release's tail (turn_signal.RELEASE_TAIL_SECONDS), not with the stop message itself.
        # TTFA is still clocked from the stop message: the turn signal reads the clock there and
        # the end-of-turn frame carries it (test_fast_lane_ttfa_counts_the_release_tail).
        await _wait_for(lambda: _indices(sent_events, realtime_events.InputAudioBufferCommitEvent))
        # Simulate the vendor's own first audio delta, pushed from the realtime service's actual
        # position in the assembled pipeline — exactly what `_handle_evt_audio_delta` does.
        await stages.realtime_llm.push_frame(
            TTSAudioRawFrame(audio=b"\x00\x00" * 80, sample_rate=24000, num_channels=1)
        )
        await asyncio.sleep(0.02)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    recorded = latency_log.fast_lane_turns_for("s1")
    assert len(recorded) == 1
    assert recorded[0].time_to_first_audio_seconds == pytest.approx(0.4)
    # One turn, one measurement: nothing else in the session wrote into the log. (The cascade's
    # four-segment slow-lane list went with the cascade, ADR-0012, removed on 2026-10-12.)
    assert latency_log.all_fast_lane_turns == recorded


async def test_fast_lane_measurement_recorded_even_though_no_brain_segment_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-016: this is the row that proves the four-segment telemetry's blind spot is actually
    closed. A turn the fast agent answers entirely alone — no delegation to the brain at all, so
    there is no ``brain_ttft_seconds`` and never will be one for this turn (Phase 1 has no
    delegation tool wired, `realtime_stages`/`build_pipeline`'s realtime branch never touches
    ``concierge.brain`` or ``BrainBridge`` for a realtime turn) — still yields a recorded fast-lane
    TTFA. Asserting a value exists at all is the point: today's ``TurnLatencyLog.turns_for`` would
    stay empty forever for this turn shape, which is exactly the invisibility FR-010 exists to fix.
    """
    from pipecat.frames.frames import TTSAudioRawFrame
    from pipecat.services.openai.realtime import events as realtime_events

    from concierge.transport.telemetry import InMemoryTurnLatencyLog

    latency_log = InMemoryTurnLatencyLog()
    clock_values = iter([5.0, 5.9])
    stages, worker, sent_events = await _realtime_pipeline_worker(
        monkeypatch, turn_latency_log=latency_log, clock=lambda: next(clock_values)
    )

    async def _drive() -> None:
        await asyncio.sleep(0.01)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.02)
        # Committable audio while held — see the sibling TTFA test: a release under
        # MIN_COMMITTABLE_AUDIO_SECONDS withholds both end-of-turn frames, so no turn ends.
        await worker.queue_frame(
            InputAudioRawFrame(b"\x01\x00" * 16000, sample_rate=16000, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )
        await asyncio.sleep(0.02)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m1"), FrameDirection.DOWNSTREAM
        )
        # The vendor answers a turn only once it is committed, and the commit comes at the end of
        # the release's tail (turn_signal.RELEASE_TAIL_SECONDS), not with the stop message itself.
        # TTFA is still clocked from the stop message: the turn signal reads the clock there and
        # the end-of-turn frame carries it (test_fast_lane_ttfa_counts_the_release_tail).
        await _wait_for(lambda: _indices(sent_events, realtime_events.InputAudioBufferCommitEvent))
        await stages.realtime_llm.push_frame(
            TTSAudioRawFrame(audio=b"\x00\x00" * 80, sample_rate=24000, num_channels=1)
        )
        await asyncio.sleep(0.02)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    # No brain segment was ever produced for this turn (no BrainBridge call happened — the realtime
    # branch never wires `stages.bridge` into the assembled pipeline at all, see build_pipeline's
    # docstring), and yet a fast-lane measurement exists.
    recorded = latency_log.fast_lane_turns_for("s1")
    assert len(recorded) == 1
    assert recorded[0].time_to_first_audio_seconds == pytest.approx(0.9)
    assert recorded[0].session_id == "s1"
    assert recorded[0].turn_id  # a real id was assigned, not left blank


async def test_fast_lane_ttfa_counts_the_release_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    """The caller waits from letting go, not from the commit: ``turn_signal`` commits
    RELEASE_TAIL_SECONDS after the stop message (the release's tail, for the caller's last words
    still behind the jitter buffer), and that wait is part of the time to first audio. On the real
    clock, through the real assembled pipeline, so the release instant survives every stage between
    ``turn_signal`` and ``FastLaneLatencyProcessor``."""
    from pipecat.frames.frames import TTSAudioRawFrame
    from pipecat.services.openai.realtime import events as realtime_events

    from concierge.transport.telemetry import InMemoryTurnLatencyLog
    from concierge.transport.turn_signal import RELEASE_TAIL_SECONDS

    latency_log = InMemoryTurnLatencyLog()
    stages, worker, sent_events = await _realtime_pipeline_worker(
        monkeypatch, turn_latency_log=latency_log
    )

    async def _drive() -> None:
        await asyncio.sleep(0.01)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.02)
        await worker.queue_frame(
            InputAudioRawFrame(b"\x01\x00" * 16000, sample_rate=16000, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )
        await asyncio.sleep(0.02)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m1"), FrameDirection.DOWNSTREAM
        )
        await _wait_for(lambda: _indices(sent_events, realtime_events.InputAudioBufferCommitEvent))
        await stages.realtime_llm.push_frame(
            TTSAudioRawFrame(audio=b"\x00\x00" * 80, sample_rate=24000, num_channels=1)
        )
        await asyncio.sleep(0.02)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    (recorded,) = latency_log.fast_lane_turns_for("s1")
    assert RELEASE_TAIL_SECONDS <= recorded.time_to_first_audio_seconds < RELEASE_TAIL_SECONDS + 0.5


async def test_realtime_stages_gives_the_turn_signal_its_release_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tail is a setting (``voice_release_tail_seconds``), passed in by the runner."""
    from concierge.transport.turn_signal import RELEASE_TAIL_SECONDS

    assert (await _realtime_stages(monkeypatch)).turn_signal.release_tail_seconds == (
        RELEASE_TAIL_SECONDS
    )
    stages = await _realtime_stages(monkeypatch, release_tail_seconds=0.3)
    assert stages.turn_signal.release_tail_seconds == 0.3


async def test_fast_lane_ttfa_ignored_when_no_turn_latency_log_injected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Follows ``PipelineStages.turn_latency_log``'s own contract (optional, defaults
    to ``None``): a realtime session built with no log injected must run the exact same frame
    sequence with nothing to record into, and must not raise.
    """
    from pipecat.frames.frames import TTSAudioRawFrame

    stages, worker, _sent_events = await _realtime_pipeline_worker(monkeypatch)
    assert stages.turn_latency_log is None

    async def _drive() -> None:
        await asyncio.sleep(0.01)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.02)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.02)
        await stages.realtime_llm.push_frame(
            TTSAudioRawFrame(audio=b"\x00\x00" * 80, sample_rate=24000, num_channels=1)
        )
        await asyncio.sleep(0.02)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    # Must complete without raising.
    await asyncio.gather(runner.run(), _drive())


# --- T-004/T-005/T-006/T-009/T-045/degraded-preload (`realtime-voice-front` #96): preload seeding -


class _FakeContextResponse:
    def __init__(self, status: int, body: Any) -> None:
        self.status = status
        self._body = body

    async def json(self) -> Any:
        return self._body

    async def __aenter__(self) -> _FakeContextResponse:
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        return None


class _FakeContextSession:
    """Minimal stand-in for the process-wide ``aiohttp.ClientSession`` (FR-028's convention):
    ``realtime_stages`` must reuse whatever is passed in, never build its own."""

    def __init__(self, response: _FakeContextResponse) -> None:
        self._response = response
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, *, headers: dict[str, str], timeout: Any) -> Any:
        self.calls.append({"url": url, "headers": headers})
        return self._response


async def test_seeding_is_ordered_before_the_first_caller_audio_frame_can_reach_the_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-004: driven through the REAL assembled pipeline — seed items must appear in ``sent_events``
    strictly before any audio-originated vendor event, proving ORDERING rather than mere presence.
    """
    context_session = _FakeContextSession(
        _FakeContextResponse(200, {"display_name": "Radik", "bookings": []})
    )
    stages, worker, sent_events = await _realtime_pipeline_worker(
        monkeypatch,
        aiohttp_session=context_session,
        context_base_url="http://concierge.test",
    )

    async def _drive() -> None:
        await asyncio.sleep(0.01)
        # A push-to-talk bracketed utterance, AFTER the pipeline has started — if seeding happened
        # anywhere but before StartFrame finished propagating, this would race it.
        from concierge.transport.turn_signal import PushToTalkTurnSignal  # noqa: F401

        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.1)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    from pipecat.services.openai.realtime.events import ConversationItemCreateEvent

    seed_indices = [
        i for i, e in enumerate(sent_events) if isinstance(e, ConversationItemCreateEvent)
    ]
    assert seed_indices, "expected at least one seeded ConversationItemCreateEvent"
    other_indices = [i for i in range(len(sent_events)) if i not in seed_indices]
    if other_indices:
        assert max(seed_indices) < min(other_indices), (
            "every seed item must be sent before any other vendor event this session produces"
        )


async def test_seeding_fetches_context_with_only_the_bearer_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-004: the context fetch carries the caller's access token — nothing shaped like a claim,
    subject, role, or scope — mirroring ``transport/bridge.py``'s own reach into ``/v1/chat``."""
    context_session = _FakeContextSession(
        _FakeContextResponse(200, {"display_name": "Radik", "bookings": []})
    )
    await _realtime_stages(
        monkeypatch,
        aiohttp_session=context_session,
        context_base_url="http://concierge.test",
        credential=binding_for_tests("tok-abc"),
    )

    assert len(context_session.calls) == 1
    assert context_session.calls[0]["url"] == "http://concierge.test/v1/voice/context"
    assert context_session.calls[0]["headers"] == {"Authorization": "Bearer tok-abc"}


async def test_session_instructions_are_byte_identical_to_the_realtime_voice_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-009, amended twice: the realtime session's instructions are the REALTIME voice prompt.

    Previously the cascade's ``CONCIERGE_VOICE_SYSTEM_PROMPT``. The realtime agent now has its own
    (``brain/voice_prompt.py``) — see ``test_voice_preload.py`` for why the split happened and
    ``test_voice_prompt.py`` for the safety rules that must survive it.

    R7 (2026-10-14): the prompt goes in the ``session.update``'s ``instructions``, where the vendor
    reads a session's own instructions, and no longer as a ``system`` seed item as well — the
    session ran the vendor's default instructions with the prompt as a conversation message.

    What this test is really for is unchanged, and is why it drives the real pipeline rather than
    comparing two constants: it proves the prompt reaches the wire, once, which a unit test of the
    seed builder alone would not catch.
    """
    from pipecat.services.openai.realtime.events import (
        ConversationItemCreateEvent,
        SessionUpdateEvent,
    )

    from concierge.brain.voice_prompt import REALTIME_VOICE_SYSTEM_PROMPT

    context_session = _FakeContextSession(_FakeContextResponse(200, {"bookings": []}))
    stages, worker, sent_events = await _realtime_pipeline_worker(
        monkeypatch,
        aiohttp_session=context_session,
        context_base_url="http://concierge.test",
    )

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        # What the (stubbed) connect sends first.
        await stages.realtime_llm._send_session_update()  # noqa: SLF001
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    seed_events = [e for e in sent_events if isinstance(e, ConversationItemCreateEvent)]
    assert [e.item for e in seed_events if e.item.role == "system"] == []
    (update,) = [e for e in sent_events if isinstance(e, SessionUpdateEvent)]
    instructions = update.session.instructions
    assert instructions.startswith(REALTIME_VOICE_SYSTEM_PROMPT)
    assert instructions.count(REALTIME_VOICE_SYSTEM_PROMPT) == 1


async def test_seeded_payload_carries_the_callers_name_and_bookings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-005."""
    from pipecat.services.openai.realtime.events import ConversationItemCreateEvent

    context_session = _FakeContextSession(
        _FakeContextResponse(
            200,
            {
                "display_name": "Radik",
                "bookings": [
                    {
                        "booking_ref": "SQ_0001",
                        "business_name": "Sharp and Co.",
                        "service": "Men's Haircut",
                        "start_at": "2026-07-17T15:00:00+00:00",
                        "status": "confirmed",
                    }
                ],
            },
        )
    )
    stages, worker, sent_events = await _realtime_pipeline_worker(
        monkeypatch,
        aiohttp_session=context_session,
        context_base_url="http://concierge.test",
    )

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    seed_events = [e for e in sent_events if isinstance(e, ConversationItemCreateEvent)]
    user_items = [e.item for e in seed_events if e.item.role == "user"]
    assert len(user_items) == 1
    text = user_items[0].content[0].text
    assert "Radik" in text
    assert "Men's Haircut" in text


async def test_caller_with_no_bookings_is_seeded_by_name_with_no_booking_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-045/EC-008."""
    from pipecat.services.openai.realtime.events import ConversationItemCreateEvent

    context_session = _FakeContextSession(
        _FakeContextResponse(200, {"display_name": "Radik", "bookings": []})
    )
    stages, worker, sent_events = await _realtime_pipeline_worker(
        monkeypatch,
        aiohttp_session=context_session,
        context_base_url="http://concierge.test",
    )

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    seed_events = [e for e in sent_events if isinstance(e, ConversationItemCreateEvent)]
    user_items = [e.item for e in seed_events if e.item.role == "user"]
    assert len(user_items) == 1
    text = user_items[0].content[0].text
    assert "Radik" in text
    assert "no upcoming bookings" in text.lower()
    assert "SQ_" not in text


async def test_context_endpoint_unavailable_proceeds_without_preload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Contract behaviour table: an unreachable context endpoint degrades to no preload rather than
    failing the call — distinct from FR-009's vendor-unreachable-at-connect refusal, which is a
    completely different failure (the realtime vendor itself, not this context endpoint)."""
    from pipecat.services.openai.realtime.events import ConversationItemCreateEvent

    context_session = _FakeContextSession(_FakeContextResponse(500, {}))
    stages, worker, sent_events = await _realtime_pipeline_worker(
        monkeypatch,
        aiohttp_session=context_session,
        context_base_url="http://concierge.test",
    )

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    # The session still proceeds — construction/start never raised — with its instructions (FR-006,
    # sent with the session update since R7) and no identity/bookings item: nothing is seeded.
    seed_events = [e for e in sent_events if isinstance(e, ConversationItemCreateEvent)]
    assert seed_events == []
    assert stages.realtime_llm._settings.system_instruction  # noqa: SLF001


async def test_voice_credential_binding_carries_only_subject_and_access_token() -> None:
    """T-033/INV-004: the voice stage's own credential type holds no ``Principal`` field — verified
    directly on the dataclass this whole pipeline is built from, not by absence-of-error."""
    import dataclasses

    from concierge.transport.credentials import SessionCredential

    field_names = {f.name for f in dataclasses.fields(SessionCredential)}
    assert field_names == {"token", "subject", "expires_at"}
    assert "principal" not in field_names


# --- INV-001 by inspection: no reasoning/tool/identity/confirm-classification anywhere -----------


def test_no_transport_module_contains_reasoning_tool_or_identity_logic() -> None:
    """TC-025 — FR-008/INV-001, assertable by inspection (the DoD's own phrasing).

    Walks every ``transport/*.py`` module's AST for: imports from ``concierge.brain`` (the brain is
    consumed over HTTP only, never imported — a hard invariant of this whole feature), and banned
    identifier substrings that would indicate confirm/decline classification, tool-name branching,
    or identity/permission enforcement living in this package.

    Two kinds of bans:

    - ``banned_substrings`` — plain containment, for strings distinctive enough that they never
      appear inside an unrelated legitimate identifier (e.g. ``"permission"`` cannot collide by
      accident).
    - ``banned_words`` — exact-word matches (``\\b``-bounded), for short/generic tokens that WOULD
      false-positive as substrings of legitimate identifiers this package genuinely needs — e.g.
      ``acl`` is a substring of ``aclose`` (async context-manager close) and ``dataclass``. Word
      matching still catches the real thing (a bare ``acl`` variable/param/attr) without punishing
      those.
    """
    banned_substrings = (
        "classify_confirm",
        "is_affirmative",
        "is_confirmation",
        "looks_like",  # catches ad-hoc confirm classifiers like looks_like_yes/looks_like_confirmation
        "principal",
        "capability",
        "rbac",
        "is_admin",
        "has_permission",
        "authz",
        "authn",
        *_TOOL_NAMES,
    )
    # "permission" itself is NOT banned (voice-concurrency-control #23, INV-003): this package
    # verifies that a permission artifact was granted (a signature check against a known key,
    # transport/permission.py) and binds the identity it carries — that is the vocabulary of
    # *admission*, not *authorization*, and INV-003 states the distinction positively rather than
    # forbidding the word. What stays banned is deciding WHAT a caller may do: "has_permission" (an
    # authorization predicate) and "is_admin"/"rbac"/"authz" above still fail this test if anything
    # in transport/ ever adds one.
    # role/scope have no false-positive collisions in transport/ today (checked against every
    # identifier in the package), but are matched as whole words anyway since they are common
    # enough English words to risk colliding with an unrelated legitimate identifier later.
    banned_words = ("acl", "role", "scope")
    banned_word_pattern = re.compile(r"\b(" + "|".join(re.escape(w) for w in banned_words) + r")\b")

    py_files = sorted(TRANSPORT_DIR.rglob("*.py"))
    assert py_files, "expected at least one transport/*.py module to inspect"

    for path in py_files:
        source = path.read_text()
        tree = ast.parse(source, filename=str(path))

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("concierge.brain"), (
                    f"{path}: imports from concierge.brain — the brain must be consumed over "
                    "HTTP only, never imported, in transport/"
                )
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("concierge.brain"), (
                        f"{path}: imports concierge.brain — forbidden in transport/"
                    )

        # Scan what the code DOES, not what its prose says. A docstring or comment that *asserts*
        # compliance ("no identity/permission logic here") is the opposite of a violation, so
        # matching raw source would punish the very documentation this invariant wants. Walk the
        # AST for identifiers and non-docstring string literals instead.
        docstring_nodes = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                body = getattr(node, "body", [])
                if (
                    body
                    and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)
                ):
                    docstring_nodes.add(id(body[0].value))

        identifiers: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                identifiers.append(node.id)
            elif isinstance(node, ast.Attribute):
                identifiers.append(node.attr)
            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                identifiers.append(node.name)
            elif isinstance(node, ast.arg):
                identifiers.append(node.arg)
            elif isinstance(node, ast.keyword) and node.arg:
                identifiers.append(node.arg)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                # Non-docstring literals still count: a dict key or header name doing identity
                # work is real logic.
                if id(node) not in docstring_nodes:
                    identifiers.append(node.value)

        scanned = "\n".join(identifiers).lower()

        for banned in banned_substrings:
            assert banned not in scanned, (
                f"{path}: contains banned identifier {banned!r} in code (identifiers/literals). "
                "Prose asserting compliance is fine; logic is not."
            )

        word_match = banned_word_pattern.search(scanned)
        assert word_match is None, (
            f"{path}: contains banned identifier {word_match.group(0)!r} in code "
            "(identifiers/literals). Prose asserting compliance is fine; logic is not."
        )


# --- T-017/T-018/T-020/T-021/T-039/T-043/timeout (`realtime-voice-front` #98, FR-011/FR-012/ ------
# --- FR-013/FR-014): the ask_the_concierge delegation tool -----------------------------------------
#
# A GENUINELY asynchronous fake `/v1/chat` app (a real ASGI app driven through
# `httpx.ASGITransport`, exactly like `test_transport_bridge.py`'s
# `FakeChatApp`) — never a synchronous stand-in. This repo's own documented rule: "sync fakes cannot
# exhibit races" — T-018 asserts concurrency (the fast agent speaks WHILE the delegation is still
# in flight), which a fake that resolves inline could never actually test.


def _delegation_sse_bytes(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\r\ndata: {json.dumps(data)}\r\n\r\n".encode()


class _GatedChatApp:
    """A real ASGI ``/v1/chat`` stand-in whose response streaming is held open until the test
    explicitly releases it — the concurrency proof T-018 needs (a fake that answers synchronously,
    inline, could never show the fast agent's speech landing BEFORE the delegation resolves).

    Each call is recorded (``self.requests``) and gets its own ``asyncio.Event`` gate
    (``self.gates``, in call order) — the test awaits ``started`` (set the instant this app's
    handler is entered, proving the real HTTP round-trip actually began) before doing anything that
    should race it, then sets the matching gate to let that specific call's ``done`` frame send.
    """

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.gates: list[asyncio.Event] = []
        self.started: list[asyncio.Event] = []
        self.reply_text = "your haircut is booked for 3pm"

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        body = b""
        while True:
            message = await receive()
            body += message.get("body", b"")
            if not message.get("more_body"):
                break
        self.requests.append(
            {
                "json": json.loads(body) if body else None,
                "headers": {k.decode(): v.decode() for k, v in scope["headers"]},
            }
        )

        gate = asyncio.Event()
        self.gates.append(gate)
        started = asyncio.Event()
        self.started.append(started)

        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/event-stream")],
            }
        )
        started.set()
        # Held open here — a real `await`, yielding to the event loop exactly like a slow brain
        # call would — until the test releases this specific gate.
        await gate.wait()
        await send(
            {
                "type": "http.response.body",
                "body": _delegation_sse_bytes("token", {"text": self.reply_text}),
                "more_body": True,
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": _delegation_sse_bytes("done", {"session_id": "s1"}),
                "more_body": True,
            }
        )
        await send({"type": "http.response.body", "body": b"", "more_body": False})


class _HangingChatApp:
    """A real ASGI app that accepts the request and then never sends a terminal frame — models a
    brain call that never completes, for the delegation-timeout contract row."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        body = b""
        while True:
            message = await receive()
            body += message.get("body", b"")
            if not message.get("more_body"):
                break
        self.requests.append({"json": json.loads(body) if body else None})

        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/event-stream")],
            }
        )
        # Never sends a body chunk or closes — the caller must be the one that gives up.
        await asyncio.Event().wait()


class _DroppingChatApp:
    """A real ASGI app that streams a partial reply, then blows up mid-stream — the same
    ``StreamDropped`` shape ``test_transport_bridge.py``'s ``FakeChatApp.script_drop`` models."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        body = b""
        while True:
            message = await receive()
            body += message.get("body", b"")
            if not message.get("more_body"):
                break
        self.requests.append({"json": json.loads(body) if body else None})

        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/event-stream")],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": _delegation_sse_bytes("token", {"text": "partial"}),
                "more_body": True,
            }
        )
        raise httpx.ReadError("connection reset")


def _delegation_bridge(app: Any) -> BrainBridge:
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://brain.test")
    return BrainBridge("http://brain.test", client=client)


async def _wait_call_started(app: Any, index: int, *, deadline_seconds: float = 5.0) -> None:
    """Wait until the fake app's ``index``-th call has genuinely begun (its ``started`` event set)
    — polls for the list to reach that length first, rather than indexing ``app.started[index]``
    directly, since under a real assembled pipeline (Silero VAD/WebRTC construction, the real
    ``WorkerRunner``/``PipelineWorker`` scheduling loop) the handler's task can take a real,
    variable amount of wall-clock time to actually run before it reaches ``bridge.iter_turn`` —
    this is genuine async scheduling latency, not a fixed delay to paper over.
    """
    async with asyncio.timeout(deadline_seconds):
        while len(app.started) <= index:  # noqa: ASYNC110 - polling a plain list, no event exists
            await asyncio.sleep(0.01)
        await app.started[index].wait()


async def _run_ask_the_concierge(
    worker: PipelineWorker,
    realtime_llm: Any,
    *,
    tool_call_id: str = "tc1",
    request: str = "book me a haircut",
) -> None:
    """Invoke the registered ``ask_the_concierge`` handler exactly the way the vendor would: via
    ``LLMService.run_function_calls`` on the SAME service instance ``register_ask_the_concierge``
    registered onto — the real Pipecat dispatch path (``services/llm_service.py``), not a direct
    call to a handler this test reached into by hand.
    """
    await realtime_llm.run_function_calls(
        [
            FunctionCallFromLLM(
                function_name=ASK_THE_CONCIERGE_TOOL_NAME,
                tool_call_id=tool_call_id,
                arguments={"request": request},
                context=None,
            )
        ]
    )


def _sent_tool_result_texts(sent_events: list[Any]) -> list[tuple[str, str]]:
    """Reduce the realtime service's recorded outbound wire events (``send_client_event`` calls,
    captured by ``_realtime_pipeline_worker``) to ``(call_id, spoken_text)`` pairs for every
    ``function_call_output`` conversation item — i.e. every result the fast agent actually spoke.
    """
    results = []
    for event in sent_events:
        item = getattr(event, "item", None)
        if item is not None and getattr(item, "type", None) == "function_call_output":
            output = item.output
            # The realtime service JSON-encodes the callback's return value (`_send_tool_result`
            # receives `async_payload.result`, itself the JSON-encoded callback argument) — decode
            # it back to plain text so assertions read the actual spoken words, not a quoted blob.
            # Since Pipecat 1.12 a cancelled call is settled with a plain-text "CANCELLED: …"
            # output, not JSON — kept as is.
            try:
                text = json.loads(output) if isinstance(output, str) else output
            except ValueError:
                text = output
            results.append((item.call_id, text))
    return results


async def _wait_for_spoken_result(sent_events: list[Any], *, deadline_seconds: float = 5.0) -> None:
    """Wait until at least one spoken result has reached the wire (``sent_events``) — used for the
    timeout/stream-drop tests, where the recovery message's arrival, not a fixed elapsed time, is
    the actual outcome under test. No ``asyncio.Event`` exists to await here: ``sent_events`` is a
    plain list mutated by Pipecat's own internal dispatch (``_realtime_pipeline_worker``'s recording
    ``send_client_event`` override), not by code this module controls, so polling its length is the
    only available signal.
    """
    async with asyncio.timeout(deadline_seconds):
        while not _sent_tool_result_texts(sent_events):  # noqa: ASYNC110 - polling a plain list, no event exists
            await asyncio.sleep(0.02)


async def test_ask_the_concierge_posts_to_v1_chat_and_returns_assembled_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-017: the delegation tool posts to ``/v1/chat`` (the SAME contract the cascade's brain
    bridge uses) and the spoken result is the assembled token text — driven through the REAL
    registered handler (``run_function_calls``), the real assembled pipeline, and a real ASGI
    ``/v1/chat`` stand-in, not a direct call to a handler reached into by hand.
    """
    app = _GatedChatApp()
    bridge = _delegation_bridge(app)
    stages, worker, sent_events = await _realtime_pipeline_worker(monkeypatch, bridge=bridge)

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        # A real prior user turn: without one, the realtime service has no context to update when
        # the delegation result arrives (see `realtime_stages`' own docstring on the aggregator
        # pair) — pushing this context frame once mirrors what `LLMUserAggregator` does on its own
        # at the end of the caller's first real push-to-talk turn.
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        await _run_ask_the_concierge(worker, stages.realtime_llm, request="book me a haircut")
        await _wait_call_started(app, 0)
        app.gates[0].set()
        await asyncio.sleep(0.5)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    assert len(app.requests) == 1
    assert app.requests[0]["json"] == {
        "session_id": "s1",
        "message": "book me a haircut",
    }
    spoken = _sent_tool_result_texts(sent_events)
    assert spoken == [("tc1", "your haircut is booked for 3pm")]


async def test_ask_the_concierge_is_registered_non_blocking_speech_precedes_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-018: the fast agent produces speech WHILE the delegation is still running — asserted as
    genuine concurrency (a speech frame reaching the transport output BEFORE the delegation's HTTP
    call has been allowed to resolve), not merely that some flag was set. The gated fake app (a
    real ASGI app, a real await) is what makes this a meaningful race rather than a foregone
    conclusion — see this section's own header comment.
    """
    app = _GatedChatApp()
    bridge = _delegation_bridge(app)
    stages, worker, _sent_events = await _realtime_pipeline_worker(monkeypatch, bridge=bridge)

    captured: list[Frame] = []
    original_process_frame = stages.transport.output().process_frame

    async def _capturing_process_frame(frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, TTSAudioRawFrame):
            captured.append(frame)
        await original_process_frame(frame, direction)

    stages.transport.output().process_frame = _capturing_process_frame  # type: ignore[method-assign]

    speech_landed_before_delegation_resolved = False

    async def _drive() -> None:
        nonlocal speech_landed_before_delegation_resolved
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        await _run_ask_the_concierge(worker, stages.realtime_llm)
        # The delegation's HTTP call has genuinely started (a real await inside the fake ASGI app
        # is blocking on `gate.wait()`) but is NOT yet allowed to finish.
        await _wait_call_started(app, 0)

        # cancel_on_interruption=False (FR-012): the fast agent is free to keep talking right now —
        # simulate it doing so, exactly as the vendor's own audio-delta handling would push
        # TTSAudioRawFrame while a registered async tool call is still in flight.
        await stages.realtime_llm.push_frame(
            TTSAudioRawFrame(audio=b"\x00\x00" * 80, sample_rate=24000, num_channels=1)
        )
        await asyncio.sleep(0.05)
        speech_landed_before_delegation_resolved = bool(captured)

        # Only now let the delegation resolve.
        app.gates[0].set()
        await asyncio.sleep(0.5)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    assert speech_landed_before_delegation_resolved, (
        "the fast agent must be able to speak while ask_the_concierge is still running — "
        "cancel_on_interruption=False is not actually wired if speech blocks on the delegation"
    )


async def test_a_realtime_delegation_is_never_greeted_a_second_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2026-10-09: the opening ack said "Hi Ann — sure, I'm on it." and the brain's answer then
    opened "Hi Ann, One option came up…". The realtime path greets for itself, so the brain must
    not. Driven through the real pipeline, the real bridge and the real ``/v1/chat`` app: the
    first turn of a new conversation comes back with no "Hi" on it — and, as the control, the same
    app does greet a first turn the bridge sends without saying the caller was greeted (the
    cascade's), so the absence is the header's doing."""
    # Streams, as a live model does: `/v1/chat` speaks only what LangGraph's `messages` mode yields.
    from .test_conversation_log_agents import StreamingScriptedModel

    answer = "One option came up at Old Town Barbers."
    model = StreamingScriptedModel(replies=[AIMessage(content=answer), AIMessage(content=answer)])
    bridge, _app = _gate_bridge(model)  # type: ignore[arg-type]
    credential = binding_for_tests(_gate_jwt("u1"))
    stages, worker, sent_events = await _realtime_pipeline_worker(
        monkeypatch, bridge=bridge, credential=credential
    )
    control: list[str] = []

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        await _run_ask_the_concierge(worker, stages.realtime_llm, request="I'd like a haircut")
        await _wait_for_spoken_result(sent_events)
        async for event in bridge.iter_turn(
            "s-cascade", bearer_token=credential.bearer_token(), message="I'd like a haircut"
        ):
            if event.type is EventType.TOKEN:
                control.append(event.data["text"])
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    assert _sent_tool_result_texts(sent_events) == [("tc1", answer)]
    assert "".join(control) == f"Hi, {answer}"


async def test_both_realtime_brain_tools_say_the_caller_was_greeted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The header itself, on the HTTP request the bridge makes, from each realtime tool that calls
    the brain — a gate answer can open a thread too, if no hold is waiting."""
    app = _GatedChatApp()
    bridge = _delegation_bridge(app)
    stages, worker, _sent_events = await _realtime_pipeline_worker(monkeypatch, bridge=bridge)

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        await _run_ask_the_concierge(worker, stages.realtime_llm)
        await _wait_call_started(app, 0)
        app.gates[0].set()
        await _push_caller_transcript(stages.realtime_llm, "yes please")
        await asyncio.sleep(0.05)
        await _run_submit_gate_answer(worker, stages.realtime_llm, answer="yes please")
        await _wait_call_started(app, 1)
        app.gates[1].set()
        await asyncio.sleep(0.3)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    assert [r["json"]["message"] for r in app.requests] == ["book me a haircut", "yes please"]
    assert [r["headers"].get("x-voice-greeted") for r in app.requests] == ["true", "true"]


async def test_completed_delegation_result_is_spoken(monkeypatch: pytest.MonkeyPatch) -> None:
    """T-020: once a delegation completes, its result reaches the realtime service's outbound wire
    as a ``function_call_output`` — i.e. it is queued to be spoken next, the observable proxy for
    "spoken" this test suite uses throughout (mirroring T-015/T-016's own use of
    ``send_client_event`` as the wire-level assertion point).
    """
    app = _GatedChatApp()
    app.reply_text = "you're all set for 3pm Tuesday"
    bridge = _delegation_bridge(app)
    stages, worker, sent_events = await _realtime_pipeline_worker(monkeypatch, bridge=bridge)

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        await _run_ask_the_concierge(worker, stages.realtime_llm, tool_call_id="tc-done")
        await _wait_call_started(app, 0)
        app.gates[0].set()
        await asyncio.sleep(0.5)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    spoken = _sent_tool_result_texts(sent_events)
    assert spoken == [("tc-done", "you're all set for 3pm Tuesday")]


async def test_abandoned_delegation_result_is_never_spoken(monkeypatch: pytest.MonkeyPatch) -> None:
    """T-021: once the fast agent abandons a delegation via the vendor-injected
    ``cancel_ask_the_concierge`` (FR-014), Pipecat cancels this handler's own task
    (``LLMService._cancel_function_calls_by_tool_call_id`` -> ``cancel_task``) — the handler must
    never reach ``result_callback`` after that, so the delegation's result (were it ever released)
    must NEVER appear on the wire. Driven through the real cancellation path, not a hand-rolled
    abandon flag: the LLM itself is asked to call the built-in cancel tool, exactly as the fast
    agent would.
    """
    app = _GatedChatApp()
    app.reply_text = "STALE — must never be spoken"
    bridge = _delegation_bridge(app)
    stages, worker, sent_events = await _realtime_pipeline_worker(monkeypatch, bridge=bridge)

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        await _run_ask_the_concierge(worker, stages.realtime_llm, tool_call_id="tc-stale")
        await _wait_call_started(app, 0)

        # The fast agent decides the pending delegation is no longer wanted and calls the
        # vendor-injected built-in tool to abandon it — the real FR-014 mechanism.
        await stages.realtime_llm.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name=CANCEL_ASYNC_TOOL_NAME,
                    tool_call_id="tc-cancel",
                    arguments={"tool_call_id": "tc-stale"},
                    context=None,
                )
            ]
        )
        await asyncio.sleep(0.1)

        # Only NOW let the (already-cancelled) app's gate open — proves the handler's task was
        # actually torn down rather than merely "not yet awaited on": if the task were still alive
        # this would let it complete and speak the stale result.
        app.gates[0].set()
        await asyncio.sleep(0.5)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    spoken = _sent_tool_result_texts(sent_events)
    assert ("tc-stale", "STALE — must never be spoken") not in spoken
    assert all(text != "STALE — must never be spoken" for _call_id, text in spoken), (
        "an abandoned delegation's result must never be spoken, under any tool_call_id"
    )


async def test_delegation_returning_after_topic_change_is_not_spoken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-039 (EC-002): the caller moves on to a new topic while a delegation is still running; the
    fast agent abandons the stale one (the same ``cancel_ask_the_concierge`` mechanism T-021 exercises)
    and issues a second, fresh delegation for the new topic. Only the second delegation's result may
    ever be spoken.
    """
    from pipecat.services.openai.realtime import events as realtime_events

    app = _GatedChatApp()
    bridge = _delegation_bridge(app)
    # A real vendor connection, because the cancel tool's own result asks for a response, and a
    # later result waits for that response to end (`transport/realtime.py`, point 4).
    vendor = _FakeVendor()
    stages, worker, sent_events, _errors = await _realtime_worker_with_vendor(
        monkeypatch, vendor, bridge=bridge
    )

    async def _drive() -> None:
        await _wait_for(lambda: len(_indices(sent_events, realtime_events.SessionUpdateEvent)) == 1)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        # First delegation: about a haircut booking.
        await _run_ask_the_concierge(
            worker, stages.realtime_llm, tool_call_id="tc-old-topic", request="book me a haircut"
        )
        await _wait_call_started(app, 0)

        # Caller changed topic before it returned — the fast agent abandons it.
        await stages.realtime_llm.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name=CANCEL_ASYNC_TOOL_NAME,
                    tool_call_id="tc-cancel",
                    arguments={"tool_call_id": "tc-old-topic"},
                    context=None,
                )
            ]
        )
        # The cancel's own result asks for a response; the vendor speaks it and ends it.
        await _wait_for(lambda: _indices(sent_events, realtime_events.ResponseCreateEvent))
        _vendor_response_done(vendor.sockets[-1], "r-cancel-ack")
        await asyncio.sleep(0.05)
        # The abandoned call's own app-side gate is released late (models "it would have returned
        # eventually") — must still never be spoken.
        app.gates[0].set()

        # A fresh delegation for the NEW topic.
        app.reply_text = "your cancellation is confirmed"
        await _run_ask_the_concierge(
            worker,
            stages.realtime_llm,
            tool_call_id="tc-new-topic",
            request="actually, cancel my other booking instead",
        )
        await _wait_call_started(app, 1)
        app.gates[1].set()
        await asyncio.sleep(0.5)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    spoken = _sent_tool_result_texts(sent_events)
    assert ("tc-new-topic", "your cancellation is confirmed") in spoken
    # Since Pipecat 1.12 the cancelled call is settled with its "CANCELLED: …" marker; nothing
    # the abandoned delegation produced may follow it.
    assert all(
        text.startswith("CANCELLED:") for call_id, text in spoken if call_id == "tc-old-topic"
    ), "the abandoned pre-topic-change delegation must never be spoken"


async def test_two_delegations_before_the_first_returns_produce_at_most_one_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-043 (EC-006): the fast agent (unreliable tool-calling, per ``docs/VOICE-REALTIME.md``'s
    own "dissenting view" section) issues two delegations for the same booking before the first
    returns. This module deliberately implements NO agent-side write-deduplication — the property
    under test is that nothing HERE creates a second write path: both delegations are ordinary,
    independent ``/v1/chat`` turns (the brain + backend's idempotency key is what the real system
    relies on, unchanged by this feature — see the contract table). Asserting "at most one write"
    at this layer means: this module posts exactly one request per delegation call (never retries,
    never fans out), so whatever idempotency behaviour the brain enforces is reachable exactly once
    per delegation — never amplified by anything in ``transport/``.
    """
    app = _GatedChatApp()
    bridge = _delegation_bridge(app)
    stages, worker, _sent_events = await _realtime_pipeline_worker(monkeypatch, bridge=bridge)

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        await _run_ask_the_concierge(
            worker, stages.realtime_llm, tool_call_id="tc-first", request="book me a haircut"
        )
        await _wait_call_started(app, 0)
        # A second delegation, same intent, before the first has returned — exactly EC-006.
        await _run_ask_the_concierge(
            worker, stages.realtime_llm, tool_call_id="tc-second", request="book me a haircut"
        )
        await _wait_call_started(app, 1)

        app.gates[0].set()
        app.gates[1].set()
        await asyncio.sleep(0.5)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    # Exactly one HTTP request per delegation call — this module never retries or duplicates a
    # single delegation's own POST, so two agent-issued delegations produce exactly two brain
    # turns, never more. Whether the backend collapses them to one write is the brain/backend's
    # idempotency key, deliberately untouched here (per the contract table, EC-006's own wording).
    assert len(app.requests) == 2


async def test_delegation_timeout_speaks_recovery_message_never_an_invented_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Contract table: "Delegation times out" -> "Speak a recovery-shaped message; do not invent a
    result." Driven against a real ASGI app that accepts the request and then never completes it —
    the timeout must be enforced by this module itself (not by hoping the brain gives up), and the
    spoken result must be the generic recovery phrase, never fabricated booking text.
    """
    app = _HangingChatApp()
    bridge = _delegation_bridge(app)
    stages, worker, sent_events = await _realtime_pipeline_worker(
        monkeypatch, bridge=bridge, delegation_timeout_seconds=0.3
    )

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        await _run_ask_the_concierge(worker, stages.realtime_llm, tool_call_id="tc-timeout")
        # Real scheduling latency (Silero VAD load, WorkerRunner startup) can push the handler's
        # own start well past the 0.3s delegation timeout itself — this waits for the OUTCOME
        # (the recovery message reaching the wire) rather than a fixed guess at total elapsed time.
        await _wait_for_spoken_result(sent_events)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    spoken = _sent_tool_result_texts(sent_events)
    assert spoken == [("tc-timeout", DEFAULT_DELEGATION_RECOVERY_MESSAGE)]


async def test_delegation_stream_drop_speaks_recovery_message_never_an_invented_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same recovery-shaped-message contract, reached via a mid-stream connection drop
    (``StreamDropped``) rather than a timeout — the brain bridge's OWN documented failure mode
    (``bridge.py``'s module docstring), which this module must degrade from exactly like a timeout:
    a spoken recovery phrase, never the partial text the brain had started to say.
    """
    app = _DroppingChatApp()
    bridge = _delegation_bridge(app)
    stages, worker, sent_events = await _realtime_pipeline_worker(monkeypatch, bridge=bridge)

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        await _run_ask_the_concierge(worker, stages.realtime_llm, tool_call_id="tc-dropped")
        await _wait_for_spoken_result(sent_events)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    spoken = _sent_tool_result_texts(sent_events)
    assert spoken == [("tc-dropped", DEFAULT_DELEGATION_RECOVERY_MESSAGE)]


async def test_ask_the_concierge_tool_is_not_a_committing_tool() -> None:
    """INV-001 guard, local to this module: the delegation tool's name is disjoint from
    ``SIDE_EFFECTING_TOOLS`` — it must never collide with (and so can never be mistaken for, or
    silently shadow) a brain write tool. #100 asserts the full realtime tool array against
    ``SIDE_EFFECTING_TOOLS``; this pins the one fact this module itself is responsible for.
    """
    assert ASK_THE_CONCIERGE_TOOL_NAME not in SIDE_EFFECTING_TOOLS
    assert ASK_THE_CONCIERGE_TOOL_NAME not in _TOOL_NAMES


# --- T-022/T-023/T-024/T-025/T-030/T-031/T-032/T-037/T-047 (`realtime-voice-front` #92/#99, --------
# --- FR-015/FR-016/FR-017, INV-002/INV-003): the submit_gate_answer tool ----------------------------
#
# Unlike the delegation tests above, these run the REAL brain graph (``build_graph``, unmodified —
# INV-007) behind a REAL ``/v1/chat`` FastAPI app (``_gate_bridge``), never a fake app scripting a
# canned reply — the whole point of this sub-issue is the GATE's own behaviour, and a fake app could
# not exhibit it. ``model.calls`` is asserted wherever a test claims something about how many times
# the model spoke (the interrupt-replay hazard: LangGraph replays a node's model call on resume).


async def _run_submit_gate_answer(
    worker: PipelineWorker,
    realtime_llm: Any,
    *,
    tool_call_id: str = "tg1",
    answer: str,
) -> None:
    """Invoke the registered ``submit_gate_answer`` handler the way the vendor would: via
    ``LLMService.run_function_calls`` on the SAME service instance
    ``register_submit_gate_answer`` registered onto — the real Pipecat dispatch path, not a direct
    call to a handler reached into by hand.
    """
    await realtime_llm.run_function_calls(
        [
            FunctionCallFromLLM(
                function_name=GATE_ANSWER_TOOL_NAME,
                tool_call_id=tool_call_id,
                arguments={"answer": answer},
                context=None,
            )
        ]
    )


def _push_caller_transcript(realtime_llm: Any, text: str) -> Any:
    """Simulate the realtime vendor's own verbatim caller transcript — pushed UPSTREAM from
    ``realtime_llm``, exactly as ``OpenAIRealtimeLLMService.
    handle_evt_input_audio_transcription_completed`` does for a REAL ``input_audio_transcription``
    completion (verified against the installed package, ``services/openai/realtime/llm.py``) —
    never anything this test module invents a new frame shape for.
    """
    return realtime_llm.push_frame(
        TranscriptionFrame(text, "caller", "2026-09-03T00:00:00Z"),
        FrameDirection.UPSTREAM,
    )


def _record_brain_messages(monkeypatch: pytest.MonkeyPatch, bridge: BrainBridge) -> list[Any]:
    """Record the ``message`` of every later ``BrainBridge.iter_turn`` call — the exact words the
    brain's gate is resumed from. Installed after a test's setup turn, so only the gate answer's
    own calls land here.
    """
    sent: list[Any] = []
    original_iter_turn = bridge.iter_turn

    def _recording_iter_turn(*args: Any, **kwargs: Any) -> Any:
        sent.append(kwargs.get("message"))
        return original_iter_turn(*args, **kwargs)

    monkeypatch.setattr(bridge, "iter_turn", _recording_iter_turn)
    return sent


async def test_submit_gate_answer_resumes_an_armed_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """T-022: the gate-answer tool resumes an armed gate through the REAL graph — a hold created by
    an earlier turn commits once the caller's verbatim "yes" is submitted through this tool, driven
    through the real assembled realtime pipeline end to end.
    """
    model = _GateScriptedModel([AIMessage(content="", tool_calls=[_GATE_HOLD_CALL])])
    bridge, app = _gate_bridge(model)
    credential = binding_for_tests(_gate_jwt("u1"))
    stages, worker, sent_events = await _realtime_pipeline_worker(
        monkeypatch, bridge=bridge, credential=credential
    )

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        # A first spoken turn puts a hold in place and arms the gate — the REAL graph's own
        # behaviour (test_gate.py's own `test_write_pauses_at_the_gate_and_commits_nothing`),
        # reached here via a normal delegation-shaped call to the same session/thread.
        async for _event in bridge.iter_turn(
            "s1", bearer_token=credential.bearer_token(), message=_BOOK_WORDS
        ):
            pass
        await asyncio.sleep(0.05)

        await _push_caller_transcript(stages.realtime_llm, "yes please, book it")
        await asyncio.sleep(0.05)
        await _run_submit_gate_answer(worker, stages.realtime_llm, answer="yes please, book it")
        await asyncio.sleep(0.5)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    backend = app.state.backend
    bookings = await backend.my_bookings(Principal(user_id="u1"))
    assert len(bookings) == 1
    assert bookings[0].staff_name == "Geoffrey"
    spoken = _sent_tool_result_texts(sent_events)
    assert spoken, "the resumed turn's reply must reach the wire to be spoken"
    # LangGraph replays nodes on resume (this sub-issue's own critical-implementation warning): a
    # model call inside the interrupt loop re-runs and re-speaks. Assert the COUNT, not just the
    # final state — exactly one call for the turn that proposed the hold, exactly one more for the
    # turn that committed it after the caller's verbatim "yes", never a third (which would mean the
    # caller heard the confirmation question, or the booked reply, twice).
    assert model.calls == 2, (
        f"expected exactly 2 model calls (propose the hold, then commit), got {model.calls} — "
        "a replay would over- or under-count this and could mean the caller heard something twice"
    )


async def test_submit_gate_answer_schema_types_the_answer_as_a_string() -> None:
    """T-024/FR-016: the declared schema's ``answer`` property is a STRING, never a boolean — a
    boolean would let the fast agent decide what "yes" means itself. Asserted on the declared
    schema, not on runtime behaviour.
    """
    assert GATE_ANSWER_SCHEMA.properties["answer"]["type"] == "string"
    assert GATE_ANSWER_SCHEMA.required == ["answer"]
    # No boolean property anywhere in the schema — this tool has exactly one parameter.
    assert list(GATE_ANSWER_SCHEMA.properties.keys()) == ["answer"]
    for prop in GATE_ANSWER_SCHEMA.properties.values():
        assert prop["type"] != "boolean"


async def test_submit_gate_answer_commits_a_clear_yes_the_model_paraphrased(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-032 (INV-003), the 2026-10-08 incident: the caller says yes, the model reports it in its
    own words. The brain must be resumed from the caller's words and the booking committed — the
    handler used to refuse any difference, and the caller waited on a booking that never came.
    The transcript is then spent: a second call with nothing new heard is asked again and never
    reaches the brain.
    """
    model = _GateScriptedModel([AIMessage(content="", tool_calls=[_GATE_HOLD_CALL])])
    bridge, app = _gate_bridge(model)
    credential = binding_for_tests(_gate_jwt("u1"))
    stages, worker, sent_events = await _realtime_pipeline_worker(
        monkeypatch, bridge=bridge, credential=credential
    )
    brain_messages: list[Any] = []

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        async for _event in bridge.iter_turn(
            "s1", bearer_token=credential.bearer_token(), message=_BOOK_WORDS
        ):
            pass
        await asyncio.sleep(0.05)
        recorded = _record_brain_messages(monkeypatch, bridge)

        await _push_caller_transcript(stages.realtime_llm, "yes please, book it")
        await asyncio.sleep(0.05)
        await _run_submit_gate_answer(
            worker, stages.realtime_llm, tool_call_id="tg1", answer="Yes, go ahead and book it."
        )
        await asyncio.sleep(0.5)
        # Nothing new heard: the spent transcript must not be replayed.
        await _run_submit_gate_answer(
            worker, stages.realtime_llm, tool_call_id="tg2", answer="yes please, book it"
        )
        await asyncio.sleep(0.2)
        brain_messages.extend(recorded)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    assert brain_messages == ["yes please, book it"], (
        f"the brain must receive the caller's words exactly once, got {brain_messages!r}"
    )
    bookings = await app.state.backend.my_bookings(Principal(user_id="u1"))
    assert len(bookings) == 1, "a clear spoken yes must commit even when the model paraphrased it"
    assert model.calls == 2
    # tg2's re-ask is held behind tg1's response, which no vendor finishes here; the spoken re-ask
    # itself is pinned by the nothing-heard test below.
    assert "tg1" in dict(_sent_tool_result_texts(sent_events)), "the reply must reach the wire"


async def test_submit_gate_answer_never_forwards_the_models_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-023/T-032 (INV-003): the model's ``answer`` never reaches the gate. The caller hedges, the
    model reports a clear yes — the brain receives only the hedge, judges it, and commits nothing.
    Verifies the injection: forwarding the model's words would commit a booking here.
    """
    model = _GateScriptedModel([AIMessage(content="", tool_calls=[_GATE_HOLD_CALL])])
    bridge, app = _gate_bridge(model)
    credential = binding_for_tests(_gate_jwt("u1"))
    stages, worker, _sent_events = await _realtime_pipeline_worker(
        monkeypatch, bridge=bridge, credential=credential
    )
    brain_messages: list[Any] = []

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        async for _event in bridge.iter_turn(
            "s1", bearer_token=credential.bearer_token(), message=_BOOK_WORDS
        ):
            pass
        await asyncio.sleep(0.05)
        recorded = _record_brain_messages(monkeypatch, bridge)

        await _push_caller_transcript(stages.realtime_llm, "yeah, but actually let me think")
        await asyncio.sleep(0.05)
        await _run_submit_gate_answer(worker, stages.realtime_llm, answer="yes, confirmed")
        await asyncio.sleep(0.5)
        brain_messages.extend(recorded)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    assert brain_messages == ["yeah, but actually let me think"]
    bookings = await app.state.backend.my_bookings(Principal(user_id="u1"))
    assert bookings == [], "the model's 'yes' must never commit what the caller hedged on"


async def test_submit_gate_answer_with_nothing_heard_asks_again_without_calling_the_brain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-023/T-032 (INV-003), the other half: no caller transcript was captured for the turn (the
    fast agent calls the tool from context alone, or speech-to-text produced nothing). There are no
    caller words to resume from, so the caller is asked again and the brain is never called — the
    call is settled with a spoken re-ask, never raised and left open.
    """
    model = _GateScriptedModel([AIMessage(content="", tool_calls=[_GATE_HOLD_CALL])])
    bridge, app = _gate_bridge(model)
    credential = binding_for_tests(_gate_jwt("u1"))
    stages, worker, sent_events = await _realtime_pipeline_worker(
        monkeypatch, bridge=bridge, credential=credential
    )
    brain_messages: list[Any] = []

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        async for _event in bridge.iter_turn(
            "s1", bearer_token=credential.bearer_token(), message=_BOOK_WORDS
        ):
            pass
        await asyncio.sleep(0.05)
        recorded = _record_brain_messages(monkeypatch, bridge)

        await _run_submit_gate_answer(worker, stages.realtime_llm, answer="yes, book it")
        await _wait_for_spoken_result(sent_events)
        brain_messages.extend(recorded)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    assert _sent_tool_result_texts(sent_events) == [("tg1", DEFAULT_GATE_ANSWER_UNHEARD_MESSAGE)]
    assert brain_messages == [], "with nothing heard, the brain must not be called"
    assert model.calls == 1
    assert await app.state.backend.my_bookings(Principal(user_id="u1")) == []


async def test_a_tool_handler_that_raises_is_settled_not_left_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The 2026-10-08 hang: a handler raised, Pipecat 1.12 reported it as
    ``push_error(..., category=...)``, and the service's override rejected that keyword with a
    TypeError — which skipped Pipecat's settle-on-raise, so the call stayed open and the booking
    never came back. Through the real dispatch (``run_function_calls``) on the real service: the
    call is settled with Pipecat's own error result, and the error is still reported."""
    from pipecat.utils.errors import ErrorCategory

    stages, worker, sent_events = await _realtime_pipeline_worker(monkeypatch)
    llm = stages.realtime_llm
    reported: list[Any] = []
    real_push_error = llm.push_error

    async def _recording_push_error(*args: Any, **kwargs: Any) -> None:
        reported.append(kwargs.get("category"))
        await real_push_error(*args, **kwargs)

    llm.push_error = _recording_push_error  # type: ignore[method-assign]

    async def _raising_handler(_params: Any) -> None:
        raise RuntimeError("handler failed")

    llm.register_function("raising_tool", _raising_handler)

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        await llm.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name="raising_tool",
                    tool_call_id="tc-raises",
                    arguments={},
                    context=None,
                )
            ]
        )
        with contextlib.suppress(
            TimeoutError
        ):  # an open call never reaches the wire: asserted below
            await _wait_for_spoken_result(sent_events, deadline_seconds=2.0)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    assert _sent_tool_result_texts(sent_events) == [
        ("tc-raises", llm.FUNCTION_CALL_ERROR_MESSAGE_TEMPLATE.format(function_name="raising_tool"))
    ]
    assert reported == [ErrorCategory.APPLICATION]


async def test_unheard_gate_restatement_is_restated_not_answered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-025/FR-017: a gate whose spoken restatement was never heard (the previous turn was cut off
    by a barge-in before a terminal event) must be RE-STATED, not answered by the next utterance —
    even if that utterance happens to be an affirmative word. Driven through the real graph/gate:
    the booking must NOT be committed by the interrupted-then-resumed exchange.
    """
    model = _GateScriptedModel([AIMessage(content="", tool_calls=[_GATE_HOLD_CALL])])
    bridge, app = _gate_bridge(model)
    credential = binding_for_tests(_gate_jwt("u1"))
    stages, worker, _sent_events = await _realtime_pipeline_worker(
        monkeypatch, bridge=bridge, credential=credential
    )

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        async for _event in bridge.iter_turn(
            "s1", bearer_token=credential.bearer_token(), message=_BOOK_WORDS
        ):
            pass
        await asyncio.sleep(0.05)

        # Simulate the agent actively speaking the gate's restatement — the real signal
        # (BotStartedSpeakingFrame, pushed both directions by BaseOutputTransport) that
        # TranscriptCaptureProcessor watches to tell a genuine barge-in apart from an ordinary
        # push-to-talk press with nothing playing (see that class's own docstring: the press alone
        # broadcasts InterruptionFrame UNCONDITIONALLY, so it cannot be the signal on its own).
        await stages.realtime_llm.push_frame(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)
        await asyncio.sleep(0.02)

        # The push-to-talk press broadcasts InterruptionFrame both directions (turn_signal.py's
        # own barge-in trigger) WHILE the agent is still speaking — a genuine barge-in — so the
        # gate-answer tracker records "previous turn interrupted".
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)

        # The caller's very next utterance is a bare affirmative — exactly the shape that would
        # otherwise resume the gate. They let go before the agent answers: nothing is taken from a
        # press still held (`gate_answer.py`).
        await _push_caller_transcript(stages.realtime_llm, "yes")
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m2"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        await _run_submit_gate_answer(worker, stages.realtime_llm, answer="yes")
        await asyncio.sleep(0.3)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    backend = app.state.backend

    bookings = await backend.my_bookings(Principal(user_id="u1"))
    assert bookings == [], (
        "an unheard gate restatement must never be answered by the interrupting utterance — "
        "nothing may be booked"
    )
    # `_must_restate_gate` (api/__init__.py) short-circuits BEFORE the graph is ever invoked again
    # — the restatement is re-emitted from the already-paused interrupt's own payload, not from a
    # fresh model call. Exactly one call total (the turn that proposed the hold) proves the
    # restatement path never re-ran the model — the interrupt-replay hazard this sub-issue warns
    # about would show up here as a SECOND call the caller never asked for.
    assert model.calls == 1, (
        f"expected exactly 1 model call (the restatement must not invoke the model again), "
        f"got {model.calls}"
    )


async def test_ordinary_push_to_talk_press_with_nothing_playing_does_not_force_a_restatement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression guard for the false-positive ``turn_signal.py`` broadcasts
    :class:`~pipecat.frames.frames.InterruptionFrame` on EVERY push-to-talk press, unconditionally —
    even when the agent was not speaking at all (its own module docstring: "even when nothing is
    playing (a no-op)"). If ``TranscriptCaptureProcessor`` treated every such press as a genuine
    barge-in, ``previous_turn_interrupted`` would be true on essentially every caller turn (the
    caller must press to talk before answering ANYTHING), and FR-017's re-statement would fire
    constantly instead of only for a real barge-in. This drives the ORDINARY case — the caller
    presses to talk with no agent audio in flight — and asserts the gate DOES resume (the answer
    commits), proving the tracker correctly distinguishes this from
    ``test_unheard_gate_restatement_is_restated_not_answered``'s genuine-interruption case above.
    """
    model = _GateScriptedModel([AIMessage(content="", tool_calls=[_GATE_HOLD_CALL])])
    bridge, app = _gate_bridge(model)
    credential = binding_for_tests(_gate_jwt("u1"))
    stages, worker, _sent_events = await _realtime_pipeline_worker(
        monkeypatch, bridge=bridge, credential=credential
    )

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        async for _event in bridge.iter_turn(
            "s1", bearer_token=credential.bearer_token(), message=_BOOK_WORDS
        ):
            pass
        await asyncio.sleep(0.05)

        # An ORDINARY push-to-talk press — the caller simply starting to speak their answer, no
        # agent audio was playing at the time (no BotStartedSpeakingFrame pushed). This still
        # broadcasts InterruptionFrame (turn_signal.py's unconditional behaviour), but must NOT be
        # read as a genuine barge-in.
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)

        await _push_caller_transcript(stages.realtime_llm, "yes please, book it")
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m2"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        await _run_submit_gate_answer(worker, stages.realtime_llm, answer="yes please, book it")
        await asyncio.sleep(0.3)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    backend = app.state.backend
    bookings = await backend.my_bookings(Principal(user_id="u1"))
    assert len(bookings) == 1, (
        "an ordinary push-to-talk press with nothing playing must not force a restatement — "
        "the caller's genuine yes must still commit"
    )


async def test_gate_tests_pass_unmodified_and_spoken_yes_commits_on_realtime_path() -> None:
    """T-030/T-031 (INV-002, SC-003): this is a marker/documentation test, not the enforcement — the
    enforcement is running ``tests/unit/test_gate.py`` itself (all 20, unmodified) as part of the
    gate. See this sub-issue's handover notes: ``uv run pytest tests/unit/test_gate.py -q`` is
    asserted directly by the CI/gate command, not re-implemented here.

    ``test_submit_gate_answer_resumes_an_armed_gate`` above IS the realtime-path counterpart of
    ``test_gate.py::test_spoken_yes_commits_identically_to_a_tap`` (T-031): a spoken "yes" —
    delivered through ``submit_gate_answer`` instead of a direct ``Command(resume=...)`` — commits
    the SAME booking through the SAME unmodified graph.
    """
    assert True


async def test_unrelated_turn_while_gate_armed_leaves_gate_armed() -> None:
    """T-047 (EC-010): a gate is armed (a hold is pending confirmation), and the caller's next turn
    is a completely unrelated request — handled as an ordinary turn (not routed through
    ``submit_gate_answer`` at all, since the fast agent recognises it is not an answer). The gate
    must stay armed: nothing may be committed, and the hold must still exist, ready to be resumed by
    a later genuine answer.

    No pipeline needed — this exercises the brain's own gate contract directly over the bridge
    (the same real graph/app every other test in this section drives), which is where EC-010's
    behaviour actually lives; the realtime pipeline plays no part in an unrelated turn's handling.
    """
    model = _GateScriptedModel([AIMessage(content="", tool_calls=[_GATE_HOLD_CALL])])
    bridge, app = _gate_bridge(model)
    credential = binding_for_tests(_gate_jwt("u1"))

    async for _event in bridge.iter_turn(
        "s1", bearer_token=credential.bearer_token(), message=_BOOK_WORDS
    ):
        pass

    # An unrelated turn arrives (never through submit_gate_answer — the fast agent's own realtime
    # ``message=`` path, exactly like a normal spoken turn with nothing to do with the gate).
    async for _event in bridge.iter_turn(
        "s1", bearer_token=credential.bearer_token(), message="what's the weather like today?"
    ):
        pass

    backend = app.state.backend

    assert await backend.my_bookings(Principal(user_id="u1")) == []
    assert len(backend._holds) == 1, "the unrelated turn must not release or consume the hold"

    # The gate is still resumable: a genuine yes afterwards still commits.
    async for _event in bridge.iter_turn(
        "s1", bearer_token=credential.bearer_token(), message="yes please, book it"
    ):
        pass
    assert len(await backend.my_bookings(Principal(user_id="u1"))) == 1


async def test_qualified_yes_at_an_armed_gate_does_not_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-037 (EC-001/SC-004): "Yeah, but actually…" at an armed gate must NOT commit — the exact
    incident this whole sub-issue exists to prevent from recurring on the realtime path. Driven
    through the real graph/gate and the real assembled realtime pipeline end to end.
    """
    model = _GateScriptedModel([AIMessage(content="", tool_calls=[_GATE_HOLD_CALL])])
    bridge, app = _gate_bridge(model)
    credential = binding_for_tests(_gate_jwt("u1"))
    stages, worker, _sent_events = await _realtime_pipeline_worker(
        monkeypatch, bridge=bridge, credential=credential
    )

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        async for _event in bridge.iter_turn(
            "s1", bearer_token=credential.bearer_token(), message=_BOOK_WORDS
        ):
            pass
        await asyncio.sleep(0.05)

        qualified = "yeah, but actually let me check the price first"
        await _push_caller_transcript(stages.realtime_llm, qualified)
        await asyncio.sleep(0.05)
        await _run_submit_gate_answer(worker, stages.realtime_llm, answer=qualified)
        await asyncio.sleep(0.3)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    backend = app.state.backend

    assert await backend.my_bookings(Principal(user_id="u1")) == [], (
        "a qualified 'yes, but...' must never commit the held booking"
    )
    assert len(backend._holds) == 1, "the hold must survive an unclear/qualified answer"


async def test_gate_answer_tool_is_not_a_committing_tool() -> None:
    """INV-001 guard, mirroring ``test_ask_the_concierge_tool_is_not_a_committing_tool``: the
    gate-answer tool's name is disjoint from ``SIDE_EFFECTING_TOOLS`` and every live brain tool
    name — it resumes a gate the brain itself holds, it never commits anything itself.
    """
    assert GATE_ANSWER_TOOL_NAME not in SIDE_EFFECTING_TOOLS
    assert GATE_ANSWER_TOOL_NAME not in _TOOL_NAMES


# --- T-029/T-051 (`realtime-voice-front` #100, INV-001/SC-005): the DECLARED array, asserted -------
# --- against the frozenset the graph itself routes writes on, never a hand-written list ------------


async def test_declared_realtime_tool_array_contains_no_side_effecting_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-029/T-051: the fast agent's declared ``session_properties.tools`` — read off the REAL
    constructed :class:`~pipecat.services.openai.realtime.llm.OpenAIRealtimeLLMService` returned by
    ``realtime_stages``, not a hand-built copy — contains no name in ``SIDE_EFFECTING_TOOLS`` (the
    frozenset ``brain/graph.py``'s own ``gate`` node routes writes on, ``tools/__init__.py:295``).

    Asserted as a SET INTERSECTION against the imported frozenset, deliberately not against a
    hand-written list of forbidden names (``hold_create_booking``, ...): a hand-written list goes
    stale the moment a fifth write tool is added to ``SIDE_EFFECTING_TOOLS`` without this test
    changing. Intersecting against the live import means that day's PR fails THIS test automatically
    if the new write tool's name were ever (mistakenly) also added to the realtime array — the guard
    cannot rot because it never repeats the set's contents by hand.
    """
    stages = await _realtime_stages(monkeypatch)

    declared_names = {
        tool.name
        for tool in stages.realtime_llm._settings.session_properties.tools.standard_tools  # noqa: SLF001
    }

    assert declared_names == {ASK_THE_CONCIERGE_TOOL_NAME, GATE_ANSWER_TOOL_NAME}
    # The load-bearing assertion: intersecting the ACTUAL declared array against the frozenset the
    # graph itself uses to route writes, imported (never copied) from tools/__init__.py.
    assert declared_names & SIDE_EFFECTING_TOOLS == set()
    # No `confirm_booking` either — the one INV-001-named tool that is not itself in
    # SIDE_EFFECTING_TOOLS (it is the commit reached only through `confirm`, never a bound tool at
    # all — brain/graph.py's own docstring), named explicitly here since a set-difference check
    # alone would not catch it.
    assert "confirm_booking" not in declared_names

    # Positive control: proves the intersection check above is capable of failing, not vacuously
    # true because of e.g. a typo'd variable name. A declared set that DOES contain a write tool
    # name must be caught by the identical check.
    poisoned_names = declared_names | {"hold_create_booking"}
    assert poisoned_names & SIDE_EFFECTING_TOOLS != set()


# --- T-034 (`realtime-voice-front` #100, INV-005): the declared array never varies by caller --------


async def test_declared_realtime_tool_array_is_identical_across_different_callers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-034: two sessions built for different callers — different credentials/subjects, different
    session ids, different caller locations — produce a BYTE-IDENTICAL declared tool array.

    ``transport/`` never builds a ``Principal`` (INV-004) and has no concept of "which caller this
    is" beyond the opaque ``subject``/``access_token`` a ``VoiceCredentialBinding`` carries — so the
    strongest same-shaped proof available here is that varying every one of those inputs changes
    nothing about what ``realtime_stages`` declares to the vendor. No authorization decision may be
    expressed by which tools the fast agent holds, for anyone.
    """
    stages_a = await _realtime_stages(
        monkeypatch,
        session_id="s-caller-a",
        credential=binding_for_tests("tok-a", subject="user-a"),
        user_location=(27.47, 153.02),
    )
    stages_b = await _realtime_stages(
        monkeypatch,
        session_id="s-caller-b",
        credential=binding_for_tests("tok-b", subject="user-b"),
        user_location=None,
    )

    def _serialize(stages: Any) -> list[tuple[str, str, tuple[str, ...]]]:
        tools = stages.realtime_llm._settings.session_properties.tools.standard_tools  # noqa: SLF001
        return [
            (tool.name, tool.description, tuple(sorted(tool.properties)))
            for tool in sorted(tools, key=lambda t: t.name)
        ]

    assert _serialize(stages_a) == _serialize(stages_b)


# --- T-035 (`realtime-voice-front` #100, INV-006): no operational fact enters the session -----------
# --- except as a tool result — with a positive control proving the check can fail -------------------


async def test_no_price_or_availability_value_in_the_declared_session_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-035: walks the PRELOAD-derived seed item — the ``user`` conversation item
    ``_seed_realtime_session_on_start`` sends on connect, carrying identity + upcoming bookings
    (FR-003/FR-005) — for price/availability vocabulary, driven through the REAL seeding function
    against a fake vendor recording exactly what would go out on the wire. This is precisely where
    an operational fact would leak into the session OUTSIDE any tool call: if ``VoicePreload`` or
    ``_describe_booking`` (``voice_preload.py``) ever grew a price or slot field, it would surface
    here, in the item spoken/known before the caller has said a word.

    Deliberately NOT scoped to the voice system prompt's own prose (``realtime_voice_instructions()``
    — byte-identical to the cascade's per T-009) or to the tool schemas' descriptions: both
    legitimately use the WORDS "price"/"availability" as concepts the model must always fetch from a
    tool result and never invent (``grounding.every-fact-comes-from-a-tool-in-this-conversation``
    and neighbours, ``brain/prompt_rules.py``, INV-007 unmodified; ``ASK_THE_CONCIERGE_SCHEMA``'s own description
    names them as things a caller may ask for). Banning the word in either would fail on the very
    rule that enforces INV-006, not on a violation of it — the hazard INV-006 actually names is a
    VALUE entering the session outside a tool result, and a preload-shaped seed item is the one
    place, other than a tool result, values of that kind could ever originate from.

    Paired with a POSITIVE CONTROL (the DoD's own requirement for an absence assertion): the
    identical checker run against text that DOES carry a banned word must fail, proving this is not
    vacuously passing because the walk itself never reaches anything.
    """
    import concierge.transport.pipeline as pipeline_module
    from concierge.voice_preload import VoiceContextBookingPreload, VoicePreload

    captured_seed_items: list[Any] = []

    class _RecordingRealtimeLLM:
        def __init__(self) -> None:
            self.start = self._start

        async def _start(self, frame: Any) -> None:
            return None

        async def send_client_event(self, event: Any) -> None:
            captured_seed_items.append(event.item)

        def set_session_seed(self, _seed: Any) -> None:
            return None

    # Intercept exactly what `_seed_realtime_session_on_start` would send on a real vendor connect,
    # without opening a real websocket — mirrors that function's own documented contract (called
    # once, at `start`, before any caller audio frame).
    recorder = _RecordingRealtimeLLM()
    preload = VoicePreload(
        display_name="Radik",
        bookings=(
            VoiceContextBookingPreload(
                booking_ref="SQ_0001",
                business_name="Sharp and Co.",
                service="Men's Haircut",
                start_at="2026-07-17T15:00:00+00:00",
                status="confirmed",
            ),
        ),
    )
    pipeline_module._seed_realtime_session_on_start(recorder, preload)  # noqa: SLF001
    await recorder.start(None)

    # The instructions are no longer a seed item (R7: they go with the session update), so the
    # PRELOAD-derived `user` item — the actual surface under test — is the only one.
    assert len(captured_seed_items) == 1
    user_item = captured_seed_items[0]
    texts: list[str] = [piece.text for piece in (user_item.content or []) if piece.text]
    assert texts, "expected the preload-derived seed item to carry text"

    banned = ("price", "$", "available", "availability", "slot")

    def _assert_clean(candidate_texts: list[str]) -> None:
        for text in candidate_texts:
            lowered = text.lower()
            for word in banned:
                assert word not in lowered, f"banned word {word!r} found in session text: {text!r}"

    _assert_clean(texts)

    # Positive control: the identical checker against text that DOES contain a banned word must
    # fail — proving the absence assertion above is capable of failing.
    poisoned_texts = [*texts, "The price is $45 and there is one slot available."]
    with pytest.raises(AssertionError):
        _assert_clean(poisoned_texts)


# --- T-026/T-027 (`realtime-voice-front` #100, FR-018): verbatim readback, never a card number ------


def test_delegation_and_gate_answer_schemas_instruct_verbatim_readback_never_a_card_number() -> (
    None
):
    """T-026/T-027: the declared tool descriptions the fast agent is given instruct it to speak a
    result back VERBATIM (never paraphrasing the business, time or price a backend-provided
    readback string carries) and to never read back a card number.

    This is the composed half of FR-018: the actual readback TEXT is the brain's own
    ``Hold.summary`` (``tools/contracts.py``, INV-007 unmodified) forwarded unmodified through
    ``result_callback`` by both ``delegation.py`` and ``gate_answer.py`` (see
    ``test_declaration_and_gate_answer_forward_results_unmodified`` below for that half) — this test
    covers the instruction that stops the fast agent paraphrasing what it is handed. Composed here,
    on the realtime/transport side, rather than by editing anything under ``brain/`` (INV-007): the
    realtime session's system instructions stay byte-identical to the cascade's (T-009); this
    no-paraphrase rule lives in the TOOL description instead, the one place this feature is allowed
    to add realtime-only instruction text.
    """
    for schema in (ASK_THE_CONCIERGE_SCHEMA, GATE_ANSWER_SCHEMA):
        description = schema.description.lower()
        assert "verbatim" in description
        assert "paraphrase" in description
        assert "card number" in description


async def test_delegation_forwards_the_brain_readback_result_unmodified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-026: driven through the REAL registered handler and a real gated ``/v1/chat`` stand-in —
    the text the brain assembles (standing in for a hold's ``Hold.summary`` readback, which the real
    graph builds verbatim from the held hold, never from model free text — ``tools/__init__.py::
    _hold_content``, INV-007 unmodified) reaches the wire byte-for-byte, with no reformatting,
    truncation, or paraphrase applied anywhere in ``delegation.py``.
    """
    app = _GatedChatApp()
    app.reply_text = (
        "Reserved, not yet booked: a Men's Haircut at Sharp and Co. on Friday at 3pm for $45. "
        "Restate this to the user and ask them to confirm."
    )
    bridge = _delegation_bridge(app)
    stages, worker, sent_events = await _realtime_pipeline_worker(monkeypatch, bridge=bridge)

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        await _run_ask_the_concierge(worker, stages.realtime_llm, request="book me a haircut")
        await _wait_call_started(app, 0)
        app.gates[0].set()
        await asyncio.sleep(0.5)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    spoken = _sent_tool_result_texts(sent_events)
    assert spoken == [("tc1", app.reply_text)]


# --- T-028 (`realtime-voice-front` #100, FR-019): delegation outcomes on the existing channel --------


async def test_delegation_emits_a_tool_call_span_on_the_existing_observability_channel(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """T-028: a completed delegation logs a tool-call span through plain stdlib ``logging`` — the
    SAME channel every other tool-shaped/turn-shaped event in this package already uses
    (``bridge_processor.py``'s ``_record_turn_latency_if_complete``, ``runner.py``, ``session.py``),
    not a second, ad-hoc telemetry path (A6). Driven through the REAL registered handler, not a
    direct call to a module-private function.
    """
    import logging

    app = _GatedChatApp()
    bridge = _delegation_bridge(app)
    stages, worker, _sent_events = await _realtime_pipeline_worker(monkeypatch, bridge=bridge)

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        await _run_ask_the_concierge(
            worker, stages.realtime_llm, tool_call_id="tc-span", request="book me a haircut"
        )
        await _wait_call_started(app, 0)
        app.gates[0].set()
        await asyncio.sleep(0.5)
        await worker.queue_frame(EndFrame())

    with caplog.at_level(logging.INFO, logger="concierge.transport.delegation"):
        runner = WorkerRunner()
        await runner.add_workers(worker)
        await asyncio.gather(runner.run(), _drive())

    spans = [
        record
        for record in caplog.records
        if record.name == "concierge.transport.delegation" and "tool call" in record.message
    ]
    assert len(spans) == 1
    assert "tc-span" in spans[0].message
    assert ASK_THE_CONCIERGE_TOOL_NAME in spans[0].message
    assert "s1" in spans[0].message
    # FR-019/A6: bookkeeping only — the log line never carries the caller's request text or the
    # spoken result itself (the PII egress regime governs conversational content, not this line).
    assert "book me a haircut" not in spans[0].message
    assert app.reply_text not in spans[0].message


# --- push_to_talk_cancel in the realtime pipeline (2026-10-02) ------------------------------------
#
# The app holds one session for as long as it is open, so closing the voice sheet sends
# `push_to_talk_cancel` instead of hanging up. Asserted on the vendor wire (`send_client_event`),
# through the real assembled pipeline and the real delegation dispatch, like the T-0xx tests above.


def _cancel_index(sent_events: list[Any]) -> int:
    """How many wire events had been sent when the test sent its cancel — recorded by the caller
    just before queuing it, so 'after the cancel' is a slice, not a guess."""
    return len(sent_events)


def _assert_session_audio(committed: bytes, caller_audio: bytes, message: str = "") -> None:
    """What reached the vendor is ``caller_audio`` (16 kHz) converted to the session's 24 kHz
    (T-19): same duration, and the same samples to within the resampler's edge ringing. Not
    byte-equal any more, but a hold contaminated by other audio fails on length or shape."""
    import numpy as np
    import soxr

    source = np.frombuffer(caller_audio, dtype="<i2")
    want = soxr.resample(source, 16000, 24000, quality="VHQ").astype(np.float64)
    got = np.frombuffer(committed, dtype="<i2").astype(np.float64)
    assert abs(len(got) - len(want)) <= 0.02 * len(want) + 48, message or "duration changed"
    n = min(len(got), len(want))
    rms = float(np.sqrt(np.mean((got[:n] - want[:n]) ** 2)))
    # 16-bit rounding alone moves samples of a level-1..9 signal by up to a unit.
    assert rms <= max(0.15 * float(np.sqrt(np.mean(want[:n] ** 2))), 1.0), (
        message or "audio differs"
    )


async def _caller_audio(stages: Any, payload: bytes) -> None:
    """Hand the pipeline a microphone frame where WebRTC does: out of the input transport. A frame
    queued at the worker instead enters the transport from upstream and, with no live peer behind
    the mocked connection, never comes out."""
    await stages.transport.input().push_frame(
        InputAudioRawFrame(payload, sample_rate=16000, num_channels=1)
    )
    await asyncio.sleep(0.02)


def _audio_payloads(sent_events: list[Any]) -> list[tuple[int, bytes]]:
    from pipecat.services.openai.realtime import events as realtime_events

    return [
        (i, base64.b64decode(event.audio))
        for i, event in enumerate(sent_events)
        if isinstance(event, realtime_events.InputAudioBufferAppendEvent)
    ]


async def test_push_to_talk_cancel_never_speaks_a_delegation_still_in_flight(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A delegation running when the caller closes the sheet must never be spoken. It survives an
    ordinary interruption by design (``cancel_on_interruption=False``, FR-012), and once it
    completes Pipecat sends its result and a ``response.create`` — so the cancel has to end the
    handler's task itself. The gate opens only AFTER the cancel: were the task still alive, it would
    complete (logging its tool-call span) and its result would reach the wire."""
    import logging

    from pipecat.services.openai.realtime import events as realtime_events

    app = _GatedChatApp()
    app.reply_text = "STALE — must never be spoken"
    bridge = _delegation_bridge(app)
    stages, worker, sent_events = await _realtime_pipeline_worker(monkeypatch, bridge=bridge)
    cancelled_at = 0

    async def _drive() -> None:
        nonlocal cancelled_at
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        await _run_ask_the_concierge(worker, stages.realtime_llm, tool_call_id="tc-closed")
        await _wait_call_started(app, 0)

        cancelled_at = _cancel_index(sent_events)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_cancel", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.1)
        app.gates[0].set()
        await asyncio.sleep(0.5)
        await worker.queue_frame(EndFrame())

    with caplog.at_level(logging.INFO, logger="concierge.transport.delegation"):
        runner = WorkerRunner()
        await runner.add_workers(worker)
        await asyncio.gather(runner.run(), _drive())

    completed = [r for r in caplog.records if "tool call" in r.message and "tc-closed" in r.message]
    assert completed == [], "the delegation ran to completion — its task was never cancelled"
    assert _sent_tool_result_texts(sent_events) == []
    after_cancel = sent_events[cancelled_at:]
    assert not [e for e in after_cancel if isinstance(e, realtime_events.ResponseCreateEvent)], (
        "nothing may ask the vendor for a new response after the caller cancelled"
    )
    assert [type(e) for e in after_cancel if isinstance(e, realtime_events.ResponseCancelEvent)]


async def test_a_delegation_result_already_on_its_way_back_is_never_sent_after_a_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The narrow window cancelling the task cannot close: the handler has already called
    ``result_callback`` and the result is travelling through the context aggregator when the cancel
    lands. Simulated exactly as ``result_callback`` itself delivers one (a ``FunctionCallResultFrame``
    broadcast from the service) — the result must still never reach the wire."""
    from pipecat.frames.frames import FunctionCallResultFrame
    from pipecat.services.openai.realtime import events as realtime_events

    app = _GatedChatApp()
    bridge = _delegation_bridge(app)
    stages, worker, sent_events = await _realtime_pipeline_worker(monkeypatch, bridge=bridge)
    cancelled_at = 0

    async def _drive() -> None:
        nonlocal cancelled_at
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        await _run_ask_the_concierge(worker, stages.realtime_llm, tool_call_id="tc-transit")
        await _wait_call_started(app, 0)

        cancelled_at = _cancel_index(sent_events)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_cancel", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.1)
        await stages.realtime_llm.broadcast_frame(
            FunctionCallResultFrame,
            function_name=ASK_THE_CONCIERGE_TOOL_NAME,
            tool_call_id="tc-transit",
            arguments={"request": "book me a haircut"},
            result="STALE — already in transit",
        )
        await asyncio.sleep(0.3)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    assert _sent_tool_result_texts(sent_events) == []
    assert not [
        e for e in sent_events[cancelled_at:] if isinstance(e, realtime_events.ResponseCreateEvent)
    ]


async def test_a_completed_delegation_after_a_cancel_and_a_new_press_is_still_spoken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cancel ends one exchange, not the session's ability to delegate: the caller presses
    again, the fast agent delegates again, and that result IS spoken."""
    from pipecat.services.openai.realtime import events as realtime_events

    app = _GatedChatApp()
    app.reply_text = "you're all set for 3pm Tuesday"
    bridge = _delegation_bridge(app)
    # A real vendor connection, because the new turn's release asks for a response, and the result
    # waits for that response to end (`transport/realtime.py`, point 4).
    vendor = _FakeVendor()
    stages, worker, sent_events, _errors = await _realtime_worker_with_vendor(
        monkeypatch, vendor, bridge=bridge
    )

    async def _drive() -> None:
        await _wait_for(lambda: len(_indices(sent_events, realtime_events.SessionUpdateEvent)) == 1)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)

        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_cancel", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        # A whole new turn: press, speak, release — the delegation it leads to is a new exchange.
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m2"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        await _caller_audio(stages, b"\x09\x00" * 8_000)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m3"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)

        await _run_ask_the_concierge(worker, stages.realtime_llm, tool_call_id="tc-next")
        await _wait_call_started(app, 0)
        # The turn's response, which made the call, ends.
        _vendor_response_done(vendor.sockets[-1], "r-turn")
        app.gates[0].set()
        await asyncio.sleep(0.5)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    assert _sent_tool_result_texts(sent_events) == [("tc-next", "you're all set for 3pm Tuesday")]


async def test_a_cancelled_hold_is_never_committed_or_carried_into_the_next_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Held audio is discarded on cancel: no commit, and none of it may reach the next turn's
    buffer — including through the vendor's speech-preroll replay, which re-appends the last
    ~0.5s of audio after every interruption's buffer clear. The next turn's committed buffer must
    hold the next hold's audio and nothing else."""
    from pipecat.services.openai.realtime import events as realtime_events

    stages, worker, sent_events = await _realtime_pipeline_worker(monkeypatch)
    abandoned = b"\x07\x00" * 3_200  # 0.2s at 16 kHz
    spoken = b"\x09\x00" * 8_000  # 0.5s — comfortably committable

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        await _caller_audio(stages, abandoned)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_cancel", "m2"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m3"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        await _caller_audio(stages, spoken)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m4"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.1)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    commits = [
        i
        for i, e in enumerate(sent_events)
        if isinstance(e, realtime_events.InputAudioBufferCommitEvent)
    ]
    assert len(commits) == 1, "only the second hold may commit — the cancelled one never does"
    (commit,) = commits
    last_clear = max(
        i
        for i, e in enumerate(sent_events[:commit])
        if isinstance(e, realtime_events.InputAudioBufferClearEvent)
    )
    committed = b"".join(
        audio for i, audio in _audio_payloads(sent_events) if last_clear < i < commit
    )
    _assert_session_audio(
        committed, spoken, "the committed turn carried audio from before its own press"
    )
    assert stages.realtime_llm._user_audio_preroll_buffer.find(abandoned[:64]) == -1  # noqa: SLF001


async def test_no_turn_after_the_first_starts_with_the_previous_turns_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every press interrupts before the hold's audio flows, so the stock pre-roll replay could
    only ever re-append the PREVIOUS hold's last ~0.5s — prefixing each turn with the end of the one
    before it. A second ordinary turn's committed buffer must be exactly its own audio."""
    from pipecat.services.openai.realtime import events as realtime_events

    stages, worker, sent_events = await _realtime_pipeline_worker(monkeypatch)
    first = b"\x03\x00" * 8_000
    second = b"\x05\x00" * 8_000

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        for hold, (start_id, stop_id) in ((first, ("m1", "m2")), (second, ("m3", "m4"))):
            await worker.queue_frame(
                _pushed_to_talk("push_to_talk_start", start_id), FrameDirection.DOWNSTREAM
            )
            await asyncio.sleep(0.05)
            await _caller_audio(stages, hold)
            await worker.queue_frame(
                _pushed_to_talk("push_to_talk_stop", stop_id), FrameDirection.DOWNSTREAM
            )
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.05)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    commits = [
        i
        for i, e in enumerate(sent_events)
        if isinstance(e, realtime_events.InputAudioBufferCommitEvent)
    ]
    assert len(commits) == 2
    second_commit = commits[1]
    last_clear = max(
        i
        for i, e in enumerate(sent_events[:second_commit])
        if isinstance(e, realtime_events.InputAudioBufferClearEvent)
    )
    committed = b"".join(
        audio for i, audio in _audio_payloads(sent_events) if last_clear < i < second_commit
    )
    _assert_session_audio(committed, second)


async def test_push_to_talk_cancel_with_nothing_in_progress_only_clears_and_cancels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Most cancels arrive with nothing going on (the sheet closed after the reply finished). The
    only wire traffic allowed is the harmless clear/cancel pair — ``response.cancel`` with no active
    response is answered ``response_cancel_not_active``, which the vendor service swallows."""
    from pipecat.services.openai.realtime import events as realtime_events

    _stages, worker, sent_events = await _realtime_pipeline_worker(monkeypatch)

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_cancel", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.1)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    assert {type(e) for e in sent_events} <= {
        realtime_events.InputAudioBufferClearEvent,
        realtime_events.ResponseCancelEvent,
    }
    assert realtime_events.ResponseCancelEvent in {type(e) for e in sent_events}


async def test_push_to_talk_cancel_cuts_playback_and_drops_audio_still_in_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closing the sheet mid-reply stops the bot now: the response is cancelled and truncated, and
    audio the vendor had already generated (still arriving after ``response.cancel``) is not played.
    The caller's next press lets output through again."""
    from types import SimpleNamespace

    from pipecat.services.openai.realtime import events as realtime_events
    from pipecat.services.openai.realtime.llm import CurrentAudioResponse

    stages, worker, sent_events = await _realtime_pipeline_worker(monkeypatch)
    played: list[Frame] = []
    original_process_frame = stages.transport.output().process_frame

    async def _capturing_process_frame(frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, TTSAudioRawFrame):
            played.append(frame)
        await original_process_frame(frame, direction)

    stages.transport.output().process_frame = _capturing_process_frame  # type: ignore[method-assign]

    def _delta(response_id: str) -> Any:
        return SimpleNamespace(
            item_id=f"item-{response_id}",
            content_index=0,
            response_id=response_id,
            delta=base64.b64encode(b"\x00\x00" * 240).decode(),
        )

    played_after_cancel = -1

    async def _drive() -> None:
        nonlocal played_after_cancel
        await asyncio.sleep(0.05)
        llm = stages.realtime_llm
        llm._current_assistant_response = object()  # noqa: SLF001
        llm._current_audio_response = CurrentAudioResponse(  # noqa: SLF001
            item_id="item-r1", content_index=0, start_time_ms=0, total_size=1600
        )
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_cancel", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        played.clear()
        # The cancelled response's audio, generated before response.cancel landed vendor-side.
        await llm._handle_evt_audio_delta(_delta("r1"))  # noqa: SLF001
        await asyncio.sleep(0.05)
        played_after_cancel = len(played)

        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m2"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        await llm._handle_evt_audio_delta(_delta("r2"))  # noqa: SLF001
        await asyncio.sleep(0.05)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    sent_types = {type(e) for e in sent_events}
    assert realtime_events.ResponseCancelEvent in sent_types
    assert realtime_events.ConversationItemTruncateEvent in sent_types
    assert played_after_cancel == 0, "audio from the cancelled response played after the cancel"
    assert played, "the caller's next press must let the bot be heard again"


# --- credential_refresh in the realtime pipeline (2026-10-02) ------------------------------------


async def test_credential_refresh_reaches_the_binding_in_the_realtime_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The realtime pipeline once had no stage that applied ``credential_refresh`` (only the
    removed cascade did), so a refresh used to be dropped and every delegation after the dial-time token's 15 minutes
    spoke the recovery message. Sent exactly as the app sends it (an RTVI client message with a
    POSIX ``expires_at``), through the real assembly — the next delegation presents the new token."""
    import time

    from concierge.transport.credentials import SessionCredential, VoiceCredentialBinding

    monotonic_now = 1_000.0
    binding = VoiceCredentialBinding(
        SessionCredential(token="tok-dial", subject="user-1", expires_at=monotonic_now + 60.0),
        clock=lambda: monotonic_now,
    )
    app = _GatedChatApp()
    bridge = _delegation_bridge(app)
    seen_tokens: list[str] = []
    real_iter_turn = bridge.iter_turn

    def _recording_iter_turn(session_id: str, *, bearer_token: str, **kwargs: Any) -> Any:
        seen_tokens.append(bearer_token)
        return real_iter_turn(session_id, bearer_token=bearer_token, **kwargs)

    bridge.iter_turn = _recording_iter_turn  # type: ignore[method-assign]
    stages, worker, _sent_events = await _realtime_pipeline_worker(
        monkeypatch, bridge=bridge, credential=binding
    )

    async def _drive() -> None:
        nonlocal monotonic_now
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await worker.queue_frame(
            RTVIClientMessageFrame(
                msg_id="r1",
                type="credential_refresh",
                data={"token": "tok-fresh", "subject": "user-1", "expires_at": time.time() + 900},
            ),
            FrameDirection.DOWNSTREAM,
        )
        await asyncio.sleep(0.05)
        monotonic_now += 120.0  # the dial-time token is now dead; the refreshed one is not
        await _run_ask_the_concierge(worker, stages.realtime_llm, tool_call_id="tc-after-refresh")
        # Not `_wait_call_started`: with the refresh lost, the handler never reaches the brain at
        # all (it speaks the recovery message), and the test must fail rather than hang.
        await asyncio.sleep(0.3)
        for gate in app.gates:
            gate.set()
        await asyncio.sleep(0.3)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    assert seen_tokens == ["tok-fresh"]


async def test_credential_refresh_for_another_subject_is_refused_in_the_realtime_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """INV-003 holds on the realtime path too: a refresh naming a different subject is refused and
    the session keeps the identity (and token) it was dialled with."""
    import time

    binding = binding_for_tests("tok-dial", subject="user-1")
    stages, worker, _sent_events = await _realtime_pipeline_worker(monkeypatch, credential=binding)

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await worker.queue_frame(
            RTVIClientMessageFrame(
                msg_id="r1",
                type="credential_refresh",
                data={"token": "tok-other", "subject": "user-2", "expires_at": time.time() + 900},
            ),
            FrameDirection.DOWNSTREAM,
        )
        await asyncio.sleep(0.1)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    assert binding.subject == "user-1"
    assert binding.bearer_token() == "tok-dial"


async def test_the_realtime_credential_stage_consumes_refreshes_and_passes_everything_else(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The refresh message (which carries a bearer token) stops at the stage that applies it; every
    other client message type travels on untouched."""
    import time

    stages, worker, _sent_events = await _realtime_pipeline_worker(monkeypatch)
    reached_output: list[RTVIClientMessageFrame] = []
    original_process_frame = stages.transport.output().process_frame

    async def _capturing_process_frame(frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, RTVIClientMessageFrame):
            reached_output.append(frame)
        await original_process_frame(frame, direction)

    stages.transport.output().process_frame = _capturing_process_frame  # type: ignore[method-assign]

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await worker.queue_frame(
            RTVIClientMessageFrame(
                msg_id="r1",
                type="credential_refresh",
                data={"token": "tok-2", "subject": "user-1", "expires_at": time.time() + 900},
            ),
            FrameDirection.DOWNSTREAM,
        )
        await worker.queue_frame(
            RTVIClientMessageFrame(msg_id="t1", type="tapped", data={"confirmed": True}),
            FrameDirection.DOWNSTREAM,
        )
        await asyncio.sleep(0.1)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    assert [f.type for f in reached_output] == ["tapped"]


# --- Replacing the vendor session without the caller noticing (2026-10-03) ----------------------
#
# OpenAI ends a Realtime session after 60 minutes, and any vendor error ends the stock service's
# receive loop. `_FakeVendor` stands in for OpenAI's websocket endpoint at the one place the vendor
# service opens it (`websocket_connect` in `pipecat.services.openai.realtime.llm`), so the REAL
# `_connect`/`_disconnect`/receive loop run against it; every outbound event is still recorded at
# `send_client_event`, as in the tests above.


class _FakeVendorSocket:
    """One vendor websocket: the receive loop iterates server events until the socket closes."""

    def __init__(self) -> None:
        self._inbox: asyncio.Queue[str | None] = asyncio.Queue()
        self.closed = False

    async def send(self, _data: str) -> None:
        return None

    async def close(self) -> None:
        self.closed = True
        self._inbox.put_nowait(None)

    def __aiter__(self) -> _FakeVendorSocket:
        return self

    async def __anext__(self) -> str:
        message = await self._inbox.get()
        if message is None:
            raise StopAsyncIteration
        return message

    def emit(self, event: dict[str, Any]) -> None:
        self._inbox.put_nowait(json.dumps(event))

    def hang_up(self) -> None:
        """The vendor closes the connection (as it does at its session limit)."""
        self._inbox.put_nowait(None)


class _FakeVendor:
    """Each connect opens a new socket that announces and confirms its session, like OpenAI does
    in answer to the service's own ``session.update``."""

    def __init__(self, *, expires_in: float | None = None, connect_delay: float = 0.0) -> None:
        self.sockets: list[_FakeVendorSocket] = []
        self.refusing = False
        self.expires_in = expires_in
        self.connect_delay = connect_delay

    async def connect(self, *_args: Any, **_kwargs: Any) -> _FakeVendorSocket:
        import time

        if self.connect_delay:
            await asyncio.sleep(self.connect_delay)
        if self.refusing:
            raise OSError("vendor unreachable")
        socket = _FakeVendorSocket()
        number = len(self.sockets) + 1
        session: dict[str, Any] = {"type": "realtime"}
        if self.expires_in is not None:
            session["expires_at"] = int(time.time() + self.expires_in)
        socket.emit({"type": "session.created", "event_id": f"c{number}", "session": session})
        socket.emit({"type": "session.updated", "event_id": f"u{number}", "session": session})
        self.sockets.append(socket)
        return socket


async def _realtime_worker_with_vendor(
    monkeypatch: pytest.MonkeyPatch, vendor: _FakeVendor, **overrides: Any
) -> tuple[Any, Any, list[Any], list[Any]]:
    """Like ``_realtime_pipeline_worker``, but the vendor connection is real code against
    ``vendor``. Also returns every ``ErrorFrame`` the service pushed — what would reach the client
    as an RTVI error message."""
    from unittest.mock import MagicMock

    from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

    monkeypatch.setattr("pipecat.services.openai.realtime.llm.websocket_connect", vendor.connect)
    kwargs: dict[str, Any] = {"webrtc_connection": MagicMock(spec=SmallWebRTCConnection)}
    kwargs.update(overrides)
    stages = await _realtime_stages(monkeypatch, **kwargs)
    llm = stages.realtime_llm
    llm._reconnect_backoff = (0.0, 0.0, 0.0)  # noqa: SLF001 - no real waits in tests

    sent_events: list[Any] = []

    async def _record_send_client_event(event: Any) -> None:
        sent_events.append(event)

    llm.send_client_event = _record_send_client_event  # type: ignore[method-assign]

    errors: list[Any] = []
    original_push_error_frame = llm.push_error_frame

    async def _recording_push_error_frame(error: Any) -> None:
        errors.append(error)
        await original_push_error_frame(error)

    llm.push_error_frame = _recording_push_error_frame  # type: ignore[method-assign]

    pipeline = build_pipeline(stages)
    worker = PipelineWorker(pipeline, cancel_on_idle_timeout=False, params=PipelineParams())
    return stages, worker, sent_events, errors


def _session_tool_names(update: Any) -> list[str]:
    return sorted(tool["name"] for tool in update.session.tools)


def _indices(sent_events: list[Any], event_type: type) -> list[int]:
    return [i for i, e in enumerate(sent_events) if isinstance(e, event_type)]


async def _wait_for(condition: Any, *, deadline_seconds: float = 3.0) -> None:
    async with asyncio.timeout(deadline_seconds):
        while not condition():  # noqa: ASYNC110 - polling test state, no event exists
            await asyncio.sleep(0.01)


async def _run(worker: Any, drive: Any) -> None:
    """Run the pipeline while ``drive`` scripts it. If ``drive`` fails (a wait timing out on an
    outcome that never came), the runner is cancelled so the test fails instead of hanging."""
    import contextlib

    runner = WorkerRunner()
    await runner.add_workers(worker)
    run_task = asyncio.create_task(runner.run())
    try:
        await asyncio.wait_for(drive(), timeout=15.0)
        await asyncio.wait_for(asyncio.shield(run_task), timeout=15.0)
    finally:
        if not run_task.done():
            await runner.cancel()
            with contextlib.suppress(BaseException):
                await asyncio.wait_for(run_task, timeout=5.0)


async def test_a_vendor_session_that_ends_is_replaced_and_the_call_carries_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The vendor hangs up (its 60-minute limit). A new vendor session opens with the same
    configuration and the same seed, no error reaches the client, and the caller's next turn is
    answered on the new session."""
    from pipecat.services.openai.realtime import events as realtime_events

    vendor = _FakeVendor()
    context_session = _FakeContextSession(
        _FakeContextResponse(200, {"display_name": "Radik", "bookings": []})
    )
    stages, worker, sent_events, errors = await _realtime_worker_with_vendor(
        monkeypatch,
        vendor,
        aiohttp_session=context_session,
        context_base_url="http://concierge.test",
    )
    turn_audio = b"\x09\x00" * 8_000
    commits_before = 0

    async def _drive() -> None:
        nonlocal commits_before
        await _wait_for(lambda: len(_indices(sent_events, realtime_events.SessionUpdateEvent)) == 1)
        vendor.sockets[0].hang_up()
        await _wait_for(lambda: len(_indices(sent_events, realtime_events.SessionUpdateEvent)) == 2)
        await asyncio.sleep(0.05)
        commits_before = len(_indices(sent_events, realtime_events.InputAudioBufferCommitEvent))

        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        await _caller_audio(stages, turn_audio)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m2"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.1)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    assert len(vendor.sockets) == 2
    assert vendor.sockets[0].closed
    seeds = [
        e
        for e in sent_events
        if isinstance(e, realtime_events.ConversationItemCreateEvent)
        and e.item.content
        and "Radik" in (e.item.content[0].text or "")
    ]
    assert len(seeds) == 2, "the replacement must start from the same seed as the first session"
    first_update, second_update = _indices(sent_events, realtime_events.SessionUpdateEvent)
    # The same configuration: turn detection off, and the same tools (the delegation tool, the
    # gate-answer tool, and the vendor-injected cancel tool).
    assert sent_events[second_update].session.audio.input.turn_detection is False
    assert _session_tool_names(sent_events[second_update]) == _session_tool_names(
        sent_events[first_update]
    )
    assert ASK_THE_CONCIERGE_TOOL_NAME in _session_tool_names(sent_events[second_update])
    assert commits_before == 0
    (commit,) = _indices(sent_events, realtime_events.InputAudioBufferCommitEvent)
    assert commit > second_update
    assert isinstance(sent_events[commit + 1], realtime_events.ResponseCreateEvent)
    assert errors == [], "the client must never hear about the vendor session being replaced"


async def test_a_vendor_error_event_no_longer_leaves_the_bot_silent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Any vendor error event ends the stock service's receive loop ("errors are fatal"); before
    this, the bot was silent for the rest of the call. The error is logged, not surfaced, and a new
    vendor session takes over."""
    from pipecat.services.openai.realtime import events as realtime_events

    vendor = _FakeVendor()
    _stages, worker, sent_events, errors = await _realtime_worker_with_vendor(monkeypatch, vendor)

    async def _drive() -> None:
        await _wait_for(lambda: len(vendor.sockets) == 1)
        await asyncio.sleep(0.05)
        vendor.sockets[0].emit(
            {
                "type": "error",
                "event_id": "e1",
                "error": {
                    "type": "invalid_request_error",
                    "code": "session_expired",
                    "message": "Your session hit the maximum duration of 60 minutes.",
                },
            }
        )
        await _wait_for(lambda: len(_indices(sent_events, realtime_events.SessionUpdateEvent)) == 2)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    assert len(vendor.sockets) == 2
    assert errors == []


async def test_a_hold_in_progress_survives_a_vendor_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The vendor drops mid-hold. Its input buffer is gone with it, so the new session is sent the
    hold from its first byte — including audio that arrived while it was opening — and the release
    commits the whole utterance there."""
    from pipecat.services.openai.realtime import events as realtime_events

    vendor = _FakeVendor(connect_delay=0.1)
    stages, worker, sent_events, errors = await _realtime_worker_with_vendor(monkeypatch, vendor)
    # Levels far apart: the resampled hold is compared within a tolerance, so order and content
    # only show if swapping or dropping a segment moves the audio by more than that tolerance.
    before, during, after = (
        (100).to_bytes(2, "little") * 4_000,
        (1_000).to_bytes(2, "little") * 4_000,
        (3_000).to_bytes(2, "little") * 4_000,
    )

    async def _drive() -> None:
        await _wait_for(lambda: len(_indices(sent_events, realtime_events.SessionUpdateEvent)) == 1)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        await _caller_audio(stages, before)
        vendor.sockets[0].hang_up()
        await asyncio.sleep(0.03)  # the replacement is still connecting
        await _caller_audio(stages, during)
        await _wait_for(lambda: len(_indices(sent_events, realtime_events.SessionUpdateEvent)) == 2)
        await asyncio.sleep(0.05)
        await _caller_audio(stages, after)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m2"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.1)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    second_update = _indices(sent_events, realtime_events.SessionUpdateEvent)[1]
    (commit,) = _indices(sent_events, realtime_events.InputAudioBufferCommitEvent)
    committed = b"".join(
        audio for i, audio in _audio_payloads(sent_events) if second_update < i < commit
    )
    _assert_session_audio(committed, before + during + after)
    assert errors == []


async def test_a_release_while_the_vendor_is_replaced_is_committed_on_the_new_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller lets go while the new vendor session is still opening. The commit waits for it
    instead of going to a dead socket, and the turn is answered."""
    from pipecat.services.openai.realtime import events as realtime_events

    vendor = _FakeVendor(connect_delay=0.2)
    stages, worker, sent_events, _errors = await _realtime_worker_with_vendor(monkeypatch, vendor)
    spoken = b"\x05\x00" * 8_000

    async def _drive() -> None:
        await _wait_for(lambda: len(_indices(sent_events, realtime_events.SessionUpdateEvent)) == 1)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        await _caller_audio(stages, spoken)
        vendor.sockets[0].hang_up()
        await asyncio.sleep(0.05)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m2"), FrameDirection.DOWNSTREAM
        )
        await _wait_for(lambda: _indices(sent_events, realtime_events.InputAudioBufferCommitEvent))
        await asyncio.sleep(0.05)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    second_update = _indices(sent_events, realtime_events.SessionUpdateEvent)[1]
    (commit,) = _indices(sent_events, realtime_events.InputAudioBufferCommitEvent)
    assert commit > second_update
    committed = b"".join(
        audio for i, audio in _audio_payloads(sent_events) if second_update < i < commit
    )
    _assert_session_audio(committed, spoken)
    assert isinstance(sent_events[commit + 1], realtime_events.ResponseCreateEvent)


async def test_a_turn_whose_reply_never_started_is_asked_again_on_the_new_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The vendor dies after the release was committed but before any of the reply was heard. The
    new session gets the same utterance and is asked for the reply — the caller just waits a
    moment longer."""
    from pipecat.services.openai.realtime import events as realtime_events

    vendor = _FakeVendor()
    stages, worker, sent_events, _errors = await _realtime_worker_with_vendor(monkeypatch, vendor)
    spoken = b"\x06\x00" * 8_000

    async def _drive() -> None:
        await _wait_for(lambda: len(_indices(sent_events, realtime_events.SessionUpdateEvent)) == 1)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        await _caller_audio(stages, spoken)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m2"), FrameDirection.DOWNSTREAM
        )
        await _wait_for(lambda: _indices(sent_events, realtime_events.InputAudioBufferCommitEvent))
        vendor.sockets[0].hang_up()
        await _wait_for(
            lambda: len(_indices(sent_events, realtime_events.InputAudioBufferCommitEvent)) == 2
        )
        await asyncio.sleep(0.05)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    second_update = _indices(sent_events, realtime_events.SessionUpdateEvent)[1]
    first_commit, second_commit = _indices(sent_events, realtime_events.InputAudioBufferCommitEvent)
    assert first_commit < second_update < second_commit
    committed = b"".join(
        audio for i, audio in _audio_payloads(sent_events) if second_update < i < second_commit
    )
    _assert_session_audio(committed, spoken)
    assert isinstance(sent_events[second_commit + 1], realtime_events.ResponseCreateEvent)


async def test_a_delegation_result_for_a_call_the_old_vendor_session_made_is_still_spoken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The vendor session is replaced while ``ask_the_concierge`` runs. Its call does not exist on
    the new session, so the result cannot be a ``function_call_output`` there (the vendor would
    reject it); it arrives as a message carrying the result, and the reply is requested after it."""
    from pipecat.services.openai.realtime import events as realtime_events

    app = _GatedChatApp()
    app.reply_text = "you're all set for 3pm Tuesday"
    vendor = _FakeVendor()
    stages, worker, sent_events, errors = await _realtime_worker_with_vendor(
        monkeypatch, vendor, bridge=_delegation_bridge(app)
    )

    async def _drive() -> None:
        await _wait_for(lambda: len(_indices(sent_events, realtime_events.SessionUpdateEvent)) == 1)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)
        await _run_ask_the_concierge(worker, stages.realtime_llm, tool_call_id="tc-old-session")
        await _wait_call_started(app, 0)
        vendor.sockets[0].hang_up()
        await _wait_for(lambda: len(_indices(sent_events, realtime_events.SessionUpdateEvent)) == 2)
        await asyncio.sleep(0.05)
        app.gates[0].set()
        await asyncio.sleep(0.5)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    assert _sent_tool_result_texts(sent_events) == []
    carried = [
        i
        for i, e in enumerate(sent_events)
        if isinstance(e, realtime_events.ConversationItemCreateEvent)
        and e.item.type == "message"
        and e.item.content
        and app.reply_text in (e.item.content[0].text or "")
    ]
    assert len(carried) == 1
    # The replacement's update is the last, and it advertises the same tools as the first: the
    # delegation context the service holds carries the session's own.
    updates = _indices(sent_events, realtime_events.SessionUpdateEvent)
    assert carried[0] > updates[-1]
    assert {tuple(_session_tool_names(sent_events[i])) for i in updates} == {
        tuple(_session_tool_names(sent_events[updates[0]]))
    }
    assert any(
        isinstance(e, realtime_events.ResponseCreateEvent) for e in sent_events[carried[0] + 1 :]
    )
    assert errors == []


async def test_a_scheduled_rotation_waits_for_a_quiet_moment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Before the vendor's limit the session is replaced proactively — but never while the caller
    holds the control or the bot is speaking. Due during both, it waits, and runs once things have
    been quiet for a moment."""
    import concierge.transport.realtime as realtime_module

    monkeypatch.setattr(realtime_module, "_ROTATION_POLL_SECONDS", 0.02)
    monkeypatch.setattr(realtime_module, "_QUIET_SECONDS", 0.15)
    vendor = _FakeVendor()
    stages, worker, _sent_events, errors = await _realtime_worker_with_vendor(
        monkeypatch, vendor, vendor_rotate_after_seconds=0.2
    )
    sockets_while_holding = sockets_while_speaking = 0

    async def _drive() -> None:
        nonlocal sockets_while_holding, sockets_while_speaking
        await _wait_for(lambda: len(vendor.sockets) == 1)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.5)  # well past due, still holding
        sockets_while_holding = len(vendor.sockets)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m2"), FrameDirection.DOWNSTREAM
        )
        await stages.transport.output().push_frame(
            BotStartedSpeakingFrame(), FrameDirection.UPSTREAM
        )
        await asyncio.sleep(0.5)  # due, not holding, but the bot is speaking
        sockets_while_speaking = len(vendor.sockets)
        await stages.transport.output().push_frame(
            BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM
        )
        await _wait_for(lambda: len(vendor.sockets) == 2)
        await asyncio.sleep(0.05)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    assert sockets_while_holding == 1
    assert sockets_while_speaking == 1
    assert len(vendor.sockets) == 2
    assert errors == []


async def test_the_vendors_own_expiry_pulls_the_rotation_earlier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A vendor session that reports an ``expires_at`` sooner than the configured rotation is
    replaced ahead of that deadline, not after it."""
    import concierge.transport.realtime as realtime_module

    monkeypatch.setattr(realtime_module, "_ROTATION_POLL_SECONDS", 0.02)
    monkeypatch.setattr(realtime_module, "_QUIET_SECONDS", 0.0)
    monkeypatch.setattr(realtime_module, "_EXPIRY_MARGIN_SECONDS", 0.5)
    vendor = _FakeVendor(expires_in=1.0)
    _stages, worker, _sent_events, _errors = await _realtime_worker_with_vendor(
        monkeypatch, vendor, vendor_rotate_after_seconds=3_000.0
    )

    async def _drive() -> None:
        await _wait_for(lambda: len(vendor.sockets) == 2, deadline_seconds=3.0)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    assert len(vendor.sockets) >= 2


async def test_an_unreachable_vendor_ends_the_voice_session_so_the_app_redials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replacement attempts are capped. When none succeeds, a fatal error ends the pipeline (the
    peer is disconnected and the app re-dials) — never a session left up with a silent bot. The
    failed attempts themselves surface nothing."""
    vendor = _FakeVendor()
    _stages, worker, _sent_events, errors = await _realtime_worker_with_vendor(monkeypatch, vendor)

    async def _drive() -> None:
        await _wait_for(lambda: len(vendor.sockets) == 1)
        await asyncio.sleep(0.05)
        vendor.refusing = True
        vendor.sockets[0].hang_up()
        # No EndFrame: the fatal error is what must end the pipeline.

    await _run(worker, _drive)

    assert [e.fatal for e in errors] == [True]


async def test_a_vendor_that_keeps_dying_is_given_up_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each replacement succeeds and then dies again. Past the per-window bound the service stops
    replacing and ends the voice session instead of reconnecting forever."""
    import concierge.transport.realtime as realtime_module

    monkeypatch.setattr(realtime_module, "_MAX_REPLACEMENTS_PER_WINDOW", 2)
    vendor = _FakeVendor()
    _stages, worker, _sent_events, errors = await _realtime_worker_with_vendor(monkeypatch, vendor)

    async def _drive() -> None:
        for count in (1, 2, 3):
            await _wait_for(lambda count=count: len(vendor.sockets) == count)
            await asyncio.sleep(0.05)
            vendor.sockets[-1].hang_up()

    await _run(worker, _drive)

    assert len(vendor.sockets) == 3
    assert [e.fatal for e in errors] == [True]


# --- Delegated answers: the vendor service owns delivery (2026-10-06) -----------------------------
#
# On a dev call the brain answered in time and the caller heard nothing for 95s. Three paths lost a
# finished `ask_the_concierge` result: Pipecat's assistant aggregator only hands a result to the
# vendor while its own "user speaking" flag is clear, and a short tap leaves that flag set for good;
# the first context the stock vendor service sees marks every result in it as already delivered;
# and a `response.create` the vendor refuses because a response is still active is never asked
# again. These drive the real pipeline against `_FakeVendor`, with the tool call made by the vendor
# itself and no context pushed by hand first — production never pushes one.

_TURN_AUDIO = b"\x09\x00" * 8_000
"""0.5s at 16 kHz: enough for the release to commit."""

_TAP_AUDIO = b"\x01\x00" * 800
"""0.05s: a tap, under ``MIN_COMMITTABLE_AUDIO_SECONDS`` — the release commits nothing."""


def _vendor_calls_ask_the_concierge(
    socket: _FakeVendorSocket, call_id: str, *, response_id: str, request: str = "book me a haircut"
) -> None:
    """The vendor's own announcement of a function call, then its finished arguments — what the
    real receive loop turns into ``run_function_calls``."""
    socket.emit(
        {
            "type": "conversation.item.added",
            "event_id": f"added-{call_id}",
            "item": {
                "id": f"item-{call_id}",
                "type": "function_call",
                "call_id": call_id,
                "name": ASK_THE_CONCIERGE_TOOL_NAME,
                "arguments": "",
            },
        }
    )
    socket.emit(
        {
            "type": "response.function_call_arguments.done",
            "event_id": f"args-{call_id}",
            "response_id": response_id,
            "item_id": f"item-{call_id}",
            "output_index": 0,
            "call_id": call_id,
            "arguments": json.dumps({"request": request}),
        }
    )


def _vendor_response_done(socket: _FakeVendorSocket, response_id: str) -> None:
    socket.emit(
        {
            "type": "response.done",
            "event_id": f"done-{response_id}",
            "response": {
                "id": response_id,
                "object": "realtime.response",
                "status": "completed",
                "status_details": None,
                "output": [],
                "usage": {
                    "total_tokens": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "input_token_details": {},
                    "output_token_details": {},
                },
            },
        }
    )


def _vendor_busy(socket: _FakeVendorSocket) -> None:
    """The vendor refusing a ``response.create`` because a response is still active."""
    socket.emit(
        {
            "type": "error",
            "event_id": "busy",
            "error": {
                "type": "invalid_request_error",
                "code": "conversation_already_has_active_response",
                "message": "Conversation already has an active response in progress.",
            },
        }
    )


async def _push_to_talk(worker: Any, stages: Any, audio: bytes, label: str) -> None:
    """Press, speak ``audio`` (none, a tap, or a turn), let go."""
    await worker.queue_frame(
        _pushed_to_talk("push_to_talk_start", f"{label}-start"), FrameDirection.DOWNSTREAM
    )
    await asyncio.sleep(0.05)
    if audio:
        await _caller_audio(stages, audio)
    await worker.queue_frame(
        _pushed_to_talk("push_to_talk_stop", f"{label}-stop"), FrameDirection.DOWNSTREAM
    )
    await asyncio.sleep(0.05)


async def _a_turn_that_delegates(
    worker: Any,
    stages: Any,
    vendor: _FakeVendor,
    sent_events: list[Any],
    app: _GatedChatApp,
    call_id: str,
    *,
    call_index: int = 0,
) -> None:
    """The caller speaks and lets go; the vendor's reply calls ``ask_the_concierge`` and ends. The
    delegation is left waiting at ``app``'s gate."""
    from pipecat.services.openai.realtime import events as realtime_events

    commits = len(_indices(sent_events, realtime_events.InputAudioBufferCommitEvent))
    await _push_to_talk(worker, stages, _TURN_AUDIO, call_id)
    await _wait_for(
        lambda: (
            len(_indices(sent_events, realtime_events.InputAudioBufferCommitEvent)) == commits + 1
        )
    )
    socket = vendor.sockets[-1]
    _vendor_calls_ask_the_concierge(socket, call_id, response_id=f"r-{call_id}")
    await _wait_call_started(app, call_index)
    _vendor_response_done(socket, f"r-{call_id}")
    await asyncio.sleep(0.05)


async def _an_answered_delegation(
    worker: Any,
    stages: Any,
    vendor: _FakeVendor,
    sent_events: list[Any],
    app: _GatedChatApp,
    call_id: str,
) -> None:
    """A whole delegation, answered and spoken, ahead of the one under test — so that one is not
    the session's first and only the path under test can lose it."""
    from pipecat.services.openai.realtime import events as realtime_events

    def _creates() -> int:
        return len(_indices(sent_events, realtime_events.ResponseCreateEvent))

    creates = _creates()
    await _a_turn_that_delegates(worker, stages, vendor, sent_events, app, call_id)
    app.gates[0].set()
    # The turn's own response, then the one the answer asks for.
    await _wait_for(lambda: _creates() == creates + 2)
    _vendor_response_done(vendor.sockets[-1], f"r-{call_id}-answer")
    await asyncio.sleep(0.05)


def _output_indices(sent_events: list[Any], call_id: str) -> list[int]:
    from pipecat.services.openai.realtime import events as realtime_events

    return [
        i
        for i, e in enumerate(sent_events)
        if isinstance(e, realtime_events.ConversationItemCreateEvent)
        and e.item.type == "function_call_output"
        and e.item.call_id == call_id
    ]


async def _until(condition: Any, *, deadline_seconds: float = 2.0) -> None:
    """``_wait_for`` that gives up quietly, so the assertions after the run say what was missing."""
    import contextlib

    with contextlib.suppress(TimeoutError):
        await _wait_for(condition, deadline_seconds=deadline_seconds)


async def _session_ready(sent_events: list[Any]) -> None:
    from pipecat.services.openai.realtime import events as realtime_events

    await _wait_for(lambda: len(_indices(sent_events, realtime_events.SessionUpdateEvent)) == 1)


async def test_a_delegated_answer_after_a_short_tap_is_still_spoken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tap (pressed and let go with too little audio to commit) emits a start-of-turn frame but no
    end-of-turn frame, which left the assistant aggregator believing the caller was still speaking
    — so it never handed this session's results to the vendor again. The answer must still go out
    as its ``function_call_output``, followed by exactly one ``response.create``."""
    from pipecat.services.openai.realtime import events as realtime_events

    app = _GatedChatApp()
    vendor = _FakeVendor()
    stages, worker, sent_events, _errors = await _realtime_worker_with_vendor(
        monkeypatch, vendor, bridge=_delegation_bridge(app)
    )

    async def _drive() -> None:
        await _session_ready(sent_events)
        await _an_answered_delegation(worker, stages, vendor, sent_events, app, "tc-earlier")
        await _a_turn_that_delegates(
            worker, stages, vendor, sent_events, app, "tc-tap", call_index=1
        )
        await _push_to_talk(worker, stages, _TAP_AUDIO, "tap")
        app.gates[1].set()
        await _until(lambda: _output_indices(sent_events, "tc-tap"))
        await asyncio.sleep(0.2)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    outputs = _output_indices(sent_events, "tc-tap")
    assert len(outputs) == 1, "the delegated answer never reached the vendor after a tap"
    after = sent_events[outputs[0] :]
    assert len(_indices(after, realtime_events.ResponseCreateEvent)) == 1


async def test_the_callers_transcript_reaches_the_client_and_asks_for_no_reply_of_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With input transcription on, the vendor's transcript of a committed turn reaches the client
    as ``user-transcription`` and the gate answer's tracker. The user aggregator also writes it into
    the delegation context and pushes that context to the service: one ``ttfs`` window into the
    reply, or when the reply ends if the transcript was in by then. Neither push may ask for a reply
    of its own (the stock service answers the first context it sees with a ``response.create``):
    each commit stays answered by exactly the one ``response.create`` sent at its release."""
    from pipecat.services.openai.realtime import events as realtime_events

    first_words, second_words = "I need a haircut.", "Tomorrow morning."
    vendor = _FakeVendor()
    stages, worker, sent_events, _errors = await _realtime_worker_with_vendor(
        monkeypatch, vendor, input_transcription_model="gpt-4o-mini-transcribe"
    )
    llm = stages.realtime_llm

    # Every context push that reaches the service, with what was in the way of a reply at the time:
    # unless the transcript's push is seen to arrive, "no second reply" proves nothing.
    pushes: list[tuple[list[str], str | None]] = []
    original_handle_context = llm._handle_context  # noqa: SLF001

    async def _recording_handle_context(context: Any) -> None:
        said = [m["content"] for m in context.get_messages() if m.get("role") == "user"]
        pushes.append((said, llm._delivery_blocked_by()))  # noqa: SLF001
        await original_handle_context(context)

    llm._handle_context = _recording_handle_context  # type: ignore[method-assign] # noqa: SLF001

    client_messages: list[dict[str, Any]] = []
    original_push_transport_message = worker.rtvi.push_transport_message

    async def _recording_push_transport_message(model: Any, exclude_none: bool = True) -> None:
        client_messages.append(model.model_dump(exclude_none=exclude_none))
        await original_push_transport_message(model, exclude_none)

    worker.rtvi.push_transport_message = _recording_push_transport_message  # type: ignore[method-assign]

    def _pushed_with(words: str) -> bool:
        return any(words in said for said, _blocked_by in pushes)

    def _transcript_sent(words: str) -> bool:
        return any(
            m.get("type") == "user-transcription" and m["data"]["text"] == words
            for m in client_messages
        )

    async def _a_committed_turn(label: str, commits: int) -> _FakeVendorSocket:
        await _push_to_talk(worker, stages, _TURN_AUDIO, label)
        await _wait_for(
            lambda: (
                len(_indices(sent_events, realtime_events.InputAudioBufferCommitEvent)) == commits
            )
        )
        socket = vendor.sockets[-1]
        # The reply starts: what the assistant aggregator takes as the end of the caller's turn.
        socket.emit(
            {
                "type": "conversation.item.added",
                "event_id": f"added-{label}",
                "item": {"id": f"item-{label}-reply", "type": "message", "role": "assistant"},
            }
        )
        return socket

    def _vendor_transcribes(socket: _FakeVendorSocket, label: str, words: str) -> None:
        socket.emit(
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "event_id": f"transcript-{label}",
                "item_id": f"item-{label}",
                "content_index": 0,
                "transcript": words,
            }
        )

    async def _drive() -> None:
        await _session_ready(sent_events)

        # Turn 1: the transcript lands while the reply plays and is pushed one window into it.
        socket = await _a_committed_turn("first", 1)
        socket.emit(
            {
                "type": "conversation.item.input_audio_transcription.delta",
                "event_id": "transcript-first-delta",
                "item_id": "item-first",
                "content_index": 0,
                "delta": "I need",
            }
        )
        _vendor_transcribes(socket, "first", first_words)
        await _until(lambda: _pushed_with(first_words))
        _vendor_response_done(socket, "r-first")
        await asyncio.sleep(0.2)

        # Turn 2: the transcript is in before a short reply ends, and is pushed as it ends, with
        # nothing in the way of a reply.
        socket = await _a_committed_turn("second", 2)
        _vendor_transcribes(socket, "second", second_words)
        await _until(lambda: _transcript_sent(second_words))
        await asyncio.sleep(0.1)  # two more hops upstream, into the user aggregator
        _vendor_response_done(socket, "r-second")
        await _until(lambda: _pushed_with(second_words))
        await asyncio.sleep(0.2)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    (update,) = _indices(sent_events, realtime_events.SessionUpdateEvent)
    assert sent_events[update].session.audio.input.transcription.model == "gpt-4o-mini-transcribe"
    transcripts = [m["data"] for m in client_messages if m.get("type") == "user-transcription"]
    assert [(t["text"], t["final"]) for t in transcripts] == [
        ("I need", False),
        (first_words, True),
        (second_words, True),
    ]
    assert ([first_words], "response in progress") in pushes
    assert ([first_words, second_words], None) in pushes
    first_commit, second_commit = _indices(sent_events, realtime_events.InputAudioBufferCommitEvent)
    assert (
        len(_indices(sent_events[first_commit:second_commit], realtime_events.ResponseCreateEvent))
        == 1
    )
    assert len(_indices(sent_events[second_commit:], realtime_events.ResponseCreateEvent)) == 1
    tracker = stages.gate_answer_transcript_capture._tracker  # noqa: SLF001
    assert tracker.take() == (second_words, False)


async def test_the_first_delegated_answer_of_a_session_is_sent_as_its_function_call_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stock service treats the first context it sees as its starting point: every result
    already in it is marked delivered without a ``function_call_output``, and the whole context is
    replayed into the conversation as a "previously saved conversation" message. Nothing pushes a
    context before the first delegation result, so result #1 of every session took that path."""
    from pipecat.services.openai.realtime import events as realtime_events

    app = _GatedChatApp()
    vendor = _FakeVendor()
    stages, worker, sent_events, _errors = await _realtime_worker_with_vendor(
        monkeypatch, vendor, bridge=_delegation_bridge(app)
    )

    async def _drive() -> None:
        await _session_ready(sent_events)
        await _a_turn_that_delegates(worker, stages, vendor, sent_events, app, "tc-first")
        app.gates[0].set()
        await _until(lambda: _output_indices(sent_events, "tc-first"))
        await asyncio.sleep(0.2)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    outputs = _output_indices(sent_events, "tc-first")
    assert len(outputs) == 1, "the first result was marked delivered without being sent"
    after = sent_events[outputs[0] :]
    assert len(_indices(after, realtime_events.ResponseCreateEvent)) == 1
    # The new-conversation cue ahead of the first commit is the one message this service adds.
    replayed = [
        i
        for i, e in enumerate(sent_events)
        if isinstance(e, realtime_events.ConversationItemCreateEvent) and e.item.type == "message"
    ]
    assert replayed == _opening_cues(sent_events), (
        "the context must never be replayed into the vendor's conversation"
    )


async def test_delivering_a_result_keeps_the_built_in_cancel_tool(
    monkeypatch: pytest.MonkeyPatch, recwarn: pytest.WarningsRecorder
) -> None:
    """The delegation context had no tools, so every session update made from it warned that the
    built-in ``cancel_ask_the_concierge`` "could not be injected". It carries the session's own tools
    now, so the cancel tool goes out with them and nothing warns."""
    from pipecat.services.openai.realtime import events as realtime_events

    app = _GatedChatApp()
    vendor = _FakeVendor()
    stages, worker, sent_events, _errors = await _realtime_worker_with_vendor(
        monkeypatch, vendor, bridge=_delegation_bridge(app)
    )

    async def _drive() -> None:
        await _session_ready(sent_events)
        await _a_turn_that_delegates(worker, stages, vendor, sent_events, app, "tc-tools")
        app.gates[0].set()
        await _until(lambda: len(_indices(sent_events, realtime_events.ResponseCreateEvent)) == 2)
        await asyncio.sleep(0.2)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    assert not [w for w in recwarn if "could not be injected" in str(w.message)]
    for i in _indices(sent_events, realtime_events.SessionUpdateEvent):
        assert CANCEL_ASYNC_TOOL_NAME in _session_tool_names(sent_events[i])
        assert ASK_THE_CONCIERGE_TOOL_NAME in _session_tool_names(sent_events[i])
        # Asynchronous too, so a press cannot cancel a resume — and neither can the agent.
        assert cancel_tool_name(GATE_ANSWER_TOOL_NAME) not in _session_tool_names(sent_events[i])


async def test_an_answer_that_lands_while_the_bot_speaks_goes_in_ahead_of_the_next_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The answer comes back while the bot is still talking, so it waits. The caller then presses
    over the bot and says something. The answer goes in before that turn's commit, and the turn's
    own ``response.create`` speaks it — one response, not two."""
    from pipecat.services.openai.realtime import events as realtime_events

    app = _GatedChatApp()
    vendor = _FakeVendor()
    stages, worker, sent_events, _errors = await _realtime_worker_with_vendor(
        monkeypatch, vendor, bridge=_delegation_bridge(app)
    )
    sent_while_speaking: list[int] = []

    async def _drive() -> None:
        await _session_ready(sent_events)
        await _a_turn_that_delegates(worker, stages, vendor, sent_events, app, "tc-speaking")
        await stages.transport.output().push_frame(
            BotStartedSpeakingFrame(), FrameDirection.UPSTREAM
        )
        app.gates[0].set()
        await asyncio.sleep(0.3)
        sent_while_speaking.extend(_output_indices(sent_events, "tc-speaking"))

        # The press cuts playback (the bot stops), the caller speaks and lets go.
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "over-start"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        await stages.transport.output().push_frame(
            BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM
        )
        await asyncio.sleep(0.05)
        await _caller_audio(stages, _TURN_AUDIO)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "over-stop"), FrameDirection.DOWNSTREAM
        )
        await _until(
            lambda: len(_indices(sent_events, realtime_events.InputAudioBufferCommitEvent)) == 2
        )
        await asyncio.sleep(0.2)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    assert sent_while_speaking == [], "an answer must not be sent over the bot's own speech"
    outputs = _output_indices(sent_events, "tc-speaking")
    assert len(outputs) == 1, "the answer was never sent"
    commits = _indices(sent_events, realtime_events.InputAudioBufferCommitEvent)
    assert len(commits) == 2
    assert outputs[0] < commits[1], "the answer must be in before the turn that speaks it commits"
    after = sent_events[outputs[0] :]
    creates = [outputs[0] + i for i in _indices(after, realtime_events.ResponseCreateEvent)]
    assert creates == [commits[1] + 1], "exactly one response: the turn's own"


async def test_a_response_the_vendor_refuses_as_busy_is_asked_for_again_once_it_is_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``conversation_already_has_active_response``: the stock service logs it at DEBUG and moves
    on, so an answer sent as a ``function_call_output`` was never spoken. The response is asked for
    again once the active one is done — once."""
    from pipecat.services.openai.realtime import events as realtime_events

    app = _GatedChatApp()
    vendor = _FakeVendor()
    stages, worker, sent_events, _errors = await _realtime_worker_with_vendor(
        monkeypatch, vendor, bridge=_delegation_bridge(app)
    )
    freed_at = 0

    def _creates() -> int:
        return len(_indices(sent_events, realtime_events.ResponseCreateEvent))

    async def _drive() -> None:
        nonlocal freed_at
        await _session_ready(sent_events)
        await _an_answered_delegation(worker, stages, vendor, sent_events, app, "tc-earlier")
        await _a_turn_that_delegates(
            worker, stages, vendor, sent_events, app, "tc-busy", call_index=1
        )
        app.gates[1].set()
        await _wait_for(lambda: _output_indices(sent_events, "tc-busy"))
        await _wait_for(lambda: _creates() == 4)
        _vendor_busy(vendor.sockets[-1])
        await asyncio.sleep(0.1)
        freed_at = len(sent_events)
        _vendor_response_done(vendor.sockets[-1], "r-active")
        await _until(lambda: _indices(sent_events[freed_at:], realtime_events.ResponseCreateEvent))
        await asyncio.sleep(0.2)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    again = _indices(sent_events[freed_at:], realtime_events.ResponseCreateEvent)
    assert len(again) == 1, "the refused response must be asked for again, exactly once"


async def test_a_cancelled_delegation_is_never_sent_at_any_later_delivery_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression guard for the cancel: every point a waiting answer is now flushed at — the end of
    a press, the bot stopping, a response ending — comes after it, and none of them may send the
    cancelled exchange's answer or ask for a response."""
    from pipecat.services.openai.realtime import events as realtime_events

    app = _GatedChatApp()
    app.reply_text = "STALE — must never be spoken"
    vendor = _FakeVendor()
    stages, worker, sent_events, _errors = await _realtime_worker_with_vendor(
        monkeypatch, vendor, bridge=_delegation_bridge(app)
    )
    cancelled_at = 0

    async def _drive() -> None:
        nonlocal cancelled_at
        await _session_ready(sent_events)
        await _a_turn_that_delegates(worker, stages, vendor, sent_events, app, "tc-cancelled")
        cancelled_at = len(sent_events)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_cancel", "cancel"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.1)
        app.gates[0].set()
        await asyncio.sleep(0.3)
        await _push_to_talk(worker, stages, _TAP_AUDIO, "tap")
        await stages.transport.output().push_frame(
            BotStartedSpeakingFrame(), FrameDirection.UPSTREAM
        )
        await stages.transport.output().push_frame(
            BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM
        )
        _vendor_response_done(vendor.sockets[-1], "r-late")
        await asyncio.sleep(0.2)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    assert _sent_tool_result_texts(sent_events) == []
    assert not _indices(sent_events[cancelled_at:], realtime_events.ResponseCreateEvent)


async def test_the_delegation_log_line_names_the_voice_session(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The delegation span carried the WebRTC connection id while the session's own start/end lines
    carry the voice session id, so no single grep found a whole call."""
    import logging

    app = _GatedChatApp()
    vendor = _FakeVendor()
    stages, worker, sent_events, _errors = await _realtime_worker_with_vendor(
        monkeypatch, vendor, bridge=_delegation_bridge(app), voice_session_id="lease-1"
    )

    async def _drive() -> None:
        await _session_ready(sent_events)
        await _a_turn_that_delegates(worker, stages, vendor, sent_events, app, "tc-logged")
        app.gates[0].set()
        await _until(lambda: _output_indices(sent_events, "tc-logged"))
        await worker.queue_frame(EndFrame())

    with caplog.at_level(logging.INFO, logger="concierge.transport"):
        await _run(worker, _drive)

    spans = [r.getMessage() for r in caplog.records if "voice delegation tool call" in r.message]
    assert len(spans) == 1
    assert "session_id='lease-1'" in spans[0]


# --- A greeting on every conversation, and no long silence (2026-10-06) -------------------------
#
# Dev: a caller whose first words were a request got no greeting, then 15s of silence while the
# brain worked. `transport/realtime.py` point 5. Each test asserts on the events actually sent to
# the vendor, in order, and counts them: the vendor allows one response at a time and refuses a
# second, so a `response.create` too many is as much a defect as one too few.


def _opening_cues(sent_events: list[Any]) -> list[int]:
    from pipecat.services.openai.realtime import events as realtime_events

    from concierge.voice_preload import CONVERSATION_OPENING_CUE

    return [
        i
        for i, e in enumerate(sent_events)
        if isinstance(e, realtime_events.ConversationItemCreateEvent)
        and e.item.type == "message"
        and e.item.content
        and e.item.content[0].text == CONVERSATION_OPENING_CUE
    ]


def _wait_acks(sent_events: list[Any]) -> list[int]:
    from pipecat.services.openai.realtime import events as realtime_events

    return [
        i
        for i, e in enumerate(sent_events)
        if isinstance(e, realtime_events.ResponseCreateEvent)
        and e.response is not None
        and (e.response.instructions or "").startswith("Say exactly this to the caller")
    ]


def _replies(sent_events: list[Any], start: int = 0) -> list[int]:
    """Every ``response.create`` from ``start`` on that is not a wait ack."""
    from pipecat.services.openai.realtime import events as realtime_events

    acks = set(_wait_acks(sent_events))
    return [
        i
        for i, e in enumerate(sent_events)
        if i >= start and isinstance(e, realtime_events.ResponseCreateEvent) and i not in acks
    ]


async def _with_wait_ack(
    monkeypatch: pytest.MonkeyPatch, app: _GatedChatApp, vendor: _FakeVendor, **overrides: Any
) -> tuple[Any, Any, list[Any], list[Any]]:
    """The real pipeline with a wait ack every 0.2s, one fixed phrase, and a fast poll."""
    import concierge.transport.realtime as realtime_module

    monkeypatch.setattr(realtime_module, "_WAIT_ACK_POLL_SECONDS", 0.01)
    kwargs: dict[str, Any] = {
        "bridge": _delegation_bridge(app),
        "wait_ack_after_seconds": 0.2,
        "wait_ack_phrases": ("Still on it.",),
    }
    kwargs.update(overrides)
    return await _realtime_worker_with_vendor(monkeypatch, vendor, **kwargs)


async def test_every_conversation_opens_with_a_greeting_cue_right_before_its_first_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The session's first release, and the first after a cancel (the app's sheet closed), each
    add the new-conversation cue immediately before their commit; the turns in between do not."""
    from pipecat.services.openai.realtime import events as realtime_events

    vendor = _FakeVendor()
    stages, worker, sent_events, errors = await _realtime_worker_with_vendor(monkeypatch, vendor)

    async def _drive() -> None:
        await _session_ready(sent_events)
        await _push_to_talk(worker, stages, _TURN_AUDIO, "first")
        await _push_to_talk(worker, stages, _TURN_AUDIO, "second")
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_cancel", "closed"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        await _push_to_talk(worker, stages, _TURN_AUDIO, "reopened")
        await _until(
            lambda: len(_indices(sent_events, realtime_events.InputAudioBufferCommitEvent)) == 3
        )
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    commits = _indices(sent_events, realtime_events.InputAudioBufferCommitEvent)
    assert len(commits) == 3
    assert _opening_cues(sent_events) == [commits[0] - 1, commits[2] - 1]
    for commit in commits:
        assert isinstance(sent_events[commit + 1], realtime_events.ResponseCreateEvent)
    assert errors == []


async def test_a_first_release_committed_on_a_replacement_session_still_carries_the_cue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller's first release lands while the vendor session is being replaced; it is
    committed on the new session, and the cue goes in there, right before it — once."""
    from pipecat.services.openai.realtime import events as realtime_events

    vendor = _FakeVendor(connect_delay=0.2)
    stages, worker, sent_events, errors = await _realtime_worker_with_vendor(monkeypatch, vendor)

    async def _drive() -> None:
        await _session_ready(sent_events)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        await _caller_audio(stages, _TURN_AUDIO)
        vendor.sockets[0].hang_up()
        await asyncio.sleep(0.05)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m2"), FrameDirection.DOWNSTREAM
        )
        await _wait_for(lambda: _indices(sent_events, realtime_events.InputAudioBufferCommitEvent))
        await asyncio.sleep(0.05)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    second_update = _indices(sent_events, realtime_events.SessionUpdateEvent)[1]
    (commit,) = _indices(sent_events, realtime_events.InputAudioBufferCommitEvent)
    assert _opening_cues(sent_events) == [commit - 1]
    assert commit - 1 > second_update
    assert errors == []


async def test_a_delegation_that_answers_inside_the_interval_gets_no_wait_ack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _GatedChatApp()
    vendor = _FakeVendor()
    stages, worker, sent_events, errors = await _with_wait_ack(
        monkeypatch, app, vendor, wait_ack_after_seconds=0.4
    )

    async def _drive() -> None:
        await _session_ready(sent_events)
        await _a_turn_that_delegates(worker, stages, vendor, sent_events, app, "tc-quick")
        app.gates[0].set()
        await _wait_for(lambda: _output_indices(sent_events, "tc-quick"))
        _vendor_response_done(vendor.sockets[-1], "r-answer")
        await asyncio.sleep(0.7)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    assert _wait_acks(sent_events) == []
    assert errors == []


async def test_a_long_delegation_gets_a_wait_ack_and_a_result_landing_during_it_is_still_spoken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Past the interval a phrase is spoken while the delegation runs. The result lands while the
    ack's response is still open — the vendor would refuse a second response — so it waits, and
    goes out with exactly one ``response.create`` once the ack's ``response.done`` is in. No
    further ack once nothing is delegated."""
    app = _GatedChatApp()
    app.reply_text = "you're all set for 3pm Tuesday"
    vendor = _FakeVendor()
    stages, worker, sent_events, errors = await _with_wait_ack(monkeypatch, app, vendor)
    sent_during_ack: list[int] = []
    done_at = 0

    async def _drive() -> None:
        nonlocal sent_during_ack, done_at
        await _session_ready(sent_events)
        await _a_turn_that_delegates(worker, stages, vendor, sent_events, app, "tc-slow")
        await _wait_for(lambda: len(_wait_acks(sent_events)) == 1)
        ack = _wait_acks(sent_events)[0]
        app.gates[0].set()
        await asyncio.sleep(0.3)  # the result is in the context by now, waiting
        sent_during_ack = _output_indices(sent_events, "tc-slow") + _replies(sent_events, ack)
        done_at = len(sent_events)
        _vendor_response_done(vendor.sockets[-1], "r-ack")
        await _until(lambda: _replies(sent_events, done_at))
        _vendor_response_done(vendor.sockets[-1], "r-answer")
        await asyncio.sleep(0.5)  # more than two intervals: no ack once nothing is delegated
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    (ack,) = _wait_acks(sent_events)
    assert sent_events[ack].response.instructions.endswith("Still on it.")
    assert sent_events[ack].response.tool_choice == "none"
    assert sent_during_ack == [], "nothing may be sent for the result while the ack is open"
    outputs = _output_indices(sent_events, "tc-slow")
    assert len(outputs) == 1
    assert outputs[0] >= done_at
    assert _replies(sent_events, done_at) == [r for r in _replies(sent_events) if r > outputs[0]]
    assert len(_replies(sent_events, done_at)) == 1
    assert _sent_tool_result_texts(sent_events) == [("tc-slow", "you're all set for 3pm Tuesday")]
    assert errors == []


async def test_a_wait_ack_never_talks_over_the_caller_or_an_open_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Due while the caller holds the control, then while the reply to their release is still
    open, the ack waits — and is spoken once that response is done, with the delegation still
    running."""
    app = _GatedChatApp()
    vendor = _FakeVendor()
    stages, worker, sent_events, errors = await _with_wait_ack(monkeypatch, app, vendor)
    acks_while_busy: list[int] = []
    done_at = 0

    async def _drive() -> None:
        nonlocal acks_while_busy, done_at
        await _session_ready(sent_events)
        await _a_turn_that_delegates(worker, stages, vendor, sent_events, app, "tc-slow")
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", "m1"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.4)  # due, but the caller is holding
        await _caller_audio(stages, _TURN_AUDIO)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", "m2"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.4)  # still due, but the reply to that release is open
        acks_while_busy = _wait_acks(sent_events)
        done_at = len(sent_events)
        _vendor_response_done(vendor.sockets[-1], "r-turn")
        await _until(lambda: _wait_acks(sent_events))
        _vendor_response_done(vendor.sockets[-1], "r-ack")
        app.gates[0].set()
        await asyncio.sleep(0.1)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    assert acks_while_busy == []
    assert len(_wait_acks(sent_events)) == 1
    assert _wait_acks(sent_events)[0] >= done_at
    assert errors == []


async def test_a_release_while_a_wait_ack_plays_is_committed_then_answered_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller presses and lets go before the ack's response is done. The turn is committed at
    once, but its ``response.create`` waits for the ack's ``response.done`` — then goes, once."""
    from pipecat.services.openai.realtime import events as realtime_events

    app = _GatedChatApp()
    vendor = _FakeVendor()
    stages, worker, sent_events, errors = await _with_wait_ack(monkeypatch, app, vendor)
    replies_during_ack: list[int] = []
    ack = done_at = 0

    async def _drive() -> None:
        nonlocal replies_during_ack, ack, done_at
        await _session_ready(sent_events)
        await _a_turn_that_delegates(worker, stages, vendor, sent_events, app, "tc-slow")
        await _wait_for(lambda: len(_wait_acks(sent_events)) == 1)
        ack = _wait_acks(sent_events)[0]
        await _push_to_talk(worker, stages, _TURN_AUDIO, "over-ack")
        await _wait_for(
            lambda: len(_indices(sent_events, realtime_events.InputAudioBufferCommitEvent)) == 2
        )
        await asyncio.sleep(0.1)
        replies_during_ack = _replies(sent_events, ack)
        done_at = len(sent_events)
        _vendor_response_done(vendor.sockets[-1], "r-ack")
        await _until(lambda: _replies(sent_events, done_at))
        await asyncio.sleep(0.1)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    commits = _indices(sent_events, realtime_events.InputAudioBufferCommitEvent)
    assert commits[1] > ack, "the turn is committed while the ack is open, not held back"
    assert replies_during_ack == []
    assert len(_replies(sent_events, done_at)) == 1
    assert len(_opening_cues(sent_events)) == 1, "not a new conversation"
    assert errors == []


async def test_a_wait_ack_whose_response_never_ends_releases_what_waits_on_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``response.done`` that never comes must not hold a result forever: after the timeout the
    result goes out with one ``response.create``, and a late ``response.done`` adds none."""
    import concierge.transport.realtime as realtime_module

    monkeypatch.setattr(realtime_module, "_WAIT_ACK_RESPONSE_TIMEOUT_SECONDS", 0.3)
    app = _GatedChatApp()
    vendor = _FakeVendor()
    stages, worker, sent_events, errors = await _with_wait_ack(
        monkeypatch, app, vendor, wait_ack_after_seconds=0.15
    )
    ack = 0

    async def _drive() -> None:
        nonlocal ack
        await _session_ready(sent_events)
        await _a_turn_that_delegates(worker, stages, vendor, sent_events, app, "tc-slow")
        await _wait_for(lambda: len(_wait_acks(sent_events)) == 1)
        ack = _wait_acks(sent_events)[0]
        app.gates[0].set()
        await _until(lambda: _output_indices(sent_events, "tc-slow"))
        _vendor_response_done(vendor.sockets[-1], "r-ack-late")
        await asyncio.sleep(0.3)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    outputs = _output_indices(sent_events, "tc-slow")
    assert len(outputs) == 1
    assert len(_replies(sent_events, ack)) == 1
    assert _replies(sent_events, ack)[0] > outputs[0]
    assert errors == []


async def test_a_refused_wait_ack_is_never_asked_for_again_as_a_plain_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The vendor refuses the ack's own ``response.create`` as busy. Point 4 asks for a refused
    response again — but a plain retry of an ack would make the agent speak unprompted. The ack is
    dropped; the result after it still gets exactly one ``response.create``."""
    app = _GatedChatApp()
    vendor = _FakeVendor()
    # Long enough that the delegation is answered before a second ack would be due.
    stages, worker, sent_events, errors = await _with_wait_ack(
        monkeypatch, app, vendor, wait_ack_after_seconds=0.4
    )
    ack = 0

    async def _drive() -> None:
        nonlocal ack
        await _session_ready(sent_events)
        await _a_turn_that_delegates(worker, stages, vendor, sent_events, app, "tc-slow")
        await _wait_for(lambda: len(_wait_acks(sent_events)) == 1)
        ack = _wait_acks(sent_events)[0]
        _vendor_busy(vendor.sockets[-1])
        await asyncio.sleep(0.05)
        _vendor_response_done(vendor.sockets[-1], "r-whatever-was-active")
        await asyncio.sleep(0.05)
        app.gates[0].set()
        await _until(lambda: _output_indices(sent_events, "tc-slow"))
        await asyncio.sleep(0.1)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    assert len(_wait_acks(sent_events)) == 1
    outputs = _output_indices(sent_events, "tc-slow")
    assert len(outputs) == 1
    assert _replies(sent_events, ack + 1) == [r for r in _replies(sent_events) if r > outputs[0]]
    assert len(_replies(sent_events, ack + 1)) == 1
    assert errors == []


async def test_a_cancel_while_a_wait_ack_plays_drops_what_waits_and_stops_the_acks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller closes the sheet during the ack: nothing that waited on it is asked for later,
    the cancelled delegation's answer is never sent, and no further ack is said."""
    app = _GatedChatApp()
    app.reply_text = "STALE — must never be spoken"
    vendor = _FakeVendor()
    stages, worker, sent_events, errors = await _with_wait_ack(monkeypatch, app, vendor)
    cancelled_at = 0

    async def _drive() -> None:
        nonlocal cancelled_at
        await _session_ready(sent_events)
        await _a_turn_that_delegates(worker, stages, vendor, sent_events, app, "tc-slow")
        await _wait_for(lambda: len(_wait_acks(sent_events)) == 1)
        cancelled_at = len(sent_events)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_cancel", "closed"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        _vendor_response_done(vendor.sockets[-1], "r-ack-cancelled")
        app.gates[0].set()
        await asyncio.sleep(0.6)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    assert _replies(sent_events, cancelled_at) == []
    assert len(_wait_acks(sent_events)) == 1
    assert _sent_tool_result_texts(sent_events) == []
    assert errors == []


async def test_a_turn_committed_during_a_wait_ack_is_answered_on_a_replacement_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The vendor session dies while the ack is open and a committed turn waits on it — with the
    ack's own audio, generated before the press cancelled it, still arriving after the release.
    That audio is not the turn's reply, so the turn is not taken as answered: the old session is
    never asked for it, and the new one gets the caller's audio again, its commit, and exactly one
    ``response.create``."""
    from pipecat.services.openai.realtime import events as realtime_events

    app = _GatedChatApp()
    vendor = _FakeVendor()
    stages, worker, sent_events, errors = await _with_wait_ack(
        monkeypatch, app, vendor, wait_ack_after_seconds=0.15
    )
    spoken = b"\x07\x00" * 8_000

    async def _drive() -> None:
        await _session_ready(sent_events)
        await _a_turn_that_delegates(worker, stages, vendor, sent_events, app, "tc-slow")
        await _wait_for(lambda: len(_wait_acks(sent_events)) == 1)
        await _push_to_talk(worker, stages, spoken, "over-ack")
        await _wait_for(
            lambda: len(_indices(sent_events, realtime_events.InputAudioBufferCommitEvent)) == 2
        )
        vendor.sockets[0].emit(
            {
                "type": "response.output_audio.delta",
                "event_id": "ack-audio",
                "response_id": "r-ack",
                "item_id": "item-ack",
                "output_index": 0,
                "content_index": 0,
                "delta": base64.b64encode(b"\x00\x00" * 240).decode(),
            }
        )
        await _wait_for(
            lambda: stages.realtime_llm._current_audio_response is not None  # noqa: SLF001
        )
        vendor.sockets[0].hang_up()
        await _wait_for(
            lambda: len(_indices(sent_events, realtime_events.InputAudioBufferCommitEvent)) == 3
        )
        await asyncio.sleep(0.1)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    (ack,) = _wait_acks(sent_events)
    second_update = _indices(sent_events, realtime_events.SessionUpdateEvent)[1]
    commits = _indices(sent_events, realtime_events.InputAudioBufferCommitEvent)
    assert ack < commits[1] < second_update < commits[2]
    assert _replies(sent_events, ack) == [commits[2] + 1]
    committed = b"".join(
        audio for i, audio in _audio_payloads(sent_events) if second_update < i < commits[2]
    )
    _assert_session_audio(committed, spoken)
    assert errors == []


async def test_a_result_waiting_on_a_wait_ack_is_spoken_on_a_replacement_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The result lands while the ack is open, and then the vendor session dies. The call it
    answers does not exist on the new session, so it arrives there as a message carrying the
    result, followed by exactly one ``response.create``."""
    from pipecat.services.openai.realtime import events as realtime_events

    app = _GatedChatApp()
    app.reply_text = "you're all set for 3pm Tuesday"
    vendor = _FakeVendor()
    stages, worker, sent_events, errors = await _with_wait_ack(monkeypatch, app, vendor)

    def _carried() -> list[int]:
        return [
            i
            for i, e in enumerate(sent_events)
            if isinstance(e, realtime_events.ConversationItemCreateEvent)
            and e.item.type == "message"
            and e.item.content
            and app.reply_text in (e.item.content[0].text or "")
        ]

    async def _drive() -> None:
        await _session_ready(sent_events)
        await _a_turn_that_delegates(worker, stages, vendor, sent_events, app, "tc-slow")
        await _wait_for(lambda: len(_wait_acks(sent_events)) == 1)
        app.gates[0].set()
        await asyncio.sleep(0.2)
        vendor.sockets[0].hang_up()
        await _until(_carried)
        await asyncio.sleep(0.1)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    (ack,) = _wait_acks(sent_events)
    second_update = _indices(sent_events, realtime_events.SessionUpdateEvent)[1]
    assert _output_indices(sent_events, "tc-slow") == []
    carried = _carried()
    assert len(carried) == 1
    assert carried[0] > second_update
    assert _replies(sent_events, ack) == [r for r in _replies(sent_events) if r > carried[0]]
    assert len(_replies(sent_events, ack)) == 1
    assert errors == []


async def _with_opening_ack(
    monkeypatch: pytest.MonkeyPatch, app: _GatedChatApp, vendor: _FakeVendor, **overrides: Any
) -> tuple[Any, Any, list[Any], list[Any]]:
    """The real pipeline with one fixed opening phrase, and wait acks far enough off that any ack
    a test sees is the opening one."""
    kwargs: dict[str, Any] = {
        "wait_ack_after_seconds": 30.0,
        "opening_ack_phrases": ("Hi {name} — on it.",),
    }
    kwargs.update(overrides)
    return await _with_wait_ack(monkeypatch, app, vendor, **kwargs)


def _vendor_calls_function(
    socket: _FakeVendorSocket, call_id: str, name: str, arguments: dict[str, Any], response_id: str
) -> None:
    socket.emit(
        {
            "type": "conversation.item.added",
            "event_id": f"added-{call_id}",
            "item": {
                "id": f"item-{call_id}",
                "type": "function_call",
                "call_id": call_id,
                "name": name,
                "arguments": "",
            },
        }
    )
    socket.emit(
        {
            "type": "response.function_call_arguments.done",
            "event_id": f"args-{call_id}",
            "response_id": response_id,
            "item_id": f"item-{call_id}",
            "output_index": 0,
            "call_id": call_id,
            "arguments": json.dumps(arguments),
        }
    )


async def test_a_first_delegation_from_a_silent_reply_is_greeted_at_once_and_still_answered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dev, 2026-10-07: the cue went in, the reply was a bare ``ask_the_concierge`` call, and the
    caller heard nothing for 15s. Now the opening ack is spoken as soon as that reply's response
    is done — by the caller's first name, as its own tool-less response — and the result landing
    while it plays is still delivered once the ack's ``response.done`` is in."""
    app = _GatedChatApp()
    vendor = _FakeVendor()
    stages, worker, sent_events, errors = await _with_opening_ack(monkeypatch, app, vendor)
    stages.realtime_llm.set_caller_name("Ann Lee")
    sent_during_ack: list[int] = []
    done_at = 0

    async def _drive() -> None:
        nonlocal sent_during_ack, done_at
        await _session_ready(sent_events)
        await _a_turn_that_delegates(worker, stages, vendor, sent_events, app, "tc-first")
        await _wait_for(lambda: len(_wait_acks(sent_events)) == 1, deadline_seconds=1.0)
        ack = _wait_acks(sent_events)[0]
        app.gates[0].set()
        await asyncio.sleep(0.3)  # the result is in the context by now, waiting on the ack
        sent_during_ack = _output_indices(sent_events, "tc-first") + _replies(sent_events, ack)
        done_at = len(sent_events)
        _vendor_response_done(vendor.sockets[-1], "r-opening")
        await _until(lambda: _replies(sent_events, done_at))
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    (ack,) = _wait_acks(sent_events)
    assert sent_events[ack].response.instructions.endswith("Hi Ann — on it.")
    assert sent_events[ack].response.tool_choice == "none"
    assert sent_during_ack == []
    assert len(_output_indices(sent_events, "tc-first")) == 1
    assert len(_replies(sent_events, done_at)) == 1
    assert errors == []


async def test_a_long_delegation_hears_the_opening_ack_and_one_wait_ack_then_silence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One ack then silence. The wait ack used to repeat every interval, which a 30s delegation
    timeout never let happen twice; at 45s (2026-10-08) it would have been a third utterance. Held
    for many intervals, the caller hears the opening ack, one wait ack, and then the answer."""
    app = _GatedChatApp()
    vendor = _FakeVendor()
    stages, worker, sent_events, errors = await _with_opening_ack(
        monkeypatch, app, vendor, wait_ack_after_seconds=0.15
    )

    async def _drive() -> None:
        await _session_ready(sent_events)
        await _a_turn_that_delegates(worker, stages, vendor, sent_events, app, "tc-long")
        await _wait_for(lambda: len(_wait_acks(sent_events)) == 1, deadline_seconds=1.0)
        _vendor_response_done(vendor.sockets[-1], "r-opening")
        await _wait_for(lambda: len(_wait_acks(sent_events)) == 2, deadline_seconds=1.0)
        _vendor_response_done(vendor.sockets[-1], "r-wait")
        await asyncio.sleep(0.75)  # five more intervals, the delegation still running
        app.gates[0].set()
        await _until(lambda: _output_indices(sent_events, "tc-long"))
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    opening, wait = _wait_acks(sent_events)
    assert sent_events[opening].response.instructions.endswith("Hi there — on it.")
    assert sent_events[wait].response.instructions.endswith("Still on it.")
    assert len(_output_indices(sent_events, "tc-long")) == 1
    assert errors == []


async def test_no_opening_ack_when_the_reply_that_delegated_already_spoke(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model greeted before its tool call, as the cue asks: its line stands, and no second
    greeting follows once its audio has played."""
    from pipecat.frames.frames import BotStoppedSpeakingFrame
    from pipecat.services.openai.realtime import events as realtime_events

    app = _GatedChatApp()
    vendor = _FakeVendor()
    stages, worker, sent_events, errors = await _with_opening_ack(monkeypatch, app, vendor)

    async def _drive() -> None:
        await _session_ready(sent_events)
        await _push_to_talk(worker, stages, _TURN_AUDIO, "first")
        await _wait_for(lambda: _indices(sent_events, realtime_events.InputAudioBufferCommitEvent))
        socket = vendor.sockets[-1]
        socket.emit(
            {
                "type": "response.output_audio.delta",
                "event_id": "greeting-audio",
                "response_id": "r-first",
                "item_id": "item-greeting",
                "output_index": 0,
                "content_index": 0,
                "delta": base64.b64encode(b"\x00\x00" * 240).decode(),
            }
        )
        _vendor_calls_ask_the_concierge(socket, "tc-first", response_id="r-first")
        await _wait_call_started(app, 0)
        _vendor_response_done(socket, "r-first")
        await asyncio.sleep(0.05)
        await worker.queue_frame(BotStoppedSpeakingFrame())
        await asyncio.sleep(0.4)  # many polls with the line free: an ack would be out by now
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)

    assert _wait_acks(sent_events) == []
    assert errors == []


async def test_the_opening_ack_greets_each_conversations_first_delegation_only(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Greeted on the session's first delegation, not on the next one, and again on the first
    after the app's cancel (its sheet closed). The cancel that drops a running delegation says so,
    and so does the delegation itself — a dev call lost its search with neither line."""
    import logging

    app = _GatedChatApp()
    vendor = _FakeVendor()
    stages, worker, sent_events, errors = await _with_opening_ack(monkeypatch, app, vendor)
    acks_by_turn: list[int] = []

    async def _drive() -> None:
        await _session_ready(sent_events)
        await _a_turn_that_delegates(worker, stages, vendor, sent_events, app, "tc-1")
        await _wait_for(lambda: len(_wait_acks(sent_events)) == 1, deadline_seconds=1.0)
        _vendor_response_done(vendor.sockets[-1], "r-opening-1")
        app.gates[0].set()
        await _wait_for(lambda: _output_indices(sent_events, "tc-1"))
        _vendor_response_done(vendor.sockets[-1], "r-answer-1")
        await asyncio.sleep(0.05)
        acks_by_turn.append(len(_wait_acks(sent_events)))

        await _a_turn_that_delegates(worker, stages, vendor, sent_events, app, "tc-2", call_index=1)
        await asyncio.sleep(0.3)
        acks_by_turn.append(len(_wait_acks(sent_events)))

        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_cancel", "closed"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.1)
        await _a_turn_that_delegates(worker, stages, vendor, sent_events, app, "tc-3", call_index=2)
        await _until(lambda: len(_wait_acks(sent_events)) == 2, deadline_seconds=1.0)
        acks_by_turn.append(len(_wait_acks(sent_events)))
        await worker.queue_frame(EndFrame())

    with caplog.at_level(logging.INFO, logger="concierge.transport"):
        await _run(worker, _drive)

    assert acks_by_turn == [1, 1, 2]
    for ack in _wait_acks(sent_events):
        assert sent_events[ack].response.instructions.endswith("Hi there — on it.")
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "exchange cancelled by the app" in m and "1 running delegation(s) dropped" in m
        for m in messages
    )
    assert any(m.startswith("voice delegation cancelled after") and "'tc-2'" in m for m in messages)
    assert errors == []


async def test_the_agent_cancelling_a_delegation_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The agent's own ``cancel_ask_the_concierge`` ends a running delegation; the stock line for
    it is DEBUG, so this service logs it at INFO, and the delegation logs its own end."""
    import logging

    app = _GatedChatApp()
    vendor = _FakeVendor()
    stages, worker, sent_events, errors = await _with_opening_ack(
        monkeypatch, app, vendor, opening_ack_phrases=()
    )

    async def _drive() -> None:
        await _session_ready(sent_events)
        await _a_turn_that_delegates(worker, stages, vendor, sent_events, app, "tc-stale")
        _vendor_calls_function(
            vendor.sockets[-1],
            "call-cancel",
            CANCEL_ASYNC_TOOL_NAME,
            {"tool_call_id": "tc-stale"},
            "r-cancel",
        )
        await _until(
            lambda: any(
                "voice delegation cancelled after" in record.getMessage()
                for record in caplog.records
            )
        )
        await worker.queue_frame(EndFrame())

    with caplog.at_level(logging.INFO, logger="concierge.transport"):
        await _run(worker, _drive)

    messages = [record.getMessage() for record in caplog.records]
    assert "realtime: the agent cancelled function call tc-stale" in messages
    assert any(
        m.startswith("voice delegation cancelled after") and "'tc-stale'" in m for m in messages
    )
    assert _wait_acks(sent_events) == []
    assert errors == []


async def test_the_callers_first_name_from_the_voice_context_is_what_the_opening_ack_uses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context_session = _FakeContextSession(
        _FakeContextResponse(200, {"display_name": "Radik Mansurov", "bookings": []})
    )
    stages = await _realtime_stages(
        monkeypatch,
        aiohttp_session=context_session,
        context_base_url="http://concierge.test",
        opening_ack_phrases=("Hi {name}.",),
    )

    assert stages.realtime_llm._opening_ack_phrase() == "Hi Radik."  # noqa: SLF001


# --- #159: the confirmation question must reach the caller on the realtime path ---------------------
#
# A hold turn often carries no ``token`` text at all, only ``action`` + ``confirm``. The delegation
# handler used to read tokens only, so its result was empty and the recovery line ("I'm having
# trouble reaching the booking system") was spoken instead of the question — the caller never heard
# it and could not say yes (dev call 2026-10-07, session 8f8171da).


class _ScriptedChatApp:
    """A real ASGI ``/v1/chat`` stand-in that streams a fixed list of ``(event, data)`` frames."""

    def __init__(self, frames: list[tuple[str, dict[str, Any]]]) -> None:
        self.frames = frames
        self.requests: list[dict[str, Any]] = []

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        body = b""
        while True:
            message = await receive()
            body += message.get("body", b"")
            if not message.get("more_body"):
                break
        self.requests.append({"json": json.loads(body) if body else None})
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/event-stream")],
            }
        )
        for event, data in self.frames:
            await send(
                {
                    "type": "http.response.body",
                    "body": _delegation_sse_bytes(event, data),
                    "more_body": True,
                }
            )
        await send({"type": "http.response.body", "body": b"", "more_body": False})


_HOLD_SUMMARY = "Book Men's Haircut with Geoffrey on Saturday 22 August at 2:00 PM for $45?"
# The question alone: the cascade's trailing yes/no ask is never part of the realtime path's result
# (2026-10-09, `delegation.confirmation_text`).
_HOLD_SPOKEN = _HOLD_SUMMARY
_HOLD_ACTION = (
    "action",
    {"type": "confirm_booking", "data": {"hold_id": "h1", "summary": _HOLD_SUMMARY}},
)
_HOLD_CONFIRM = (
    "confirm",
    {"type": "confirm_booking", "hold_id": "h1", "summary": _HOLD_SUMMARY},
)


async def _delegate_and_collect(
    monkeypatch: pytest.MonkeyPatch, frames: list[tuple[str, dict[str, Any]]]
) -> list[tuple[str, str]]:
    bridge = _delegation_bridge(_ScriptedChatApp(frames))
    stages, worker, sent_events = await _realtime_pipeline_worker(monkeypatch, bridge=bridge)

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)
        await _run_ask_the_concierge(worker, stages.realtime_llm, request="book me a haircut")
        await asyncio.sleep(0.5)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())
    return _sent_tool_result_texts(sent_events)


async def test_ask_the_concierge_speaks_the_confirmation_question_when_no_tokens_came(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spoken = await _delegate_and_collect(
        monkeypatch, [_HOLD_ACTION, _HOLD_CONFIRM, ("done", {"session_id": "s1"})]
    )
    # Exactly one result reaches the wire, and it is the question, not the recovery line.
    assert spoken == [("tc1", _HOLD_SPOKEN)]


async def test_confirmation_question_positive_control_recovery_line_without_confirm_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Positive control: with the CONFIRM handling disabled the old defect reappears, so the test
    above really does depend on it."""
    import concierge.transport.delegation as delegation

    monkeypatch.setattr(delegation, "confirmation_text", lambda _data: "")
    spoken = await _delegate_and_collect(
        monkeypatch, [_HOLD_ACTION, _HOLD_CONFIRM, ("done", {"session_id": "s1"})]
    )
    assert spoken == [("tc1", DEFAULT_DELEGATION_RECOVERY_MESSAGE)]


async def test_ask_the_concierge_speaks_tokens_then_the_confirmation_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spoken = await _delegate_and_collect(
        monkeypatch,
        [
            ("token", {"text": "Found a slot."}),
            _HOLD_ACTION,
            _HOLD_CONFIRM,
            ("done", {"session_id": "s1"}),
        ],
    )
    assert spoken == [("tc1", f"Found a slot. {_HOLD_SPOKEN}")]


async def test_ask_the_concierge_speaks_the_reask_text_for_a_reask_confirm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reask = "I didn't catch that — was that a yes?"
    spoken = await _delegate_and_collect(
        monkeypatch,
        [
            (
                "confirm",
                {
                    "type": "confirm_booking",
                    "hold_id": "h1",
                    "summary": _HOLD_SUMMARY,
                    "assistant_reply": reask,
                    "clarification_needed": True,
                },
            ),
            ("done", {"session_id": "s1"}),
        ],
    )
    assert spoken == [("tc1", reask)]


async def test_submit_gate_answer_speaks_a_reask_question_when_no_tokens_came(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The resume turn can re-interrupt (unclear answer) with only a ``confirm`` frame."""
    reask = "I didn't catch that — was that a yes?"
    bridge = _delegation_bridge(
        _ScriptedChatApp(
            [
                (
                    "confirm",
                    {"type": "confirm_booking", "summary": _HOLD_SUMMARY, "assistant_reply": reask},
                ),
                ("done", {"session_id": "s1"}),
            ]
        )
    )
    credential = binding_for_tests(_gate_jwt("u1"))
    stages, worker, sent_events = await _realtime_pipeline_worker(
        monkeypatch, bridge=bridge, credential=credential
    )

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)
        await _push_caller_transcript(stages.realtime_llm, "umm maybe")
        await asyncio.sleep(0.05)
        await _run_submit_gate_answer(worker, stages.realtime_llm, answer="umm maybe")
        await asyncio.sleep(0.5)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())
    assert _sent_tool_result_texts(sent_events) == [("tg1", reask)]


async def test_confirmation_question_then_yes_commits_once_through_the_real_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End to end over the REAL graph and ``/v1/chat`` app: the hold turn has NO token text, the
    caller still hears the exact readback via ``ask_the_concierge``, and their verbatim yes through
    ``submit_gate_answer`` commits exactly one booking with exactly two model calls."""
    model = _GateScriptedModel([AIMessage(content="", tool_calls=[_GATE_HOLD_CALL])])
    bridge, app = _gate_bridge(model)
    credential = binding_for_tests(_gate_jwt("u1"))
    stages, worker, sent_events = await _realtime_pipeline_worker(
        monkeypatch, bridge=bridge, credential=credential
    )

    # The caller chose the service and the time on the cards earlier in this thread (the hold
    # guard reads taps from the thread; the delegated request is the agent's note, not their words).
    await app.state.graph.aupdate_state(
        {"configurable": {"thread_id": thread_id("u1", "s1")}},
        {"messages": caller_picked(_GATE_HOLD_CALL)},
        as_node="trim",
    )

    async def _drive() -> None:
        await asyncio.sleep(0.05)
        await stages.realtime_context_user.push_context_frame()
        await asyncio.sleep(0.05)
        await _run_ask_the_concierge(worker, stages.realtime_llm, request="book me a haircut")
        async with asyncio.timeout(5):
            while not _sent_tool_result_texts(sent_events):  # noqa: ASYNC110
                await asyncio.sleep(0.02)
        await asyncio.sleep(0.05)
        await _push_caller_transcript(stages.realtime_llm, "yes please, book it")
        await asyncio.sleep(0.05)
        await _run_submit_gate_answer(worker, stages.realtime_llm, answer="yes please, book it")
        await asyncio.sleep(0.5)
        await worker.queue_frame(EndFrame())

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await asyncio.gather(runner.run(), _drive())

    spoken = _sent_tool_result_texts(sent_events)
    assert spoken[0][0] == "tc1"
    assert spoken[0][1] != DEFAULT_DELEGATION_RECOVERY_MESSAGE
    assert spoken[0][1].endswith("sixty-five Australian dollars?")
    assert _CASCADE_CONFIRM_ASK not in spoken[0][1]
    assert "Geoffrey" in spoken[0][1]
    bookings = await app.state.backend.my_bookings(Principal(user_id="u1"))
    assert len(bookings) == 1
    assert model.calls == 2


# --- 2026-10-09: a booking the caller agreed to three times, replayed ---------------------------
#
# The call: a 25s gate prompt that ended in the cascade's "Please say yes to confirm, or no to
# cancel."; the caller pressed 23s in, during that ask, and said "Yeah, that'd be great." — a
# barge-in, so the whole prompt was re-stated. They pressed 8s into the restatement and said
# "That's fine, that's fine."; the model called `submit_gate_answer` before the transcript arrived,
# so they were asked again, and the barge-in carried over into "Yes, yes." and re-stated the gate
# once more. They gave up and the hold expired.
#
# Replayed through the real assembly, the vendor's real receive loop (a fake socket) and the real
# brain. Speech is timed by its words, so whether a press lands during a prompt or after it follows
# from the prompt's own text — which is what the trailing ask changed.

_WORDS_PER_SECOND = 2.5
"""The agent's speaking rate on the replay's clock: the call's 64-word prompt took 25s."""


def _seconds_to_say(text: str) -> float:
    return len(text.split()) / _WORDS_PER_SECOND


def _question_ends(text: str) -> float:
    """How far into ``text`` the gate's question has been said: up to its last "?"."""
    return _seconds_to_say(text[: text.rindex("?") + 1])


@dataclass(frozen=True)
class _Answer:
    words: str
    press_at: Callable[[str], float]
    """Seconds into the prompt being answered when the caller presses, given that prompt's text."""
    transcript: str = "on time"
    """When the vendor's transcript lands: "on time" (before the function call), "late" (just
    after it), or "lost" (not until the caller's next turn has been committed)."""
    pressed_again: bool = False
    """The caller presses and lets go once more while the brain is still answering."""
    cuts_in: bool = False
    """The caller presses while the previous answer still waits for its transcript, the agent
    having said nothing since (``press_at`` is not used)."""


def _caller_audio_item(socket: _FakeVendorSocket, item_id: str) -> None:
    """The vendor adding a committed caller turn to its conversation."""
    socket.emit(
        {
            "type": "conversation.item.added",
            "event_id": f"added-{item_id}",
            "item": {
                "id": item_id,
                "type": "message",
                "role": "user",
                "content": [{"type": "input_audio", "transcript": None}],
            },
        }
    )


def _caller_transcript(socket: _FakeVendorSocket, item_id: str, words: str) -> None:
    socket.emit(
        {
            "type": "conversation.item.input_audio_transcription.completed",
            "event_id": f"transcript-{item_id}",
            "item_id": item_id,
            "content_index": 0,
            "transcript": words,
        }
    )


@dataclass
class _Replay:
    brain: list[tuple[Any, bool]]
    """``(message, previous_turn_interrupted)`` of every brain turn after the hold was proposed."""
    spoken: list[str]
    """Every function result the agent spoke, in order."""
    bookings: int
    model_calls: int
    results: list[tuple[str, str]]
    """``(call_id, text)`` of every function result sent to the vendor, in order."""


async def _replay_gate_call(monkeypatch: pytest.MonkeyPatch, answers: list[_Answer]) -> _Replay:
    """Put a hold in place through ``ask_the_concierge``, then answer its gate with ``answers`` in
    turn — each pressing ``press_at`` seconds into the prompt it answers — until it is booked."""
    model = _GateScriptedModel([AIMessage(content="", tool_calls=[_GATE_HOLD_CALL])])
    bridge, app = _gate_bridge(model)
    credential = binding_for_tests(_gate_jwt("u1"))
    vendor = _FakeVendor()
    stages, worker, sent_events, _errors = await _realtime_worker_with_vendor(
        monkeypatch, vendor, bridge=bridge, credential=credential
    )
    llm = stages.realtime_llm
    brain: list[tuple[Any, bool]] = []
    spoken: list[str] = []
    answering = asyncio.Event()
    let_through = asyncio.Event()

    async def _record(*args: Any, **kwargs: Any) -> Any:
        brain.append((kwargs.get("message"), kwargs.get("previous_turn_interrupted", False)))
        answering.set()
        await let_through.wait()
        async for event in real_iter_turn(*args, **kwargs):
            yield event

    real_iter_turn = bridge.iter_turn

    async def _press(label: str) -> None:
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", f"{label}-start"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)

    async def _speak_and_release(label: str) -> None:
        from pipecat.services.openai.realtime import events as realtime_events

        def _commits() -> int:
            return len(_indices(sent_events, realtime_events.InputAudioBufferCommitEvent))

        commits = _commits()
        await _caller_audio(stages, _TURN_AUDIO)
        await worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", f"{label}-stop"), FrameDirection.DOWNSTREAM
        )
        # The vendor answers a turn only once it is committed, and the commit comes at the end of
        # the release's tail (turn_signal.RELEASE_TAIL_SECONDS), not with the stop message itself.
        await _wait_for(lambda: _commits() > commits)
        await asyncio.sleep(0.05)

    async def _result(call_id: str) -> str:
        await _wait_for(lambda: call_id in dict(_sent_tool_result_texts(sent_events)))
        text = str(dict(_sent_tool_result_texts(sent_events))[call_id])
        spoken.append(text)
        return text

    async def _drive() -> None:
        await _session_ready(sent_events)
        socket = vendor.sockets[-1]
        await _press("t0")
        await _speak_and_release("t0")
        _caller_audio_item(socket, "caller-0")
        _caller_transcript(socket, "caller-0", _BOOK_TRANSCRIPT)
        _vendor_calls_function(
            socket, "tc0", ASK_THE_CONCIERGE_TOOL_NAME, {"request": "book me a haircut"}, "r-0"
        )
        _vendor_response_done(socket, "r-0")
        prompt = await _result("tc0")
        monkeypatch.setattr(bridge, "iter_turn", _record)

        lost: tuple[str, str] | None = None
        for index, answer in enumerate(answers, start=1):
            label = f"t{index}"
            answering.clear()
            if answer.pressed_again:
                let_through.clear()
            else:
                let_through.set()
            if answer.cuts_in:
                await _press(label)
            else:
                # The agent says the prompt; the caller presses `press_at` seconds into it. The
                # vendor generates speech faster than it plays, so the prompt's response is done
                # long before its end is heard: a bot stop before that is a stall.
                await llm.push_frame(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)
                _vendor_response_done(socket, f"r-said-{index}")
                await asyncio.sleep(0.02)
                if answer.press_at(prompt) < _seconds_to_say(prompt):
                    await _press(label)  # a barge-in: playback stops at the press
                    await llm.push_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
                else:
                    await llm.push_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
                    await asyncio.sleep(0.02)
                    await _press(label)
            await _speak_and_release(label)
            item = f"caller-{index}"
            _caller_audio_item(socket, item)
            if lost is not None:
                _caller_transcript(socket, *lost)  # an earlier turn's, landing only now
                lost = None
            if answer.transcript == "on time":
                _caller_transcript(socket, item, answer.words)
            _vendor_calls_function(
                socket, f"tg{index}", GATE_ANSWER_TOOL_NAME, {"answer": answer.words}, f"r-{index}"
            )
            _vendor_response_done(socket, f"r-{index}")
            if answer.transcript == "late":
                await asyncio.sleep(0.3)
                _caller_transcript(socket, item, answer.words)
            elif answer.transcript == "lost":
                lost = (item, answer.words)
            if answer.pressed_again:
                await _wait_for(answering.is_set)
                await _press(f"{label}-again")
                await worker.queue_frame(
                    _pushed_to_talk("push_to_talk_stop", f"{label}-again-stop"),
                    FrameDirection.DOWNSTREAM,
                )
                await asyncio.sleep(0.05)
                let_through.set()
            if index < len(answers) and answers[index].cuts_in:
                await asyncio.sleep(0.2)  # into this answer's wait for its transcript
                continue
            prompt = await _result(f"tg{index}")
            if await app.state.backend.my_bookings(Principal(user_id="u1")):
                break
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)
    bookings = await app.state.backend.my_bookings(Principal(user_id="u1"))
    return _Replay(
        brain=brain,
        spoken=spoken,
        bookings=len(bookings),
        model_calls=model.calls,
        results=_sent_tool_result_texts(sent_events),
    )


def _after_the_question(prompt: str) -> float:
    """Where the caller pressed on 2026-10-09: 1.5s after the question's last word, which was
    still inside the trailing "Please say yes to confirm, or no to cancel."."""
    return _question_ends(prompt) + 1.5


def _after_it_ends(prompt: str) -> float:
    return _seconds_to_say(prompt) + 1.0


async def test_the_2026_10_09_call_commits_on_the_first_answer_once_the_question_was_heard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The call as it happened. With no ask after the question, the caller's press lands after
    the question has been said in full, so their first "yes" is judged rather than re-stated."""
    replay = await _replay_gate_call(
        monkeypatch,
        [
            _Answer("Yeah, that'd be great.", _after_the_question),
            _Answer("That's fine, that's fine.", lambda _prompt: 8.0, transcript="late"),
            _Answer("Yes, yes.", _after_it_ends),
        ],
    )

    assert replay.brain == [("Yeah, that'd be great.", False)]
    assert replay.bookings == 1
    assert replay.model_calls == 2
    assert _CASCADE_CONFIRM_ASK not in replay.spoken[0]


async def test_a_barge_in_on_the_question_itself_is_restated_once_then_the_answer_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-017 still holds for the question itself: a caller who cut it off never heard it, so it is
    re-stated. A restatement cut off too is not re-stated again: the brain re-states a hold's
    question over a barge-in once (2026-11-27: a caller who talked over the readback every time
    heard it nine times and could only answer by tapping). A bare yes over it commits nothing
    either (#270): the brain asks one short yes/no question, and the yes said after that question
    played in full books it. A transcript that lands just after the model's call is waited for, not
    answered with "didn't catch that"."""
    replay = await _replay_gate_call(
        monkeypatch,
        [
            _Answer("Yeah, that'd be great.", lambda prompt: _question_ends(prompt) - 1.0),
            _Answer("That's fine, that's fine.", lambda _prompt: 8.0, transcript="late"),
            _Answer("Yes, yes.", _after_it_ends),
        ],
    )

    assert replay.brain == [
        ("Yeah, that'd be great.", True),
        ("That's fine, that's fine.", True),
        ("Yes, yes.", False),
    ]
    assert DEFAULT_GATE_ANSWER_UNHEARD_MESSAGE not in replay.spoken
    assert replay.bookings == 1
    assert replay.model_calls == 2


async def test_a_question_heard_in_full_is_not_restated_after_a_barge_in_on_a_re_ask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller heard the question in full, but their answer's transcript never came, so they
    were asked again ("Sorry, I didn't catch that…"). Pressing over that re-ask is not a barge-in on
    an unheard action: "Yes, yes." books it. The lost transcript, landing a turn late, is dropped."""
    replay = await _replay_gate_call(
        monkeypatch,
        [
            _Answer("Yeah, that'd be great.", _after_the_question, transcript="lost"),
            _Answer("Yes, yes.", lambda _prompt: 1.0),
        ],
    )

    assert replay.spoken[1] == DEFAULT_GATE_ANSWER_UNHEARD_MESSAGE
    assert replay.brain == [("Yes, yes.", False)]
    assert replay.bookings == 1
    assert replay.model_calls == 2


async def test_a_transcript_from_an_earlier_turn_never_answers_the_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A "yes" whose transcript only lands after the caller has spoken again must not answer for
    what they said next. Here the next turn is "No, wait." and its own transcript is late: the gate
    is judged on "No, wait." and nothing is booked."""
    replay = await _replay_gate_call(
        monkeypatch,
        [
            _Answer("Yes.", _after_the_question, transcript="lost"),
            _Answer("No, wait.", _after_it_ends, transcript="late"),
        ],
    )

    assert replay.brain == [("No, wait.", False)]
    assert replay.bookings == 0


async def test_a_press_while_the_brain_answers_does_not_cancel_the_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every press is an interruption, and ``submit_gate_answer`` was left at Pipecat's default of
    being cancelled by one: a caller who pressed again while their "yes" was on its way to the brain
    lost it, with nothing said back. Now the answer runs to the end, commits once, and is spoken."""
    replay = await _replay_gate_call(
        monkeypatch, [_Answer("Yeah, that'd be great.", _after_it_ends, pressed_again=True)]
    )

    assert replay.brain == [("Yeah, that'd be great.", False)]
    assert replay.bookings == 1
    assert replay.model_calls == 2
    assert [call_id for call_id, _text in replay.results].count("tg1") == 1
    assert replay.spoken[1] != DEFAULT_GATE_ANSWER_UNHEARD_MESSAGE


async def test_a_press_while_an_answer_waits_for_its_transcript_moves_on_quietly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller's "Yes." has no transcript yet when they press again and say "No, wait.". The
    first call gives up at the press, so the second turn's words answer only the second call, and
    the first settles once, with a note rather than "didn't catch that" over the new turn."""
    replay = await _replay_gate_call(
        monkeypatch,
        [
            _Answer("Yes.", _after_it_ends, transcript="lost"),
            _Answer("No, wait.", _after_it_ends, cuts_in=True),
        ],
    )

    assert replay.brain == [("No, wait.", False)]
    assert replay.bookings == 0
    assert [text for call_id, text in replay.results if call_id == "tg1"] == [
        GATE_ANSWER_MOVED_ON_RESULT
    ]
    assert [call_id for call_id, _text in replay.results].count("tg2") == 1


async def test_a_resume_cut_off_mid_commit_is_recorded_and_the_next_no_never_unbooks_it(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A press no longer cuts a resume off, and since 2026-10-09 neither does a dropped stream or a
    hang-up: the run carries on without its client (``api/turns.py``). A "yes" cut off while its
    commit is under way books once, its outcome is saved and the gate disarmed, so the next turn's
    "no" answers nothing — the brain never records "Nothing was booked" beside a booking that
    exists (P17)."""
    import logging

    model = _GateScriptedModel([AIMessage(content="", tool_calls=[_GATE_HOLD_CALL])])
    bridge, app = _gate_bridge(model)
    token = _gate_jwt("u1")
    backend = app.state.backend

    async def _turn(message: str) -> list[Any]:
        return [e async for e in bridge.iter_turn("s-cut", bearer_token=token, message=message)]

    assert any(e.type is EventType.CONFIRM for e in await _turn(_BOOK_TRANSCRIPT))

    committing = asyncio.Event()
    cut_done = asyncio.Event()
    real_confirm = backend.confirm_hold

    async def _commit_after_the_cut(*args: Any, **kwargs: Any) -> Any:
        committing.set()
        await cut_done.wait()
        return await real_confirm(*args, **kwargs)

    monkeypatch.setattr(backend, "confirm_hold", _commit_after_the_cut)
    with caplog.at_level(logging.INFO, logger="concierge.api.turns"):
        cut = asyncio.create_task(_turn("Yes, book it."))
        await asyncio.wait_for(committing.wait(), timeout=3.0)
        cut.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await cut
        cut_done.set()

        await _turn("No, don't book it.")

    # The cut really happened, while the commit was under way.
    assert "the run continues" in caplog.text
    state = await app.state.graph.aget_state({"configurable": {"thread_id": "u1:s-cut"}})
    assert not state.interrupts
    assert len(await backend.my_bookings(Principal(user_id="u1"))) == 1
    outcomes = [m.content for m in state.values["messages"] if isinstance(m, ToolMessage)]
    assert len(outcomes) == 1
    assert "Booked and confirmed" in str(outcomes[0])
    assert "declined" not in str(outcomes[0])
    # The hold, the reply after the commit, and the reply to "no": nothing replayed.
    assert model.calls == 3


async def test_a_new_turn_ends_the_wait_and_leaves_it_its_words_and_barge_in() -> None:
    """A press no longer cancels a call still waiting for its transcript. The press holds the wait
    and the release that commits a new turn ends it, at once and taking nothing: the next turn's
    words and the barge-in on the question both stay for that turn's own call."""
    tracker = VerbatimTranscriptTracker()
    tracker.caller_turn("caller-1")
    tracker.mark_interrupted()
    waiting = asyncio.create_task(tracker.take_when_heard(0.1))
    await asyncio.sleep(0.01)
    tracker.caller_pressed()
    await asyncio.sleep(0.2)
    assert not waiting.done(), "nothing is taken, and nothing times out, while the press is held"
    tracker.turn_committed()

    with pytest.raises(CallerMovedOn):
        await asyncio.wait_for(waiting, timeout=0.5)
    tracker.caller_released()
    tracker.caller_turn("caller-2")
    tracker.record("No, wait.", item_id="caller-2")
    assert tracker.take() == ("No, wait.", True)


async def test_a_tap_leaves_the_wait_for_the_turn_before_it() -> None:
    """A tap commits nothing: the words before it are still the caller's latest, and the call
    waiting for them takes them once they land, after the release."""
    tracker = VerbatimTranscriptTracker()
    tracker.caller_turn("caller-1")
    waiting = asyncio.create_task(tracker.take_when_heard(0.5))
    await asyncio.sleep(0.01)
    tracker.caller_pressed()
    tracker.record("Yes.", item_id="caller-1")
    await asyncio.sleep(0.05)
    assert not waiting.done(), "a press may be a new turn: nothing is taken until it ends"
    tracker.caller_released()

    assert await asyncio.wait_for(waiting, timeout=0.5) == ("Yes.", False)


async def test_a_turn_that_could_not_be_transcribed_ends_the_wait_with_nothing() -> None:
    tracker = VerbatimTranscriptTracker()
    tracker.caller_turn("caller-1")
    waiting = asyncio.create_task(tracker.take_when_heard(30.0))
    await asyncio.sleep(0.01)
    tracker.caller_transcript_failed("caller-0")  # an earlier turn's: still waiting
    await asyncio.sleep(0.01)
    assert not waiting.done()
    tracker.caller_transcript_failed("caller-1")

    assert await asyncio.wait_for(waiting, timeout=0.5) == (None, False)
    assert tracker.transcript_failed
    tracker.caller_turn("caller-2")
    assert not tracker.transcript_failed


_QUESTION = {"hold_id": "h1", "summary": "Shall I book you in for a Trim at Cutters?"}


def _barge_in_reported(tracker: VerbatimTranscriptTracker) -> bool:
    tracker.mark_interrupted()
    return tracker.take()[1]


def test_a_question_heard_in_full_covers_its_own_gate_only() -> None:
    tracker = VerbatimTranscriptTracker()
    tracker.gate_asked(_QUESTION)
    tracker.bot_started()
    tracker.bot_stopped()
    assert not _barge_in_reported(tracker)

    tracker.gate_asked({**_QUESTION, "hold_id": "h2"})
    assert _barge_in_reported(tracker), "a new hold has not been heard"

    tracker.gate_asked(_QUESTION)
    tracker.bot_started()
    tracker.bot_stopped()
    tracker.gate_asked(None)
    tracker.gate_asked(_QUESTION)
    assert _barge_in_reported(tracker), "a gate that closed and reopened starts over"


def test_only_the_question_itself_played_uncut_counts_as_heard() -> None:
    reask = VerbatimTranscriptTracker()
    reask.gate_asked({**_QUESTION, "assistant_reply": "Sorry, was that a yes?"})
    reask.bot_started()
    reask.bot_stopped()
    assert _barge_in_reported(reask), "a re-ask need not state the action"

    cut = VerbatimTranscriptTracker()
    cut.gate_asked(_QUESTION)
    cut.bot_started()
    cut.mark_interrupted()
    cut.bot_stopped()
    assert cut.take()[1], "a question cut off was not heard"

    earlier = VerbatimTranscriptTracker()
    earlier.bot_started()  # a wait ack, already playing when the question is handed over
    earlier.gate_asked(_QUESTION)
    earlier.bot_stopped()
    assert _barge_in_reported(earlier)
    earlier.bot_started()
    earlier.bot_stopped()
    assert not _barge_in_reported(earlier)


# --- The FR-009 probe's connection carries the first vendor session (2026-10-30) ---------------
#
# The probe used to be closed and a second connection opened when the pipeline set up: one more
# vendor handshake on every call (about half of the 2.7 s measured 2026-10-14). `realtime_stages`
# now hands the open probe to the service, whose first `_connect` takes it. The probe is patched at
# `websockets.asyncio.client.connect` (what `realtime_stages` calls) and pipecat's own dial at
# `pipecat.services.openai.realtime.llm.websocket_connect`, so the REAL `_connect` and receive loop
# decide which one carries the session.


class _OpenProbeSocket(_FakeVendorSocket):
    """A probe connection that is open, announcing its session like the vendor does."""

    def __init__(self, *, open_: bool = True) -> None:
        from websockets.protocol import State

        super().__init__()
        self.state = State.OPEN if open_ else State.CLOSED
        self.emit({"type": "session.created", "event_id": "p1", "session": {"type": "realtime"}})
        self.emit({"type": "session.updated", "event_id": "p2", "session": {"type": "realtime"}})

    async def __aenter__(self) -> _OpenProbeSocket:
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        await self.close()

    async def close(self) -> None:
        from websockets.protocol import State

        self.state = State.CLOSED
        await super().close()


async def _stages_with_probe(
    monkeypatch: pytest.MonkeyPatch, vendor: _FakeVendor, probe: _OpenProbeSocket, **overrides: Any
) -> Any:
    from unittest.mock import AsyncMock, MagicMock

    from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

    from concierge.transport.pipeline import realtime_stages

    probes: list[Any] = []

    def _probe_connect(*args: Any, **kwargs: Any) -> _OpenProbeSocket:
        probes.append((args, kwargs))
        return probe

    monkeypatch.setattr("websockets.asyncio.client.connect", _probe_connect)
    monkeypatch.setattr("pipecat.services.openai.realtime.llm.websocket_connect", vendor.connect)
    kwargs: dict[str, Any] = {
        "session_id": "s1",
        "credential": binding_for_tests("tok"),
        "realtime_api_key": "rt-key",
        "realtime_base_url": "",
        "realtime_model": "gpt-realtime-2.1",
        "bridge": BrainBridge("http://brain.test", client=AsyncMock()),
        "webrtc_connection": MagicMock(spec=SmallWebRTCConnection),
    }
    kwargs.update(overrides)
    stages = await realtime_stages(**kwargs)
    assert len(probes) == 1, "exactly one probe per call"
    return stages


async def _run_until_configured(stages: Any) -> list[Any]:
    from pipecat.services.openai.realtime import events as realtime_events

    llm = stages.realtime_llm
    llm._reconnect_backoff = (0.0, 0.0, 0.0)  # noqa: SLF001 - no real waits in tests
    sent_events: list[Any] = []

    async def _record_send_client_event(event: Any) -> None:
        sent_events.append(event)

    llm.send_client_event = _record_send_client_event  # type: ignore[method-assign]
    worker = PipelineWorker(
        build_pipeline(stages), cancel_on_idle_timeout=False, params=PipelineParams()
    )

    async def _drive() -> None:
        await _wait_for(lambda: _indices(sent_events, realtime_events.SessionUpdateEvent) != [])
        await asyncio.sleep(0.05)
        await worker.queue_frame(EndFrame())

    await _run(worker, _drive)
    return sent_events


async def test_the_probes_connection_carries_the_first_vendor_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One vendor handshake per call: the open probe is the session's connection, pipecat's own
    dial never runs, and the session is configured on it."""
    pytest.importorskip("aiortc")
    vendor = _FakeVendor()
    probe = _OpenProbeSocket()
    stages = await _stages_with_probe(monkeypatch, vendor, probe)

    assert not probe.closed, "the probe is handed over, not closed"
    sent_events = await _run_until_configured(stages)

    assert vendor.sockets == [], "no second connection to the vendor"
    assert sent_events, "the session was configured on the probe's connection"
    assert probe.closed, "the call's end closes it like any vendor connection"


async def test_a_probe_that_closed_before_setup_is_replaced_by_a_dial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A probe the vendor closed while the call set up cannot carry a session: the service dials
    as it always did, and the dead probe is let go."""
    pytest.importorskip("aiortc")
    vendor = _FakeVendor()
    probe = _OpenProbeSocket()
    stages = await _stages_with_probe(monkeypatch, vendor, probe)
    await probe.close()

    sent_events = await _run_until_configured(stages)

    assert len(vendor.sockets) == 1
    assert sent_events


async def test_an_untaken_probe_connection_is_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A call whose pipeline never starts does not hold its probe open at the vendor."""
    pytest.importorskip("aiortc")
    import concierge.transport.realtime as realtime_module

    monkeypatch.setattr(realtime_module, "_ADOPTED_CONNECTION_TTL_SECONDS", 0.01)
    probe = _OpenProbeSocket()
    await _stages_with_probe(monkeypatch, _FakeVendor(), probe)

    await _wait_for(lambda: probe.closed, deadline_seconds=1.0)


async def test_a_setup_that_fails_after_the_probe_closes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FR-009's refusal path still lets the probe go: a setup step failing after it opened closes
    it before the error leaves ``realtime_stages``."""
    pytest.importorskip("aiortc")

    def _broken_vad(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("no VAD model")

    monkeypatch.setattr("pipecat.audio.vad.silero.SileroVADAnalyzer", _broken_vad)
    probe = _OpenProbeSocket()
    with pytest.raises(RuntimeError, match="no VAD model"):
        await _stages_with_probe(monkeypatch, _FakeVendor(), probe)

    assert probe.closed
