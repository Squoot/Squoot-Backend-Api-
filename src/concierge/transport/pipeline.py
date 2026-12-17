"""Assembles the voice pipeline: transport → VAD → turn signal → OpenAI Realtime → transport.

The realtime fast agent (`realtime-voice-front` #92/#94/#95, FR-001/FR-002/FR-007/FR-008/FR-009,
ADR-0014) is the only pipeline this module builds:

    SmallWebRTC transport (in)
      → Silero VAD (kept — per-stream silence-gating; never drives end-of-turn)
      → push-to-talk turn signal (``PushToTalkTurnSignal`` — RTVI client message → turn frames)
      → credential refresh (``CredentialRefreshProcessor`` — RTVI ``credential_refresh``)
      → client metrics (``ClientMetricsProcessor`` — RTVI ``client_metrics`` → the call's trace)
      → confirmation card (``ConfirmCardProcessor`` — the armed hold's card, and a tap on it)
      → delegation context, user side (``LLMUserAggregator``)
      → gate-answer transcript capture (``TranscriptCaptureProcessor``)
      → OpenAI Realtime (``ConciergeRealtimeLLMService`` — caller audio in, spoken audio out)
      → delegation context, assistant side (``LLMAssistantAggregator``)
      → fast-lane latency (``FastLaneLatencyProcessor``)
      → SmallWebRTC transport (out)

The STT → brain bridge → TTS cascade (ADR-0012) this module also used to build,
switched off behind ``voice_realtime_enabled``, was removed on 2026-10-12; ADR-0014 supersedes
ADR-0012.

Every stage is a plain constructor argument (:class:`PipelineStages`), so this module never
hard-constructs a vendor inline — tests build a :class:`PipelineStages` out of fakes and pass it to
:func:`build_pipeline` directly; :func:`realtime_stages` is the only place real vendor stages
(SmallWebRTC/Silero/OpenAI Realtime) are constructed, and it is never called by
:func:`build_pipeline` itself.

**Push-to-talk (#21):** the smart-turn end-of-turn model (``LocalSmartTurnAnalyzerV3``, ~18 MB/
session) is never constructed for any session — the user's control release is the sole authority
for end-of-turn (FR-015), and while the control is not held, ambient audio never produces a turn
(FR-016) because ``turn_signal.py`` drops it before it reaches the vendor. Barge-in (2026-08-21)
is driven by that same control: ``turn_signal`` broadcasts the interruption itself on the press,
because :class:`~pipecat.turns.user_start.external_user_turn_start_strategy.ExternalUserTurnStartStrategy`
is built with ``enable_interruptions=False``. One trigger, one authority — pressing to talk cuts
playback, which is also what stops the bot's own voice from being heard as the caller's.

INV-001: nothing in this module reasons, touches tools, or resolves identity. It only wires frame
processors together in the documented order.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pipecat.frames.frames import Frame, TTSAudioRawFrame, UserStoppedSpeakingFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.user_stop import ExternalUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies

from concierge.observability.conversation_log import ConversationRecorder
from concierge.transport.bridge import BrainBridge
from concierge.transport.confirm_card import ConfirmCardProcessor
from concierge.transport.credentials import VoiceCredentialBinding
from concierge.transport.delegation import (
    ASK_THE_CONCIERGE_SCHEMA,
    DEFAULT_DELEGATION_TIMEOUT_SECONDS,
    register_ask_the_concierge,
)
from concierge.transport.gate_answer import (
    GATE_ANSWER_SCHEMA,
    TranscriptCaptureProcessor,
    VerbatimTranscriptTracker,
    register_submit_gate_answer,
)
from concierge.transport.heard import PlaybackGaps
from concierge.transport.line_conversation import (
    BrainSeeder,
    BrainSessionId,
    ChatBoundaryProcessor,
    ConversationReader,
    HistorySwitch,
    LineConversation,
    SwitchListener,
)
from concierge.transport.rtvi import ClientMetricsProcessor, CredentialRefreshProcessor
from concierge.transport.telemetry import (
    ClockFn,
    FastLaneTurnLatency,
    TurnLatencyLog,
)
from concierge.transport.turn_signal import (
    PushToTalkStoppedSpeakingFrame,
    PushToTalkTurnSignal,
)

if TYPE_CHECKING:
    import aiohttp
    from pipecat.audio.vad.vad_analyzer import VADAnalyzer
    from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

    from concierge.conversation_history import HistoryMessage

__all__ = ["PipelineStages", "build_pipeline", "realtime_stages"]

_WEBRTC_SAMPLE_RATE = 16_000
"""One sample rate for the whole voice path, pinned rather than negotiated.

16 kHz is ample for speech; the cost of a mismatch is silence with no error, so every stage that
can be told a rate is told this one."""

DEFAULT_TURN_STOP_TIMEOUT_SECONDS = 0.15
"""How often the delegation context's ``ExternalUserTurnStopStrategy`` re-checks, after the
release, whether the caller's transcript has arrived so its turn can close. Pipecat's default is
0.5s; a short tick keeps the context's view of a turn close behind the release."""


@dataclass(slots=True)
class PipelineStages:
    """Injectable stage instances for one voice pipeline.

    Every field is a constructed instance (or ``None`` where a stage is optional), never a class —
    so a test builds this out of fakes and :func:`build_pipeline` never has to know or care whether
    a stage is real or fake. ``vad_analyzer`` is the analyzer object (not the enclosing processor);
    ``build_pipeline`` wraps it in the matching Pipecat processor itself.

    There is deliberately no ``turn_analyzer`` field (#21, FR-015/FR-016): end-of-turn is the
    push-to-talk control signal, never an inference model.
    """

    transport: BaseTransport
    vad_analyzer: VADAnalyzer
    realtime_llm: FrameProcessor
    """The realtime fast-agent LLM stage (`realtime-voice-front` #92/#94, FR-001/FR-002), e.g. an
    :class:`~pipecat.services.openai.realtime.llm.OpenAIRealtimeLLMService`: the whole front half
    of the pipeline, since a speech-to-speech service turns caller audio directly into spoken
    output. ``realtime_stages`` is the only place this is set to a real vendor instance.
    """
    session_id: str
    credential: VoiceCredentialBinding
    """The session's identity binding (#9, FR-009/FR-010/FR-011, INV-003).

    A binding rather than a bare token string: the token is read fresh per delegation through
    :meth:`~concierge.transport.credentials.VoiceCredentialBinding.bearer_token`, so a refresh
    accepted mid-call takes effect on the very next brain call and an expired credential raises
    instead of being forwarded. A string captured at construction can neither expire nor be
    replaced.
    """
    turn_latency_log: TurnLatencyLog | None = None
    """Per-turn latency sink (`realtime-voice-front` #97, FR-010): :func:`build_pipeline` wires it
    into ``FastLaneLatencyProcessor``. No log injected, no metric, no crash.
    """
    fast_lane_clock: ClockFn = time.monotonic
    """Clock for fast-lane TTFA timing (#97), following the ``ClockFn`` convention (injected,
    defaulting to ``time.monotonic``) so tests drive it with a fake sequence rather than a real
    sleep.
    """
    realtime_context_user: FrameProcessor | None = None
    """The delegation context's USER-side aggregator (`realtime-voice-front` #98, FR-011/FR-012/
    FR-013), e.g. an :class:`~pipecat.processors.aggregators.llm_response_universal.
    LLMUserAggregator` from an :class:`~pipecat.processors.aggregators.llm_response_universal.
    LLMContextAggregatorPair`. ``None`` (the default) leaves it out.

    Both this and :attr:`realtime_context_assistant` exist because ``ask_the_concierge``'s spoken
    result depends on Pipecat's OWN context-aggregator machinery, not on anything this repo builds:
    a completed delegation's result only reaches the realtime service's wire (and so gets spoken)
    once the assistant-side aggregator turns a ``FunctionCallResultFrame`` into a
    ``build_final_result_message`` (``processors/aggregators/async_tool_messages.py:209``) in the
    context ``realtime_llm`` delivers from — see ``delegation.py``'s module docstring, verified
    against the installed package before this was wired in, and ``transport/realtime.py`` point 4
    for why the service, not the aggregator's own context push, decides when it is sent. Without
    this pair sitting around ``realtime_llm`` in the pipeline, a delegation still RUNS (the handler
    still calls the brain and gets a result) but is never spoken — the wire event that would carry
    it to the caller is never produced. ``realtime_stages`` is the only place a real pair is
    constructed.
    """
    realtime_context_assistant: FrameProcessor | None = None
    """The delegation context's ASSISTANT-side aggregator — see :attr:`realtime_context_user`."""
    gate_answer_transcript_capture: FrameProcessor | None = None
    """The ``submit_gate_answer`` tool's verbatim-transcript capture stage (`realtime-voice-front`
    #92/#99, FR-015/FR-016/FR-017, INV-003), e.g. a
    :class:`~concierge.transport.gate_answer.TranscriptCaptureProcessor`. ``None`` (the default)
    leaves it out.

    Placement is load-bearing (see that class's own docstring): the realtime vendor pushes a
    caller's :class:`~pipecat.frames.frames.TranscriptionFrame` UPSTREAM from ``realtime_llm``, so
    this stage must sit somewhere upstream of it to ever observe one — but ``LLMUserAggregator``
    (:attr:`realtime_context_user`) CONSUMES every ``TranscriptionFrame`` it sees rather than
    forwarding it upstream (verified against the installed package), so this stage must sit
    IMMEDIATELY before ``realtime_llm`` — downstream of ``realtime_context_user``, when present, not
    upstream of it — or a verbatim transcript would never reach it at all.
    :func:`build_pipeline` places it exactly there. ``realtime_stages`` is the only place a real one
    is constructed.
    """
    call_flow: ConversationRecorder | None = None
    """The call's recorder (``observability/call_flow.py``): the push-to-talk stage logs each step
    of the call on it. ``None`` logs nothing."""
    turn_signal: PushToTalkTurnSignal | None = None
    """The push-to-talk stage, built by ``realtime_stages`` so the runner can ask whether a press
    is open before it cuts one (T-18, T-11). ``None`` makes :func:`build_pipeline` build its own."""
    metrics_clock: ClockFn = time.monotonic
    """The monotonic clock the per-call one-metrics-message-per-second limit reads (FR-074),
    following the ``ClockFn`` convention so tests drive it with a fake rather than a real sleep."""
    confirm_card: FrameProcessor | None = None
    """The confirmation card stage (2026-10-15), e.g. a
    :class:`~concierge.transport.confirm_card.ConfirmCardProcessor`: the armed hold's card goes to
    the app, and a tap on it resumes the gate. ``None`` (the default) leaves it out, and a spoken
    answer is the only one. :func:`build_pipeline` places it with the other client-message stages,
    upstream of ``realtime_llm`` so its interruption reaches the service and the output.
    ``realtime_stages`` is the only place a real one is constructed."""
    chat_boundary: FrameProcessor | None = None
    """The chat boundaries (D3), a :class:`~concierge.transport.line_conversation.
    ChatBoundaryProcessor`: the app's ``chat_open``/``chat_close`` move the line to another
    conversation at the next press, with no redial. ``None`` leaves it out, and those messages pass
    through unanswered. :func:`build_pipeline` places it between VAD and the turn signal, so the
    synthetic cancel and the switch it sends ahead of a press reach every stage before the press."""


def _external_strategies(turn_stop_timeout_seconds: float) -> ExternalUserTurnStrategies:
    # Explicit since Pipecat 1.12, whose default is True: the push-to-talk press is the only
    # barge-in trigger (turn_signal.py), so no strategy may broadcast an interruption of its own.
    # `ExternalUserTurnStrategies.__post_init__` overwrites both lists, so the stop timeout is
    # applied after construction rather than passed through it.
    strategies = ExternalUserTurnStrategies(enable_interruptions=False)
    strategies.stop = [ExternalUserTurnStopStrategy(timeout=turn_stop_timeout_seconds)]
    return strategies


class FastLaneLatencyProcessor(FrameProcessor):
    """T-015/T-016 (`realtime-voice-front` #97, FR-010): fast-lane time-to-first-audio, measured
    from the caller's turn ending to the realtime service's first spoken audio.

    Placed AFTER ``realtime_llm`` (:func:`build_pipeline`), immediately before
    ``transport.output()``, purely by frame-flow position: ``OpenAIRealtimeLLMService.
    process_frame`` forwards every frame it does not consume downstream unconditionally (including
    ``UserStoppedSpeakingFrame``, ``turn_signal.py``'s own end-of-turn signal), and it pushes each
    ``TTSAudioRawFrame`` it produces downstream too — so one processor sitting downstream of it sees
    both without needing to sit upstream of anything or duplicate a frame.

    ``UserStoppedSpeakingFrame`` marks the turn's end (release, not the earlier
    ``push_to_talk_start`` — TTFA is measured from when the caller stopped talking). It reaches this
    stage at the end of the release's tail, with the commit; a
    :class:`~concierge.transport.turn_signal.PushToTalkStoppedSpeakingFrame` carries when the release
    message arrived (``released_at``, on this stage's clock), and the measurement starts there, so
    the tail the caller waits through is counted. Any other end-of-turn frame starts it on
    arrival. The FIRST
    ``TTSAudioRawFrame`` reaching this stage after that closes the measurement; the mark is cleared
    immediately so a turn is never recorded twice and a later frame in the same reply (the second,
    third, ... audio chunk) is inert. A turn that produces no audio at all (e.g. ended by
    ``EndFrame`` mid-call) simply never records — there is no timeout/flush path here.

    Every other frame is forwarded unchanged, in both content and timing — this stage never delays,
    drops, or mutates anything in the audio/turn path; it only observes and records.

    INV-001: no reasoning, no tool access, no identity — this only measures elapsed time between two
    frame types Pipecat already defines and records it through the existing telemetry channel.
    """

    def __init__(
        self,
        *,
        session_id: str,
        turn_latency_log: TurnLatencyLog | None,
        clock: ClockFn = time.monotonic,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self._session_id = session_id
        self._turn_latency_log = turn_latency_log
        # NOT `self._clock`: FrameProcessor's own base class already owns that attribute (its
        # BaseClock for internal metrics timing) — shadowing it broke Pipecat's own frame handling
        # ("'SystemClock' object is not callable") the first time this was tried.
        self._latency_clock = clock
        self._turn_ended_at: float | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, UserStoppedSpeakingFrame):
            released_at = (
                frame.released_at if isinstance(frame, PushToTalkStoppedSpeakingFrame) else None
            )
            self._turn_ended_at = released_at if released_at is not None else self._latency_clock()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, TTSAudioRawFrame) and self._turn_ended_at is not None:
            ttfa_seconds = self._latency_clock() - self._turn_ended_at
            # Cleared before the sink call, not after: a sink raising must never leave this turn
            # able to be recorded twice on a later audio chunk.
            self._turn_ended_at = None
            if self._turn_latency_log is not None:
                self._turn_latency_log.record_fast_lane_turn(
                    FastLaneTurnLatency(
                        session_id=self._session_id,
                        turn_id=uuid.uuid4().hex,
                        time_to_first_audio_seconds=ttfa_seconds,
                    )
                )
            await self.push_frame(frame, direction)
            return

        await self.push_frame(frame, direction)


def build_pipeline(stages: PipelineStages) -> Pipeline:
    """Assemble the pipeline in the fixed stage order, from already-constructed stage instances.

    This function never constructs a vendor stage itself (see :func:`realtime_stages` for that) —
    it only wires the given instances together, so a caller can swap any single stage (a fake
    transport or vendor service in tests, ...) without touching this function. The pipeline
    returned is ``transport in → VAD → [chat boundary →] push-to-talk turn signal → credential refresh → client
    metrics → [confirm card →] [context user →] [transcript capture →] realtime_llm [→ context
    assistant] → fast-lane latency → transport out``.

    **``turn_signal`` is not optional.** ``realtime_stages`` constructs the vendor service with
    server-side turn detection OFF (``turn_detection=False`` — see that function's docstring), and
    the installed vendor code (``services/openai/realtime/llm.py``) makes the control-driven
    contract explicit — with detection disabled, ``_handle_user_stopped_speaking`` is what commits
    the input audio buffer and requests a response (``InputAudioBufferCommitEvent`` +
    ``ResponseCreateEvent``), and it fires only on a plain ``UserStoppedSpeakingFrame`` reaching the
    service. Nothing else produces one. Without ``turn_signal`` upstream, no frame would ever tell
    the vendor a turn ended, and — because a realtime service is a straight-through audio pipe —
    raw microphone audio would also stream to the vendor continuously, unbracketed (FR-016's
    ambient-audio hazard, ``turn_signal.py``'s module docstring). ``PushToTalkTurnSignal`` solves
    both: it emits ``UserStartedSpeakingFrame``/``UserStoppedSpeakingFrame`` on the RTVI
    push-to-talk press/release (exactly what ``_handle_user_stopped_speaking`` above consumes) and
    drops every raw ``InputAudioRawFrame`` while the control is not held, so the vendor never
    receives audio it wasn't pressed to hear. The Silero VAD frames
    (``VADUserStartedSpeakingFrame``/``VADUserStoppedSpeakingFrame``) are inert to the realtime
    service — ``OpenAIRealtimeLLMService.process_frame`` does not special-case them.

    **Playback-cut (FR-008) reuses the SAME trigger, not a second one.** ``turn_signal`` calls
    ``broadcast_interruption()`` on every ``push_to_talk_start`` (turn_signal.py's own 2026-08-21
    barge-in fix, restored for exactly this acoustic-echo failure class). Pipecat's
    ``InterruptionFrame`` is a system frame every processor — the realtime service included — reacts
    to in its base ``process_frame``; ``OpenAIRealtimeLLMService`` additionally handles it directly
    (``_handle_interruption``), which truncates/cancels the in-flight response and, with turn
    detection disabled, also clears the vendor's input audio buffer. (Its speech-preroll replay is
    switched off — in this pipeline it could only replay the previous hold; see
    ``transport/realtime.py``.) One press, one authority.
    """
    # `realtime-voice-front` #98 (FR-011/FR-012/FR-013): the delegation context-aggregator pair
    # sits immediately around `realtime_llm` — see `PipelineStages.realtime_context_user`'s
    # docstring for why this is load-bearing (a completed `ask_the_concierge` result is never
    # spoken without it) and `realtime_stages` for where the real pair is constructed. Optional, so
    # a test that omits both fields builds the bare
    # `transport -> turn_signal -> realtime_llm -> latency -> transport` pipeline.
    middle: list[FrameProcessor] = [stages.realtime_llm]
    if stages.gate_answer_transcript_capture is not None:
        # `realtime-voice-front` #99 (FR-015/FR-016/FR-017, INV-003): inserted IMMEDIATELY
        # before `realtime_llm` — i.e. AFTER `realtime_context_user` below, when both are
        # present. This placement is load-bearing, not arbitrary: `LLMUserAggregator` (the
        # delegation context pair's user-side aggregator, `realtime_context_user`) CONSUMES
        # every `TranscriptionFrame` it sees rather than forwarding it upstream (verified
        # against the installed package, ``processors/aggregators/llm_response_universal.py``'s
        # own `_handle_transcription` branch) — a capture stage placed upstream of it would
        # never observe the caller's verbatim words at all. Sitting directly adjacent to
        # `realtime_llm` is the only position that sees the frame before anything else can
        # consume it, regardless of whether the delegation context pair is wired in for this
        # session (see `TranscriptCaptureProcessor`'s own docstring for the full placement
        # argument).
        middle.insert(0, stages.gate_answer_transcript_capture)
    if stages.realtime_context_user is not None:
        middle.insert(0, stages.realtime_context_user)
    if stages.realtime_context_assistant is not None:
        middle.append(stages.realtime_context_assistant)
    return Pipeline(
        [
            stages.transport.input(),
            VADProcessor(vad_analyzer=stages.vad_analyzer),
            # D3: ahead of the turn signal, so a press that moves the line to another conversation
            # reaches it after the cancel and the switch this stage sends first.
            *([stages.chat_boundary] if stages.chat_boundary is not None else []),
            stages.turn_signal
            if stages.turn_signal is not None
            else PushToTalkTurnSignal(call_flow=stages.call_flow),
            # Applies the client's `credential_refresh` to the session's binding — without this
            # stage a refresh was dropped and every delegation after the dial-time token's 15
            # minutes spoke the recovery message. Anywhere downstream of Pipecat's own
            # RTVIProcessor sees the client message.
            CredentialRefreshProcessor(stages.credential, session_id=stages.session_id),
            # Records the client's `client_metrics` on the call's trace (FR-039), allowlisted and
            # bounded (FR-072..FR-074); every other client message passes through (FR-040).
            ClientMetricsProcessor(stages.call_flow, clock=stages.metrics_clock),
            # The confirmation card (2026-10-15): the app's `confirm_card_shown`/`a2ui_action`
            # reach it here, like every client message above, and a tap over the bot's speech cuts
            # it through the realtime service and the output below, as a press does.
            *([stages.confirm_card] if stages.confirm_card is not None else []),
            *middle,
            # T-015/T-016 (#97, FR-010): AFTER realtime_llm, not before — see
            # FastLaneLatencyProcessor's own docstring for why this position sees both the
            # forwarded UserStoppedSpeakingFrame and every TTSAudioRawFrame the service emits.
            # The assistant aggregator (when present) forwards both frame types unchanged, same
            # as every other processor here, so its presence never moves this stage's view.
            FastLaneLatencyProcessor(
                session_id=stages.session_id,
                turn_latency_log=stages.turn_latency_log,
                clock=stages.fast_lane_clock,
            ),
            stages.transport.output(),
        ]
    )


def _conversation_seed(
    realtime_llm: Any,
    preload: Any,
    user_location: tuple[float, float] | None,
    messages: Callable[[], Awaitable[Sequence[HistoryMessage]]],
) -> Callable[[], Awaitable[None]]:
    """What a vendor session of this call is seeded with: the caller-context item, then the
    conversation's earlier messages (``messages``, awaited when the session opens) as one item.
    The line's first session and a session the line moved to another conversation with (D3) are
    seeded the same way."""
    from concierge.voice_preload import build_history_seed_item, build_seed_conversation_items

    async def _seed() -> None:
        # R7: the instructions go with every `session.update` (`Settings.system_instruction`, set
        # in `realtime_stages`), where the vendor reads them as the session's own. A copy in the
        # conversation as well was the prompt twice, once outside the instructions slot. Only the
        # caller-context item, when there is one, is seeded.
        items = build_seed_conversation_items(
            preload, include_instructions=False, user_location=user_location
        )
        continued = await messages()
        history_item = build_history_seed_item(continued) if continued else None
        if history_item is not None:
            items.append(history_item)
        for item in items:
            from pipecat.services.openai.realtime.events import ConversationItemCreateEvent

            await realtime_llm.send_client_event(ConversationItemCreateEvent(item=item))

    return _seed


def _seed_realtime_session_on_start(
    realtime_llm: Any,
    preload: Any,
    user_location: tuple[float, float] | None = None,
    continued: Sequence[HistoryMessage] = (),
) -> None:
    """Wrap ``realtime_llm.start`` so the seed items are sent on the SAME connect this session will
    only ever perform once, strictly before ``StartFrame`` propagates to any downstream stage.

    ``start(frame)`` is called by the pipeline exactly once at session setup, and Pipecat only
    advances a frame to the NEXT processor after the current one's ``process_frame``/``start``
    returns — ``realtime_llm`` sits downstream of the transport, VAD, and turn-signal stages in the
    assembled pipeline (:func:`build_pipeline`), so no ``InputAudioRawFrame`` can reach this service
    (there is nothing upstream of it to originate one before its own ``start`` has returned) —
    seeding here therefore happens-before the first caller audio frame is processed (T-004),
    provably from the frame order Pipecat itself guarantees, not from a race won by timing.

    Sends the seed ``ConversationItem``s directly via ``send_client_event`` (the real, public wire
    method every other write in ``services/openai/realtime/llm.py`` uses) rather than through an
    ``LLMContextFrame`` — the context-frame path triggers ``_create_response()`` unconditionally on
    its first frame, which would make the fast agent speak before the caller ever presses
    push-to-talk. Seeding is silent by construction: it adds items to the vendor's conversation
    state without asking it to respond to them.

    ``continued`` (`concierge-chat-history` FR-020): the earlier messages of a conversation the
    caller opened from history, seeded after the caller-context item as one item
    (``voice_preload.build_history_seed_item``, capped). A replacement vendor session gets them too.
    """

    async def _continued() -> Sequence[HistoryMessage]:
        return continued

    _seed = _conversation_seed(realtime_llm, preload, user_location, _continued)
    real_start = realtime_llm.start

    async def _start_and_seed(frame: Any) -> None:
        await real_start(frame)
        await _seed()

    realtime_llm.start = _start_and_seed
    # A replacement vendor session (`transport/realtime.py`) starts from the same seed.
    realtime_llm.set_session_seed(_seed)


async def realtime_stages(
    *,
    session_id: str,
    credential: VoiceCredentialBinding,
    realtime_api_key: str,
    realtime_base_url: str,
    realtime_model: str,
    bridge: BrainBridge,
    webrtc_connection: SmallWebRTCConnection,
    aiohttp_session: aiohttp.ClientSession | None = None,
    context_base_url: str = "",
    turn_latency_log: TurnLatencyLog | None = None,
    clock: ClockFn = time.monotonic,
    user_location: tuple[float, float] | None = None,
    caller_timezone: str | None = None,
    delegation_timeout_seconds: float = DEFAULT_DELEGATION_TIMEOUT_SECONDS,
    vendor_rotate_after_seconds: float | None = None,
    location_accuracy_m: float | None = None,
    location_status: str | None = None,
    voice_session_id: str | None = None,
    wait_ack_after_seconds: float | None = None,
    wait_ack_phrases: Sequence[str] = (),
    opening_ack_phrases: Sequence[str] = (),
    input_transcription_model: str | None = None,
    input_transcription_language: str | None = None,
    input_transcription_prompt: str | None = None,
    call_flow: ConversationRecorder | None = None,
    gaps: PlaybackGaps | None = None,
    release_tail_seconds: float | None = None,
    continued: Sequence[HistoryMessage] = (),
    conversation: LineConversation | None = None,
    read_conversation: ConversationReader | None = None,
    seed_brain: BrainSeeder | None = None,
    on_switch: SwitchListener | None = None,
    on_history_switch: HistorySwitch | None = None,
    card_sent: Callable[[dict[str, Any]], None] | None = None,
) -> PipelineStages:
    """Construct the realtime fast-agent :class:`PipelineStages` (`realtime-voice-front` #92/#94,
    FR-001/FR-002/FR-009, ADR-0014).

    The ONLY place a real :class:`~pipecat.services.openai.realtime.llm.OpenAIRealtimeLLMService`
    is constructed, never called by :func:`build_pipeline` itself, so the pipeline stays
    swappable/fakeable stage by stage.

    ``turn_latency_log``/``clock`` (`realtime-voice-front` #97, FR-010/T-015): forwarded straight
    onto the returned :class:`PipelineStages` (``turn_latency_log``/``fast_lane_clock``) for
    :func:`build_pipeline` to wire into ``FastLaneLatencyProcessor``. They default to
    ``None``/``time.monotonic``, so a call without a log injected simply measures nothing rather
    than raising. ``clock`` also stamps the caller's release in the turn signal, so the measurement
    starts there. ``release_tail_seconds`` is the turn signal's release tail
    (``turn_signal.RELEASE_TAIL_SECONDS`` when ``None``; the runner passes
    ``Settings.voice_release_tail_seconds``).

    **FR-007 — vendor-side automatic turn detection is OFF.** The service is constructed with
    ``session_properties.audio.input.turn_detection=False`` through its own real, documented
    ``Settings`` path — never by reaching into the constructed instance and setting an attribute
    after the fact. ``services/openai/realtime/llm.py`` treats ``False`` here as a distinct,
    supported state from ``None`` (``_is_turn_detection_disabled``, ~line 527): ``None`` leaves the
    vendor's own server-VAD default active, ``False`` is the explicit opt-out into manual mode,
    where the vendor commits the input buffer and starts a response only when it is told a turn
    ended (``_handle_user_stopped_speaking``, ~line 573) rather than deciding that itself. That is
    the load-bearing half of keeping the push-to-talk control authoritative for end-of-turn in the
    realtime path too (FR-015's principle, carried over from `voice-concurrency-control` #21) — with
    detection left on, the vendor's own server VAD would race the control for who ends the turn.

    ``realtime_base_url`` follows ``Settings.realtime_base_url``'s own documented convention: empty
    means "the vendor's own default", so it is only forwarded as a constructor argument when
    non-empty — passing an empty string through would override a real default with a URL that
    connects nowhere.

    **FR-009 — refuse a session the vendor cannot speak through, at connect, not after.** The
    vendor's own ``_connect()`` (``services/openai/realtime/llm.py``) swallows a failed handshake
    into an ``ErrorFrame`` pushed *into* an already-running pipeline — by the time that frame would
    surface, the session has already been admitted, which is exactly the outcome FR-009 forbids. So
    this function performs its OWN reachability probe — a real WebSocket handshake attempt against
    the exact URL/model the service will use — and lets a failure raise, before ever returning a
    :class:`PipelineStages`. A probe that succeeds is not closed: it is handed to the service
    (``ConciergeRealtimeLLMService.adopt_connection``), whose first ``_connect()`` carries the session
    on it, so a call pays for one vendor handshake rather than two. The caller (``runner.py``'s
    ``_run_voice_session``) already treats any
    exception raised while building stages as a setup failure: the session is recorded
    :attr:`~concierge.transport.session.TerminationReason.ERROR` and the connection is refused
    (never a half-admitted call that goes on to sit in silence) — the SAME existing mechanism every
    other stage-construction failure already goes through, not a second one.

    ``bridge`` is the ONE process-wide :class:`~concierge.transport.bridge.BrainBridge` (FR-028's
    convention): both brain tools (``ask_the_concierge``, ``submit_gate_answer``) reach ``/v1/chat``
    through it.

    **Preload seeding (`realtime-voice-front` #96, FR-003/FR-004/FR-005/FR-006).** Before returning,
    this function wraps ``realtime_llm.start`` so that, once the vendor websocket connects (the real
    ``start`` — never bypassed), the session is seeded with ``ConversationItem``s of role
    ``system``/``user`` (``services/openai/realtime/events.py:273``) BEFORE any caller audio frame
    can reach the service — ``StartFrame`` is the first frame any Pipecat stage receives, ahead of
    every ``InputAudioRawFrame``, so seeding inside the wrapped ``start`` satisfies T-004's ordering
    by construction rather than by a race against the transport.

    The session's instructions are ``voice_preload.realtime_voice_instructions()`` (T-009), sent as
    ``Settings.system_instruction`` with every ``session.update`` rather than as a seed item (R7) —
    imported from ``voice_preload``, not from ``concierge.brain`` directly: this module (like every other ``transport/`` module) may never
    import the brain package (INV-001, the AST guard). The ``user`` item carries identity + upcoming
    bookings fetched from the brain-side context endpoint (FR-004: the ``Principal`` that content is
    resolved from is built and stays entirely server-side — this function only ever forwards the
    caller's already-verified ``access_token``, never a claim, role, or scope, mirroring
    ``transport/bridge.py``'s own reach into ``/v1/chat``).

    ``aiohttp_session``/``context_base_url`` are both optional. With either left unset,
    :func:`~concierge.voice_preload.fetch_voice_context` is never called and the session seeds no
    item at all, its instructions alone — the exact "context endpoint unavailable" degrade the spec's contract
    table requires, reached here through the same code path a real fetch failure takes rather than a
    special case.

    **Delegation (`realtime-voice-front` #98, FR-011/FR-012/FR-013).** This function is also the
    ONE place :data:`~concierge.transport.delegation.ASK_THE_CONCIERGE_SCHEMA` is advertised
    (``session_properties.tools``) and :func:`~concierge.transport.delegation.
    register_ask_the_concierge` is called — mirroring every other "constructed once here, wired by
    ``build_pipeline``" stage in this module. The returned :class:`PipelineStages` carries the
    delegation context-aggregator pair in ``realtime_context_user``/``realtime_context_assistant``;
    see those fields' own docstrings for why the pair (not just the registered handler) is required
    for a delegation result to actually be spoken. ``user_location``/``delegation_timeout_seconds``
    are forwarded straight to :func:`~concierge.transport.delegation.register_ask_the_concierge`,
    as is ``voice_session_id`` — the id the voice session's own log lines carry, for the
    delegation's (``session_id`` stays the brain thread). ``call_flow`` is the call's recorder,
    given to both brain tools and the gate-answer tracker.

    ``card_sent`` (`concierge-chat-history` FR-049): told each confirmation card the app is sent,
    with its payload — the call's history writer (:meth:`~concierge.transport.history.
    ConversationHistory.card_sent`), which records a hold's card once, after the reply that asked
    it. ``None``, the default for direct callers and a call with history off, records none.
    """
    from pipecat.adapters.schemas.tools_schema import ToolsSchema
    from pipecat.audio.vad.silero import SileroVADAnalyzer
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.aggregators.llm_response_universal import (
        LLMContextAggregatorPair,
        LLMUserAggregatorParams,
    )
    from pipecat.services.openai.realtime import events as realtime_events
    from pipecat.transports.base_transport import TransportParams
    from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
    from websockets.asyncio.client import connect as websocket_connect

    from concierge.transport.realtime import ConciergeRealtimeLLMService
    from concierge.voice_preload import realtime_voice_instructions

    transport = SmallWebRTCTransport(
        webrtc_connection,
        TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=_WEBRTC_SAMPLE_RATE,
            audio_out_sample_rate=_WEBRTC_SAMPLE_RATE,
        ),
    )
    # NFR-001: building the media stack is synchronous work on the shared event loop; hand the loop
    # back between the heavy constructions so no one stall is their sum.
    await asyncio.sleep(0)

    # Empty-string-means-vendor-default (Settings.realtime_base_url's own convention) — only
    # override the vendor's own default when a real value was configured.
    service_kwargs: dict[str, Any] = {
        "api_key": realtime_api_key,
        # `realtime-voice-front` #98 (FR-014): `LLMService.__init__`'s own default is `False` —
        # without this, the vendor-injected `cancel_ask_the_concierge` tool (and its system
        # instructions) never gets advertised at all, even though `ask_the_concierge` is
        # registered `cancel_on_interruption=False` below. Verified against the installed
        # package: with this left at its default, calling the built-in cancel tool logs "not in
        # the currently advertised tool set" and does nothing — FR-014's abandonment path would
        # be silently unreachable.
        "enable_async_tool_cancellation": True,
    }
    if realtime_base_url:
        service_kwargs["base_url"] = realtime_base_url
    # `realtime-voice-front` #98/#99 (FR-011/FR-015): the ONLY tools advertised to the fast agent.
    # No `hold_*`/`confirm_booking` — or any brain tool at all — is ever added here
    # (INV-001/INV-005): this array is principal-independent and identical for every caller,
    # `docs/VOICE-REALTIME.md` §5.3. The delegation context below carries the SAME schema: a
    # context's tools replace the session's in every session update made from it, so a context
    # without them (as it once was) dropped the vendor-injected cancel tool's schema with a warning.
    realtime_tools = ToolsSchema(standard_tools=[ASK_THE_CONCIERGE_SCHEMA, GATE_ANSWER_SCHEMA])
    delegation_context = LLMContext(tools=realtime_tools)
    # The caller's own words, transcribed by the vendor (`Settings.voice_realtime_input_
    # transcription_model`). Without a transcription model the vendor sends no
    # `input_audio_transcription` events, so no `TranscriptionFrame` exists: the client never gets
    # `user-transcription`, and `submit_gate_answer` has no verbatim words to send the gate
    # (gate_answer.py), so it asks every spoken answer again. A transcript asks for no response of
    # its own: the context it lands in only sends waiting function results (transport/realtime.py,
    # point 4). `None`, the default for direct callers, leaves transcription off.
    # The language and prompt go to the vendor with it: without a language the transcription model
    # guesses per turn and turns short English answers into another language's words, which the
    # gate then cannot read as a yes (`Settings.voice_realtime_input_transcription_*`).
    audio_input = realtime_events.AudioInput(
        turn_detection=False,
        transcription=(
            realtime_events.InputAudioTranscription(
                model=input_transcription_model,
                language=input_transcription_language or None,
                prompt=input_transcription_prompt or None,
            )
            if input_transcription_model
            else None
        ),
    )
    # The vendor service plus push_to_talk_cancel handling, no stale pre-roll replay, and its own
    # delivery of function results from `delegation_context` — see `transport/realtime.py`. Same
    # constructor, same Settings.
    realtime_llm = ConciergeRealtimeLLMService(
        context=delegation_context,
        # How long one vendor session may run before it is replaced at a quiet moment; `None` (the
        # default for direct callers) only replaces a vendor session that ends on its own.
        rotate_after_seconds=vendor_rotate_after_seconds,
        # Said while a delegation runs long (`Settings.voice_realtime_wait_ack_*`); `None` or no
        # phrases, the default for direct callers, keeps the line quiet as before.
        wait_ack_after_seconds=wait_ack_after_seconds,
        wait_ack_phrases=wait_ack_phrases,
        # Said at once when a conversation's first delegation comes from a silent reply
        # (`Settings.voice_realtime_opening_ack_phrases`); none, the default, leaves it silent.
        opening_ack_phrases=opening_ack_phrases,
        settings=ConciergeRealtimeLLMService.Settings(
            model=realtime_model,
            # R7: the voice prompt as the session's instructions, sent with every `session.update`
            # (a replacement session's too). Unset, the vendor's default instructions ran.
            system_instruction=realtime_voice_instructions(),
            # FR-007: vendor-side automatic turn detection OFF, through the service's own real
            # Settings/session-config path — `turn_detection=False` (not `None`) is the documented
            # opt-out into manual mode (`events.AudioInput.turn_detection`,
            # `OpenAIRealtimeLLMService._is_turn_detection_disabled`). The push-to-talk control
            # (`turn_signal.py`, wired in by `build_pipeline` — see its docstring) becomes the sole end-of-turn authority in its place.
            session_properties=realtime_events.SessionProperties(
                audio=realtime_events.AudioConfiguration(input=audio_input),
                tools=realtime_tools,
            ),
        ),
        **service_kwargs,
    )
    await asyncio.sleep(0)

    # `realtime-voice-front` #98 (FR-011/FR-012/FR-013): register the handler side of the seam —
    # `ASK_THE_CONCIERGE_SCHEMA` above is what the vendor is told exists; this is what actually runs
    # (in our process, never the vendor's) when it is called. `cancel_on_interruption=False` inside
    # `register_ask_the_concierge` is the entire FR-012 mechanism — see `delegation.py`.
    # The gate-answer tracker (below) hears which gate each brain tool's result asks about, and
    # which vendor item each committed caller turn is — so a gate heard in full is not re-stated
    # and only the current turn's words can answer it (`gate_answer.py`). It also hears a turn the
    # vendor could not transcribe, and when a response ends, so a stall is not a question's end.
    # T-14 (#198, FR-017/FR-018/FR-042): `gaps` is the call's own (the grace window's), so speech
    # that played in a media gap, or while the client reported an audio interruption, is not heard
    # -- by the gate's question and by every reply. Without it only interruptions are seen.
    gate_answer_tracker = VerbatimTranscriptTracker(
        call_flow=call_flow,
        responding=lambda: realtime_llm.responding,
        gaps=gaps if gaps is not None else PlaybackGaps(),
        # T-16 (#200): what the caller missed is said again, by the vendor, on a restore or an
        # interruption's end -- no model call, no brain turn.
        speak=realtime_llm.speak_again,
        # The call's history writer records the gate answers it submits; with none, the brain does.
        history_recorded=card_sent is not None,
    )
    realtime_llm.set_caller_turn_listener(gate_answer_tracker.caller_turn)
    realtime_llm.set_transcription_failed_listener(gate_answer_tracker.caller_transcript_failed)
    # How loud each released hold was, beside its transcript step: a transcript that came back
    # short or empty is told apart from audio too quiet to transcribe (2026-10-15).
    realtime_llm.set_caller_audio_listener(gate_answer_tracker.caller_audio)
    realtime_llm.set_response_done_listener(gate_answer_tracker.response_done)
    # T-17 (#201): what the vendor said in each response, so a re-speak is the reply's words as first
    # delivered and what it said the second time is compared with them.
    realtime_llm.set_response_transcript_listener(gate_answer_tracker.response_transcript)
    realtime_llm.set_hold_expired_listener(gate_answer_tracker.caller_hold_expired)
    # R8/R1: a gate's question waiting for the caller's answer holds off a scheduled vendor-session
    # rotation, and a replacement session is told the question.
    realtime_llm.set_open_gate_source(
        lambda: gate_answer_tracker.awaiting_answer, lambda: gate_answer_tracker.open_question
    )
    # D2: every voice turn goes to the brain thread of the conversation the line is on as it
    # starts; the line moves at a press after a chat boundary (D3).
    brain_session: BrainSessionId = (
        conversation.current_id if conversation is not None else session_id
    )
    register_ask_the_concierge(
        realtime_llm,
        bridge=bridge,
        session_id=brain_session,
        credential=credential,
        user_location=user_location,
        # The device's asserted zone, and only that: the brain looks the caller's PROFILE zone up
        # itself (it holds the principal; this process does not) and prefers it over this.
        caller_timezone=caller_timezone,
        timeout_seconds=delegation_timeout_seconds,
        location_accuracy_m=location_accuracy_m,
        location_status=location_status,
        voice_session_id=voice_session_id,
        on_gate=gate_answer_tracker.gate_asked,
        call_flow=call_flow,
        # The tracker hears the playback, and so what the caller heard of each reply.
        replies=gate_answer_tracker.replies,
        # And it holds the caller's own transcript of the turn, which each delegation sends beside
        # the agent's request, so a date the agent left out still reaches the brain (P12).
        caller_words=gate_answer_tracker.caller_words,
    )

    # `realtime-voice-front` #99 (FR-015/FR-016/FR-017, INV-002/INV-003): register the handler side
    # of the gate-answer seam, mirroring the delegation tool immediately above. The tracker is
    # shared with the `TranscriptCaptureProcessor` wired into `PipelineStages` below — the ONE
    # collaborator that proves a `submit_gate_answer` call carries the caller's own verbatim words
    # rather than anything the fast agent generated (see `gate_answer.py`'s module docstring).
    # 2026-10-15 (dev calls #19 and #22): every spoken yes went untranscribed and nothing could be
    # booked. The card follows the gate the tracker hears of, and a tap on it resumes that gate
    # through the same brain turn a spoken answer takes; its reply is said by the vendor word for
    # word. The two never both resume one hold (`confirm_card.py`).
    confirm_card = ConfirmCardProcessor(
        tracker=gate_answer_tracker,
        bridge=bridge,
        session_id=brain_session,
        credential=credential,
        say=realtime_llm.say_reply,
        # The call's history hears each card sent, so a reopened chat shows it.
        on_card_sent=card_sent,
        user_location=user_location,
        location_accuracy_m=location_accuracy_m,
        location_status=location_status,
        caller_timezone=caller_timezone,
    )
    gate_answer_tracker.on_gate_asked = confirm_card.gate_asked
    register_submit_gate_answer(
        realtime_llm,
        bridge=bridge,
        session_id=brain_session,
        credential=credential,
        tracker=gate_answer_tracker,
        user_location=user_location,
        location_accuracy_m=location_accuracy_m,
        location_status=location_status,
        caller_timezone=caller_timezone,
        card=confirm_card,
    )

    # The delegation context-aggregator pair (`PipelineStages.realtime_context_user`'s docstring
    # explains why this is required, not optional, for a delegation result to be spoken).
    # `realtime_service_mode=True`: this pair sits around a realtime service, not a text LLM —
    # decouples context writes from turn frames, per `LLMContextAggregatorPair`'s own documented
    # contract for this exact pairing. `user_turn_strategies` uses `_external_strategies` (this
    # module's push-to-talk convention) rather than Pipecat's default (which would construct
    # `LocalSmartTurnAnalyzerV3`, the very per-session inference model FR-015/FR-016 removed) —
    # end-of-turn stays the control signal.
    # The pair writes into `delegation_context`, the same context `realtime_llm` delivers from.
    context_pair = LLMContextAggregatorPair(
        delegation_context,
        realtime_service_mode=True,
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=_external_strategies(DEFAULT_TURN_STOP_TIMEOUT_SECONDS)
        ),
    )
    await asyncio.sleep(0)

    # T-004/T-006/degraded-preload: fetch the caller's identity + upcoming bookings from the
    # brain-side context endpoint (FR-004) BEFORE the session ever starts — a fetch failure (no
    # session, no aiohttp_session, endpoint unreachable, 401) degrades to `preload=None` rather than
    # raising, per the spec's contract table (this is NOT the FR-009 vendor-unreachable path below,
    # which DOES refuse the session). `credential.bearer_token()` is the SAME opaque access token
    # every brain turn already forwards — never a subject claim, never a Principal.
    #
    # Seeding as a whole (including the instructions-only item) is gated on ``aiohttp_session``/
    # ``context_base_url`` being given at all — the real entrypoint (``runner.py``) always supplies
    # both, so a live session always seeds; call sites that omit them (every test built before this
    # sub-issue, none of which is about preload) get the pre-existing, unmodified behaviour: no
    # ``send_client_event`` call happens on ``start`` that they did not already expect.
    #
    # FR-024/FR-025/FR-066 (NFR-001): the setup steps run CONCURRENTLY, not in series — the context
    # fetch goes on the wire while the vendor probe runs (a probe that fails still refuses the
    # call, and the in-flight fetch is then cancelled AND awaited so no setup task outlives the
    # refusal), and the Silero model (a blocking ONNX load) is built on a worker thread so it never
    # stalls the shared event loop other live calls run on. One model per call — never shared.
    preload_task: asyncio.Future[Any] | None = None
    if aiohttp_session is not None and context_base_url:
        from concierge.transport.credentials import CredentialExpired
        from concierge.voice_preload import fetch_voice_context

        try:
            token: str | None = credential.bearer_token()
        except CredentialExpired:
            # An already-dead credential at session setup is caught elsewhere (the same check the
            # bridge makes every turn); here it only means no preload rather than a construction
            # failure — the call still proceeds, exactly as an unreachable context endpoint would.
            token = None
        if token is not None:
            preload_task = asyncio.ensure_future(
                fetch_voice_context(
                    aiohttp_session,
                    context_base_url,
                    access_token=token,
                    caller_timezone=caller_timezone,
                )
            )

    vad_task: asyncio.Future[Any] = asyncio.ensure_future(asyncio.to_thread(SileroVADAnalyzer))
    setup_tasks = [t for t in (preload_task, vad_task) if t is not None]
    probe: Any = None
    try:
        # FR-009: probe the exact resolved URL (vendor default or override, with the model query
        # param the service itself appends) BEFORE admitting the session — never the swallowed
        # ``_connect()`` above, which only ever reports failure into an already-running pipeline.
        # The probe is not closed: it is the URL and key the service's own ``_connect()`` would
        # dial, so the service takes it as its first session (``adopt_connection``) and the call
        # pays for one vendor handshake, not two.
        probe = await websocket_connect(
            realtime_llm.base_url,
            additional_headers={"Authorization": f"Bearer {realtime_api_key}"},
        ).__aenter__()
        preload = await preload_task if preload_task is not None else None
        vad_analyzer = await vad_task
    except BaseException:
        for task in setup_tasks:
            task.cancel()
        await asyncio.gather(*setup_tasks, return_exceptions=True)
        if probe is not None:
            await probe.close()
        raise
    realtime_llm.adopt_connection(probe)

    if aiohttp_session is not None and context_base_url:
        # The name an opening ack greets the caller by; the seed already gives it to the vendor.
        realtime_llm.set_caller_name(preload.display_name if preload is not None else None)
    if (aiohttp_session is not None and context_base_url) or continued:
        # `concierge-chat-history` FR-020: a continued conversation is seeded even when the caller
        # context could not be fetched.
        _seed_realtime_session_on_start(realtime_llm, preload, user_location, continued)

    chat_boundary: ChatBoundaryProcessor | None = None
    if conversation is not None:

        def _seed_for(
            messages: Callable[[], Awaitable[Sequence[HistoryMessage]]],
        ) -> Callable[[], Awaitable[None]]:
            return _conversation_seed(realtime_llm, preload, user_location, messages)

        chat_boundary = ChatBoundaryProcessor(
            conversation,
            read_conversation=read_conversation,
            seed_factory=_seed_for,
            seed_brain=seed_brain,
            on_switch=on_switch,
            on_history_switch=on_history_switch,
            # The old conversation's gate is not the new one's: tracker and card forget it.
            gate_reset=lambda: gate_answer_tracker.gate_asked(None, spoken=False),
            call_flow=call_flow,
        )

    return PipelineStages(
        transport=transport,
        vad_analyzer=vad_analyzer,
        session_id=session_id,
        credential=credential,
        realtime_llm=realtime_llm,
        realtime_context_user=context_pair.user(),
        realtime_context_assistant=context_pair.assistant(),
        gate_answer_transcript_capture=TranscriptCaptureProcessor(gate_answer_tracker),
        confirm_card=confirm_card,
        chat_boundary=chat_boundary,
        turn_latency_log=turn_latency_log,
        fast_lane_clock=clock,
        call_flow=call_flow,
        turn_signal=PushToTalkTurnSignal(
            call_flow=call_flow, release_tail_seconds=release_tail_seconds, latency_clock=clock
        ),
    )
