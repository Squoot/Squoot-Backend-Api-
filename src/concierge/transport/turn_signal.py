"""Push-to-talk turn signal (#21, FR-015/FR-016, TC-016/TC-017).

`voice-pipeline` (epic #1) drove end-of-turn from *inference* — VAD start plus a smart-turn model
judging when the user was done. `voice-concurrency-control` (epic #16, ADR-0012 Amendment
2026-08-18) replaces that with **push-to-talk**: the user holds a control to speak and releases it
to send, so the control signal — not inference — is authoritative for both start- and end-of-turn.

This module is the service-side half of that contract. The client (`squoot_ios`, out of surface)
sends two RTVI client messages bracketing a held turn:

- ``push_to_talk_start`` — sent the instant the user presses the control down.
- ``push_to_talk_stop`` — sent the instant the user releases it.

Neither message carries a payload; the message *type* itself is the signal (mirroring how
``rtvi.py`` routes ``credential_refresh`` on type alone, never on content — INV-001/FR-008). On ``push_to_talk_start`` this processor emits
:class:`~pipecat.frames.frames.UserStartedSpeakingFrame`; on ``push_to_talk_stop`` it emits
:class:`~pipecat.frames.frames.UserStoppedSpeakingFrame` — exactly the vocabulary
:class:`~pipecat.turns.user_start.external_user_turn_start_strategy.ExternalUserTurnStartStrategy`
and :class:`~pipecat.turns.user_stop.external_user_turn_stop_strategy.ExternalUserTurnStopStrategy`
already consume (``pipeline.py`` wires ``UserTurnStrategies`` to
:class:`~pipecat.turns.user_turn_strategies.ExternalUserTurnStrategies` for exactly this reason —
no bespoke turn-controller logic lives here or there).

**Placement.** The stage sits immediately after Silero VAD and before everything that consumes
audio or turn frames (``pipeline.py::build_pipeline``): the realtime user-context aggregator, whose
external turn strategies act on the frames emitted here, and the realtime LLM service, which
streams the audio to the vendor. See below for why the audio half of that placement is
load-bearing, not incidental.

**FR-016 — audio gating, not just turn-frame suppression.** It is NOT enough to only translate the
two RTVI message types and rely on ``ExternalUserTurnStrategies`` never looking at VAD frames. The
realtime service appends every audio frame it receives to the vendor's input buffer, and the vendor
transcribes and answers whatever that buffer holds at the commit. Raw microphone audio is not
itself gated by anything upstream, so ambient speech captured while the control is not held would
reach the vendor and be answered as the caller's. This processor therefore also drops every raw
audio frame while the control is not held: the only audio that ever reaches the vendor is audio
sent while a ``push_to_talk_start``/``push_to_talk_stop`` pair brackets it. (The rule dates from
the STT/TTS cascade, ADR-0012, removed 2026-10-12, whose brain-bridge stage submitted a turn on any
final transcript.) Silero VAD sits UPSTREAM of this processor and therefore still sees and
processes every audio frame regardless of hold state — its per-stream state keeps running exactly
as before, deliberately unchanged; only the *downstream* path (the vendor, and therefore
transcripts, and therefore turns) is gated.

**Barge-in — RESTORED here, by the control (2026-08-21).** #21 dropped it: turn strategies drive
interruption in Pipecat, and ``ExternalUserTurnStartStrategy`` then hard-coded
``enable_interruptions=False`` (Pipecat 1.12 made it an argument; ``pipeline.py`` passes False), so
the press is the one trigger. Two live faults
made restoring it necessary rather than a preference:

1. **The caller could not interrupt.** Pressing the control while the bot spoke did nothing to
   playback; the caller talked over a reply they had already decided against, and the bot kept
   going. Waiting out a wrong answer is the single most irritating failure a voice agent has.
2. **The bot's own voice was transcribed as the caller's.** With playback continuing through a
   held control, loudspeaker audio re-entered the microphone (browser AEC does not reliably
   cancel it) and was transcribed — the audio path is only ever fed while the control is held. On
   2026-08-21 a caller pressed to talk mid-reply and the bot's sentence came back as *their* transcript, so the
   gate answered its own question. Cutting playback at the press removes the echo SOURCE, which is
   why this is fixed here and not with a filter downstream.

Rather than fight the strategy, the control does it directly: ``push_to_talk_start`` calls
``broadcast_interruption()`` before emitting its turn frames. That keeps FR-015's principle intact
— the control, not inference, is authoritative — and it is strictly more predictable than VAD
barge-in was, because only a deliberate press can ever trigger it. The strategy stays
``enable_interruptions=False``; there is exactly one interruption trigger in this pipeline, and it
is this line.

**What an interruption does and does not discard.** ``broadcast_interruption()`` cancels in-flight
processing across the pipeline: playback stops, and the realtime service clears the vendor's input
buffer and cancels its in-flight response (``transport/realtime.py``). It does NOT erase
conversation history — the brain owns that. The HTTP stream to the brain is
abandoned, but the brain's run is detached from it (``api/turns.py``): it runs to the end and
checkpoints what it did — the reply, a tool's result, a hold, a commit. (Until 2026-10-09 the run
was cancelled with its stream while the node it was in carried on unsaved, which broke the thread.)
That is deliberate (chosen 2026-08-21): context survives an interruption, and the model is never
left with a hole where its own last turn should be. The reply is then cut to what the caller heard
of it on their next turn (problem 10, ``transport/heard.py`` and ``api/heard.py``): the model used to
believe it had said more than the caller heard.

**The release is also the commit.** With the vendor's turn detection disabled, the realtime
service commits the vendor's input buffer — the vendor then transcribes and answers it — when it
sees the PLAIN :class:`~pipecat.frames.frames.UserStoppedSpeakingFrame`: its
``_handle_user_stopped_speaking`` sends ``InputAudioBufferCommitEvent``. This processor emits that
frame at the end of a release's tail (below) when the press forwarded at least
:data:`MIN_COMMITTABLE_AUDIO_SECONDS` of audio, so the one commit per turn happens at the release,
and only then. OpenAI rejects a buffer under 100ms with ``input_audio_buffer_commit_empty``;
emitted unconditionally (before 2026-09-14), a release that forwarded no audio still commanded a
commit. See the release branch in :meth:`PushToTalkTurnSignal.process_frame`.

**The release's tail (U2, audit 2026-10-14).** The release message overtakes the end of the
caller's speech: it leaves the phone on the data channel the instant the control is let go, while
the last audio frames are still behind the receiver's jitter buffer. Closing the gate at the
message dropped them, clipping the last word or two of every turn. So the gate stays open for
:data:`RELEASE_TAIL_SECONDS` after it; the tail's audio is forwarded and counts toward the commit
floor, and only then do the end-of-turn frames go on, followed by the release message itself, held
back so that everything downstream (the realtime service's hold, the gate's ``caller_released``)
sees the release when the commit happens. The tail ends early, in order, when something cannot wait
for it: a new press (the old release ends first, then the press starts), the call's ``EndFrame``,
a cancel (the release ends first, then the cancel) and a press cut queued before the runner saw the
release (there is nothing left to cut). Each ends it as a release, committed if it reached the
floor: the tail only delays the commit, it never changes which turns commit. A cancel itself has no
tail. :attr:`PushToTalkTurnSignal.press_open` is false from the release message on.

**A release with no press open (U3, audit 2026-10-14)** — a duplicate, or one arriving after a
cancel or a press cut ended its press — passes on and does nothing else: no log, no end-of-turn
frame. It used to run the release again, and since the held-audio count was only reset at the next
press, a duplicate release committed the previous press's audio a second time. The count is now
also reset at every release.

It also DROPS every Silero ``VADUserStartedSpeakingFrame``/``VADUserStoppedSpeakingFrame`` and emits
its own pair instead, at the press and at a committing release. Nothing on the realtime path acts on
them (``ExternalUserTurnStrategies`` never reads them; barge-in is off), but Silero's verdicts land
on whatever pause its timers find — mid-sentence while held, or never after release — so no stage
downstream may take them for the caller's turn boundaries. The pair was the cascade STT's commit
trigger (measured live 2026-08-20: left to Silero, every final transcript landed 5-10 s after the
release); it is kept, inert, so a stage that reads VAD frames sees the control's boundaries.

**Cancel (2026-10-02).** The app holds one session open for as long as it is foregrounded, so
closing the voice sheet (or backgrounding the app) can no longer hang up to stop the bot. It sends
a third message instead, ``push_to_talk_cancel``: abandon the current exchange, keep the line. The
press's interruption is reused to stop playback and the vendor's in-flight response, the gate
closes, and whatever was held is discarded — no end-of-turn frame is emitted, so nothing commits.
A :class:`PushToTalkCancelFrame` follows the interruption downstream for the parts this stage
cannot reach (in the realtime pipeline: a delegation still running, and the vendor-side audio
buffer — see ``transport/realtime.py``).

**The call flow (2026-10-09).** Every press, release and cancel is a call-flow step
(``observability/call_flow.py``), and so is each stretch of bot speech this stage sees go by
upstream — which is what lets a press be told apart from a barge-in, and says how much of the
bot's utterance was played before it was cut. That state is for the log only: the interruption
stays unconditional, for the reason given at the press. Each release and press cut also logs how
many audio frames the press forwarded and the largest gap between two of them (``frames``,
``max_gap_ms``; U4), which shows whether the caller's audio arrived steadily, and each release what
its tail caught (``tail_audio_ms``).

**A press the media path's loss cut short (T-18, #202, FR-020/FR-021).** When the media path goes
down (a close with no hang-up, or an accepted restart offer) the runner queues a
:class:`PressCutFrame`. If a press is open it ends HERE, uncommitted: the gate closes (audio still
arriving is dropped, and so is anything after the restore until a NEW press), the held audio count
is zeroed, its late release finds no press open and commits nothing, and the frame goes on
downstream for the realtime service to drop its copies and clear the vendor's buffer. Unlike a cancel it sends no
interruption and abandons no delegation: the call stays alive (FR-012), only the press is lost.
With no press open the frame ends here and changes nothing.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    SystemFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.frames import RTVIClientMessageFrame

from concierge.observability.conversation_log import ConversationRecorder

__all__ = [
    "MIN_COMMITTABLE_AUDIO_SECONDS",
    "RELEASE_TAIL_SECONDS",
    "RTVI_CLIENT_PUSH_TO_TALK_CANCEL_TYPE",
    "RTVI_CLIENT_PUSH_TO_TALK_START_TYPE",
    "RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE",
    "PressCutFrame",
    "PushToTalkCancelFrame",
    "PushToTalkStoppedSpeakingFrame",
    "PushToTalkTurnSignal",
]

MIN_COMMITTABLE_AUDIO_SECONDS = 0.3
"""The least audio a hold must have forwarded for its release to commit the vendor's input buffer.

OpenAI Realtime rejects a commit of under 100ms (``input_audio_buffer_commit_empty``), surfaced to
the caller as a server error frame. 0.3s is the cascade STT's own floor (ADR-0012, removed
2026-10-12), kept: it clears OpenAI's with margin, and a hold that short carries no answerable
speech. A tap shorter than this commits nothing; the next press's interruption clears what it left
in the vendor's buffer. Audio forwarded during the release's tail counts toward it."""

RELEASE_TAIL_SECONDS = 0.12
"""How long the gate stays open after the release message, for the caller's last words still on
their way (U2, audit 2026-10-14; module docstring).

The release message overtakes the end of the caller's speech: it goes out on the data channel the
instant the control is let go, while the last audio sits behind the receiver's jitter buffer. 0.12s
covers that: 80 ms of buffer lag (prefetch 4 x 20 ms Opus frames once ``jitter.py`` keeps the buffer
at prefetch; 280 ms before it), plus one 20 ms frame the phone may still send after the message, plus
20 ms for decoding, resampling and scheduling. Not more: the commit, and so the reply, waits for the
tail, so every millisecond here is a millisecond of reply latency. The release log's
``tail_audio_ms`` shows what the tail caught."""

RTVI_CLIENT_PUSH_TO_TALK_START_TYPE = "push_to_talk_start"
"""RTVI client message type the app sends the instant the push-to-talk control is pressed."""

RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE = "push_to_talk_stop"
"""RTVI client message type the app sends the instant the push-to-talk control is released.

This is FR-015's authoritative end-of-turn signal — the control release, not any inference."""

RTVI_CLIENT_PUSH_TO_TALK_CANCEL_TYPE = "push_to_talk_cancel"
"""RTVI client message type the app sends, with no payload, when the caller abandons the current
exchange without hanging up — the voice sheet closed or the app backgrounded, possibly mid-hold,
mid-reply, or with a delegation still running. Harmless when nothing is in progress."""


@dataclass
class PushToTalkCancelFrame(SystemFrame):
    """The current exchange was cancelled (``push_to_talk_cancel``); pushed downstream right after
    the cancel's interruption.

    A :class:`~pipecat.frames.frames.SystemFrame` on purpose: system frames travel each
    processor's input queue in order, so this reaches every downstream stage strictly after that
    stage has finished handling the interruption — and an interruption's process-queue reset can
    never drop it the way it drops queued data frames.
    """


@dataclass
class PushToTalkStoppedSpeakingFrame(UserStoppedSpeakingFrame):
    """The end of a push-to-talk turn, carrying when the caller let go.

    Pushed at the end of the release's tail, so the commit waits for the caller's last words; but
    the caller has been waiting since the release message, and ``released_at`` says when that was,
    read from the clock :class:`PushToTalkTurnSignal` was given. ``FastLaneLatencyProcessor``
    (``pipeline.py``) measures the time to first audio from it, so the tail is counted. Every stage
    that acts on a :class:`~pipecat.frames.frames.UserStoppedSpeakingFrame` acts on this one too.
    """

    released_at: float | None = None


@dataclass
class _ReleaseTailElapsedFrame(SystemFrame):
    """Queued to :class:`PushToTalkTurnSignal` by its own timer when a release's tail is up; never
    pushed on.

    A :class:`~pipecat.frames.frames.SystemFrame` so it is handled in order with the caller's audio
    frames: every frame that reached this stage during the tail is forwarded before the release
    ends. ``release`` numbers the release it ends, so a timer that fires late ends nothing else.
    """

    release: int = 0


@dataclass
class PressCutFrame(SystemFrame):
    """The media path went down while a press was open (T-18); pushed downstream by
    :class:`PushToTalkTurnSignal` only when a press WAS open, so it means "drop that press's audio".

    A :class:`~pipecat.frames.frames.SystemFrame` on purpose, like :class:`PushToTalkCancelFrame`:
    it travels in order with the caller's audio frames (also system frames), so none of the cut
    press's audio can pass it.
    """


class PushToTalkTurnSignal(FrameProcessor):
    """Translates push-to-talk RTVI client messages into Pipecat's turn-boundary frames, and gates
    raw audio to the control's hold state (FR-016 — see module docstring for why gating audio,
    not merely suppressing turn frames, is required).

    Placed immediately after Silero VAD and before the realtime context aggregator and LLM
    service (``pipeline.py::build_pipeline``). Every frame this processor does not recognise (i.e.
    not audio, and not the push-to-talk message types — every frame flowing the other direction,
    every other RTVI client message type) is forwarded downstream unchanged in both content and
    timing.
    """

    def __init__(
        self,
        *,
        call_flow: ConversationRecorder | None = None,
        release_tail_seconds: float | None = None,
        latency_clock: Callable[[], float] = time.monotonic,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        # The gate: audio is forwarded while this is set, from the press to the end of the
        # release's tail.
        self._held = False
        self._held_audio_seconds = 0.0
        self._call_flow = call_flow
        self._pressed_at: float | None = None
        self._bot_speaking_since: float | None = None
        self._bot_cut = False
        # The release's tail (U2): set from the release message until the tail ends, with the
        # release message held back to go on after the end-of-turn frames.
        self._release_tail_seconds = (
            RELEASE_TAIL_SECONDS if release_tail_seconds is None else release_tail_seconds
        )
        self._releasing = False
        self._release_number = 0
        self._release_frame: RTVIClientMessageFrame | None = None
        self._release_direction = FrameDirection.DOWNSTREAM
        self._released_held_ms: int | None = None
        # When the release message arrived, on the fast lane's latency clock (not `_clock`, which
        # is the base class's).
        self._latency_clock = latency_clock
        self._released_at: float | None = None
        self._tail_audio_seconds = 0.0
        self._tail_task: asyncio.Task[None] | None = None
        # Per-press audio diagnostics (U4), for the log only.
        self._press_frames = 0
        self._press_max_gap_seconds: float | None = None
        self._last_audio_at: float | None = None

    @property
    def press_open(self) -> bool:
        """Whether a press is open: the runner queues a :class:`PressCutFrame` only then, so a
        media-down moment with no press puts nothing on the pipeline (T-11, EC-016). A released
        press is not open, even while its tail still forwards audio."""
        return self._held and not self._releasing

    @property
    def release_tail_seconds(self) -> float:
        """How long the gate stays open after a release (``RELEASE_TAIL_SECONDS`` unless given)."""
        return self._release_tail_seconds

    def _flow(self, event: str, **fields: Any) -> None:
        if self._call_flow is not None:
            self._call_flow.flow(event, **fields)

    def _played_ms(self) -> int | None:
        if self._bot_speaking_since is None:
            return None
        return round((time.monotonic() - self._bot_speaking_since) * 1000)

    def _held_ms(self) -> int | None:
        if self._pressed_at is None:
            return None
        return round((time.monotonic() - self._pressed_at) * 1000)

    def _audio_received(self) -> dict[str, int | None]:
        """The press's audio frames and the largest gap between two of them (U4): whether the
        caller's audio arrived steadily. ``max_gap_ms`` is left off below two frames."""
        gap = self._press_max_gap_seconds
        return {
            "frames": self._press_frames,
            "max_gap_ms": round(gap * 1000) if gap is not None else None,
        }

    async def cleanup(self) -> None:
        # The base class leaves tasks made with `create_task` to the subclass.
        await self._stop_tail_timer()
        await super().cleanup()  # type: ignore[no-untyped-call]

    async def _stop_tail_timer(self) -> None:
        task, self._tail_task = self._tail_task, None
        if task is not None:
            await self.cancel_task(task)

    async def _end_tail_after(self, release: int) -> None:
        await asyncio.sleep(self._release_tail_seconds)
        # Through this stage's own input queue, behind every audio frame that arrived meanwhile.
        await self.queue_frame(_ReleaseTailElapsedFrame(release=release))

    async def _finish_release(self) -> None:
        """End a released press: close the gate, log the release, then send its end-of-turn frames
        (if it held enough audio) and the release message itself, in that order."""
        release_frame, direction = self._release_frame, self._release_direction
        released_at, self._released_at = self._released_at, None
        committed = self._held_audio_seconds >= MIN_COMMITTABLE_AUDIO_SECONDS
        # State first, before any await: the call's EndFrame is handled on another task, and must
        # find this release already finished rather than finish it twice.
        self._held = False
        self._releasing = False
        self._release_frame = None
        # Ids, counts and enums only (FR-064, FR-080).
        self._flow(
            "release",
            held_ms=self._released_held_ms,
            audio_ms=round(self._held_audio_seconds * 1000),
            committed=committed,
            tail_audio_ms=round(self._tail_audio_seconds * 1000),
            **self._audio_received(),
        )
        # Zeroed here, not only at the next press, so nothing after this release can commit it again.
        self._held_audio_seconds = 0.0
        self._tail_audio_seconds = 0.0
        self._released_held_ms = None
        await self._stop_tail_timer()
        if committed:
            await self.push_frame(
                PushToTalkStoppedSpeakingFrame(released_at=released_at), direction
            )
            await self.push_frame(VADUserStoppedSpeakingFrame(), direction)
        if release_frame is not None:
            await self.push_frame(release_frame, direction)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, _ReleaseTailElapsedFrame):
            if self._releasing and frame.release == self._release_number:
                await self._finish_release()
            return

        if isinstance(frame, EndFrame):
            # The call is ending: a release inside its tail ends now, as it would have before the
            # tail existed, rather than leave its frames and its timer behind.
            if self._releasing:
                await self._finish_release()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, CancelFrame):
            # The pipeline is being torn down: nothing downstream will act on a commit.
            if self._releasing:
                self._held = False
                self._releasing = False
                self._release_frame = None
                await self._stop_tail_timer()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, BotStartedSpeakingFrame | BotStoppedSpeakingFrame):
            # Pushed both ways by the output transport; the upstream copy is the one that passes
            # here. Logged, never acted on.
            if direction == FrameDirection.UPSTREAM:
                if isinstance(frame, BotStartedSpeakingFrame):
                    self._bot_speaking_since = time.monotonic()
                    self._bot_cut = False
                    self._flow("bot_speech_start")
                elif self._bot_speaking_since is not None:
                    self._flow(
                        "bot_speech_end", played_ms=self._played_ms(), interrupted=self._bot_cut
                    )
                    self._bot_speaking_since = None
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, PressCutFrame):
            if self._releasing:
                # Queued before the runner saw the release. The press was already released, so it
                # ends as released, as it did before the tail existed; there is nothing to cut.
                await self._finish_release()
                return
            if self._held:
                # No interruption, no end-of-turn frame: the press just stops existing. Its release
                # (whenever it arrives) finds no press open and commits nothing.
                # Ids, counts and enums only (FR-064, FR-080).
                self._flow(
                    "press_cut",
                    held_ms=self._held_ms(),
                    audio_ms=round(self._held_audio_seconds * 1000),
                    **self._audio_received(),
                )
                self._held = False
                self._held_audio_seconds = 0.0
                self._pressed_at = None
                await self.push_frame(frame, direction)
            return

        if isinstance(frame, RTVIClientMessageFrame):
            if frame.type == RTVI_CLIENT_PUSH_TO_TALK_START_TYPE:
                if self._releasing:
                    # A new press inside the last release's tail: that release ends first, so its
                    # commit and its release message go on ahead of this press's interruption.
                    await self._finish_release()
                self._held = True
                self._held_audio_seconds = 0.0
                self._pressed_at = time.monotonic()
                self._press_frames = 0
                self._press_max_gap_seconds = None
                self._last_audio_at = None
                bot_speaking = self._bot_speaking_since is not None
                self._flow("press", bot_speaking=bot_speaking)
                if bot_speaking:
                    self._bot_cut = True
                    self._flow("barge_in", played_ms=self._played_ms())
                # Barge-in: the press cuts whatever the bot is currently saying, BEFORE any turn
                # frame is emitted. Ordering is load-bearing — audio the caller speaks into this
                # press must never be mixed with playback that is still running, or the bot's own
                # voice lands in this turn's transcript (the 2026-08-21 echo; see module
                # docstring). Unconditional by design: broadcasting when nothing is playing is a
                # no-op, whereas tracking "is the bot speaking?" here would duplicate state this
                # stage cannot see reliably and would fail exactly when it mattered.
                # `broadcast_interruption` is unannotated upstream (Pipecat 1.6.0), which
                # mypy --strict flags as an untyped call in a typed context. Narrow, targeted
                # ignore — the method is Pipecat's own public interruption API.
                await self.broadcast_interruption()  # type: ignore[no-untyped-call]
                await self.push_frame(UserStartedSpeakingFrame(), direction)
                # The control's own VAD start, in place of Silero's (dropped below): inert on the
                # realtime path, kept so a stage that reads VAD frames sees the control's boundary.
                await self.push_frame(VADUserStartedSpeakingFrame(), direction)
                # The RTVIClientMessageFrame itself still carries no information anything
                # downstream needs (the type label alone was the signal) — but it is forwarded
                # anyway, so any future consumer of the raw client-message stream is unaffected by
                # this stage's existence.
                await self.push_frame(frame, direction)
                return
            if frame.type == RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE:
                if not self._held or self._releasing:
                    # No press open (U3): a duplicate release, or one whose press a cancel or a
                    # press cut already ended. It ends nothing, logs nothing and commits nothing;
                    # the message goes on as every client message does.
                    await self.push_frame(frame, direction)
                    return
                # The release IS the commit: the PLAIN UserStoppedSpeakingFrame reaches the vendor
                # service's `_handle_user_stopped_speaking`, which with turn detection disabled
                # sends InputAudioBufferCommitEvent unconditionally. OpenAI rejects a buffer under
                # 100ms with `input_audio_buffer_commit_empty`, surfaced to the caller as a server
                # error frame. Emitting the frame unconditionally (as this did before 2026-09-14)
                # meant a release that forwarded no audio still commanded a commit: observed live
                # as an `input_audio_buffer_commit_empty` error on a 0.00ms buffer at connect,
                # before the caller had pressed anything. A hold too short to commit ends the turn
                # silently. The VAD stop rides the same threshold (module docstring).
                #
                # But not yet (U2): the gate stays open for RELEASE_TAIL_SECONDS, for the caller's
                # last words still behind the jitter buffer. This message is held back with the
                # end-of-turn frames, so everything downstream sees the release when the commit
                # happens, after the last of the audio.
                self._releasing = True
                self._released_held_ms = self._held_ms()
                self._released_at = self._latency_clock()
                self._pressed_at = None
                self._release_frame = frame
                self._release_direction = direction
                self._tail_audio_seconds = 0.0
                if self._release_tail_seconds <= 0:
                    await self._finish_release()
                    return
                self._release_number += 1
                self._tail_task = self.create_task(
                    self._end_tail_after(self._release_number), "release_tail"
                )
                return
            if frame.type == RTVI_CLIENT_PUSH_TO_TALK_CANCEL_TYPE:
                if self._releasing:
                    # A cancel inside a release's tail: the tail only delays the release's commit,
                    # it must not change which turns commit. Without it the release had committed
                    # before the cancel arrived, so it finishes, committed, first; then the cancel
                    # cuts whatever follows, as it always did.
                    await self._finish_release()
                # Close the gate first, so no audio still arriving from the client (it closes its
                # mic, but frames may be in flight) is forwarded after the cancel. No tail.
                self._held = False
                self._held_audio_seconds = 0.0
                self._pressed_at = None
                bot_speaking = self._bot_speaking_since is not None
                self._bot_cut = self._bot_cut or bot_speaking
                self._flow("cancel", bot_speaking=bot_speaking)
                # The same interruption the press sends: playback stops now, and the realtime
                # vendor clears its input buffer and cancels its response. Unconditional for the
                # press's reason — when nothing is playing it is a no-op.
                await self.broadcast_interruption()  # type: ignore[no-untyped-call]
                # No UserStoppedSpeakingFrame/VADUserStoppedSpeakingFrame, whatever was held: the
                # plain one commands a commit (see the release branch), and the whole point is that
                # the held audio is discarded. The turn simply ends uncommitted, like a too-short tap.
                await self.push_frame(PushToTalkCancelFrame(), direction)
                await self.push_frame(frame, direction)
                return
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, InputAudioRawFrame):
            if not self._held:
                # FR-016: dropped, not forwarded — the vendor (and everything downstream) never
                # sees audio captured while the control is not held. VAD, upstream of this
                # processor, already saw and processed this frame; that is unaffected.
                return
            now = time.monotonic()
            if self._last_audio_at is not None:
                gap = now - self._last_audio_at
                if self._press_max_gap_seconds is None or gap > self._press_max_gap_seconds:
                    self._press_max_gap_seconds = gap
            self._last_audio_at = now
            self._press_frames += 1
            seconds = len(frame.audio) / (frame.sample_rate * frame.num_channels * 2)  # 16-bit PCM
            self._held_audio_seconds += seconds
            if self._releasing:
                self._tail_audio_seconds += seconds
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, VADUserStartedSpeakingFrame | VADUserStoppedSpeakingFrame):
            # Silero's verdicts never go downstream: while held they would mark a boundary
            # mid-sentence; after release there is no audio left for them to be right about. The
            # control emits the only start/stop pair this pipeline sees (above).
            return

        await self.push_frame(frame, direction)
