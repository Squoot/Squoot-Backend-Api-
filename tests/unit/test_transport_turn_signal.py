"""``turn_signal.py`` (#21) — the push-to-talk RTVI-message-to-turn-frame translator.

Covers, in isolation (the module under test alone, driven through Pipecat's own ``run_test``
harness — the same pattern ``test_transport_rtvi.py`` uses):

- FR-015: a ``push_to_talk_start``/``push_to_talk_stop`` pair produces exactly one
  ``UserStartedSpeakingFrame`` and exactly one ``UserStoppedSpeakingFrame`` — the vocabulary
  ``ExternalUserTurnStrategies`` consumes downstream — and audio sent while held passes through.
- TC-017/FR-016: audio sent WITHOUT the control held is dropped, not forwarded — the processor
  never emits a turn-boundary frame for it either.
- Every other RTVI client message type (``tapped``, ``user_confirmed``, ``credential_refresh``, an
  arbitrary unknown type) passes through completely unchanged, proving this stage only ever adds
  behaviour for the two push-to-talk types and never intercepts anything else `rtvi.py` needs to
  see downstream.
- Every non-audio, non-RTVI frame (e.g. a transcript) passes through untouched.
- ``push_to_talk_cancel`` (2026-10-02): abandons the exchange without hanging up — interrupts,
  closes the gate, commits nothing, and hands a ``PushToTalkCancelFrame`` downstream.
"""

from __future__ import annotations

from pipecat.frames.frames import (
    InputAudioRawFrame,
    InterruptionFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frameworks.rtvi.frames import RTVIClientMessageFrame
from pipecat.tests.utils import SleepFrame, run_test

from concierge.transport.turn_signal import (
    MIN_COMMITTABLE_AUDIO_SECONDS,
    RELEASE_TAIL_SECONDS,
    RTVI_CLIENT_PUSH_TO_TALK_CANCEL_TYPE,
    RTVI_CLIENT_PUSH_TO_TALK_START_TYPE,
    RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE,
    PushToTalkCancelFrame,
    PushToTalkTurnSignal,
)


def _audio(payload: bytes = b"\x01\x00" * 160) -> InputAudioRawFrame:
    return InputAudioRawFrame(payload, sample_rate=16000, num_channels=1)


def _push_to_talk(message_type: str, msg_id: str = "m1") -> RTVIClientMessageFrame:
    return RTVIClientMessageFrame(msg_id=msg_id, type=message_type, data=None)


# --- FR-015: hold -> speak -> release produces exactly one start/stop pair -----------------------


async def test_push_to_talk_start_emits_user_started_speaking() -> None:
    down, _ = await run_test(
        PushToTalkTurnSignal(),
        frames_to_send=[_push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_START_TYPE)],
    )

    started = [f for f in down if isinstance(f, UserStartedSpeakingFrame)]
    assert len(started) == 1
    # The original RTVI client message is still forwarded (rtvi.py's own confirm/refresh handling
    # does the same) — nothing downstream loses visibility into the raw message stream.
    assert any(isinstance(f, RTVIClientMessageFrame) for f in down)


async def test_push_to_talk_stop_emits_user_stopped_speaking() -> None:
    """The release emits the turn's end — given a hold long enough to be committable.

    The press ALWAYS opens the turn (the caller pressed; barge-in must cut playback regardless of
    what follows). The release only closes it when there is something to commit: both stop frames
    command a vendor commit, and an empty one is an error in each pipeline. See
    ``test_a_hold_too_short_to_commit_emits_neither_stop_frame``.
    """
    down, _ = await run_test(
        PushToTalkTurnSignal(),
        frames_to_send=[
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_START_TYPE, "m1"),
            _audio_seconds(MIN_COMMITTABLE_AUDIO_SECONDS * 2),
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE, "m2"),
        ],
    )

    assert len([f for f in down if isinstance(f, UserStartedSpeakingFrame)]) == 1
    assert len([f for f in down if isinstance(f, UserStoppedSpeakingFrame)]) == 1


async def test_a_hold_speak_release_cycle_produces_exactly_one_turn_boundary_pair() -> None:
    """FR-015/TC-016 (the service-side half): hold, speak, release — exactly one
    UserStartedSpeakingFrame and exactly one UserStoppedSpeakingFrame, no more, no fewer, and the
    audio sent while held passes through untouched for STT to consume.
    """
    down, _ = await run_test(
        PushToTalkTurnSignal(),
        frames_to_send=[
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_START_TYPE, "m1"),
            # Long enough to be committable: a release under MIN_COMMITTABLE_AUDIO_SECONDS
            # deliberately emits no stop frame at all, which is a different case (see
            # test_a_hold_too_short_to_commit_emits_neither_stop_frame).
            _audio_seconds(MIN_COMMITTABLE_AUDIO_SECONDS),
            _audio_seconds(MIN_COMMITTABLE_AUDIO_SECONDS),
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE, "m2"),
        ],
    )

    assert len([f for f in down if isinstance(f, UserStartedSpeakingFrame)]) == 1
    assert len([f for f in down if isinstance(f, UserStoppedSpeakingFrame)]) == 1
    audio_out = [f for f in down if isinstance(f, InputAudioRawFrame)]
    assert len(audio_out) == 2, "audio sent while the control is held must reach STT"


# --- TC-017/FR-016: audio without the control held is dropped, no turn is ever produced ----------


async def test_audio_without_the_control_held_is_dropped_not_forwarded() -> None:
    """The core of TC-017: no push_to_talk_start/stop is ever sent, only raw audio — modelling
    ambient background speech. Nothing must reach downstream: no audio (so STT never transcribes
    it) and no turn-boundary frame (so no turn is ever considered started or stopped).
    """
    down, _ = await run_test(PushToTalkTurnSignal(), frames_to_send=[_audio(), _audio()])

    assert not any(isinstance(f, InputAudioRawFrame) for f in down), (
        "ambient audio reached downstream (STT) despite the control never being held"
    )
    assert not any(isinstance(f, UserStartedSpeakingFrame) for f in down)
    assert not any(isinstance(f, UserStoppedSpeakingFrame) for f in down)


async def test_audio_after_release_is_dropped_again() -> None:
    """Audio sent after release (control let go) must be dropped exactly like audio sent before
    ever being held — the gate re-closes on release, it does not stay open for the rest of the
    session. It re-closes at the end of the release's tail (``RELEASE_TAIL_SECONDS``, audit U2),
    which keeps it open just long enough for the caller's last words still in flight.
    """
    down, _ = await run_test(
        PushToTalkTurnSignal(),
        frames_to_send=[
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_START_TYPE, "m1"),
            _audio(),
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE, "m2"),
            SleepFrame(sleep=RELEASE_TAIL_SECONDS + 0.2),
            _audio(),  # sent after release — must not reach STT
        ],
    )

    audio_out = [f for f in down if isinstance(f, InputAudioRawFrame)]
    assert len(audio_out) == 1, "audio sent after release must be dropped, not forwarded"


# --- Every other RTVI client message type passes through unchanged -------------------------------


async def test_non_push_to_talk_rtvi_messages_pass_through_unchanged() -> None:
    """``tapped``/``user_confirmed``/``credential_refresh``/unknown types are rtvi.py's concern —
    this stage must never intercept, transform, or drop any of them (only add behaviour for its
    own two message types).
    """
    messages = [
        _push_to_talk("tapped", "m1"),
        _push_to_talk("user_confirmed", "m2"),
        _push_to_talk("credential_refresh", "m3"),
        _push_to_talk("some_future_message_type", "m4"),
    ]

    down, _ = await run_test(PushToTalkTurnSignal(), frames_to_send=messages)

    forwarded = [f for f in down if isinstance(f, RTVIClientMessageFrame)]
    assert [f.type for f in forwarded] == [m.type for m in messages]
    assert not any(isinstance(f, UserStartedSpeakingFrame | UserStoppedSpeakingFrame) for f in down)


# --- Every non-audio, non-RTVI frame passes through untouched ------------------------------------


async def test_unrelated_frames_pass_through_untouched() -> None:
    transcript = TranscriptionFrame("hello", "user-1", "2026-01-01T00:00:00Z")

    down, _ = await run_test(PushToTalkTurnSignal(), frames_to_send=[transcript])

    transcripts = [f for f in down if isinstance(f, TranscriptionFrame)]
    assert transcripts == [transcript]


# --- The release: the control emits its own VAD pair, Silero's never reaches downstream ------------


def _audio_seconds(seconds: float) -> InputAudioRawFrame:
    """``seconds`` of 16 kHz mono 16-bit audio in one frame."""
    return _audio(b"\x01\x00" * int(16000 * seconds))


async def test_release_emits_the_controls_own_vad_stop_frame() -> None:
    """Silero's VAD frames are dropped and the control's own pair emitted instead, so a stage that
    reads VAD frames sees the caller's boundaries, never Silero's timers. The pair was the removed
    cascade STT's commit trigger (ADR-0012, removed 2026-10-12; measured live on dev 2026-08-20:
    left to Silero, every final transcript landed 5-10 s after the release); it is kept, inert.
    """
    down, _ = await run_test(
        PushToTalkTurnSignal(),
        frames_to_send=[
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_START_TYPE, "m1"),
            _audio_seconds(MIN_COMMITTABLE_AUDIO_SECONDS),
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE, "m2"),
        ],
    )

    # The control's stop is a UserStoppedSpeakingFrame subclass carrying the release instant
    # (turn_signal.PushToTalkStoppedSpeakingFrame); named here by what it is to every reader.
    kinds = [
        "UserStoppedSpeakingFrame" if isinstance(f, UserStoppedSpeakingFrame) else type(f).__name__
        for f in down
        if not isinstance(f, InputAudioRawFrame)
    ]
    # Ordered: the control's turn boundary first, then the VAD frame — a reader sees the start
    # before any audio and the stop (commit) only after the last audio frame has been forwarded.
    assert kinds.index("UserStartedSpeakingFrame") < kinds.index("VADUserStartedSpeakingFrame")
    assert kinds.index("UserStoppedSpeakingFrame") < kinds.index("VADUserStoppedSpeakingFrame")
    assert kinds.count("VADUserStoppedSpeakingFrame") == 1
    assert kinds.count("VADUserStartedSpeakingFrame") == 1


async def test_a_hold_too_short_to_commit_emits_neither_stop_frame() -> None:
    """A tap too short to commit must withhold BOTH end-of-turn frames, because each one
    triggers a vendor commit that fails on a near-empty buffer.

    OpenAI (realtime) rejects a buffer under 100 ms with ``input_audio_buffer_commit_empty``. The realtime commit is driven by the PLAIN
    ``UserStoppedSpeakingFrame``, so emitting that one unconditionally — as this did before
    2026-09-14 — put an empty commit on the wire on every short release. Observed live: a
    0.00 ms-buffer error at connect, before the caller had pressed anything.
    """
    down, _ = await run_test(
        PushToTalkTurnSignal(),
        frames_to_send=[
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_START_TYPE, "m1"),
            _audio_seconds(MIN_COMMITTABLE_AUDIO_SECONDS / 2),
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE, "m2"),
        ],
    )

    assert not any(isinstance(f, VADUserStoppedSpeakingFrame) for f in down)
    assert not any(isinstance(f, UserStoppedSpeakingFrame) for f in down)


async def test_a_release_with_no_audio_at_all_commands_no_commit() -> None:
    """The exact live failure: a release that forwarded zero audio must emit no stop frame.

    This is the connect-time case — a press/release pair (or a stray release) before any
    microphone audio has flowed. The realtime vendor answers an empty commit with
    ``input_audio_buffer_commit_empty``, which reaches the caller as a server error frame.
    """
    down, _ = await run_test(
        PushToTalkTurnSignal(),
        frames_to_send=[
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_START_TYPE, "m1"),
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE, "m2"),
        ],
    )

    assert not any(
        isinstance(f, UserStoppedSpeakingFrame | VADUserStoppedSpeakingFrame) for f in down
    )


async def test_the_held_audio_counter_resets_per_hold() -> None:
    """Two short taps must not add up to one committable hold."""
    down, _ = await run_test(
        PushToTalkTurnSignal(),
        frames_to_send=[
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_START_TYPE, "m1"),
            _audio_seconds(MIN_COMMITTABLE_AUDIO_SECONDS * 0.75),
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE, "m2"),
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_START_TYPE, "m3"),
            _audio_seconds(MIN_COMMITTABLE_AUDIO_SECONDS * 0.75),
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE, "m4"),
        ],
    )

    assert not any(isinstance(f, VADUserStoppedSpeakingFrame) for f in down)


async def test_sileros_own_vad_frames_are_dropped_held_or_not() -> None:
    """Silero sits upstream and keeps judging every frame. Its verdicts must never reach STT:
    while held, a mid-sentence pause would commit a fragment (and trigger a brain call before the
    user is done); after release there is no audio left for it to be right about — that stray
    stop frame is exactly what committed an almost-empty gated buffer ("only 0.10s of uncommitted
    audio") before.
    """
    down, _ = await run_test(
        PushToTalkTurnSignal(),
        frames_to_send=[
            VADUserStartedSpeakingFrame(start_secs=0.2),  # ambient, not held
            VADUserStoppedSpeakingFrame(stop_secs=0.2),
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_START_TYPE, "m1"),
            _audio_seconds(MIN_COMMITTABLE_AUDIO_SECONDS),
            VADUserStoppedSpeakingFrame(stop_secs=0.2),  # a pause mid-hold
            VADUserStartedSpeakingFrame(start_secs=0.2),
            _audio_seconds(MIN_COMMITTABLE_AUDIO_SECONDS),
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE, "m2"),
            VADUserStoppedSpeakingFrame(stop_secs=0.2),  # Silero catching up after release
        ],
    )

    stops = [f for f in down if isinstance(f, VADUserStoppedSpeakingFrame)]
    starts = [f for f in down if isinstance(f, VADUserStartedSpeakingFrame)]
    # Exactly the control's own pair survives — Silero's stop_secs=0.2 frames are all gone.
    assert len(stops) == 1 and stops[0].stop_secs == 0.0
    assert len(starts) == 1 and starts[0].start_secs == 0.0


# --- Barge-in: the press cuts playback (2026-08-21) ----------------------------------------------


async def test_pressing_to_talk_broadcasts_an_interruption() -> None:
    """The press interrupts the bot — restored 2026-08-21, and driven by the control.

    Two live faults made this necessary (turn_signal.py's module docstring has the detail): the
    caller could not interrupt a reply they had already decided against, and — worse — playback
    continuing through a held control meant the bot's own voice re-entered the microphone and was
    transcribed as the CALLER's speech, so the gate answered its own question.

    Asserted on the interruption reaching the pipeline, not on any internal flag, because the
    whole point is that downstream stages (TTS playback, the brain bridge's in-flight turn) act
    on it.
    """
    down, up = await run_test(
        PushToTalkTurnSignal(),
        frames_to_send=[_push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_START_TYPE)],
    )

    # `broadcast_interruption()` sends the frame BOTH ways: upstream so the transport stops
    # playing queued audio, downstream so the brain bridge cancels the turn it is streaming.
    assert any(isinstance(f, InterruptionFrame) for f in down + up), (
        "pressing push-to-talk did not interrupt — the bot keeps speaking over the caller and "
        "its own playback can be re-transcribed as their speech"
    )


async def test_the_interruption_precedes_the_turn_start_frame() -> None:
    """Ordering is load-bearing, not incidental.

    The interruption must land BEFORE this turn opens, so no audio the caller speaks into the
    press is ever mixed with playback that is still running. Reversed, the first moments of the
    new turn overlap the tail of the old reply — which is precisely the echo this fixes.
    """
    down, _ = await run_test(
        PushToTalkTurnSignal(),
        frames_to_send=[_push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_START_TYPE)],
    )

    kinds = [type(f).__name__ for f in down]
    assert "InterruptionFrame" in kinds, kinds
    assert "UserStartedSpeakingFrame" in kinds, kinds
    assert kinds.index("InterruptionFrame") < kinds.index("UserStartedSpeakingFrame")


async def test_releasing_the_control_does_not_interrupt() -> None:
    """Only the PRESS interrupts. A release ends the caller's turn and hands over to the bot —
    interrupting there would cut off the reply at the instant it is supposed to begin.
    """
    down, up = await run_test(
        PushToTalkTurnSignal(),
        frames_to_send=[_push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE)],
    )

    assert not [f for f in down + up if isinstance(f, InterruptionFrame)]


# --- push_to_talk_cancel: abandon the exchange, keep the line (2026-10-02) -----------------------


_TURN_FRAMES = (
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)


async def test_cancel_with_nothing_held_interrupts_and_opens_no_turn() -> None:
    """The app sends a cancel whenever the sheet closes, so most arrive with nothing going on. It
    must still stop any playback (the interruption is unconditional, like the press's) and must
    not open or close a turn of its own."""
    down, up = await run_test(
        PushToTalkTurnSignal(),
        frames_to_send=[_push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_CANCEL_TYPE)],
    )

    assert any(isinstance(f, InterruptionFrame) for f in down)
    assert any(isinstance(f, InterruptionFrame) for f in up)
    assert not [f for f in down if isinstance(f, _TURN_FRAMES)]
    assert len([f for f in down if isinstance(f, PushToTalkCancelFrame)]) == 1
    # The raw client message is still forwarded, like the start and stop messages.
    assert [f.type for f in down if isinstance(f, RTVIClientMessageFrame)] == [
        RTVI_CLIENT_PUSH_TO_TALK_CANCEL_TYPE
    ]


async def test_cancel_mid_hold_commits_nothing_and_closes_the_gate() -> None:
    """Cancelling a hold must discard it: no end-of-turn frame (each one commands a vendor
    commit), however much audio was held, and nothing the client still sends after the cancel is
    forwarded."""
    down, _ = await run_test(
        PushToTalkTurnSignal(),
        frames_to_send=[
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_START_TYPE, "m1"),
            _audio_seconds(MIN_COMMITTABLE_AUDIO_SECONDS * 3),
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_CANCEL_TYPE, "m2"),
            _audio_seconds(MIN_COMMITTABLE_AUDIO_SECONDS),  # still in flight from the client
        ],
    )

    assert not any(
        isinstance(f, UserStoppedSpeakingFrame | VADUserStoppedSpeakingFrame) for f in down
    )
    assert len([f for f in down if isinstance(f, InputAudioRawFrame)]) == 1, (
        "audio after the cancel reached downstream — the gate did not close"
    )


async def test_the_cancel_frame_follows_the_cancels_interruption() -> None:
    """Downstream stages act on the cancel AFTER they have handled its interruption — the realtime
    service clears the vendor buffer a second time only once the interruption's own handling (which
    used to replay buffered audio) is done."""
    down, _ = await run_test(
        PushToTalkTurnSignal(),
        frames_to_send=[
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_START_TYPE, "m1"),
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_CANCEL_TYPE, "m2"),
        ],
    )

    kinds = [type(f).__name__ for f in down]
    last_interruption = len(kinds) - 1 - kinds[::-1].index("InterruptionFrame")
    assert last_interruption < kinds.index("PushToTalkCancelFrame")


async def test_a_press_after_a_cancel_starts_a_fresh_turn() -> None:
    """The line stays up: the next press opens a normal turn, and the cancelled hold's audio does
    not count towards the new hold's commit threshold."""
    down, _ = await run_test(
        PushToTalkTurnSignal(),
        frames_to_send=[
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_START_TYPE, "m1"),
            _audio_seconds(MIN_COMMITTABLE_AUDIO_SECONDS * 0.75),
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_CANCEL_TYPE, "m2"),
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_START_TYPE, "m3"),
            _audio_seconds(MIN_COMMITTABLE_AUDIO_SECONDS * 0.75),
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE, "m4"),
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_START_TYPE, "m5"),
            _audio_seconds(MIN_COMMITTABLE_AUDIO_SECONDS),
            _push_to_talk(RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE, "m6"),
        ],
    )

    assert len([f for f in down if isinstance(f, UserStartedSpeakingFrame)]) == 3
    # Only the last hold is long enough on its own; the first never adds to the second.
    assert len([f for f in down if isinstance(f, UserStoppedSpeakingFrame)]) == 1
    assert len([f for f in down if isinstance(f, InputAudioRawFrame)]) == 3
