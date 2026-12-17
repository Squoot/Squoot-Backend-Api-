"""``turn_signal.py`` (audit 2026-10-14) — the release's tail (U2), a stray release (U3) and the
per-press audio diagnostics (U4).

U2: the caller's last words left the phone just before the release message, but they reach this
stage up to a jitter buffer's lag later. The gate used to close the instant the release arrived,
so those frames were dropped and the end of the sentence never reached the vendor. The release now
keeps the gate open for a short tail, counts what it lets through, and only then commits.

U3: a release with no press open used to run the release path again: it logged a release, and,
because the held-audio count was only reset at the NEXT press, a duplicate release committed the
previous press's audio a second time.

U4: each release (and press cut) logs how many audio frames the press forwarded and the largest gap
between two of them — numbers only.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import pytest
from pipecat.frames.frames import (
    CancelFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.frames import RTVIClientMessageFrame
from pipecat.tests.utils import SleepFrame, run_test

from concierge.observability.conversation_log import ConversationRecorder
from concierge.transport import turn_signal
from concierge.transport.turn_signal import (
    RTVI_CLIENT_PUSH_TO_TALK_CANCEL_TYPE,
    RTVI_CLIENT_PUSH_TO_TALK_START_TYPE,
    RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE,
    PressCutFrame,
    PushToTalkCancelFrame,
    PushToTalkStoppedSpeakingFrame,
    PushToTalkTurnSignal,
)
from tests.unit._helpers import RecordingConversationLog

_AFTER_THE_TAIL = 0.4
"""Longer than any release tail these tests use, with room for a loaded machine."""


def _audio_seconds(seconds: float) -> InputAudioRawFrame:
    """``seconds`` of 16 kHz mono 16-bit audio in one frame."""
    return InputAudioRawFrame(b"\x01\x00" * int(16000 * seconds), sample_rate=16000, num_channels=1)


def _press(msg_id: str) -> RTVIClientMessageFrame:
    return RTVIClientMessageFrame(
        msg_id=msg_id, type=RTVI_CLIENT_PUSH_TO_TALK_START_TYPE, data=None
    )


def _release(msg_id: str) -> RTVIClientMessageFrame:
    return RTVIClientMessageFrame(msg_id=msg_id, type=RTVI_CLIENT_PUSH_TO_TALK_STOP_TYPE, data=None)


def _cancel(msg_id: str) -> RTVIClientMessageFrame:
    return RTVIClientMessageFrame(
        msg_id=msg_id, type=RTVI_CLIENT_PUSH_TO_TALK_CANCEL_TYPE, data=None
    )


def _labels(frames: Any) -> list[str]:
    """What came out, in order, as short labels (the frames these tests care about)."""
    out: list[str] = []
    for frame in frames:
        if isinstance(frame, RTVIClientMessageFrame):
            out.append(f"rtvi:{frame.msg_id}")
        elif isinstance(frame, InputAudioRawFrame):
            out.append(f"audio:{round(len(frame.audio) / 32)}ms")
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            out.append("vad_stopped")
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            out.append("vad_started")
        elif isinstance(frame, UserStoppedSpeakingFrame):
            out.append("stopped")
        elif isinstance(frame, UserStartedSpeakingFrame):
            out.append("started")
        elif isinstance(frame, PushToTalkCancelFrame):
            out.append("cancel")
        elif isinstance(frame, InterruptionFrame):
            out.append("interruption")
    return out


def _recorder() -> tuple[ConversationRecorder, RecordingConversationLog]:
    log = RecordingConversationLog()
    return ConversationRecorder(log, service="voice", channel="voice", session_id="s1"), log


def _tail_tasks() -> list[asyncio.Task[Any]]:
    return [t for t in asyncio.all_tasks() if "release_tail" in t.get_name() and not t.done()]


# --- U3: a release with no press open --------------------------------------------------------


async def test_a_second_release_does_not_commit_the_previous_press_again() -> None:
    """The repro: the count was only reset at the next press, so a duplicate release re-committed
    the previous press's audio — a second commit of an empty vendor buffer."""
    down, _ = await run_test(
        PushToTalkTurnSignal(),
        frames_to_send=[
            _press("m1"),
            _audio_seconds(0.6),
            _release("m2"),
            SleepFrame(sleep=_AFTER_THE_TAIL),
            _release("m3"),
            SleepFrame(sleep=_AFTER_THE_TAIL),
        ],
    )

    labels = _labels(down)
    assert labels.count("stopped") == 1
    assert labels.count("vad_stopped") == 1
    # Both release messages still go on: this stage never swallows a client message.
    assert "rtvi:m2" in labels and "rtvi:m3" in labels


async def test_a_release_with_no_press_open_only_passes_the_message_on() -> None:
    flow, log = _recorder()

    down, _ = await run_test(
        PushToTalkTurnSignal(call_flow=flow),
        frames_to_send=[_release("m1"), SleepFrame(sleep=_AFTER_THE_TAIL)],
    )

    assert _labels(down) == ["rtvi:m1"]
    assert log.events(event="release") == []


async def test_a_release_after_a_press_cut_logs_no_second_release() -> None:
    """The cut already ended the press; the late release finds nothing open."""
    flow, log = _recorder()

    down, _ = await run_test(
        PushToTalkTurnSignal(call_flow=flow),
        frames_to_send=[
            _press("m1"),
            _audio_seconds(0.6),
            PressCutFrame(),
            _release("m2"),
            SleepFrame(sleep=_AFTER_THE_TAIL),
        ],
    )

    assert "stopped" not in _labels(down)
    assert [r["event"] for r in log.records if r["event"] in ("press_cut", "release")] == [
        "press_cut"
    ]


# --- U2: the release's tail ------------------------------------------------------------------


async def test_audio_arriving_just_after_the_release_is_forwarded_and_committed() -> None:
    """The repro: the caller's last 200 ms reach this stage after the release message. They used to
    be dropped, which here also left the press under the commit floor, so nothing was sent."""
    down, _ = await run_test(
        PushToTalkTurnSignal(),
        frames_to_send=[
            _press("m1"),
            _audio_seconds(0.2),
            _release("m2"),
            _audio_seconds(0.2),
            SleepFrame(sleep=_AFTER_THE_TAIL),
        ],
    )

    after_press = _labels(down)[_labels(down).index("rtvi:m1") + 1 :]
    # The commit waits for the tail: the stop frames come after the tail audio, then the release.
    assert after_press == ["audio:200ms", "audio:200ms", "stopped", "vad_stopped", "rtvi:m2"]


async def test_the_tail_is_timed_not_just_the_frames_already_queued() -> None:
    tail = 0.3
    down, _ = await run_test(
        PushToTalkTurnSignal(release_tail_seconds=tail),
        frames_to_send=[
            _press("m1"),
            _audio_seconds(0.4),
            _release("m2"),
            SleepFrame(sleep=tail / 3),
            _audio_seconds(0.1),
            SleepFrame(sleep=tail * 2),
            _audio_seconds(0.1),  # after the tail: dropped
            SleepFrame(sleep=0.1),
        ],
    )

    after_press = _labels(down)[_labels(down).index("rtvi:m1") + 1 :]
    assert after_press == ["audio:400ms", "audio:100ms", "stopped", "vad_stopped", "rtvi:m2"]


async def test_the_commit_floor_still_counts_the_tail() -> None:
    """0.1 s held + 0.1 s in the tail is under the 0.3 s floor: nothing commits."""
    down, _ = await run_test(
        PushToTalkTurnSignal(),
        frames_to_send=[
            _press("m1"),
            _audio_seconds(0.1),
            _release("m2"),
            _audio_seconds(0.1),
            SleepFrame(sleep=_AFTER_THE_TAIL),
        ],
    )

    labels = _labels(down)
    assert labels.count("audio:100ms") == 2
    assert "stopped" not in labels and "vad_stopped" not in labels
    assert labels[-1] == "rtvi:m2"


async def test_the_press_is_no_longer_open_during_the_tail() -> None:
    """``press_open`` gates the runner's PressCutFrame: a media drop during the tail must not cut a
    press that has already been released."""
    signal = PushToTalkTurnSignal()
    seen: list[bool] = []

    class _Probe(FrameProcessor):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, InputAudioRawFrame):
                seen.append(signal.press_open)
            await self.push_frame(frame, direction)

    await run_test(
        Pipeline([signal, _Probe()]),
        frames_to_send=[
            _press("m1"),
            _audio_seconds(0.4),
            SleepFrame(sleep=0.05),
            _release("m2"),
            _audio_seconds(0.1),
            SleepFrame(sleep=_AFTER_THE_TAIL),
        ],
    )

    assert seen == [True, False]


async def test_a_cancel_during_the_tail_finishes_the_release_first_and_closes_the_gate() -> None:
    """The tail only delays the release's commit; it must not change which turns commit. Without a
    tail the release had committed before the cancel arrived, and the cancel then cut whatever
    followed: so the release commits first, then the cancel runs as usual."""
    down, _ = await run_test(
        PushToTalkTurnSignal(),
        frames_to_send=[
            _press("m1"),
            _audio_seconds(0.6),
            _release("m2"),
            _cancel("m3"),
            _audio_seconds(0.1),  # after the cancel: dropped, the cancel has no tail
            SleepFrame(sleep=_AFTER_THE_TAIL),
        ],
    )

    after_press = _labels(down)[_labels(down).index("rtvi:m1") + 1 :]
    assert after_press == [
        "audio:600ms",
        "stopped",
        "vad_stopped",
        "rtvi:m2",
        "interruption",
        "cancel",
        "rtvi:m3",
    ]


async def test_a_press_during_the_tail_finishes_the_old_release_first() -> None:
    flow, log = _recorder()

    down, _ = await run_test(
        PushToTalkTurnSignal(call_flow=flow),
        frames_to_send=[
            _press("m1"),
            _audio_seconds(0.6),
            _release("m2"),
            _press("m3"),
            _audio_seconds(0.2),
            _release("m4"),
            SleepFrame(sleep=_AFTER_THE_TAIL),
        ],
    )

    after_first_press = _labels(down)[_labels(down).index("rtvi:m1") + 1 :]
    assert after_first_press == [
        "audio:600ms",
        "stopped",
        "vad_stopped",
        "rtvi:m2",
        "interruption",
        "started",
        "vad_started",
        "rtvi:m3",
        "audio:200ms",
        # 0.2 s on its own: the first press's audio is not carried into it.
        "rtvi:m4",
    ]
    assert [(r["audio_ms"], r["committed"]) for r in log.events(event="release")] == [
        (600, True),
        (200, False),
    ]


async def test_the_call_ending_during_the_tail_finishes_the_release_and_leaves_no_task() -> None:
    """``run_test`` sends its EndFrame straight after the release, inside the tail."""
    down, _ = await run_test(
        PushToTalkTurnSignal(),
        frames_to_send=[_press("m1"), _audio_seconds(0.6), _release("m2")],
    )

    assert _labels(down)[-3:] == ["stopped", "vad_stopped", "rtvi:m2"]
    assert _tail_tasks() == []


async def test_the_call_cancelled_during_the_tail_leaves_no_task() -> None:
    down, _ = await run_test(
        PushToTalkTurnSignal(release_tail_seconds=5.0),
        frames_to_send=[_press("m1"), _audio_seconds(0.6), _release("m2"), CancelFrame()],
        send_end_frame=False,
    )

    assert "stopped" not in _labels(down)
    assert _tail_tasks() == []


async def test_a_zero_tail_releases_at_once() -> None:
    down, _ = await run_test(
        PushToTalkTurnSignal(release_tail_seconds=0),
        frames_to_send=[_press("m1"), _audio_seconds(0.6), _release("m2"), _audio_seconds(0.1)],
    )

    after_press = _labels(down)[_labels(down).index("rtvi:m1") + 1 :]
    assert after_press == ["audio:600ms", "stopped", "vad_stopped", "rtvi:m2"]


def test_the_default_tail_covers_the_buffer_lag_and_no_more() -> None:
    """80 ms of jitter-buffer lag (prefetch 4 x 20 ms, ``jitter.py``) plus one 20 ms frame the phone
    may still send after the release, plus margin; every millisecond is added reply latency."""
    assert 0.1 <= turn_signal.RELEASE_TAIL_SECONDS <= 0.15


async def test_the_end_of_turn_carries_the_release_instant_on_the_latency_clock() -> None:
    """The caller waits from letting go, not from the commit at the end of the tail: the end-of-turn
    frame carries when the release message arrived, read from the clock the fast-lane TTFA is
    measured on, so ``FastLaneLatencyProcessor`` counts the tail."""
    instants = iter([7.5])
    down, _ = await run_test(
        PushToTalkTurnSignal(latency_clock=lambda: next(instants)),
        frames_to_send=[
            _press("m1"),
            _audio_seconds(0.6),
            _release("m2"),
            SleepFrame(sleep=_AFTER_THE_TAIL),
        ],
    )

    (stopped,) = [f for f in down if isinstance(f, UserStoppedSpeakingFrame)]
    assert isinstance(stopped, PushToTalkStoppedSpeakingFrame)
    assert stopped.released_at == 7.5


def test_the_tail_length_is_the_one_it_was_given() -> None:
    assert PushToTalkTurnSignal().release_tail_seconds == turn_signal.RELEASE_TAIL_SECONDS
    assert PushToTalkTurnSignal(release_tail_seconds=0.3).release_tail_seconds == 0.3


# --- U4: per-press audio diagnostics ---------------------------------------------------------


async def test_the_release_logs_frames_and_the_largest_gap(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    flow, log = _recorder()

    await run_test(
        PushToTalkTurnSignal(call_flow=flow),
        frames_to_send=[
            _press("m1"),
            _audio_seconds(0.2),
            SleepFrame(sleep=0.15),
            _audio_seconds(0.1),
            _audio_seconds(0.1),
            _release("m2"),
            _audio_seconds(0.02),
            SleepFrame(sleep=_AFTER_THE_TAIL),
        ],
    )

    [release] = log.events(event="release")
    assert release["frames"] == 4
    assert 140 <= release["max_gap_ms"] < 400
    assert release["audio_ms"] == 420
    assert release["tail_audio_ms"] == 20
    assert release["committed"] is True
    [line] = [
        r.getMessage()
        for r in caplog.records
        if r.name == "concierge.call_flow" and "event=release" in r.getMessage()
    ]
    assert "frames=4" in line and "max_gap_ms=" in line and "tail_audio_ms=20" in line


async def test_the_press_cut_logs_frames_and_the_largest_gap() -> None:
    flow, log = _recorder()

    await run_test(
        PushToTalkTurnSignal(call_flow=flow),
        frames_to_send=[
            _press("m1"),
            _audio_seconds(0.1),
            SleepFrame(sleep=0.1),
            _audio_seconds(0.1),
            PressCutFrame(),
        ],
    )

    [cut] = log.events(event="press_cut")
    assert cut["frames"] == 2
    assert 90 <= cut["max_gap_ms"] < 400


async def test_the_counts_are_per_press() -> None:
    flow, log = _recorder()

    await run_test(
        PushToTalkTurnSignal(call_flow=flow),
        frames_to_send=[
            _press("m1"),
            _audio_seconds(0.1),
            SleepFrame(sleep=0.15),
            _audio_seconds(0.1),
            _release("m2"),
            SleepFrame(sleep=_AFTER_THE_TAIL),
            _press("m3"),
            _audio_seconds(0.1),
            _release("m4"),
            SleepFrame(sleep=_AFTER_THE_TAIL),
        ],
    )

    first, second = log.events(event="release")
    assert first["frames"] == 2 and first["max_gap_ms"] >= 140
    # One frame has no gap: the field is left off rather than reported as 0 ms.
    assert second["frames"] == 1 and second.get("max_gap_ms") is None
