"""What a spoken gate answer must survive besides the caller's words (2026-10-09, after #170).

#170 made a "yes" the caller heard the question for book on the first answer, and made a press
never cancel it. Four ways around that were left, each replayed here through the REAL assembly —
``realtime_stages`` + ``build_pipeline`` against the vendor's real receive loop on a fake socket,
every brain tool answered by the REAL ``/v1/chat`` app over the real graph and stub backend
(``test_call_flow_log.py``'s ``_Call``), and read back from the call flow:

- the caller closes the voice sheet while their answer is still on its way to the brain;
- a tap (a press too short to commit) while an answer waits for its transcript;
- the vendor stalling mid-question, which Pipecat reports as the bot having stopped;
- the vendor failing to transcribe the caller's turn.

Bot speech is pushed where the output transport pushes it, upstream from the vendor service. The
vendor's ``response.done`` arrives as it usually does on a real call: while the question is still
playing, since the vendor generates speech faster than it is played, and Pipecat reports the end
of the speech only when it plays the stop the vendor service queues at ``response.done``. The
other order, a stall, is replayed where it is the point.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import timedelta
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from pipecat.frames.frames import BotStartedSpeakingFrame, BotStoppedSpeakingFrame, EndFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.realtime import events as realtime_events

from concierge.tools.backend import StubBackend
from concierge.tools.contracts import BookingStatus
from concierge.tools.principal import Principal
from concierge.transport.bridge import BrainBridge
from concierge.transport.gate_answer import (
    DEFAULT_GATE_ANSWER_UNHEARD_MESSAGE,
    GATE_ANSWER_MOVED_ON_RESULT,
    GATE_ANSWER_TOOL_NAME,
)
from tests.unit._helpers import RecordingConversationLog
from tests.unit.test_call_flow_log import _assemble, _assert_in_order, _Call, _flow, _timeline
from tests.unit.test_transport_pipeline import (
    _GATE_NOW,
    _TAP_AUDIO,
    _caller_audio,
    _caller_audio_item,
    _caller_transcript,
    _indices,
    _output_indices,
    _pushed_to_talk,
    _run,
    _sent_tool_result_texts,
    _vendor_calls_function,
    _vendor_response_done,
    _wait_for,
)


async def _bot(call: _Call, frame: type[BotStartedSpeakingFrame | BotStoppedSpeakingFrame]) -> None:
    await call.stages.realtime_llm.push_frame(frame(), FrameDirection.UPSTREAM)
    await asyncio.sleep(0.05)


async def _question_heard(call: _Call, response_id: str) -> None:
    """The agent says what it was handed, to the end, with no press."""
    await _bot(call, BotStartedSpeakingFrame)
    _vendor_response_done(call.socket, response_id)
    await asyncio.sleep(0.05)
    await _bot(call, BotStoppedSpeakingFrame)


async def _tap(call: _Call, label: str) -> None:
    """A press and release with too little audio to commit."""
    await call.press(label)
    await _caller_audio(call.stages, _TAP_AUDIO)
    await call.worker.queue_frame(
        _pushed_to_talk("push_to_talk_stop", f"{label}-stop"), FrameDirection.DOWNSTREAM
    )
    await asyncio.sleep(0.05)


def _transcription_failed(call: _Call, item_id: str) -> None:
    call.socket.emit(
        {
            "type": "conversation.item.input_audio_transcription.failed",
            "event_id": f"failed-{item_id}",
            "item_id": item_id,
            "content_index": 0,
            "error": {
                "type": "invalid_request_error",
                "code": "audio_unintelligible",
                "message": "Audio could not be transcribed.",
            },
        }
    )


def _gate_call(call: _Call, index: int, words: str = "yes") -> None:
    """The agent's ``submit_gate_answer`` call for caller turn ``index``, and its response ending."""
    _vendor_calls_function(
        call.socket, f"tg{index}", GATE_ANSWER_TOOL_NAME, {"answer": words}, f"r-{index}"
    )
    _vendor_response_done(call.socket, f"r-{index}")


def _voice(log: RecordingConversationLog, event: str) -> list[dict[str, Any]]:
    return [r for r in _flow(log, "voice") if r["event"] == event]


async def _bookings(call: _Call) -> int:
    return len(await call.app.state.backend.my_bookings(Principal(user_id="u1")))


# --- 1. the sheet closes while an answer is on its way -------------------------------------------


async def test_an_answer_still_on_its_way_when_the_sheet_closes_is_never_spoken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``submit_gate_answer`` is never cancelled (#170): a resume cut off mid-commit can leave a
    booking the brain records as declined. So when the caller closes the sheet while their "Yes."
    is being committed, the commit runs to the end — but its result belongs to the exchange they
    walked away from. It used to wait for their next press and be spoken then, out of context,
    ahead of whatever they said next."""
    log = RecordingConversationLog()
    call, _recorder = await _assemble(monkeypatch, log)
    backend = call.app.state.backend
    real_confirm = backend.confirm_hold
    committing = asyncio.Event()
    let_through = asyncio.Event()

    async def _slow_confirm(*args: Any, **kwargs: Any) -> Any:
        committing.set()
        await let_through.wait()
        return await real_confirm(*args, **kwargs)

    monkeypatch.setattr(backend, "confirm_hold", _slow_confirm)
    cancelled_at = 0

    async def _drive() -> None:
        nonlocal cancelled_at
        await call.book()
        await _question_heard(call, "r-said-1")
        await call.press("t1")
        await call.release("t1")
        call.answer(1, "Yes.")
        await asyncio.wait_for(committing.wait(), timeout=3.0)

        cancelled_at = len(call.sent)
        await call.worker.queue_frame(
            _pushed_to_talk("push_to_talk_cancel", "closed"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        let_through.set()
        await _wait_for(
            lambda: any(r.get("tool_call_id") == "tg1" for r in _voice(log, "tool_end"))
        )
        await asyncio.sleep(0.1)

        # The caller opens the sheet again and says something new.
        await call.press("t2")
        await call.release("t2")
        _caller_audio_item(call.socket, "caller-2")
        _caller_transcript(call.socket, "caller-2", "What time is it?")
        await asyncio.sleep(0.2)
        _vendor_response_done(call.socket, "r-2")
        await asyncio.sleep(0.2)
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert await _bookings(call) == 1, "the resume must still run to the end"
    [tool_end] = [r for r in _voice(log, "tool_end") if r["tool_call_id"] == "tg1"]
    # "empty": the scripted model's reply is not streamed, so the commit's result has no words.
    assert tool_end["outcome"] in {"ok", "empty"}
    assert "tg1" not in dict(_sent_tool_result_texts(call.sent)), (
        "the result of an exchange the caller cancelled was spoken after their next press"
    )
    after = call.sent[cancelled_at:]
    assert len(_indices(after, realtime_events.ResponseCreateEvent)) == 1, (
        "only the new turn's own response may be asked for"
    )


async def test_a_restatement_on_its_way_when_the_sheet_closes_is_not_taken_as_heard_later(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The answer in flight at the cancel comes back as a restatement of the gate (the caller had
    barged in on the question). It is never said, so the next thing the agent says, a reply to
    the caller's next turn, must not count as that question heard in full."""
    log = RecordingConversationLog()
    call, _recorder = await _assemble(monkeypatch, log)
    real_iter_turn = BrainBridge.iter_turn
    answering = asyncio.Event()
    let_through = asyncio.Event()

    async def _slow_iter_turn(self: BrainBridge, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("previous_turn_interrupted"):
            answering.set()
            await let_through.wait()
        async for event in real_iter_turn(self, *args, **kwargs):
            yield event

    monkeypatch.setattr(BrainBridge, "iter_turn", _slow_iter_turn)

    async def _drive() -> None:
        await call.book()
        await _bot(call, BotStartedSpeakingFrame)
        _vendor_response_done(call.socket, "r-said-1")
        await call.press("t1")  # a barge-in on the question
        await _bot(call, BotStoppedSpeakingFrame)
        await call.release("t1")
        call.answer(1, "Yes.")
        await asyncio.wait_for(answering.wait(), timeout=3.0)
        await call.worker.queue_frame(
            _pushed_to_talk("push_to_talk_cancel", "closed"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)
        let_through.set()
        await _wait_for(
            lambda: any(r.get("tool_call_id") == "tg1" for r in _voice(log, "tool_end"))
        )

        await call.press("t2")
        await call.release("t2")
        _caller_audio_item(call.socket, "caller-2")
        _caller_transcript(call.socket, "caller-2", "What time is it?")
        await _question_heard(call, "r-2")  # the agent's own reply
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert "tg1" not in dict(_sent_tool_result_texts(call.sent))
    assert [r["states_action"] for r in _voice(log, "gate_asked")] == [True, False]
    assert not _voice(log, "gate_heard_in_full"), "a reply was taken for the unsaid restatement"


# --- 2. a tap while an answer waits for its transcript ---------------------------------------------


async def test_a_tap_while_an_answer_waits_for_its_transcript_leaves_the_answer_waiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller says "Yes." and lets go; the agent calls ``submit_gate_answer`` before the
    transcript is in, and the caller taps the control. A tap commits nothing, so it is not a new
    turn: the call goes on waiting, and "Yes." books when its transcript lands. It used to end the
    wait at the press, and the tap's release asked the agent to speak "the caller moved on" — a note
    that was never meant to be said, about a turn that did not exist."""
    log = RecordingConversationLog()
    call, _recorder = await _assemble(monkeypatch, log)

    async def _drive() -> None:
        await call.book()
        await _question_heard(call, "r-said-1")
        await call.press("t1")
        await call.release("t1")
        _caller_audio_item(call.socket, "caller-1")
        _gate_call(call, 1, "Yes.")
        await _wait_for(lambda: bool(_voice(log, "tool_start")[1:]))
        await asyncio.sleep(0.1)
        await _tap(call, "tap")
        await asyncio.sleep(0.1)
        _caller_transcript(call.socket, "caller-1", "Yes.")
        await call.result("tg1")
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    results = [text for call_id, text in _sent_tool_result_texts(call.sent) if call_id == "tg1"]
    assert results != [GATE_ANSWER_MOVED_ON_RESULT], "the tap's release spoke the moved-on note"
    assert len(results) == 1
    assert await _bookings(call) == 1
    [answer] = _voice(log, "gate_answer")
    assert answer["outcome"] == "submitted"
    assert answer["previous_turn_interrupted"] is False


async def test_a_new_turn_while_an_answer_waits_settles_it_without_a_response_of_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The other side of the tap: a press that commits a turn does move the waiting call on, and
    the note that settles it never asks the agent to speak. Only the new turn's response and the
    answer to it are asked for."""
    log = RecordingConversationLog()
    call, _recorder = await _assemble(monkeypatch, log)
    second_turn_at = 0

    async def _drive() -> None:
        nonlocal second_turn_at
        await call.book()
        await _question_heard(call, "r-said-1")
        await call.press("t1")
        await call.release("t1")
        _caller_audio_item(call.socket, "caller-1")
        _gate_call(call, 1, "Yes.")
        await _wait_for(lambda: bool(_voice(log, "tool_start")[1:]))
        await asyncio.sleep(0.1)
        second_turn_at = len(call.sent)
        await call.press("t2")
        await call.release("t2")
        call.answer(2, "No, wait.")
        await call.result("tg2")
        await asyncio.sleep(0.2)
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    results = _sent_tool_result_texts(call.sent)
    assert [text for call_id, text in results if call_id == "tg1"] == [GATE_ANSWER_MOVED_ON_RESULT]
    assert await _bookings(call) == 0
    creates = _indices(call.sent[second_turn_at:], realtime_events.ResponseCreateEvent)
    assert len(creates) == 2, "the moved-on note asked for a response of its own"
    [tg2_output] = _output_indices(call.sent, "tg2")
    assert second_turn_at + creates[-1] > tg2_output


async def test_a_press_whose_release_never_comes_moves_the_waiting_answer_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A press pauses the wait until its release, and a release can be lost (a dropped message, a
    client bug). The wait must not pause forever: past the ceiling the press counts as a new turn,
    so the call moves on with nothing confirmed, and the call flow says why. The gate stays armed:
    when the caller's turn does come through, their "Yes." books."""
    monkeypatch.setattr("concierge.transport.realtime._HELD_PRESS_SECONDS", 0.5)
    log = RecordingConversationLog()
    call, _recorder = await _assemble(monkeypatch, log)

    async def _drive() -> None:
        await call.book()
        await _question_heard(call, "r-said-1")
        await call.press("t1")
        await call.release("t1")
        _caller_audio_item(call.socket, "caller-1")
        _gate_call(call, 1, "Yes.")
        await _wait_for(lambda: bool(_voice(log, "tool_start")[1:]))
        await call.press("t2")  # its release is lost
        await _wait_for(lambda: bool(_voice(log, "gate_answer")))
        _caller_transcript(call.socket, "caller-1", "Yes.")  # too late: the call moved on
        await asyncio.sleep(0.1)
        await call.release("t2")
        call.answer(2, "Yes.")
        await call.result("tg2")
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    [expired] = _voice(log, "caller_hold_expired")
    assert expired["held_ms"] >= 500
    first, second = _voice(log, "gate_answer")
    assert first["outcome"] == "moved_on"
    assert second["outcome"] == "submitted"
    _assert_in_order(
        _timeline(log),
        [
            ("voice", "caller_hold_expired", {}),
            ("voice", "gate_answer", {"outcome": "moved_on"}),
            ("voice", "gate_answer", {"outcome": "submitted"}),
        ],
    )
    results = _sent_tool_result_texts(call.sent)
    assert [text for call_id, text in results if call_id == "tg1"] == [GATE_ANSWER_MOVED_ON_RESULT]
    assert await _bookings(call) == 1


async def test_a_result_waiting_on_a_press_whose_release_never_comes_is_spoken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A result waits while the caller holds the control, and goes at the release (``realtime.py``,
    point 4). With the release lost it waited for good: the caller's "Yes." booked and they never
    heard so. Past the same ceiling the press no longer holds delivery back: the result goes in
    and is asked to be spoken, with the release still to come."""
    monkeypatch.setattr("concierge.transport.realtime._HELD_PRESS_SECONDS", 0.5)
    log = RecordingConversationLog()
    call, _recorder = await _assemble(monkeypatch, log)
    backend = call.app.state.backend
    real_confirm = backend.confirm_hold
    committing = asyncio.Event()
    let_through = asyncio.Event()

    async def _slow_confirm(*args: Any, **kwargs: Any) -> Any:
        committing.set()
        await let_through.wait()
        return await real_confirm(*args, **kwargs)

    monkeypatch.setattr(backend, "confirm_hold", _slow_confirm)
    pressed_at = 0

    async def _drive() -> None:
        nonlocal pressed_at
        await call.book()
        await _question_heard(call, "r-said-1")
        await call.press("t1")
        await call.release("t1")
        call.answer(1, "Yes.")
        await asyncio.wait_for(committing.wait(), timeout=3.0)
        pressed_at = len(call.sent)
        await call.press("t2")  # its release is lost
        let_through.set()
        await call.result("tg1")
        await asyncio.sleep(0.1)
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert await _bookings(call) == 1
    [expired] = _voice(log, "caller_hold_expired")
    assert expired["held_ms"] >= 500
    after = call.sent[pressed_at:]
    [tg1_output] = _output_indices(after, "tg1")
    creates = _indices(after, realtime_events.ResponseCreateEvent)
    assert creates and creates[-1] > tg1_output, "the result went in but was never asked to be said"


# --- 3. a vendor stall mid-question ----------------------------------------------------------------


async def test_a_press_after_a_stall_mid_question_still_cuts_a_question_never_heard_in_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The vendor stalls mid-question long enough for the output transport's fallback (3 s with
    no audio queued) to report the bot stopped; then the rest of the question plays and the caller
    presses over it. That stop was not the question's end: the vendor was still generating it. The caller
    never heard the action in full, so their "Yes." re-states it rather than booking."""
    log = RecordingConversationLog()
    call, _recorder = await _assemble(monkeypatch, log)

    async def _drive() -> None:
        await call.book()
        await _bot(call, BotStartedSpeakingFrame)
        await _bot(call, BotStoppedSpeakingFrame)  # the stall
        await _bot(call, BotStartedSpeakingFrame)  # the rest of the question
        await call.press("t1")
        _vendor_response_done(call.socket, "r-said-1")
        await asyncio.sleep(0.05)
        await _bot(call, BotStoppedSpeakingFrame)
        await call.release("t1")
        call.answer(1, "Yes.")
        await call.result("tg1")
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert await _bookings(call) == 0, "booked on a question the caller never heard in full"
    assert not _voice(log, "gate_heard_in_full")
    _assert_in_order(
        _timeline(log),
        [
            ("voice", "bot_speech_start", {}),
            ("voice", "gate_question_stalled", {}),
            ("voice", "bot_speech_end", {}),
            ("voice", "bot_speech_start", {}),
            ("voice", "barge_in", {}),
            ("voice", "gate_question_cut", {}),
            ("voice", "gate_answer", {"outcome": "submitted", "previous_turn_interrupted": True}),
            ("agents", "gate_restated", {"reason": "previous_turn_interrupted"}),
        ],
    )


async def test_a_press_in_the_gap_of_a_stall_cuts_the_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller presses during the stall itself, when nothing is playing for that instant. The
    press still cuts the question off — the rest of it is never played."""
    log = RecordingConversationLog()
    call, _recorder = await _assemble(monkeypatch, log)

    async def _drive() -> None:
        await call.book()
        await _bot(call, BotStartedSpeakingFrame)
        await _bot(call, BotStoppedSpeakingFrame)  # the stall
        await call.press("t1")
        _vendor_response_done(call.socket, "r-said-1")
        await asyncio.sleep(0.05)
        await call.release("t1")
        call.answer(1, "Yes.")
        await call.result("tg1")
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert await _bookings(call) == 0
    assert _voice(log, "gate_question_cut")
    [answer] = _voice(log, "gate_answer")
    assert answer["previous_turn_interrupted"] is True


@pytest.mark.parametrize("order", ["done_then_stop", "stop_then_done"])
async def test_a_question_played_to_the_end_is_heard_in_full_whichever_comes_first(
    monkeypatch: pytest.MonkeyPatch, order: str
) -> None:
    """Both orders of the vendor's ``response.done`` and the final bot stop happen on a real call
    (Pipecat 1.12, ``transports/base_output.py``). Usually the vendor is done first: it generates
    faster than real time, and the output transport reports the stop when it plays the
    ``TTSStoppedFrame`` the vendor service pushes at ``response.done``, queued behind the audio.
    The stop comes first only when the vendor stalls long enough for the transport's fallback
    (3 s with no audio queued) to fire — and then the stop it reports is the only one: that
    ``TTSStoppedFrame`` stops nothing that is not still speaking.

    Either way the question was played to the end with no press, so it was heard in full, once,
    and is never left stalled: the press after it is an answer, not a barge-in, and books."""
    log = RecordingConversationLog()
    call, _recorder = await _assemble(monkeypatch, log)

    async def _drive() -> None:
        await call.book()
        await _bot(call, BotStartedSpeakingFrame)
        if order == "done_then_stop":
            _vendor_response_done(call.socket, "r-said-1")
            await asyncio.sleep(0.05)
            await _bot(call, BotStoppedSpeakingFrame)
        else:
            await _bot(call, BotStoppedSpeakingFrame)
            await asyncio.sleep(0.1)
            _vendor_response_done(call.socket, "r-said-1")
        await asyncio.sleep(0.2)
        await call.press("t1")
        await call.release("t1")
        call.answer(1, "Yes.")
        await call.result("tg1")
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert await _bookings(call) == 1
    assert len(_voice(log, "gate_heard_in_full")) == 1
    assert not _voice(log, "gate_question_cut")
    assert len(_voice(log, "gate_question_stalled")) == (order == "stop_then_done")
    _assert_in_order(
        _timeline(log),
        [
            ("voice", "bot_speech_start", {}),
            ("voice", "gate_heard_in_full", {}),
            ("voice", "press", {"bot_speaking": False}),
        ],
    )
    [answer] = _voice(log, "gate_answer")
    assert answer["previous_turn_interrupted"] is False


# --- 4. the vendor could not transcribe the caller -------------------------------------------------


async def test_a_turn_the_vendor_could_not_transcribe_is_asked_again_at_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The vendor reports ``conversation.item.input_audio_transcription.failed``, which the stock
    receive loop has no branch for: no transcript will ever come for that turn. The gate answer
    must not wait for one. Whether the failure lands before the agent's call or while it waits,
    the caller is asked again at once, the brain is not called and the gate stays armed — a "Yes."
    on the next turn books — and the call flow says why."""
    caplog.set_level(logging.INFO)
    # Long enough that a call still waiting for the failed transcript cannot answer in time.
    monkeypatch.setattr("concierge.transport.gate_answer._TRANSCRIPT_WAIT_SECONDS", 30.0)
    log = RecordingConversationLog()
    call, _recorder = await _assemble(monkeypatch, log)

    async def _drive() -> None:
        await call.book()
        await _question_heard(call, "r-said-1")

        await call.press("t1")
        await call.release("t1")
        _caller_audio_item(call.socket, "caller-1")
        _transcription_failed(call, "caller-1")  # before the agent's call
        _gate_call(call, 1)
        assert await call.result("tg1") == DEFAULT_GATE_ANSWER_UNHEARD_MESSAGE
        await _question_heard(call, "r-said-2")

        await call.press("t2")
        await call.release("t2")
        _caller_audio_item(call.socket, "caller-2")
        _gate_call(call, 2)
        await asyncio.sleep(0.2)
        _transcription_failed(call, "caller-2")  # while the call waits
        assert await call.result("tg2") == DEFAULT_GATE_ANSWER_UNHEARD_MESSAGE
        await _question_heard(call, "r-said-3")

        await call.press("t3")
        await call.release("t3")
        call.answer(3, "Yes.")
        await call.result("tg3")
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert await _bookings(call) == 1
    failed = _voice(log, "caller_transcript_failed")
    assert len(failed) == 2 and not any(r["stale"] for r in failed)
    answers = _voice(log, "gate_answer")
    assert [r["outcome"] for r in answers] == [
        "transcription_failed",
        "transcription_failed",
        "submitted",
    ]
    assert all(r["waited_ms"] < 1000 for r in answers[:2])
    # The brain heard one answer only: the "Yes." that booked.
    assert len([r for r in _flow(log, "agents") if r["event"] == "turn_start"]) == 2
    for call_id in ("tg1", "tg2"):
        [output] = _output_indices(call.sent, call_id)
        assert isinstance(call.sent[output + 1], realtime_events.ResponseCreateEvent)
    assert any("could not transcribe" in r.getMessage() for r in caplog.records)


# --- 5. "Shall I cancel…?" answered in the caller's own words --------------------------------------


class _CancelsTheListedBooking:
    """The brain's model for "cancel my haircut": it lists the caller's bookings, then proposes
    cancelling the one listed, by the handle the list gave it, as a real model must."""

    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.calls += 1
        listed = [m for m in messages if isinstance(m, ToolMessage) and m.tool_call_id == "list-1"]
        if not listed:
            call = {"name": "my_bookings", "args": {}, "id": "list-1", "type": "tool_call"}
            return AIMessage(content="", tool_calls=[call])
        if not any(isinstance(m, ToolMessage) and m.tool_call_id == "hold-1" for m in messages):
            ref = json.loads(str(listed[0].content))[0]["booking_ref"]
            call = {
                "name": "hold_cancel_booking",
                "args": {"booking_ref": ref},
                "id": "hold-1",
                "type": "tool_call",
            }
            return AIMessage(content="", tool_calls=[call])
        return AIMessage(content="Anything else I can help with?")


@pytest.mark.parametrize(("said", "cancelled"), [("Cancel it.", True), ("Keep it.", False)])
async def test_a_spoken_answer_to_a_cancel_readback_cancels_only_on_cancel_it(
    monkeypatch: pytest.MonkeyPatch, said: str, cancelled: bool
) -> None:
    """The most natural yes to "Shall I cancel your haircut…?" is "Cancel it", and it used to
    decline: the hold was released and the caller told the booking was not cancelled. Driven
    through the voice pipeline and the real ``/v1/chat`` gate, it cancels; "Keep it" keeps it."""
    backend = StubBackend(now=_GATE_NOW)
    seeded = backend.seed_booking(
        owner="caller",
        business_id="biz_salon_1",
        service="Men's Haircut",
        start_at=_GATE_NOW + timedelta(days=3),
        location_id="loc_bne_valley",
        staff_name="Geoffrey",
    )
    log = RecordingConversationLog()
    call, _recorder = await _assemble(
        monkeypatch, log, model=_CancelsTheListedBooking(), backend=backend
    )

    async def _drive() -> None:
        readback = await call.book()  # the caller's request; this brain proposes the cancel
        assert "cancel your Men's Haircut" in readback, readback
        await _bot(call, BotStartedSpeakingFrame)
        _vendor_response_done(call.socket, "r-said-1")
        await asyncio.sleep(0.05)
        await _bot(call, BotStoppedSpeakingFrame)
        await asyncio.sleep(0.2)
        await call.press("t1")
        await call.release("t1")
        call.answer(1, said)
        await call.result("tg1")
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    everything = await backend.my_bookings(Principal(user_id="u1"), include_past=True)
    statuses = [b.status for b in everything if b.booking_ref == seeded.booking_ref]
    assert statuses == [BookingStatus.CANCELLED if cancelled else BookingStatus.CONFIRMED]
    assert not backend._holds, "the hold is resolved either way, never left to expire"
