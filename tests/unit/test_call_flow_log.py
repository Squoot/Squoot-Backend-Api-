"""Every step of a voice call, provable in order from its logs (2026-10-09, problem 13).

On the 2026-10-09 dev call a caller said yes three times and nothing was booked, and the logs could
not say why: they had no press, no barge-in, no re-statement or its reason, no gate verdict, no hold
lifecycle, and the two services' lines carried different ids. These tests drive the REAL assembly —
``realtime_stages`` + ``build_pipeline`` against the vendor's real receive loop on a fake socket
(``test_transport_pipeline.py``'s replay harness), every delegation and gate answer answered by the
REAL ``/v1/chat`` app over the real graph and stub backend — and read the call back the way an
engineer would: the call-flow records of both services, joined by call id and turn id, in ``seq``
order, plus the application log lines that carry the same events without any words.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import timedelta
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from pipecat.frames.frames import BotStartedSpeakingFrame, BotStoppedSpeakingFrame, EndFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.realtime import events as realtime_events

import concierge.observability.conversation_log as conversation_log_module
from concierge.observability.call_flow import CALL_FLOW_EVENTS, bind_call_flow, release_call_flow
from concierge.observability.conversation_log import CONVERSATION_EVENTS, ConversationRecorder
from concierge.tools import capabilities
from concierge.tools.backend import CommitOutcomeUnknown, StubBackend
from concierge.tools.conflicts import ScheduleConflict
from concierge.tools.principal import Principal
from concierge.transport.delegation import ASK_THE_CONCIERGE_TOOL_NAME
from concierge.transport.gate_answer import (
    DEFAULT_GATE_ANSWER_UNHEARD_MESSAGE,
    GATE_ANSWER_TOOL_NAME,
)
from tests.unit._helpers import RecordingConversationLog, binding_for_tests
from tests.unit.test_conversation_log_agents import HOLD_CALL, _client, _turn
from tests.unit.test_schedule_conflicts import NOON, seed
from tests.unit.test_transport_pipeline import (
    _GATE_HOLD_CALL,
    _TURN_AUDIO,
    _caller_audio,
    _caller_audio_item,
    _caller_transcript,
    _FakeVendor,
    _gate_bridge,
    _gate_jwt,
    _GateScriptedModel,
    _pushed_to_talk,
    _realtime_worker_with_vendor,
    _run,
    _sent_tool_result_texts,
    _session_ready,
    _vendor_calls_function,
    _vendor_response_done,
    _wait_for,
)

CALL_ID = "SmallWebRTCConnection#3-0a1b2c3d4e5f60718293a4b5c6d7e8f9"
"""Shaped like Pipecat's own connection id (``<name>#<n>-<hex>``). The stand-in once had no ``#``,
and hid that every application line on dev said ``call_id=-`` (2026-10-12)."""
BOOK_TRANSCRIPT = "Book me a Men's Haircut with Geoffrey at 3pm."
"""The booking turn's transcript: it names the service and the 15:00 time of the hold the model
proposes, so the caller-pick guard sees them as the caller's own words."""
CALLER_WORDS = ("Book me a Men's Haircut", "Yes please", "Yes.")
"""What the caller said, which no application log line may carry."""
BOOKING_WORDS = ("Geoffrey", "Haircut", "Sharp and Co")
"""What the booking says. The brain's own commit line already logs its result; no call-flow line
may carry any of it."""

_FLOW_LINE = re.compile(
    r"^call_flow event=(?P<event>\S+) service=(?P<service>\S+) call_id=(?P<call_id>\S+) "
    r"seq=(?P<seq>\d+)"
)


# --- reading a call back -------------------------------------------------------------------------


def _flow(log: RecordingConversationLog, service: str) -> list[dict[str, Any]]:
    """One service's call-flow records for the call, in ``seq`` order."""
    records = [
        r
        for r in log.records
        if r["service"] == service
        and r.get("call_id") == CALL_ID
        and r["event"] not in CONVERSATION_EVENTS - {"session_start", "session_end"}
    ]
    return sorted(records, key=lambda r: r["seq"])


def _timeline(log: RecordingConversationLog) -> list[dict[str, Any]]:
    """The whole call as one sequence: the voice stage's records in ``seq`` order, with each brain
    turn's records spliced in right after the voice record that started it (``brain_turn_start``,
    joined on ``turn_id``)."""
    brain: dict[str, list[dict[str, Any]]] = {}
    for record in _flow(log, "agents"):
        brain.setdefault(record["turn_id"], []).append(record)
    merged: list[dict[str, Any]] = []
    for record in _flow(log, "voice"):
        merged.append(record)
        if record["event"] == "brain_turn_start":
            merged.extend(brain.pop(record["turn_id"], []))
    assert not brain, f"brain turns no voice turn started: {sorted(brain)}"
    return merged


def _assert_in_order(
    timeline: list[dict[str, Any]], expected: list[tuple[str, str, dict[str, Any]]]
) -> None:
    """``expected`` happens in ``timeline``, in this order (other records may come between)."""
    position = 0
    for service, event, fields in expected:
        while position < len(timeline):
            record = timeline[position]
            position += 1
            if (
                record["service"] == service
                and record["event"] == event
                and all(record.get(k) == v for k, v in fields.items())
            ):
                break
        else:
            seen = [(r["service"], r["event"], r.get("seq")) for r in timeline]
            pytest.fail(f"{service} {event} {fields} not found in order; timeline: {seen}")


def _flow_lines(caplog: pytest.LogCaptureFixture) -> list[dict[str, str]]:
    lines = []
    for record in caplog.records:
        match = _FLOW_LINE.match(record.getMessage())
        if match and record.name == "concierge.call_flow":
            lines.append(match.groupdict())
    return lines


def _assert_lines_mirror_records(
    log: RecordingConversationLog, caplog: pytest.LogCaptureFixture
) -> None:
    """Every call-flow record also reached the application log, with the same call id, event and
    seq — and no line there carries the caller's words."""
    lines = {
        (line["service"], line["call_id"], line["event"], line["seq"])
        for line in _flow_lines(caplog)
    }
    for service in ("voice", "agents"):
        for record in _flow(log, service):
            assert (service, CALL_ID, record["event"], str(record["seq"])) in lines, record
    for record in caplog.records:
        message = record.getMessage()
        assert not any(words in message for words in CALLER_WORDS), message
        if record.name == "concierge.call_flow":
            assert not any(words in message for words in BOOKING_WORDS), message


# --- the assembled call ---------------------------------------------------------------------------


class _Call:
    """The real voice pipeline for one call, its brain, and the moves a caller makes."""

    def __init__(self, stages: Any, worker: Any, sent: list[Any], app: Any, vendor: Any) -> None:
        self.stages = stages
        self.worker = worker
        self.sent = sent
        self.app = app
        self.vendor = vendor

    @property
    def socket(self) -> Any:
        return self.vendor.sockets[-1]

    async def press(self, label: str) -> None:
        await self.worker.queue_frame(
            _pushed_to_talk("push_to_talk_start", f"{label}-start"), FrameDirection.DOWNSTREAM
        )
        await asyncio.sleep(0.05)

    async def release(self, label: str) -> None:
        commits = self._commits()
        await _caller_audio(self.stages, _TURN_AUDIO)
        await self.worker.queue_frame(
            _pushed_to_talk("push_to_talk_stop", f"{label}-stop"), FrameDirection.DOWNSTREAM
        )
        # The vendor answers a turn only once it is committed, and the commit comes at the end of
        # the release's tail (turn_signal.RELEASE_TAIL_SECONDS), not with the stop message itself.
        await _wait_for(lambda: self._commits() > commits)
        await asyncio.sleep(0.05)

    def _commits(self) -> int:
        return sum(isinstance(e, realtime_events.InputAudioBufferCommitEvent) for e in self.sent)

    async def bot_says(self, *, pressed_over_by: str | None = None) -> None:
        """The agent speaks the result it was handed; the caller presses over it, or waits."""
        llm = self.stages.realtime_llm
        await llm.push_frame(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)
        await asyncio.sleep(0.05)
        if pressed_over_by is not None:
            await self.press(pressed_over_by)
        await llm.push_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
        await asyncio.sleep(0.05)

    async def result(self, call_id: str) -> str:
        await _wait_for(lambda: call_id in dict(_sent_tool_result_texts(self.sent)))
        return str(dict(_sent_tool_result_texts(self.sent))[call_id])

    async def book(self) -> str:
        """Press, ask for the haircut, and hear back the readback question."""
        await _session_ready(self.sent)
        await self.press("t0")
        await self.release("t0")
        _caller_audio_item(self.socket, "caller-0")
        _caller_transcript(self.socket, "caller-0", BOOK_TRANSCRIPT)
        _vendor_calls_function(
            self.socket, "tc0", ASK_THE_CONCIERGE_TOOL_NAME, {"request": "book me a haircut"}, "r-0"
        )
        _vendor_response_done(self.socket, "r-0")
        return await self.result("tc0")

    def answer(self, index: int, words: str | None) -> None:
        """The caller's committed turn, its transcript (``None``: none came), and the agent's
        ``submit_gate_answer`` call for it."""
        item = f"caller-{index}"
        _caller_audio_item(self.socket, item)
        if words is not None:
            _caller_transcript(self.socket, item, words)
        _vendor_calls_function(
            self.socket,
            f"tg{index}",
            GATE_ANSWER_TOOL_NAME,
            {"answer": words or "yes"},
            f"r-{index}",
        )
        _vendor_response_done(self.socket, f"r-{index}")


async def _assemble(
    monkeypatch: pytest.MonkeyPatch,
    log: RecordingConversationLog,
    *,
    model: Any = None,
    backend: StubBackend | None = None,
) -> tuple[_Call, ConversationRecorder]:
    """The call, its brain proposing the haircut unless ``model`` proposes something else (with a
    ``backend`` seeded for it)."""
    # The brain writes to the process's log, as the agents service does to the shared group.
    monkeypatch.setattr(conversation_log_module, "_log", log)
    if model is None:
        model = _GateScriptedModel([AIMessage(content="", tool_calls=[_GATE_HOLD_CALL])])
    bridge, app = _gate_bridge(model, backend)
    flow = ConversationRecorder(
        log, service="voice", channel="voice", session_id="s1", user_id="u1", call_id=CALL_ID
    )
    vendor = _FakeVendor()
    stages, worker, sent, _errors = await _realtime_worker_with_vendor(
        monkeypatch,
        vendor,
        bridge=bridge,
        credential=binding_for_tests(_gate_jwt("u1")),
        call_flow=flow,
    )
    return _Call(stages, worker, sent, app, vendor), flow


@pytest.fixture
def caplog_flow(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    caplog.set_level(logging.INFO)
    return caplog


async def test_a_call_booked_after_a_barge_in_reads_back_in_order_across_both_services(
    monkeypatch: pytest.MonkeyPatch, caplog_flow: pytest.LogCaptureFixture
) -> None:
    """Book → press during the confirmation readback → "yes" (re-stated: the readback was cut) →
    the restatement heard in full → "yes" → committed. Every step is in the log, in order, joined
    across the voice stage and the brain by the call id and each brain turn's id."""
    log = RecordingConversationLog()
    call, _flow_recorder = await _assemble(monkeypatch, log)

    async def _drive() -> None:
        await call.book()
        # The vendor is done generating each readback before its end is heard: a bot stop while
        # it is still generating would be a stall, not the end of the question.
        _vendor_response_done(call.socket, "r-said-1")
        await call.bot_says(pressed_over_by="t1")  # the readback, cut off by the press
        await call.release("t1")
        # A bare yes: re-stated over a cut readback ("Yes please" says to act and would commit).
        call.answer(1, "Yes.")
        await call.result("tg1")  # the restatement
        _vendor_response_done(call.socket, "r-said-2")
        await call.bot_says()  # played to the end this time
        await call.press("t2")
        await call.release("t2")
        call.answer(2, "Yes.")
        await call.result("tg2")
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert len(await call.app.state.backend.my_bookings(Principal(user_id="u1"))) == 1
    timeline = _timeline(log)
    _assert_in_order(
        timeline,
        [
            ("voice", "press", {"bot_speaking": False}),
            ("voice", "release", {"committed": True}),
            ("voice", "tool_start", {"tool": ASK_THE_CONCIERGE_TOOL_NAME, "tool_call_id": "tc0"}),
            ("voice", "brain_turn_start", {"tool_call_id": "tc0"}),
            ("agents", "turn_start", {"previous_turn_interrupted": False}),
            ("agents", "tool_start", {"tool": "hold_create_booking"}),
            ("agents", "schedule_check", {"mode": "proposal", "verdict": "no_clash"}),
            ("agents", "tool_end", {"tool": "hold_create_booking", "outcome": "ok"}),
            ("agents", "hold_proposed", {"action": "create", "tool_call_id": "call_hold_1"}),
            ("agents", "gate_asked", {"reask": False}),
            ("agents", "turn_end", {"outcome": "done", "gate_armed": True}),
            ("voice", "brain_turn_end", {"outcome": "done", "gate_asked": True}),
            ("voice", "gate_asked", {"new_gate": True, "states_action": True}),
            ("voice", "tool_end", {"tool": ASK_THE_CONCIERGE_TOOL_NAME, "outcome": "ok"}),
            # The readback starts playing; the caller presses over it.
            ("voice", "bot_speech_start", {}),
            ("voice", "press", {"bot_speaking": True}),
            ("voice", "barge_in", {}),
            ("voice", "gate_question_cut", {}),
            ("voice", "bot_speech_end", {"interrupted": True}),
            ("voice", "release", {"committed": True}),
            ("voice", "tool_start", {"tool": GATE_ANSWER_TOOL_NAME, "tool_call_id": "tg1"}),
            ("voice", "gate_answer", {"outcome": "submitted", "previous_turn_interrupted": True}),
            ("voice", "brain_turn_start", {"previous_turn_interrupted": True}),
            ("agents", "turn_start", {"previous_turn_interrupted": True}),
            ("agents", "gate_restated", {"reason": "previous_turn_interrupted"}),
            ("agents", "turn_end", {"outcome": "done", "gate_armed": True}),
            ("voice", "brain_turn_end", {"outcome": "done", "gate_asked": True}),
            ("voice", "gate_asked", {"new_gate": False}),
            ("voice", "tool_end", {"tool": GATE_ANSWER_TOOL_NAME, "outcome": "ok"}),
            # The restatement plays to the end: heard in full.
            ("voice", "bot_speech_start", {}),
            ("voice", "gate_heard_in_full", {}),
            ("voice", "bot_speech_end", {"interrupted": False}),
            ("voice", "press", {"bot_speaking": False}),
            ("voice", "release", {"committed": True}),
            ("voice", "gate_answer", {"outcome": "submitted", "previous_turn_interrupted": False}),
            ("voice", "brain_turn_start", {"previous_turn_interrupted": False}),
            ("agents", "gate_verdict", {"verdict": "yes", "via": "words"}),
            ("agents", "hold_committed", {}),
            ("agents", "turn_end", {"outcome": "done", "gate_armed": False}),
            ("voice", "brain_turn_end", {"outcome": "done", "gate_asked": False}),
            # The scripted model's reply is not streamed, so this answer's result has no words.
            ("voice", "tool_end", {"tool": GATE_ANSWER_TOOL_NAME, "tool_call_id": "tg2"}),
        ],
    )

    # Joined, not guessed: every brain turn the voice stage started is answered by the brain under
    # the same call id and turn id, and the hold the gate asked about is the one committed.
    voice_turns = [r["turn_id"] for r in _flow(log, "voice") if r["event"] == "brain_turn_start"]
    brain_turns = [r["turn_id"] for r in _flow(log, "agents") if r["event"] == "turn_start"]
    assert voice_turns == brain_turns and len(set(voice_turns)) == 3
    [proposed] = [r for r in timeline if r["event"] == "hold_proposed"]
    [committed] = [r for r in timeline if r["event"] == "hold_committed"]
    assert proposed["hold_id"] == committed["hold_id"]
    assert committed["status"] in {"pending", "confirmed"}
    # The brain stamps the call and turn on its words and tool records too, not only its flow.
    brain_records = [r for r in log.records if r["service"] == "agents"]
    assert {r["call_id"] for r in brain_records} == {CALL_ID}
    assert {r["turn_id"] for r in brain_records} == set(voice_turns)

    # Ordered at the source: seq counts up per service, and no record is stamped before the one
    # it follows.
    for service in ("voice", "agents"):
        records = _flow(log, service)
        assert [r["seq"] for r in records] == sorted({r["seq"] for r in records})
        stamps = [r["ts"] for r in records]
        assert stamps == sorted(stamps), service
    played = [r for r in timeline if r["event"] == "barge_in"][0]["played_ms"]
    assert isinstance(played, int) and played >= 0
    assert {r["event"] for r in timeline} <= CALL_FLOW_EVENTS
    _assert_lines_mirror_records(log, caplog_flow)


async def test_no_transcript_a_late_one_and_an_unknown_commit_outcome_are_each_logged(
    monkeypatch: pytest.MonkeyPatch, caplog_flow: pytest.LogCaptureFixture
) -> None:
    """The failure paths fire their own records: the answer whose transcript never came in time
    (asked again), that transcript landing late, and a commit the backend could not confirm."""
    monkeypatch.setattr("concierge.transport.gate_answer._TRANSCRIPT_WAIT_SECONDS", 0.2)
    log = RecordingConversationLog()
    call, _flow_recorder = await _assemble(monkeypatch, log)

    async def _commit_lost(*_args: Any, **_kwargs: Any) -> Any:
        raise CommitOutcomeUnknown("the commit's answer never arrived")

    async def _drive() -> None:
        await call.book()
        _vendor_response_done(call.socket, "r-said-1")
        await call.bot_says()  # the readback, heard in full
        await call.press("t1")
        await call.release("t1")
        call.answer(1, None)  # no transcript yet
        assert await call.result("tg1") == DEFAULT_GATE_ANSWER_UNHEARD_MESSAGE
        _caller_transcript(call.socket, "caller-1", "Yes.")  # lands after the call gave up
        await _wait_for(lambda: any(r.get("late") for r in log.events(event="caller_transcript")))
        monkeypatch.setattr(call.app.state.backend, "confirm_hold", _commit_lost)
        await call.press("t2")
        await call.release("t2")
        call.answer(2, "Yes.")
        await call.result("tg2")
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    _assert_in_order(
        _timeline(log),
        [
            ("voice", "gate_heard_in_full", {}),
            ("voice", "tool_start", {"tool": GATE_ANSWER_TOOL_NAME, "tool_call_id": "tg1"}),
            ("voice", "gate_answer", {"outcome": "no_transcript"}),
            ("voice", "tool_end", {"tool": GATE_ANSWER_TOOL_NAME, "outcome": "no_transcript"}),
            ("voice", "caller_transcript", {"late": True}),
            ("voice", "gate_answer", {"outcome": "submitted"}),
            ("voice", "brain_turn_start", {}),
            ("agents", "gate_verdict", {"verdict": "yes"}),
            ("agents", "hold_outcome_unknown", {}),
            ("agents", "turn_end", {"outcome": "done", "gate_armed": False}),
            ("voice", "brain_turn_end", {"outcome": "done"}),
        ],
    )
    [no_transcript] = [
        r
        for r in _flow(log, "voice")
        if r["event"] == "gate_answer" and r["outcome"] != "submitted"
    ]
    assert no_transcript["waited_ms"] >= 150
    assert not [r for r in _flow(log, "agents") if r["event"] == "hold_released"], (
        "an unknown outcome is never released — it may be a booking"
    )
    _assert_lines_mirror_records(log, caplog_flow)


async def test_each_release_says_how_loud_it_was_and_a_lost_transcript_says_why(
    monkeypatch: pytest.MonkeyPatch, caplog_flow: pytest.LogCaptureFixture
) -> None:
    """2026-10-15: 9 of 13 caller turns came back with no words of the caller's, and the log could
    say neither why nor whether the audio was even loud enough to transcribe. Through the real
    pipeline: every release logs its hold's level (``caller_audio``), a transcript logs its word
    count, and one with no words logs which kind of nothing it was — never the words."""
    log = RecordingConversationLog()
    call, _flow_recorder = await _assemble(monkeypatch, log)

    async def _drive() -> None:
        await call.book()
        _vendor_response_done(call.socket, "r-said-1")
        await call.bot_says()
        await call.press("t1")
        await call.release("t1")
        _caller_audio_item(call.socket, "caller-1")
        _caller_transcript(call.socket, "caller-1", "")
        await _wait_for(lambda: bool(log.events(event="caller_transcript_failed")))
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    # _TURN_AUDIO: half a second of samples at amplitude 9, far below speech.
    assert [
        (r["audio_ms"], r["level_dbfs"], r["peak_dbfs"], r["voiced_pct"])
        for r in log.events(event="caller_audio")
    ] == [(500, -71, -71, 0), (500, -71, -71, 0)]
    [heard] = log.events(event="caller_transcript")
    assert (heard["chars"], heard["word_count"]) == (len(BOOK_TRANSCRIPT), 9)
    [lost] = log.events(event="caller_transcript_failed")
    assert (lost["reason"], lost["stale"]) == ("empty", False)
    _assert_in_order(
        _timeline(log),
        [
            ("voice", "release", {"committed": True}),
            ("voice", "caller_audio", {}),
            ("voice", "caller_transcript", {}),
            ("voice", "release", {"committed": True}),
            ("voice", "caller_audio", {}),
            ("voice", "caller_transcript_failed", {"reason": "empty"}),
        ],
    )
    _assert_lines_mirror_records(log, caplog_flow)


# --- the brain on its own -------------------------------------------------------------------------


def test_the_brain_stamps_the_call_and_turn_it_was_sent_and_logs_a_decline(
    monkeypatch: pytest.MonkeyPatch, caplog_flow: pytest.LogCaptureFixture
) -> None:
    """``X-Call-Id``/``X-Turn-Id`` are stamped on every record of their turn; a "no" is a decline
    and a release of the very hold that was proposed."""
    log = RecordingConversationLog()
    monkeypatch.setattr(conversation_log_module, "_log", log)
    client = _client([AIMessage(content="", tool_calls=[HOLD_CALL])])

    _turn(
        client,
        {"message": "book a Men's Haircut at 3pm"},
        **{"X-Call-Id": CALL_ID, "X-Turn-Id": "turn-a"},
    )
    _turn(client, {"message": "no"}, **{"X-Call-Id": CALL_ID, "X-Turn-Id": "turn-b"})

    first = [r for r in log.records if r.get("turn_id") == "turn-a"]
    second = [r for r in log.records if r.get("turn_id") == "turn-b"]
    assert first and second and len(first) + len(second) == len(log.records)
    assert {r["call_id"] for r in log.records} == {CALL_ID}
    assert {"user_turn", "tool_call", "tool_result"} <= {r["event"] for r in first}
    [proposed] = [r for r in first if r["event"] == "hold_proposed"]
    events = [(r["event"], r.get("verdict") or r.get("hold_id")) for r in second]
    assert ("gate_verdict", "no") in events
    assert events.index(("gate_verdict", "no")) < events.index(
        ("hold_declined", proposed["hold_id"])
    )
    assert events.index(("hold_declined", proposed["hold_id"])) < events.index(
        ("hold_released", proposed["hold_id"])
    )
    seqs = [r["seq"] for r in sorted(first + second, key=lambda r: r["seq"])]
    assert seqs == list(range(seqs[0], seqs[0] + len(seqs))), "one count across the call's turns"


def test_a_turn_with_no_ids_sent_is_still_one_turn_of_its_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The text client sends neither header: the session stands in for the call, and the turn
    gets an id of its own."""
    log = RecordingConversationLog()
    monkeypatch.setattr(conversation_log_module, "_log", log)
    client = _client([AIMessage(content="Hello there, how can I help?")])

    _turn(client, {"message": "hi"}, **{"X-Turn-Id": "not an id!"})

    assert {r["call_id"] for r in log.records} == {"s1"}
    [turn_id] = {r["turn_id"] for r in log.records}
    assert re.fullmatch(r"[0-9a-f]{32}", turn_id), "a malformed header is replaced, never logged"
    assert [r["event"] for r in log.records if r["event"] in ("turn_start", "turn_end")] == [
        "turn_start",
        "turn_end",
    ]


def test_a_real_connection_id_is_the_call_id_on_both_services_lines(
    monkeypatch: pytest.MonkeyPatch, caplog_flow: pytest.LogCaptureFixture
) -> None:
    """The id a call really has — Pipecat's own connection id, ``#`` and all — is on every line of
    both services, so the §5a queries over the services' own log groups put a call back together.
    On dev every line said ``call_id=-``: the id failed the line's id shape, and the brain refused
    the header and fell back to the session (2026-10-12)."""
    from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

    async def _real_id() -> str:
        connection = SmallWebRTCConnection()
        try:
            return connection.pc_id
        finally:
            await connection.pc.close()

    call_id = asyncio.run(_real_id())
    log = RecordingConversationLog()
    monkeypatch.setattr(conversation_log_module, "_log", log)
    voice = ConversationRecorder(
        log, service="voice", channel="voice", session_id=call_id, call_id=call_id
    )
    client = _client([AIMessage(content="Hello there, how can I help?")])

    voice.flow("press", bot_speaking=False)
    _turn(client, {"message": "hi"}, **{"X-Call-Id": call_id, "X-Turn-Id": "turn-a"})

    lines = _flow_lines(caplog_flow)
    assert {line["service"] for line in lines} == {"voice", "agents"}
    assert {line["call_id"] for line in lines} == {call_id}
    assert {r["call_id"] for r in log.records} == {call_id}, "the header names the call, not s1"


async def test_a_schedule_check_logs_its_clash_verdict() -> None:
    """The check before a proposal reports a clash as a clash, and a standalone check reports its
    own verdict — both at the capability that made them."""
    log = RecordingConversationLog()
    flow = ConversationRecorder(
        log, service="agents", channel="voice", session_id="s1", call_id=CALL_ID
    )
    backend = StubBackend(now=NOON - timedelta(days=3))
    seed(backend, "SQ_8001", NOON, appointment_id="appt_a")
    user = Principal(user_id="u1")
    token = bind_call_flow(flow)
    try:
        with pytest.raises(ScheduleConflict):
            await capabilities.hold_create_booking(
                user, backend, "biz_salon_1", "Men's Haircut", "Marcus", NOON, "loc_bne_valley"
            )
        await capabilities.check_schedule_conflicts(
            user,
            backend,
            start_at=NOON + timedelta(hours=4),
            business_id="biz_salon_1",
            service="Men's Haircut",
            location_id="loc_bne_valley",
        )
    finally:
        release_call_flow(token)

    assert [(r["mode"], r["verdict"]) for r in log.events(event="schedule_check")] == [
        ("proposal", "clash"),
        ("time", "no_clash"),
    ]


def test_a_flow_line_never_carries_words(caplog_flow: pytest.LogCaptureFixture) -> None:
    """A field that is not identifier-shaped is left off the application line; the conversation
    log, the one place words may go, still has it."""
    log = RecordingConversationLog()
    flow = ConversationRecorder(log, service="voice", channel="voice", session_id="s1")

    flow.flow("gate_answer", outcome="submitted", note="yes book it", chars=11)

    [line] = [r.getMessage() for r in caplog_flow.records if r.name == "concierge.call_flow"]
    assert "book" not in line and "note=" not in line
    assert "outcome=submitted" in line and "chars=11" in line and "call_id=s1" in line
    assert log.records[0]["note"] == "yes book it"
    assert json.loads(json.dumps(log.records[0]))["seq"] == 1


# --- the session's ends ---------------------------------------------------------------------------


async def test_a_session_says_how_it_ended(
    monkeypatch: pytest.MonkeyPatch, caplog_flow: pytest.LogCaptureFixture
) -> None:
    """``session_end`` names the termination reason and whether media ever connected; both ends
    carry the call id the brain is sent."""
    from tests.unit.test_conversation_log_voice import _run_session

    log = RecordingConversationLog()
    monkeypatch.setattr(conversation_log_module, "_log", log)

    await _run_session(monkeypatch)

    start, end = log.records
    assert (start["event"], start["call_id"], start["pipeline"]) == (
        "session_start",
        "pc-abc",
        "realtime",
    )
    assert (end["event"], end["reason"], end["media_connected"]) == (
        "session_end",
        "client_closed",
        False,
    )
    assert any(
        line["event"] == "session_end" and line["call_id"] == "pc-abc"
        for line in _flow_lines(caplog_flow)
    )


async def test_the_brain_logs_its_side_of_a_call_that_ended_at_the_gate(
    monkeypatch: pytest.MonkeyPatch, caplog_flow: pytest.LogCaptureFixture
) -> None:
    """The voice stage's ``/v1/session/end`` reaches a thread whose gate is armed: the brain logs
    the end, the gate's "no" as the session's (never a decline by the caller), and the release of
    the very hold that was proposed — numbered on from the call's own turns."""
    from tests.unit import test_interrupt_safety as safety

    log = RecordingConversationLog()
    monkeypatch.setattr(conversation_log_module, "_log", log)
    async with safety._served(safety.Brain()) as brain, safety._bridge(brain) as bridge:
        await brain.ask(bridge)(safety._Call(request="book a haircut at three"))
        await brain.settled()
        await bridge.end_session(safety.SESSION, bearer_token=safety._jwt())
        await brain.settled()

    (created,) = brain.backend.created
    assert brain.backend.released == [created], "the injection: the session end released it"
    words = CONVERSATION_EVENTS - {"session_start", "session_end"}
    steps = sorted(
        (r for r in log.records if r["call_id"] == safety.SESSION and r["event"] not in words),
        key=lambda r: r["seq"],
    )
    events = [(r["event"], r.get("outcome") or r.get("verdict") or r.get("hold_id")) for r in steps]
    ended = events.index(("session_end", None))
    assert events[ended - 1] == ("turn_end", "done")
    assert events[ended:] == [
        ("session_end", None),
        ("gate_verdict", "no"),
        ("hold_released", created),
    ]
    assert steps[ended]["gate_armed"] is True
    assert (steps[ended + 1]["via"], steps[ended + 1]["hold_id"]) == ("session_end", created)
    assert "hold_declined" not in {event for event, _ in events}, "the caller declined nothing"
    seqs = sorted(r["seq"] for r in log.records if r["call_id"] == safety.SESSION)
    assert seqs == list(range(seqs[0], seqs[0] + len(seqs))), "one count across turn and end"
    lines = {(line["event"], line["seq"]) for line in _flow_lines(caplog_flow)}
    assert {(r["event"], str(r["seq"])) for r in steps} <= lines


async def test_a_turn_whose_client_left_while_it_waited_ends_as_never_started(
    monkeypatch: pytest.MonkeyPatch, caplog_flow: pytest.LogCaptureFixture
) -> None:
    """A turn waiting for its thread's previous run whose client leaves never runs (#175), and its
    ``turn_end`` says so — not ``cancelled``, which is a run its client left that carries on."""
    from tests.unit import test_interrupt_safety as safety

    log = RecordingConversationLog()
    monkeypatch.setattr(conversation_log_module, "_log", log)
    async with safety._served(safety.Brain()) as brain, safety._bridge(brain) as bridge:
        brain.backend.categories_gate.clear()
        first = asyncio.create_task(brain.ask(bridge)(safety._Call(request="what can I book")))
        await safety._until(brain.backend.in_categories.is_set)
        waiting = asyncio.create_task(
            brain.ask(bridge)(safety._Call(request="book a haircut at three"))
        )
        await safety._until(lambda: safety._logged(caplog_flow, safety.WAIT_LOG))
        await safety._cut(waiting)
        await safety._until(lambda: safety._logged(caplog_flow, safety.LEFT_WAITING_LOG))
        brain.backend.categories_gate.set()
        await first
        await brain.settled()

    assert brain.backend.created == []
    assert sorted(r["outcome"] for r in log.events(event="turn_end")) == ["done", "not_started"]
    assert any(
        "event=turn_end" in r.getMessage() and "outcome=not_started" in r.getMessage()
        for r in caplog_flow.records
        if r.name == "concierge.call_flow"
    )


async def test_a_turn_whose_wait_gave_up_ends_as_busy(
    monkeypatch: pytest.MonkeyPatch, caplog_flow: pytest.LogCaptureFixture
) -> None:
    """A turn that waited out the thread's previous run never ran, and says so: ``busy``, not the
    ``error`` of a run that failed."""
    import concierge.api.turns as turns
    from tests.unit import test_interrupt_safety as safety

    monkeypatch.setattr(turns, "TURN_WAIT_SECONDS", 0.3)
    log = RecordingConversationLog()
    monkeypatch.setattr(conversation_log_module, "_log", log)
    async with safety._served(safety.Brain()) as brain, safety._bridge(brain) as bridge:
        brain.backend.categories_gate.clear()
        first = asyncio.create_task(brain.ask(bridge)(safety._Call(request="what can I book")))
        await safety._until(brain.backend.in_categories.is_set)
        waited = safety._Call(request="and what about nails")
        await brain.ask(bridge)(waited)
        brain.backend.categories_gate.set()
        await first
        await brain.settled()

    assert "still finishing" in waited.results[0], "the injection: the wait gave up"
    assert sorted(r["outcome"] for r in log.events(event="turn_end")) == ["busy", "done"]
