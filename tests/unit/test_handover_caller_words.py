"""The brain hears what the caller said, not only the voice agent's reading of it (P12).

Dev call 2026-10-09, Realtime: the caller said "haircut next week near Brisbane". The voice agent
delegated "search for a hair cut… near where the caller is", and ``ask_the_concierge`` forwarded
only that, so the brain searched for today. The date never reached it.

Each delegation now carries the caller's own transcript of the turn that triggered it: the brain
gets those words as the message, with the agent's wording as a secondary note. A transcript that is
late (past a short bounded wait), missing or failed falls back to the agent's wording alone, exactly
as before. The words reach only the conversation log; the call-flow lines say only whether they came
and how long they were.

Driven through the REAL assembly: ``realtime_stages`` + ``build_pipeline`` against the vendor's real
receive loop on a fake socket, and the REAL ``/v1/chat`` app over the real graph and stub backend,
with a model that records what it was sent.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pipecat.frames.frames import EndFrame

import concierge.observability.conversation_log as conversation_log_module
import concierge.transport.gate_answer as gate_answer_module
from concierge.observability.conversation_log import ConversationRecorder
from concierge.transport.delegation import ASK_THE_CONCIERGE_TOOL_NAME
from tests.unit._helpers import RecordingConversationLog, binding_for_tests
from tests.unit.test_call_flow_log import CALL_ID, _Call, _flow
from tests.unit.test_transport_gate_answer_replays import _transcription_failed
from tests.unit.test_transport_pipeline import (
    _caller_audio_item,
    _caller_transcript,
    _FakeVendor,
    _gate_bridge,
    _gate_jwt,
    _GateScriptedModel,
    _realtime_worker_with_vendor,
    _run,
    _session_ready,
    _vendor_calls_function,
    _vendor_response_done,
)

CALLER_SAID = "Can you find me a haircut next week near Brisbane?"
AGENT_SENT = "search for a hair cut near where the caller is"
"""The 10-09 hand-over: the agent's request has no day in it."""


class _RecordingModel(_GateScriptedModel):
    """The brain's model, answering in words and keeping every message list it was sent."""

    def __init__(self) -> None:
        super().__init__([])
        self.seen: list[list[BaseMessage]] = []

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.seen.append(list(messages))
        return await super().ainvoke(messages, config, **kwargs)

    def human_messages(self) -> list[str]:
        """The caller-side message of each brain turn, in order."""
        texts: list[str] = []
        for messages in self.seen:
            last = [m for m in messages if isinstance(m, HumanMessage)][-1]
            if not texts or texts[-1] != last.content:
                texts.append(str(last.content))
        return texts


async def _assemble(
    monkeypatch: pytest.MonkeyPatch, log: RecordingConversationLog
) -> tuple[_Call, _RecordingModel]:
    monkeypatch.setattr(conversation_log_module, "_log", log)
    model = _RecordingModel()
    bridge, app = _gate_bridge(model)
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
    return _Call(stages, worker, sent, app, vendor), model


async def _ask(call: _Call, *, transcript: str | None, item: str = "caller-0") -> None:
    """The caller's committed turn, its transcript if one came before the call, then the agent's
    ``ask_the_concierge`` with its own wording."""
    await _session_ready(call.sent)
    await call.press("t0")
    await call.release("t0")
    _caller_audio_item(call.socket, item)
    if transcript is not None:
        _caller_transcript(call.socket, item, transcript)
    _delegate(call, "tc0", "r-0")


def _delegate(call: _Call, call_id: str, response_id: str) -> None:
    _vendor_calls_function(
        call.socket, call_id, ASK_THE_CONCIERGE_TOOL_NAME, {"request": AGENT_SENT}, response_id
    )
    _vendor_response_done(call.socket, response_id)


def _started(log: RecordingConversationLog) -> tuple[dict[str, Any], dict[str, Any]]:
    """The voice stage's ``brain_turn_start`` and the brain's ``turn_start`` for the one turn."""
    [voice] = [r for r in _flow(log, "voice") if r["event"] == "brain_turn_start"]
    [agents] = [r for r in _flow(log, "agents") if r["event"] == "turn_start"]
    return voice, agents


@pytest.fixture
def caplog_info(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    caplog.set_level(logging.INFO)
    return caplog


async def test_the_brain_hears_next_week_when_the_agent_left_it_out(
    monkeypatch: pytest.MonkeyPatch, caplog_info: pytest.LogCaptureFixture
) -> None:
    log = RecordingConversationLog()
    call, model = await _assemble(monkeypatch, log)

    async def _drive() -> None:
        await _ask(call, transcript=CALLER_SAID)
        await call.result("tc0")
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    [message] = model.human_messages()
    assert "next week" in message, message
    assert message.startswith(CALLER_SAID), "the caller's words are the message"
    assert AGENT_SENT in message, "the agent's wording rides along as a note"
    assert model.calls == 1

    voice, agents = _started(log)
    assert voice["caller_words"] is True
    assert voice["caller_words_chars"] == len(CALLER_SAID)
    assert agents["caller_words"] is True
    assert agents["caller_words_chars"] == len(CALLER_SAID)
    assert agents["delegated"] is True

    # The words reach the conversation log, as the turn the brain took…
    [user_turn] = [r for r in log.records if r["event"] == "user_turn" and r["service"] == "agents"]
    assert "next week" in user_turn["text"]
    # …and no application log line.
    for record in caplog_info.records:
        assert "next week" not in record.getMessage(), record.getMessage()


async def test_a_transcript_that_lands_just_after_the_call_is_waited_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """gpt-4o-transcribe can finish after the agent has already delegated (#169)."""
    log = RecordingConversationLog()
    call, model = await _assemble(monkeypatch, log)

    async def _drive() -> None:
        await _ask(call, transcript=None)
        await asyncio.sleep(0.3)
        _caller_transcript(call.socket, "caller-0", CALLER_SAID)
        await call.result("tc0")
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    [message] = model.human_messages()
    assert "next week" in message, message
    voice, _agents = _started(log)
    assert voice["caller_words"] is True


async def test_a_transcript_later_than_the_wait_falls_back_to_the_agents_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gate_answer_module, "_TRANSCRIPT_WAIT_SECONDS", 0.2)
    log = RecordingConversationLog()
    call, model = await _assemble(monkeypatch, log)

    async def _drive() -> None:
        await _ask(call, transcript=None)
        await call.result("tc0")
        _caller_transcript(call.socket, "caller-0", CALLER_SAID)  # too late for this turn
        await asyncio.sleep(0.1)
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert model.human_messages() == [AGENT_SENT]
    voice, agents = _started(log)
    assert voice["caller_words"] is False
    assert voice["caller_words_chars"] == 0
    assert agents["caller_words"] is False


async def test_a_failed_transcript_falls_back_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The vendor said no transcript is coming: there is nothing to wait for."""
    monkeypatch.setattr(gate_answer_module, "_TRANSCRIPT_WAIT_SECONDS", 10.0)
    log = RecordingConversationLog()
    call, model = await _assemble(monkeypatch, log)
    elapsed: list[float] = []

    async def _drive() -> None:
        await _session_ready(call.sent)
        await call.press("t0")
        await call.release("t0")
        _caller_audio_item(call.socket, "caller-0")
        _transcription_failed(call, "caller-0")
        await asyncio.sleep(0.1)
        started = time.monotonic()
        _delegate(call, "tc0", "r-0")
        await call.result("tc0")
        elapsed.append(time.monotonic() - started)
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert model.human_messages() == [AGENT_SENT]
    assert elapsed[0] < 5.0, f"it waited {elapsed[0]:.1f}s for a transcript that was never coming"
    voice, _agents = _started(log)
    assert voice["caller_words"] is False


async def test_a_delegation_with_no_caller_turn_is_the_agents_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No committed caller turn (the agent delegated on its own): no words to send, no wait."""
    monkeypatch.setattr(gate_answer_module, "_TRANSCRIPT_WAIT_SECONDS", 10.0)
    log = RecordingConversationLog()
    call, model = await _assemble(monkeypatch, log)
    elapsed: list[float] = []

    async def _drive() -> None:
        await _session_ready(call.sent)
        started = time.monotonic()
        _delegate(call, "tc0", "r-0")
        await call.result("tc0")
        elapsed.append(time.monotonic() - started)
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert model.human_messages() == [AGENT_SENT]
    assert elapsed[0] < 5.0
    voice, _agents = _started(log)
    assert voice["caller_words"] is False


async def test_a_transcript_of_an_earlier_turn_is_never_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Words the vendor finished for a turn before this one belong to that turn."""
    monkeypatch.setattr(gate_answer_module, "_TRANSCRIPT_WAIT_SECONDS", 0.2)
    log = RecordingConversationLog()
    call, model = await _assemble(monkeypatch, log)

    async def _drive() -> None:
        await _session_ready(call.sent)
        await call.press("t0")
        await call.release("t0")
        _caller_audio_item(call.socket, "caller-0")
        await call.press("t1")
        await call.release("t1")
        _caller_audio_item(call.socket, "caller-1")
        _caller_transcript(call.socket, "caller-0", CALLER_SAID)  # the earlier turn's
        _delegate(call, "tc0", "r-0")
        await call.result("tc0")
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert model.human_messages() == [AGENT_SENT]


async def test_a_second_delegation_in_the_same_turn_sends_only_the_agents_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller's words went with the first; the second is the agent's own follow-up."""
    log = RecordingConversationLog()
    call, model = await _assemble(monkeypatch, log)
    second = "now look near Fortitude Valley instead"

    async def _drive() -> None:
        await _ask(call, transcript=CALLER_SAID)
        await call.result("tc0")
        _vendor_calls_function(
            call.socket, "tc1", ASK_THE_CONCIERGE_TOOL_NAME, {"request": second}, "r-1"
        )
        _vendor_response_done(call.socket, "r-1")
        await call.result("tc1")
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    first, then = model.human_messages()
    assert "next week" in first
    assert then == second


async def test_a_second_delegation_after_the_first_gave_up_does_not_wait_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One wait per turn: the first delegation already waited out this turn's transcript, so the
    agent's follow-up in the same turn goes at once rather than adding the wait a second time."""
    monkeypatch.setattr(gate_answer_module, "_TRANSCRIPT_WAIT_SECONDS", 2.0)
    log = RecordingConversationLog()
    call, model = await _assemble(monkeypatch, log)
    second = "now look near Fortitude Valley instead"
    elapsed: list[float] = []

    async def _drive() -> None:
        started = time.monotonic()
        await _ask(call, transcript=None)
        await call.result("tc0")
        elapsed.append(time.monotonic() - started)
        started = time.monotonic()
        _vendor_calls_function(
            call.socket, "tc1", ASK_THE_CONCIERGE_TOOL_NAME, {"request": second}, "r-1"
        )
        _vendor_response_done(call.socket, "r-1")
        await call.result("tc1")
        elapsed.append(time.monotonic() - started)
        await call.worker.queue_frame(EndFrame())

    await _run(call.worker, _drive)

    assert model.human_messages() == [AGENT_SENT, second]
    assert elapsed[0] >= 2.0, "the first delegation never waited: the wait was not reached"
    assert elapsed[1] < 1.0, f"the follow-up waited {elapsed[1]:.1f}s for the same transcript"
