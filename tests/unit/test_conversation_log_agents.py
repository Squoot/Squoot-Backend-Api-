"""The brain's part of the conversation log (``concierge-pii-egress-controls`` FR-014/FR-020):
each ``/v1/chat`` turn's message and reply, and every tool call with its arguments and result.

Driven through the real app (``create_app``) over the real graph and stub backend, with a model
that STREAMS — the reply text the client is sent only exists as streamed chunks
(``_stream_turn`` skips whole messages), so a non-streaming scripted model would leave every reply
assertion here passing on nothing.
"""

from __future__ import annotations

import base64
import json
import logging
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

import concierge.observability.conversation_log as conversation_log_module
from concierge.api import create_app
from concierge.brain.graph import build_graph
from concierge.observability.conversation_log import CONVERSATION_EVENTS
from concierge.observability.logging import configure_log_hygiene
from concierge.tools.backend import StubBackend
from tests.unit._a2ui import book
from tests.unit._helpers import RecordingConversationLog

NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
SLOT = datetime(2026, 7, 17, 15, 0, tzinfo=UTC)

READ_CALL = {"name": "search_providers", "args": {"query": "barber"}, "id": "call_read_1"}
HOLD_CALL = {
    "name": "hold_create_booking",
    "args": {
        "business_id": "biz_salon_1",
        "service": "Men's Haircut",
        "staff_name": "Geoffrey",
        "start_at": SLOT.isoformat(),
        "location_id": "loc_bne_valley",
    },
    "id": "call_hold_1",
}
CALLER_SAYS = "find me a barber near Fortitude Valley, my name is Wilhelmina Zothique"
REPLY = "Sharp & Co Barbers in the Valley has a 3pm with Geoffrey."


class StreamingScriptedModel(BaseChatModel):
    """Replays scripted replies as a real chat model streams them: text in pieces, a tool call as
    ``tool_call_chunks`` — so LangGraph's ``messages`` mode yields the chunks ``/v1/chat`` turns
    into ``token`` events, exactly as it does for a live model."""

    replies: list[AIMessage]

    @property
    def _llm_type(self) -> str:
        return "streaming-scripted"

    def _next(self) -> AIMessage:
        return self.replies.pop(0) if self.replies else AIMessage(content="Anything else?")

    def _generate(self, messages: list[BaseMessage], *a: Any, **k: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next())])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        reply = self._next()
        if reply.tool_calls:
            chunks = [
                {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i}
                for i, c in enumerate(reply.tool_calls)
            ]
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=chunks))
            return
        text = str(reply.content)
        middle = len(text) // 2
        for piece in (text[:middle], text[middle:]):
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))


def _jwt(sub: str = "u1") -> str:
    def b64(d: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    return f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': sub})}.sig"


def _client(replies: list[AIMessage]) -> TestClient:
    model = StreamingScriptedModel(replies=replies)
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    return TestClient(create_app(graph=graph, backend=backend))


def _turn(client: TestClient, body: dict[str, Any], **headers: str) -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []
    with client.stream(
        "POST",
        "/v1/chat",
        headers={"Authorization": f"Bearer {_jwt()}", **headers},
        json={"session_id": "s1", **body},
    ) as resp:
        assert resp.status_code == 200
        event = None
        for line in resp.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and event:
                out.append((event, json.loads(line.split(":", 1)[1].strip())))
                event = None
    return out


@pytest.fixture
def log(monkeypatch: pytest.MonkeyPatch) -> RecordingConversationLog:
    recording = RecordingConversationLog()
    monkeypatch.setattr(conversation_log_module, "_log", recording)
    return recording


def _conversation(log: RecordingConversationLog) -> list[dict[str, Any]]:
    """The conversation's own records, without the turn's call-flow steps."""
    return [r for r in log.records if r["event"] in CONVERSATION_EVENTS]


def test_a_turn_is_recorded_with_its_tool_calls(log: RecordingConversationLog) -> None:
    client = _client([AIMessage(content="", tool_calls=[READ_CALL]), AIMessage(content=REPLY)])

    events = _turn(client, {"message": CALLER_SAYS})

    # The client's stream is what it always was: the reply, then done.
    assert [d["text"] for e, d in events if e == "token"] == [REPLY]
    assert events[-1][0] == "done"

    assert [(r["event"], r.get("tool")) for r in _conversation(log)] == [
        ("user_turn", None),
        ("tool_call", "search_providers"),
        ("tool_result", "search_providers"),
        ("assistant_turn", None),
    ]
    user, call, result, reply = _conversation(log)
    assert user["text"] == CALLER_SAYS
    assert call["tool_call_id"] == "call_read_1" and call["args"] == {"query": "barber"}
    assert result["tool_call_id"] == "call_read_1"
    assert "Sharp and Co. Barbers" in result["result"], "the result the model was given, verbatim"
    assert reply["text"] == REPLY
    for record in log.records:
        assert record["v"] == 1
        assert record["service"] == "agents" and record["channel"] == "text"
        assert record["session_id"] == "s1"
        assert record["thread_id"] == "u1:s1" and record["user_id"] == "u1"
    assert set(log.streams) == {f"agents/{datetime.now(UTC).date().isoformat()}/s1"}
    assert log.flushes == [log.streams[0]], "the end of a turn asks for its records to go out"


def test_a_held_write_and_its_confirmation_are_recorded(log: RecordingConversationLog) -> None:
    client = _client(
        [AIMessage(content="", tool_calls=[HOLD_CALL]), AIMessage(content="You're booked in.")]
    )

    first = _turn(client, {"message": "book a Men's Haircut with Geoffrey at 3pm"})
    hold = next(d for e, d in first if e == "confirm")["hold_id"]

    held = [r for r in log.records if r["event"] in ("tool_call", "tool_result")]
    assert [(r["event"], r["tool"]) for r in held] == [
        ("tool_call", "hold_create_booking"),
        ("tool_result", "hold_create_booking"),
    ]
    pending = held[1]["result"]["pending_confirmation"]
    assert pending["tool_call_id"] == "call_hold_1" and pending["summary"]
    # A turn that stops at the gate is answered by the question the client is shown.
    [question] = log.events(event="assistant_turn")
    assert question["text"] == pending["summary"]

    log.records.clear()
    second = _turn(client, {"a2ui_action": book(hold)})
    assert any(e == "done" for e, _ in second)

    assert _conversation(log)[0]["event"] == "user_turn"
    assert json.loads(_conversation(log)[0]["text"]) == book(hold)
    [outcome] = log.events(event="tool_result")
    assert outcome["tool"] == "confirm_hold" and outcome["tool_call_id"] == "call_hold_1"
    assert "booking_ref" in outcome["result"]["artifact"]
    assert log.events(event="assistant_turn")[0]["text"] == "You're booked in."


def test_a_voice_turn_is_recorded_on_the_voice_channel(log: RecordingConversationLog) -> None:
    client = _client([AIMessage(content=REPLY)])

    _turn(client, {"message": "hello"}, **{"X-Modality": "voice"})

    assert {r["channel"] for r in log.records} == {"voice"}
    assert {r["service"] for r in log.records} == {"agents"}


def test_a_failed_turn_records_the_notice_the_client_was_sent(
    log: RecordingConversationLog,
) -> None:
    class _Failing(StreamingScriptedModel):
        async def _astream(self, *_a: Any, **_k: Any) -> AsyncIterator[ChatGenerationChunk]:
            raise RuntimeError("model unavailable")
            yield  # pragma: no cover

    model = _Failing(replies=[])
    graph = build_graph(
        StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=lambda t, tools: model
    )
    client = TestClient(create_app(graph=graph))

    events = _turn(client, {"message": "hello"})

    [notice] = [d["message"] for e, d in events if e == "error"]
    assert log.events(event="assistant_turn")[0]["text"] == notice


def test_with_the_log_off_nothing_is_recorded_and_the_stream_is_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    off = RecordingConversationLog(enabled=False)
    monkeypatch.setattr(conversation_log_module, "_log", off)
    client = _client([AIMessage(content="", tool_calls=[READ_CALL]), AIMessage(content=REPLY)])

    events = _turn(client, {"message": CALLER_SAYS})

    assert [d["text"] for e, d in events if e == "token"] == [REPLY]
    assert off.records == [] and off.flushes == []


def test_the_conversation_reaches_the_conversation_log_and_never_an_application_log(
    log: RecordingConversationLog, caplog: pytest.LogCaptureFixture
) -> None:
    """FR-018 / SC-006 with the log ON: the caller's words and the reply land in the conversation
    log (the positive control — the text was live in this process) and in no application log
    record, at any level, from any logger.

    ``create_app(graph=...)`` skips the lifespan, so the vendor-logger pins it applies are applied
    here the same way — at DEBUG, the level local dev runs at — or this would be testing a process
    that does not exist.
    """
    configure_log_hygiene("DEBUG")
    client = _client([AIMessage(content="", tool_calls=[READ_CALL]), AIMessage(content=REPLY)])

    with caplog.at_level(logging.DEBUG):
        _turn(client, {"message": CALLER_SAYS})

    assert log.events(event="user_turn")[0]["text"] == CALLER_SAYS
    assert log.events(event="assistant_turn")[0]["text"] == REPLY
    for record in caplog.records:
        line = record.getMessage()
        assert "Zothique" not in line, f"the caller's words reached {record.name}"
        assert "Sharp & Co Barbers in the Valley" not in line, f"the reply reached {record.name}"


def test_recording_a_malformed_update_never_fails_the_turn(log: RecordingConversationLog) -> None:
    """FR-017: the recording sits inside the turn's own loop, so a message shape it does not expect
    must cost the record, never the turn."""
    from types import SimpleNamespace

    from concierge.api import _collect_reply, _record_tool_events
    from concierge.observability.conversation_log import ConversationRecorder

    recorder = ConversationRecorder(log, service="agents", channel="text", session_id="s1")
    _record_tool_events(recorder, {"messages": [SimpleNamespace(tool_calls=[object()])]}, {})
    reply: list[str] = []
    _collect_reply(reply, {"event": "token", "data": "[1, 2"})
    _collect_reply(reply, {"event": "token"})

    assert reply == []


def test_write_access_revoked_under_a_running_task_never_touches_a_turn(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """squoot_IaC's kill switch: the task role loses its grants while this process still has its
    group configured. Every turn streams exactly as with the log off, the first refusal stops the
    writer, and a later turn sends nothing at all."""
    from concierge.observability.conversation_log import CloudWatchConversationLog
    from tests.unit.test_conversation_log import GROUP, FakeLogsClient

    client = FakeLogsClient(deny_everything=True)
    revoked = CloudWatchConversationLog(GROUP, client_factory=lambda: client)
    monkeypatch.setattr(conversation_log_module, "_log", revoked)
    replies = [AIMessage(content="", tool_calls=[READ_CALL]), AIMessage(content=REPLY)]
    app = _client(replies + [AIMessage(content="Anything else?")])

    with caplog.at_level(logging.WARNING):
        first = _turn(app, {"message": CALLER_SAYS})
        revoked.flush(timeout_seconds=3.0)
        refused_after = client.attempts
        second = _turn(app, {"message": "thanks"})
        revoked.close()

    assert [d["text"] for e, d in first if e == "token"] == [REPLY]
    assert first[-1][0] == "done" and second[-1][0] == "done"
    assert refused_after >= 1 and client.attempts == refused_after
    assert not revoked.enabled
    warnings = [r for r in caplog.records if r.name == conversation_log_module.__name__]
    assert len(warnings) == 1 and "AccessDeniedException" in warnings[0].getMessage()
    assert all("Zothique" not in r.getMessage() for r in caplog.records)
