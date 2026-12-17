"""A gate re-ask reaches the caller once (2026-11-27 dev calls).

The conversation log showed every re-ask doubled — "Sorry, was that a yes? Sorry, was that a
yes?" — while the side model wrote it once. It was not only the log: ``/v1/chat`` sent it twice.
The side model's call inside ``confirm`` streamed through LangGraph's ``messages`` mode, so the
reply went out as ``token`` text AND as the ``confirm`` event's ``assistant_reply``, and every
client joins both: the Go voice gateway (``callBrain``), the Python voice tools
(``append_turn_event_text``) and the text channel the app types on (``textline/channel.py``).

The ``confirm`` event's ``assistant_reply`` is the one delivery (every client speaks it in place of
the summary), so the side reply is never streamed. That also keeps the completion backstop
structural: a side reply claiming the booking is done is replaced before it is sent, which a
streamed copy would already have outrun.

Driven through the real app over the real graph, with a model that STREAMS as a live one does —
the earlier gate tests use a model LangGraph cannot stream from, which is why they never saw it.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage

import concierge.observability.conversation_log as conversation_log_module
from concierge.api.events import EventType
from concierge.transport.delegation import append_turn_event_text
from tests.unit._helpers import RecordingConversationLog
from tests.unit.test_conversation_log_agents import HOLD_CALL, _client, _turn

RE_ASK = "Sorry, was that a yes?"


@pytest.fixture
def log(monkeypatch: pytest.MonkeyPatch) -> RecordingConversationLog:
    recording = RecordingConversationLog()
    monkeypatch.setattr(conversation_log_module, "_log", recording)
    return recording


def _spoken(events: list[tuple[str, dict[str, Any]]]) -> str:
    """What a voice client says for a turn: its events folded as the voice tools fold them (the Go
    gateway's ``callBrain`` does the same: ``token`` text, then the ``confirm`` question)."""
    pieces: list[str] = []
    for kind, data in events:
        append_turn_event_text(pieces, SimpleNamespace(type=EventType(kind), data=data))
    return "".join(pieces).strip()


def _armed_then(said: str, side_reply: str, modality: str) -> list[tuple[str, dict[str, Any]]]:
    client = _client([AIMessage(content="", tool_calls=[HOLD_CALL]), AIMessage(content=side_reply)])
    headers = {"X-Modality": modality}
    first = _turn(client, {"message": "book a Men's Haircut with Geoffrey at 3pm"}, **headers)
    # The first ask is untouched: no tokens, the readback in the confirm event's summary. A voice
    # turn's hold proposal is a tool call, and a tool call says nothing first (#282).
    assert [kind for kind, _ in first] == ["confirm", "done"]
    assert "Geoffrey" in _spoken(first)
    return _turn(client, {"message": said}, **headers)


@pytest.mark.parametrize("modality", ["voice", "text"])
def test_an_unclear_answer_is_re_asked_once(log: RecordingConversationLog, modality: str) -> None:
    events = _armed_then("hmm", RE_ASK, modality)

    assert [d["text"] for kind, d in events if kind == "token"] == [], "the re-ask was streamed"
    (confirm,) = [d for kind, d in events if kind == "confirm"]
    assert confirm["assistant_reply"] == RE_ASK
    assert _spoken(events) == RE_ASK
    # The log records what the caller got: the readback, then the re-ask once.
    asked, reply = log.events(event="assistant_turn")
    assert "Geoffrey" in asked["text"]
    assert reply["text"] == RE_ASK


def test_a_side_reply_claiming_the_booking_is_done_never_reaches_the_caller(
    log: RecordingConversationLog,
) -> None:
    events = _armed_then("hmm", "That's confirmed, you're booked in.", "voice")

    spoken = _spoken(events)
    assert "booked" not in spoken and "confirmed" not in spoken, spoken
    (confirm,) = [d for kind, d in events if kind == "confirm"]
    assert spoken == confirm["assistant_reply"]
