"""Every ``gate_verdict`` says which rule decided it, and how long the answer was — never the answer.

On the 2026-11-27 dev call (e1f788, 13:15:17) a real spoken answer at an armed gate was judged
``unclear`` and nothing in the logs said why: the delegated rule, an empty transcript, a qualified
yes and a long sentence with no commit phrase all logged the same line. Now the line names the
branch of ``_decide`` / ``classify_confirmation`` that made the call (``reason``) and the answer's
length (``words_chars``), and still no caller word reaches it (FR-018).

Driven through the real app over the real graph and stub backend: the hold is proposed by a turn,
and the answer is a second ``/v1/chat`` turn, exactly as the voice stage sends one.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest
from langchain_core.messages import AIMessage

import concierge.observability.conversation_log as conversation_log_module
from concierge.api.call_flow import record_gate_verdict
from concierge.brain.graph import GATE_UNHEARD, SESSION_ENDED, delegated_answer
from concierge.observability.conversation_log import ConversationRecorder
from tests.unit._a2ui import book
from tests.unit._helpers import RecordingConversationLog
from tests.unit.test_conversation_log_agents import HOLD_CALL, _client, _turn


@pytest.fixture
def log(monkeypatch: pytest.MonkeyPatch) -> RecordingConversationLog:
    recording = RecordingConversationLog()
    monkeypatch.setattr(conversation_log_module, "_log", recording)
    return recording


@pytest.fixture
def flow_lines(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    caplog.set_level(logging.INFO, logger="concierge.call_flow")
    return caplog


def _verdict(log: RecordingConversationLog) -> dict[str, Any]:
    [verdict] = log.events(event="gate_verdict")
    return verdict


def _answer_the_gate(
    log: RecordingConversationLog,
    flow_lines: pytest.LogCaptureFixture,
    words: str,
    **headers: str,
) -> dict[str, Any]:
    client = _client([AIMessage(content="", tool_calls=[HOLD_CALL])])
    proposed = _turn(client, {"message": "book me a Men's Haircut at 3pm"})
    assert any(event == "confirm" for event, _ in proposed), proposed
    flow_lines.clear()  # only the answering turn's lines are read for the caller's words
    _turn(client, {"message": words}, **headers)
    return _verdict(log)


@pytest.mark.parametrize(
    ("words", "verdict", "reason"),
    [
        ("yes", "yes", "affirmative"),
        ("no", "no", "negative"),
        ("...", "unclear", "empty"),
        ("um, uh", "unclear", "filler_only"),
        ("no, not today", "no", "negative_lead"),
        ("yeah, great", "yes", "affirmative_lead"),
        ("the red one", "unclear", "no_affirmative_lead"),
        ("sure, wait", "unclear", "qualified_tail"),
        ("yes, um", "unclear", "trails_off"),
        # The 2026-11-27 answer itself: five words, no commit phrase in them.
        ("I've already selected the time.", "unclear", "long_no_consent"),
        ("yes please book it but not today", "unclear", "long_with_negation"),
        ("that sounds great go ahead and book it", "yes", "explicit_consent"),
    ],
)
def test_each_rule_names_itself_and_the_answer_length_never_the_words(
    log: RecordingConversationLog,
    flow_lines: pytest.LogCaptureFixture,
    words: str,
    verdict: str,
    reason: str,
) -> None:
    record = _answer_the_gate(log, flow_lines, words)

    assert record["verdict"] == verdict
    assert record["reason"] == reason
    assert record["words_chars"] == len(words.strip())
    assert record["via"] == "words"
    _assert_no_words(log, flow_lines, words)


def test_a_delegated_answer_says_delegated(
    log: RecordingConversationLog, flow_lines: pytest.LogCaptureFixture
) -> None:
    """The realtime agent's own wording is never a yes or a no — and now the line says that is
    why, rather than looking like a "yes" the classifier could not read."""
    record = _answer_the_gate(
        log, flow_lines, "yes please go ahead", **{"X-Delegated-Request": "true"}
    )

    assert (record["verdict"], record["reason"]) == ("unclear", "delegated")
    assert record["words_chars"] == len("yes please go ahead")
    _assert_no_words(log, flow_lines, "yes please go ahead")


def test_a_tap_says_tap_and_has_no_words(log: RecordingConversationLog) -> None:
    client = _client([AIMessage(content="", tool_calls=[HOLD_CALL])])
    proposed = _turn(client, {"message": "book me a Men's Haircut at 3pm"})
    hold = next(data for event, data in proposed if event == "confirm")["hold_id"]
    _turn(client, {"a2ui_action": book(hold)})

    record = _verdict(log)
    assert (record["verdict"], record["via"], record["reason"]) == ("yes", "tap", "tap")
    assert record["words_chars"] == 0


@pytest.mark.parametrize(
    ("answer", "verdict", "reason", "chars"),
    [
        (SESSION_ENDED, "no", "session_ended", 0),
        (GATE_UNHEARD, "no", "gate_unheard", 0),
        (12345, "unclear", "not_text", 0),
        (delegated_answer("  sure  "), "unclear", "delegated", 4),
    ],
)
def test_answers_no_caller_types_name_their_rule_too(
    answer: Any, verdict: str, reason: str, chars: int
) -> None:
    log = RecordingConversationLog()
    recorder = ConversationRecorder(log, service="agents", channel="voice", session_id="s1")

    record_gate_verdict(recorder, answer, tapped=False, hold_id="h1")

    [record] = log.events(event="gate_verdict")
    assert (record["verdict"], record["reason"], record["words_chars"]) == (verdict, reason, chars)


def test_a_cancel_gate_is_judged_as_confirm_judges_it() -> None:
    """``confirm`` reads "cancel it" as a yes to "Shall I cancel…?" (the cancel gate). The record
    used to judge it without the held action, and logged a no for the answer that cancelled."""
    log = RecordingConversationLog()
    recorder = ConversationRecorder(log, service="agents", channel="voice", session_id="s1")

    record_gate_verdict(recorder, "cancel it", tapped=False, hold_id="h1", action="cancel")

    [record] = log.events(event="gate_verdict")
    assert (record["verdict"], record["reason"]) == ("yes", "affirmative")
    assert not log.events(event="hold_declined")


def _assert_no_words(
    log: RecordingConversationLog, flow_lines: pytest.LogCaptureFixture, words: str
) -> None:
    """Neither the record nor any application log line carries the caller's words."""
    record = _verdict(log)
    assert set(record) >= {"verdict", "via", "hold_id", "reason", "words_chars"}
    assert "text" not in record and "words" not in record
    meaningful = [w for w in words.replace(",", " ").replace(".", " ").split() if len(w) > 3]
    lines = [r.getMessage() for r in flow_lines.records if r.name == "concierge.call_flow"]
    verdict_lines = [line for line in lines if "event=gate_verdict" in line]
    assert verdict_lines, lines
    for line in verdict_lines:
        assert f"reason={record['reason']}" in line
        assert f"words_chars={record['words_chars']}" in line
    for line in lines:
        for word in meaningful:
            assert word not in line, f"caller word {word!r} reached a log line: {line}"
