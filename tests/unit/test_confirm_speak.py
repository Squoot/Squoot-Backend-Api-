"""Every ``confirm`` event carries ``speak``: the exact sentence a voice client says (D11,
feature ``voice-gateway-relay-only``).

The Go voice gateway speaks ``speak`` verbatim and reads no other confirm field, so the choice of
what a gate says belongs to the brain: the re-ask's ``assistant_reply`` when the event carries one,
else the hold's ``summary``, untrimmed. The brain never also streams that question as ``token``
text, or the caller would hear it twice. Both are asserted on every path that arms or re-states a
gate: the first ask, a re-ask after an unclear answer, a re-statement over a barge-in, and the
approval sentence of #274.

Driven through the real app over the real graph with a model that STREAMS as a live one does, so a
question that leaked into ``token`` text would show.
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage

from tests.unit.test_conversation_log_agents import HOLD_CALL, _client, _turn
from tests.unit.test_payment_report_api import _Brain as _PaidBrain

RE_ASK = "Sorry, was that a yes?"
INTERRUPTED = {"X-Previous-Turn-Interrupted": "true"}


def _confirms(events: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    return [data for kind, data in events if kind == "confirm"]


def _tokens(events: list[tuple[str, dict[str, Any]]]) -> list[str]:
    return [data["text"] for kind, data in events if kind == "token"]


def _armed(modality: str) -> Any:
    client = _client([AIMessage(content="", tool_calls=[HOLD_CALL]), AIMessage(content=RE_ASK)])
    headers = {"X-Modality": modality}
    first = _turn(client, {"message": "book a Men's Haircut with Geoffrey at 3pm"}, **headers)
    return client, headers, first


@pytest.mark.parametrize("modality", ["voice", "text"])
def test_the_first_ask_speaks_the_summary_untrimmed_and_streams_no_token(modality: str) -> None:
    _, _, first = _armed(modality)

    (confirm,) = _confirms(first)
    assert confirm["speak"] == confirm["summary"]
    assert "Geoffrey" in confirm["speak"]
    assert _tokens(first) == [], "the question was streamed as well as spoken"


@pytest.mark.parametrize("modality", ["voice", "text"])
def test_a_re_ask_speaks_the_side_reply_and_streams_no_token(modality: str) -> None:
    client, headers, _ = _armed(modality)

    events = _turn(client, {"message": "hmm"}, **headers)

    (confirm,) = _confirms(events)
    assert confirm["assistant_reply"] == RE_ASK
    assert confirm["speak"] == RE_ASK
    assert confirm["speak"] != confirm["summary"]
    assert _tokens(events) == [], "the re-ask was streamed as well as spoken"


def test_a_restatement_over_a_barge_in_speaks_the_summary_not_the_last_re_ask() -> None:
    client, headers, first = _armed("voice")
    (asked,) = _confirms(first)
    _turn(client, {"message": "hmm"}, **headers)  # a re-ask is now on the saved interrupt

    events = _turn(client, {"message": "yes"}, **headers, **INTERRUPTED)

    (confirm,) = _confirms(events)
    assert "assistant_reply" not in confirm
    assert confirm["speak"] == asked["summary"]
    assert _tokens(events) == [], "the restatement was streamed as well as spoken"


def test_the_prepaid_approval_sentence_is_spoken_and_never_streamed() -> None:
    brain = _PaidBrain()
    brain.gate()

    for how in ({}, {"X-Modality": "voice"}):
        events = brain.post({"message": "yes please"}, **how)

        (confirm,) = _confirms(events)
        assert confirm["speak"] == confirm["assistant_reply"]
        assert confirm["speak"].strip()
        assert _tokens(events) == [], "the approval sentence was streamed as well as spoken"


def test_a_blank_re_ask_falls_back_to_the_summary_and_nothing_to_say_is_blank() -> None:
    from concierge.api import speak_of

    assert speak_of({"summary": "Book it.  ", "assistant_reply": "  "}) == "Book it.  "
    assert speak_of({"summary": "Book it.", "assistant_reply": RE_ASK}) == RE_ASK
    assert speak_of({"summary": "  ", "assistant_reply": ""}) == ""
    assert speak_of({"hold_id": "h1"}) == ""
    assert speak_of({"summary": 7, "assistant_reply": None}) == ""
    assert speak_of("not a mapping") == ""
