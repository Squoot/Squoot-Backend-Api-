"""Taps as A2UI actions over ``/v1/chat`` (`_spec/features/concierge-agent-ui`, TC-005, TC-006,
TC-011, TC-015–TC-019, TC-024).

The real app, graph, gate and stub backend with a scripted streaming model. Only ConfirmBooking's
Book on the armed hold's own card answers a gate (FR-020, D1.8); everything else is words the gate
reads as neither a yes nor a no (FR-022).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.agent_ui.actions import (
    ACTION_WORDS_MAX_CHARS,
    MalformedAction,
    RendererError,
    action_words,
    read_renderer_message,
)
from concierge.api import create_app
from concierge.brain.graph import build_graph
from concierge.memory import thread_id
from concierge.tools.backend import StubBackend
from concierge.tools.principal import Principal

from ._a2ui import CAPS, book, card_kinds, ordinary
from .test_agent_ui_cards import BOOK_WORDS, HOLD, NOW, _actions, _jwt
from .test_conversation_log_agents import StreamingScriptedModel

USER = Principal(user_id="u1")


class _Brain:
    def __init__(self, replies: list[AIMessage]) -> None:
        self.backend = StubBackend(now=NOW)
        self.model = StreamingScriptedModel(replies=list(replies))
        self.graph = build_graph(
            self.backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: self.model
        )
        self.client = TestClient(create_app(graph=self.graph, backend=self.backend))

    def status(self, body: dict[str, Any]) -> int:
        headers = {"Authorization": f"Bearer {_jwt()}"}
        return self.client.post("/v1/chat", headers=headers, json=body).status_code

    def post(self, body: dict[str, Any]) -> list[tuple[str, Any]]:
        from .test_agent_ui_cards import _events

        return _events(self.client, {"a2ui_capabilities": CAPS, **body})

    def armed(self, session: str) -> bool:
        config = {"configurable": {"thread_id": thread_id("u1", session)}}
        return bool(asyncio.run(self.graph.aget_state(config)).interrupts)

    def human_turns(self, session: str) -> list[str]:
        config = {"configurable": {"thread_id": thread_id("u1", session)}}
        messages = asyncio.run(self.graph.aget_state(config)).values.get("messages") or []
        return [str(m.content) for m in messages if isinstance(m, HumanMessage)]

    def booked(self) -> int:
        return len(asyncio.run(self.backend.my_bookings(USER)))


def _gate(brain: _Brain, session: str) -> str:
    asked = brain.post({"session_id": session, "message": BOOK_WORDS})
    return str(next(data for name, data in asked if name == "confirm")["hold_id"])


# --- reading a renderer message ----------------------------------------------------------------


def test_tc005_the_whole_message_and_the_bare_action_read_the_same() -> None:
    whole = book("h1")
    assert read_renderer_message(whole) == read_renderer_message(whole["action"])


def test_tc006_a_renderer_error_reads_as_an_error() -> None:
    error = {
        "version": "1.0",
        "error": {"code": "VALIDATION_FAILED", "surfaceId": "x", "path": "/"},
    }
    assert read_renderer_message(error) == RendererError(code="VALIDATION_FAILED", surface_id="x")


@pytest.mark.parametrize(
    "raw",
    [
        "confirm",
        None,
        [],
        {"version": "1.0"},
        {"version": "1.0", "action": {"surfaceId": "s", "sourceComponentId": "c", "context": {}}},
        {"version": "1.0", "action": {"name": "x", "sourceComponentId": "c", "context": {}}},
        {"version": "1.0", "action": {"name": "x", "surfaceId": "s", "context": {}}},
        {"version": "1.0", "action": {"name": "x", "surfaceId": "s", "sourceComponentId": "c"}},
        {
            "version": "1.0",
            "action": {"name": "x", "surfaceId": "s", "sourceComponentId": "c", "context": []},
        },
    ],
)
def test_tc018_a_message_that_is_not_an_action_is_malformed(raw: Any) -> None:
    with pytest.raises(MalformedAction):
        read_renderer_message(raw)


def test_tc005_action_words_are_the_user_message_else_the_fixed_sentence() -> None:
    said = read_renderer_message(ordinary("open", venue="Cuts"))
    assert action_words(said) == (
        '[The caller tapped "open" on a card in the app. What it carried: {"venue": "Cuts"}]'
    )
    with_words = ordinary("hold_slot")
    with_words["action"]["userMessage"] = "Hold 3pm with Mia"
    assert action_words(read_renderer_message(with_words)) == "Hold 3pm with Mia"
    long = ordinary("x", blob="y" * 5000)
    assert len(action_words(read_renderer_message(long))) == ACTION_WORDS_MAX_CHARS


# --- over /v1/chat -----------------------------------------------------------------------------


def test_tc005_an_ordinary_action_with_no_gate_is_the_turns_words() -> None:
    brain = _Brain([AIMessage(content="Which time suits?")])
    tap = ordinary("hold_slot", staff_id="h_abc", venue="Cuts")

    events = brain.post({"session_id": "s-words", "a2ui_action": tap})

    assert events[-1][0] == "done"
    assert brain.human_turns("s-words") == [action_words(read_renderer_message(tap))]


def test_tc006_a_renderer_error_runs_no_model_and_ends_the_turn() -> None:
    brain = _Brain([AIMessage(content="never said")])
    error = {"version": "1.0", "error": {"code": "VALIDATION_FAILED", "surfaceId": "x"}}

    events = brain.post({"session_id": "s-err", "a2ui_action": error})

    assert events == [("done", {"session_id": "s-err"})]
    assert len(brain.model.replies) == 1, "no model ran"
    assert brain.human_turns("s-err") == []


def test_tc015_the_book_tap_on_the_armed_hold_commits_once() -> None:
    brain = _Brain([AIMessage(content="", tool_calls=[HOLD]), AIMessage(content="Booked.")])
    hold = _gate(brain, "s-yes")

    booked = brain.post({"session_id": "s-yes", "a2ui_action": book(hold)})

    assert card_kinds(_actions(booked)) == ["BookingSummary"]
    assert brain.booked() == 1 and not brain.armed("s-yes")
    again = brain.post({"session_id": "s-yes", "a2ui_action": book(hold)})
    assert brain.booked() == 1, "a second tap never books twice"
    assert card_kinds(_actions(again)) == [f"deleteSurface:confirm-{hold}"]


def test_tc015_book_with_confirmed_false_answers_no() -> None:
    brain = _Brain([AIMessage(content="", tool_calls=[HOLD]), AIMessage(content="Released.")])
    hold = _gate(brain, "s-no")

    brain.post({"session_id": "s-no", "a2ui_action": book(hold, confirmed=False)})

    assert brain.booked() == 0 and not brain.armed("s-no")


def _mutations(hold: str) -> list[tuple[str, dict[str, Any]]]:
    no_hold = book(hold)
    del no_hold["action"]["context"]["hold_id"]
    return [
        ("wrong surface", book(hold, surfaceId="venues-abc")),
        ("wrong component", book(hold, sourceComponentId="book-button")),
        ("missing hold_id", no_hold),
        ("confirmed not a bool", book(hold, context={"hold_id": hold, "confirmed": "yes"})),
        ("confirm on a VenueList", book(hold, surfaceId="venues-1", sourceComponentId="row-0")),
        ("other hold's id", book(hold, context={"hold_id": "hold_other", "confirmed": True})),
    ]


@pytest.mark.parametrize("case", range(6))
def test_tc016_a_book_tap_that_fails_any_check_never_commits(case: int) -> None:
    brain = _Brain([AIMessage(content="", tool_calls=[HOLD])])
    hold = _gate(brain, f"s-m{case}")
    name, tap = _mutations(hold)[case]

    events = brain.post({"session_id": f"s-m{case}", "a2ui_action": tap})

    assert brain.booked() == 0, name
    assert brain.armed(f"s-m{case}"), f"{name}: the gate is neither answered yes nor no"
    assert events[-1][0] == "done"
    assert "BookingSummary" not in card_kinds(_actions(events))


def test_tc017_a_slot_hold_tap_while_a_gate_is_armed_is_never_a_yes() -> None:
    brain = _Brain([AIMessage(content="", tool_calls=[HOLD])])
    hold = _gate(brain, "s-slot")

    events = brain.post(
        {"session_id": "s-slot", "a2ui_action": ordinary("hold_slot", staff_id="h_x")}
    )

    assert brain.booked() == 0 and brain.armed("s-slot")
    # The gate asks again, and its card is the same hold's.
    assert any(name == "confirm" and data["hold_id"] == hold for name, data in events)


def test_tc011_a_book_tap_on_a_hold_not_armed_takes_its_card_down() -> None:
    brain = _Brain([AIMessage(content="", tool_calls=[HOLD])])
    _gate(brain, "s-stale")

    events = brain.post({"session_id": "s-stale", "a2ui_action": book("hold_gone")})

    assert card_kinds(_actions(events)) == ["deleteSurface:confirm-hold_gone"]
    assert events[-1] == ("done", {"session_id": "s-stale"})
    assert brain.armed("s-stale") and brain.booked() == 0
    assert brain.human_turns("s-stale") == [BOOK_WORDS], "no turn ran"


@pytest.mark.parametrize(
    "body",
    [
        {"session_id": "s", "confirm": {"confirmed": True}},
        {"session_id": "s", "message": "hi", "a2ui_action": book("h")},
        {"session_id": "s"},
        {"session_id": "s", "a2ui_action": "confirm"},
        {"session_id": "s", "a2ui_action": {"version": "1.0", "action": {"name": "x"}}},
    ],
)
def test_tc018_tc019_a_request_without_exactly_one_readable_input_is_400(
    body: dict[str, Any],
) -> None:
    assert _Brain([]).status(body) == 400


def test_tc024_a_malformed_action_logs_no_value(caplog: pytest.LogCaptureFixture) -> None:
    secret = "eyJhbGciOiJIUzI1NiJ9.c2VjcmV0.c2ln"
    email = "someone@example.com"
    caplog.set_level(logging.DEBUG)
    tap = {"version": "1.0", "action": {"name": secret, "surfaceId": email, "context": {}}}

    assert _Brain([]).status({"session_id": "s", "a2ui_action": tap}) == 400
    for record in caplog.records:
        assert secret not in record.getMessage() and email not in record.getMessage()
