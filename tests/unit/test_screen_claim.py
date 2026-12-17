"""Never say a card is on screen without sending it (dev chat 66016a6d, 2026-12-02).

The concierge said "The services are back on your screen" with no card, then "I've put the
options back on your screen" beside a times card when the caller needed the services; the caller
said "I can not see any cards". Now a reply that says options are on the screen goes out with the
card of the kind it names, from the thread's own results, or does not say it.

Through the real app and graph with a scripted model and the stub backend: what is asserted is
what reaches the app on the SSE stream.
"""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.api import create_app
from concierge.brain.graph import build_graph
from concierge.brain.screen_claim import card_for_reply
from concierge.memory import thread_id
from concierge.tools.backend import StubBackend
from concierge.tools.handles import _handle_for

from ._a2ui import CAPS, card_kinds, components
from .test_agent_ui_cards import LOCATED, NOW, SEARCH, _actions, _events, _words

MENS = "Men's Haircut"
BEARD = "Haircut & Beard Trim"
SHOW = {"name": "show_last_options", "args": {}, "id": "call_show", "type": "tool_call"}
SHOW_SERVICES = {
    "name": "show_last_options",
    "args": {"what": "services"},
    "id": "call_show_services",
    "type": "tool_call",
}


class _Chat:
    """One conversation over ``/v1/chat``: the scripted model's replies are appended per turn."""

    def __init__(self, session: str) -> None:
        self.session = session
        tid = thread_id("u1", session)
        self.business = _handle_for(tid, "business_id", "biz_salon_1")
        self.location = _handle_for(tid, "location_id", "loc_bne_valley")
        from .test_conversation_log_agents import StreamingScriptedModel

        self.model = StreamingScriptedModel(replies=[])
        backend = StubBackend(now=NOW)
        graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=self._factory)
        self.client = TestClient(create_app(graph=graph, backend=backend))

    def _factory(self, tier: Any, tools: Any) -> Any:
        return self.model

    def pricing(self) -> dict[str, Any]:
        return {
            "name": "get_service_pricing",
            "args": {"business_id": self.business},
            "id": "call_menu",
            "type": "tool_call",
        }

    def availability(self) -> dict[str, Any]:
        return {
            "name": "get_availability",
            "args": {
                "business_id": self.business,
                "location_id": self.location,
                "service": BEARD,
                "date_from": "2026-07-21",
                "date_to": "2026-07-22",
            },
            "id": "call_slots",
            "type": "tool_call",
        }

    def turn(self, words: str, *replies: AIMessage, caps: Any = CAPS) -> list[tuple[str, Any]]:
        self.model.replies.extend(replies)
        body: dict[str, Any] = {"session_id": self.session, "message": words}
        if caps is not None:
            body["a2ui_capabilities"] = caps
        return _events(self.client, body, **LOCATED)


def _menu_buttons(events: list[tuple[str, Any]]) -> list[str]:
    return [
        c["action"]["event"]["context"]["service"]
        for a in _actions(events)
        for c in components(a)
        if c.get("component") == "Button"
    ]


def _menu_and_times(chat: _Chat) -> None:
    chat.turn(
        "book me a haircut",
        AIMessage(content="", tool_calls=[SEARCH]),
        AIMessage(content="", tool_calls=[chat.pricing()]),
        AIMessage(content="", tool_calls=[chat.availability()]),
        AIMessage(content="Which service and time would you like?"),
    )


# --- through the app: what reaches the stream ---------------------------------------------------


def test_the_dev_chat_services_are_back_on_your_screen_sends_the_service_menu() -> None:
    chat = _Chat("s-claim-services")
    _menu_and_times(chat)

    events = chat.turn(
        "Prepayment",
        AIMessage(content="The services are back on your screen — please tap the one you want."),
    )

    assert "back on your screen" in _words(events)
    assert sorted(_menu_buttons(events)) == sorted([MENS, BEARD]), card_kinds(_actions(events))


def test_a_claim_that_the_times_are_on_screen_sends_the_times() -> None:
    chat = _Chat("s-claim-times")
    _menu_and_times(chat)

    events = chat.turn("I can't see them", AIMessage(content="The times are on your screen now."))

    assert "SlotPicker" in card_kinds(_actions(events))
    assert not _menu_buttons(events)


def test_a_claim_made_with_the_card_this_turn_sends_it_once() -> None:
    chat = _Chat("s-claim-once")
    events = chat.turn(
        "book me a haircut",
        AIMessage(content="", tool_calls=[SEARCH]),
        AIMessage(content="", tool_calls=[chat.pricing()]),
        AIMessage(content="The services are on your screen."),
    )

    assert sorted(_menu_buttons(events)) == sorted([MENS, BEARD])
    assert card_kinds(_actions(events)).count("Card") == 1


def test_a_claim_with_no_such_card_in_the_thread_is_not_said() -> None:
    chat = _Chat("s-claim-none")
    events = chat.turn(
        "hello",
        AIMessage(content="The services are back on your screen. Which one would you like?"),
    )

    said = _words(events)
    assert "screen" not in said and "Which one would you like?" in said
    assert _actions(events) == []


def test_a_reply_that_is_only_the_claim_becomes_a_question() -> None:
    chat = _Chat("s-claim-only")
    events = chat.turn("hello", AIMessage(content="The times are on your screen."))

    assert _words(events) == "Which time would you like?"


def test_show_last_options_can_bring_back_the_service_menu() -> None:
    chat = _Chat("s-show-services")
    _menu_and_times(chat)

    events = chat.turn(
        "I can not see any cards",
        AIMessage(content="", tool_calls=[SHOW_SERVICES]),
        AIMessage(content="The services are back on your screen."),
    )

    assert sorted(_menu_buttons(events)) == sorted([MENS, BEARD]), card_kinds(_actions(events))
    assert "SlotPicker" not in card_kinds(_actions(events))


# --- the check itself ------------------------------------------------------------------------


def test_words_that_claim_no_screen_are_left_alone() -> None:
    assert card_for_reply("Which service would you like?", []) is None
    assert card_for_reply("I've booked the screen protector fitting.", []) is None
