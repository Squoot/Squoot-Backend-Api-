"""Cards shown again (dev call d3a55502, 2026-11-27).

The caller could not see the Confirm button. The voice agent passed on "The caller cannot see a
Confirm button … Please reset or resend the booking confirmation", the gate read it as unclear (a
delegated answer always is), and the brain said only "Sorry, was that a yes?". Venues and times had
no way back on the screen at all: a card was built only from a search or availability result of
the same turn.

Driven through the real ``/v1/chat`` app over the real graph, tools and stub backend with a scripted
model; every card read is checked against the vendored catalog (``tests/unit/_a2ui.py``).
"""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.agent_ui import confirm_surface_id
from concierge.api import create_app
from concierge.brain.graph import asks_to_see_the_proposal, build_graph
from concierge.memory import thread_id
from concierge.tools import SIDE_EFFECTING_TOOLS, TOOL_SCOPES, build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.handles import _handle_for
from concierge.tools.last_options import with_thread_messages
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from ._a2ui import CAPS, a2ui_messages, book, card_kinds, components
from .test_conversation_log_agents import StreamingScriptedModel

NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
SLOT = datetime(2026, 7, 17, 15, 0, tzinfo=UTC)
LOCATED = {"X-User-Location": "-27.4698,153.0251"}
DELEGATED = {"X-Delegated-Request": "true"}

SEARCH = {
    "name": "search_providers",
    "args": {"query": ""},
    "id": "call_search",
    "type": "tool_call",
}
SHOW = {"name": "show_last_options", "args": {}, "id": "call_show", "type": "tool_call"}
HOLD = {
    "name": "hold_create_booking",
    "args": {
        "business_id": "biz_salon_1",
        "service": "Men's Haircut",
        "staff_name": "Geoffrey",
        "start_at": SLOT.isoformat(),
        "location_id": "loc_bne_valley",
    },
    "id": "call_hold",
    "type": "tool_call",
}

# What the voice agent passed on in the dev call, word for word, and the caller's own words.
AGENT_WORDING = (
    "The caller cannot see a Confirm button and voice confirmation is not being accepted. Please "
    "reset or resend the booking confirmation for Monday the thirtieth at nine in the morning for "
    "a Classic Cut at Blade & Bone Barbers in West End, or provide an alternative way to complete "
    "the booking."
)
CALLER_WORDS = "and just ask whoever can let them do the magic."


class _Counted(StreamingScriptedModel):
    """The scripted model, counting its calls: a side reply is one."""

    calls: int = 0

    def _next(self) -> AIMessage:
        self.calls += 1
        return super()._next()


def _client(responses: list[AIMessage]) -> tuple[TestClient, StubBackend, _Counted]:
    backend = StubBackend(now=NOW)
    model = _Counted(replies=list(responses))
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    return TestClient(create_app(graph=graph, backend=backend)), backend, model


def _jwt(sub: str = "u1") -> str:
    def b64(d: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    return f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': sub})}.sig"


def _events(client: TestClient, body: dict, **headers: str) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    sent = {"Authorization": f"Bearer {_jwt()}", **headers}
    body = {"a2ui_capabilities": CAPS, **body}
    with client.stream("POST", "/v1/chat", headers=sent, json=body) as resp:
        assert resp.status_code == 200, resp.read()
        event = None
        for line in resp.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and event:
                out.append((event, json.loads(line.split(":", 1)[1].strip())))
                event = None
    return out


def _actions(events: list[tuple[str, Any]]) -> list[Any]:
    return [data for name, data in events if name == "action"]


BOOK_WORDS = "book a Men's Haircut at 3pm"
"""What the caller says to choose ``HOLD``'s service and its 15:00 time (the hold guard)."""


def _armed(client: TestClient, session: str) -> dict[str, Any]:
    asked = _events(client, {"session_id": session, "message": BOOK_WORDS})
    return next(data for name, data in asked if name == "confirm")


# --- 1. at an armed gate ------------------------------------------------------------------------


def test_d3a55502_a_delegated_resend_request_re_sends_the_card_with_the_readback() -> None:
    """The dev call's own turn: the card comes down and back up (drawn again beside the question,
    not replaced where it first stood), the readback is the action itself, and no side model is
    asked to say "Sorry, was that a yes?"."""
    client, _, model = _client([AIMessage(content="", tool_calls=[HOLD])])
    gate = _armed(client, "s-resend")
    calls = model.calls
    surface = confirm_surface_id(gate["hold_id"])

    resent = _events(
        client,
        {"session_id": "s-resend", "message": AGENT_WORDING, "caller_words": CALLER_WORDS},
        **DELEGATED,
    )

    assert card_kinds(_actions(resent)) == [f"deleteSurface:{surface}", "ConfirmBooking"]
    [create] = a2ui_messages(_actions(resent)[1])
    assert create["createSurface"]["surfaceId"] == surface
    restated = next(data for name, data in resent if name == "confirm")
    assert restated["summary"] == gate["summary"]
    assert "assistant_reply" not in restated and "clarification_needed" not in restated
    assert model.calls == calls, "a resend is answered without a side reply"
    assert [name for name, _ in resent][-1] == "done"

    # Nothing was answered: the hold is still armed and the Book tap commits it.
    booked = _events(client, {"session_id": "s-resend", "a2ui_action": book(gate["hold_id"])})
    assert "BookingSummary" in card_kinds(_actions(booked))


def test_a_typed_resend_request_re_sends_the_card_and_keeps_the_hold() -> None:
    client, _, _ = _client([AIMessage(content="", tool_calls=[HOLD])])
    gate = _armed(client, "s-typed")

    resent = _events(
        client, {"session_id": "s-typed", "message": "I can't see the confirm button, resend it?"}
    )

    assert "ConfirmBooking" in card_kinds(_actions(resent))
    restated = next(d for n, d in resent if n == "confirm")
    assert restated["summary"] == gate["summary"] and "assistant_reply" not in restated
    committed = _events(client, {"session_id": "s-typed", "message": "yes"})
    assert "BookingSummary" in card_kinds(_actions(committed))


def test_a_resend_request_without_cards_still_restates_the_readback() -> None:
    client, _, _ = _client([AIMessage(content="", tool_calls=[HOLD])])
    gate = _armed(client, "s-nocards")

    resent = _events(
        client,
        {"session_id": "s-nocards", "message": "show it again", "a2ui_capabilities": None},
    )

    assert _actions(resent) == []
    restated = next(d for n, d in resent if n == "confirm")
    assert restated["summary"] == gate["summary"] and "assistant_reply" not in restated


def test_a_course_change_that_mentions_the_screen_still_changes_course() -> None:
    """ "Show me another time" asks for something else: the gate releases the hold as before."""
    client, _, _ = _client([AIMessage(content="", tool_calls=[HOLD])])
    _armed(client, "s-course")

    turned = _events(client, {"session_id": "s-course", "message": "show me another time instead"})

    assert "confirm" not in [name for name, _ in turned]


def test_a_clear_yes_that_mentions_the_button_still_commits() -> None:
    client, _, _ = _client([AIMessage(content="", tool_calls=[HOLD])])
    _armed(client, "s-yes")

    booked = _events(client, {"session_id": "s-yes", "message": "yes"})

    assert "BookingSummary" in card_kinds(_actions(booked))


def test_an_unclear_re_ask_draws_the_card_again_beside_the_question() -> None:
    """Every unclear re-ask carries the card, taken down first so the app draws it again at the
    bottom of the chat rather than replacing it where it first stood, out of sight."""
    client, _, _ = _client([AIMessage(content="", tool_calls=[HOLD])])
    gate = _armed(client, "s-reask")
    surface = confirm_surface_id(gate["hold_id"])

    again = _events(client, {"session_id": "s-reask", "message": "hmm"})

    assert card_kinds(_actions(again)) == [f"deleteSurface:{surface}", "ConfirmBooking"]
    assert next(d for n, d in again if n == "confirm").get("assistant_reply")


@pytest.mark.parametrize(
    "text",
    [
        AGENT_WORDING,
        "I can't see the confirm button",
        "can you send it again",
        "show it again please",
        "there's nothing on my screen",
        "re-send the confirmation",
    ],
)
def test_resend_requests_are_recognised(text: str) -> None:
    assert asks_to_see_the_proposal(text)


@pytest.mark.parametrize(
    "text", ["yes", "how much is it?", CALLER_WORDS, "no thanks", "who is the barber?"]
)
def test_other_answers_are_not_resend_requests(text: str) -> None:
    assert not asks_to_see_the_proposal(text)


# --- 2. show_last_options -----------------------------------------------------------------------


def test_show_last_options_is_a_read_with_no_identity_argument() -> None:
    [tool] = [t for t in build_tools(StubBackend()) if t.name == "show_last_options"]
    assert tool.name not in SIDE_EFFECTING_TOOLS
    assert TOOL_SCOPES[tool.name] == "availability:read"
    assert set(tool.tool_call_schema.model_json_schema().get("properties", {})) == {"what"}


def test_show_last_options_re_sends_the_last_venue_list_without_a_backend_call() -> None:
    client, backend, _ = _client(
        [
            AIMessage(content="", tool_calls=[SEARCH]),
            AIMessage(content="Found some salons."),
            AIMessage(content="", tool_calls=[SHOW]),
            AIMessage(content="They're back on your screen."),
        ]
    )
    first = _actions(_events(client, {"session_id": "s-venues", "message": "a salon"}, **LOCATED))
    searches = 0
    real = backend.search_providers

    async def counted(*args: Any, **kwargs: Any) -> Any:
        nonlocal searches
        searches += 1
        return await real(*args, **kwargs)

    backend.search_providers = counted  # type: ignore[method-assign]

    again = _actions(_events(client, {"session_id": "s-venues", "message": "show them again"}))

    assert card_kinds(again) == ["VenueList"]
    assert components(again[0])[0]["venues"] == components(first[0])[0]["venues"]
    first_id = a2ui_messages(first[0])[0]["createSurface"]["surfaceId"]
    again_id = a2ui_messages(again[0])[0]["createSurface"]["surfaceId"]
    assert again_id != first_id, "a new card at the bottom, not the old one replaced"
    assert searches == 0


def test_show_last_options_re_sends_the_last_slot_pickers() -> None:
    session = "s-slots"
    tid = thread_id("u1", session)
    availability = {
        "name": "get_availability",
        "args": {
            "business_id": _handle_for(tid, "business_id", "biz_salon_1"),
            "location_id": _handle_for(tid, "location_id", "loc_bne_valley"),
            "service": "Men's Haircut",
            "date_from": "2026-07-21",
            "date_to": "2026-07-22",
        },
        "id": "call_slots",
        "type": "tool_call",
    }
    client, _, _ = _client(
        [
            AIMessage(content="", tool_calls=[SEARCH]),
            AIMessage(content="", tool_calls=[availability]),
            AIMessage(content="Here are the times."),
            AIMessage(content="", tool_calls=[SHOW]),
            AIMessage(content="Back on your screen."),
        ]
    )
    first = _actions(_events(client, {"session_id": session, "message": "a haircut"}, **LOCATED))
    pickers = [k for k in card_kinds(first) if k == "SlotPicker"]
    assert pickers

    again = _actions(_events(client, {"session_id": session, "message": "show the times again"}))

    assert card_kinds(again) == pickers
    venue = {c["venueName"] for a in again for c in components(a)}
    assert venue == {c["venueName"] for a in first for c in components(a) if "venueName" in c}


def test_show_last_options_with_nothing_earlier_shows_nothing_and_says_so() -> None:
    client, _, _ = _client(
        [AIMessage(content="", tool_calls=[SHOW]), AIMessage(content="Nothing yet.")]
    )
    events = _events(client, {"session_id": "s-empty", "message": "show the list again"})

    assert _actions(events) == []
    [result] = [d for n, d in events if n == "tool_activity" and d["tool"] == "show_last_options"]
    assert result


async def test_show_last_options_fails_closed_and_reads_only_the_out_of_band_history() -> None:
    [tool] = [t for t in build_tools(StubBackend()) if t.name == "show_last_options"]

    with pytest.raises(PermissionError):
        await tool.ainvoke(SHOW, {"configurable": {}})

    caller = {"configurable": {PRINCIPAL_CONFIG_KEY: Principal(user_id="u1")}}
    nothing = await tool.ainvoke(SHOW, caller)
    assert "no earlier options" in nothing.content and nothing.artifact is None

    found = ToolMessage(
        content=json.dumps([{"name": "Sharp and Co.", "business_id": "h_1"}]),
        name="search_providers",
        tool_call_id="call_old",
    )
    shown = await tool.ainvoke(SHOW, with_thread_messages(caller, [found]))
    assert "Sharp and Co." in shown.content
    assert shown.artifact == {"tool_call_id": "call_old", "tool": "search_providers"}
