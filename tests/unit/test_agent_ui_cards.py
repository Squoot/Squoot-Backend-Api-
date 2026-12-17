"""Cards as A2UI 1.0 for ``squoot.concierge.v1`` (`_spec/features/concierge-agent-ui`, TC-001–
TC-003, TC-007–TC-010, TC-014, TC-019, TC-021, TC-022, TC-024, TC-025).

Driven through the real ``/v1/chat`` app over the real graph, tools and stub backend with a scripted
model; every card read is checked against the vendored catalog with Google's SDK
(``tests/unit/_a2ui.py``).
"""

from __future__ import annotations

import base64
import json
import logging
import re
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

import concierge.agent_ui.cards as cards_module
import concierge.api as api_module
from concierge.agent_ui import CATALOG_ID, confirm_surface_id
from concierge.agent_ui.cards import venue_list
from concierge.agent_ui.catalog import CATALOG_PATH, catalog, checked
from concierge.api import create_app
from concierge.brain.graph import build_graph
from concierge.memory import thread_id
from concierge.tools.backend import StubBackend
from concierge.tools.handles import _handle_for

from ._a2ui import CAPS, a2ui_messages, book, card_kinds, components
from .test_conversation_log_agents import StreamingScriptedModel

NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
SLOT = datetime(2026, 7, 17, 15, 0, tzinfo=UTC)
LOCATED = {"X-User-Location": "-27.4698,153.0251"}
REPO = Path(__file__).resolve().parents[2]

SEARCH = {
    "name": "search_providers",
    "args": {"query": ""},
    "id": "call_search",
    "type": "tool_call",
}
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


BOOK_WORDS = "book a Men's Haircut at 3pm"
"""What the caller says to choose ``HOLD``'s service and its 15:00 time (the hold guard)."""


def _client(responses: list[AIMessage]) -> tuple[TestClient, StubBackend]:
    backend = StubBackend(now=NOW)
    model = StreamingScriptedModel(replies=list(responses))
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    return TestClient(create_app(graph=graph, backend=backend)), backend


def _jwt(sub: str = "u1") -> str:
    def b64(d: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    return f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': sub})}.sig"


def _events(client: TestClient, body: dict, **headers: str) -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    sent = {"Authorization": f"Bearer {_jwt()}", **headers}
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


def _words(events: list[tuple[str, Any]]) -> str:
    return "".join(data["text"] for name, data in events if name == "token")


def _search_turn(caps: Any = CAPS, session: str = "s1") -> list[tuple[str, Any]]:
    client, _ = _client([AIMessage(content="", tool_calls=[SEARCH]), AIMessage(content="Found.")])
    body: dict[str, Any] = {"session_id": session, "message": "find me a salon"}
    if caps is not None:
        body["a2ui_capabilities"] = caps
    return _events(client, body, **LOCATED)


# --- format, check, capabilities ---------------------------------------------------------------


def test_tc001_a_search_sends_one_a2ui_venue_list_the_catalog_accepts() -> None:
    events = _search_turn()

    [action] = _actions(events)
    assert set(action) == {"type", "data"} and action["type"] == "a2ui"
    messages = a2ui_messages(action)  # checked against the catalog with Google's SDK
    [create] = messages
    assert create["version"] == "1.0"
    assert create["createSurface"]["catalogId"] == CATALOG_ID
    assert card_kinds([action]) == ["VenueList"]
    assert events[-1][0] == "done"


@pytest.mark.parametrize(
    "caps",
    [None, {}, {"1.0": {"supportedCatalogIds": ["other.catalog"]}}, {"0.9": CAPS["1.0"]}],
)
def test_tc003_no_card_for_an_app_that_cannot_draw_the_catalog(caps: Any) -> None:
    events = _search_turn(caps)

    assert _actions(events) == []
    assert _words(events) == _words(_search_turn())
    assert [name for name, _ in events][-1] == "done"


def test_tc002_a_card_the_catalog_refuses_is_not_sent_and_the_turn_carries_on(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    secret = "eyJhbGciOiJIUzI1NiJ9.c2VjcmV0.c2ln"
    email = "someone@example.com"

    def _bad(surface_id: str, *args: Any) -> list[dict[str, Any]]:
        # A component the catalog does not have, carrying a token-like string and an email.
        return [
            {
                "version": "1.0",
                "createSurface": {
                    "surfaceId": surface_id,
                    "catalogId": CATALOG_ID,
                    "components": [{"id": "root", "component": f"Nope {secret} {email}"}],
                },
            }
        ]

    monkeypatch.setattr(api_module, "venue_list", _bad)
    caplog.set_level(logging.DEBUG)

    events = _search_turn()

    assert _actions(events) == []
    assert _words(events) == "Found." and events[-1][0] == "done"
    refused = [r.getMessage() for r in caplog.records if "card not sent" in r.getMessage()]
    assert refused and "VenueList" in refused[0]
    # TC-024 (INV-004): the log line names the card and the SDK's code and path, never a value.
    for record in caplog.records:
        assert secret not in record.getMessage() and email not in record.getMessage()


def test_tc025_a_card_of_building_blocks_only_passes_the_check() -> None:
    blocks = [
        {
            "version": "1.0",
            "createSurface": {
                "surfaceId": "note-1",
                "catalogId": CATALOG_ID,
                "components": [
                    {"id": "root", "component": "Card", "child": "col"},
                    {"id": "col", "component": "Column", "children": ["t", "b"]},
                    {"id": "t", "component": "Text", "text": "Your usual?", "variant": "title"},
                    {
                        "id": "b",
                        "component": "Button",
                        "child": "bt",
                        "variant": "primary",
                        "action": {"event": {"name": "rebook", "context": {}}},
                    },
                    {"id": "bt", "component": "Text", "text": "Book again"},
                ],
            },
        }
    ]

    assert checked(blocks, card="note") == {"type": "a2ui", "data": {"messages": blocks}}


# --- the four cards ----------------------------------------------------------------------------


def test_tc007_venue_rows_carry_real_ids_and_never_a_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stub's ids are not UUIDs, so they are left out of a row (the catalog asks for UUIDs);
    with that check lifted the rows carry the stub's real ids, resolved from the handles the
    model read. A handle never reaches a card either way."""
    rows = components(_actions(_search_turn())[0])[0]["venues"]
    assert rows and all("businessId" not in row for row in rows)
    assert "h_" not in json.dumps(rows)

    monkeypatch.setattr(cards_module, "_uuid", lambda value: value or None)
    rows = components(_actions(_search_turn())[0])[0]["venues"]
    assert {row["businessId"] for row in rows} >= {"biz_salon_1"}
    assert "h_" not in json.dumps(rows)


def test_tc007_a_uuid_business_id_reaches_the_row() -> None:
    business = "6f1c1d2e-8a4b-4c3d-9e5f-0a1b2c3d4e5f"
    messages = venue_list(
        "venues-x",
        [{"name": "Cuts", "business_id": "h_1", "rating": 4.5, "distance_km": 1.2}],
        {"h_1": business},
        {},
    )
    assert messages is not None
    [row] = messages[0]["createSurface"]["components"][0]["venues"]
    assert row == {"name": "Cuts", "businessId": business, "rating": 4.5, "distanceKm": 1.2}


def test_tc008_an_availability_result_gives_one_slot_picker_the_first_professionals() -> None:
    """One card per reply (`concierge-ask-first-booking` FR-012): the first professional's
    SlotPicker replaces the search's VenueList; the others are not drawn beside it."""
    session = "s-slots"
    tid = thread_id("u1", session)
    venue = _handle_for(tid, "business_id", "biz_salon_1")
    availability = {
        "name": "get_availability",
        "args": {
            "business_id": venue,
            "location_id": _handle_for(tid, "location_id", "loc_bne_valley"),
            "service": "Men's Haircut",
            # Sharp and Co. is fully booked for three days in the stub; day four is open.
            "date_from": "2026-07-21",
            "date_to": "2026-07-22",
        },
        "id": "call_slots",
        "type": "tool_call",
    }
    client, _ = _client(
        [
            AIMessage(content="", tool_calls=[SEARCH]),
            AIMessage(content="", tool_calls=[availability]),
            AIMessage(content="Here are the times."),
        ]
    )
    body = {"session_id": session, "message": "a haircut", "a2ui_capabilities": CAPS}

    actions = _actions(_events(client, body, **LOCATED))

    pickers = [c for a in actions for c in components(a) if c["component"] == "SlotPicker"]
    assert len(pickers) == 1, card_kinds(actions)
    [venues, down, _] = card_kinds(actions)
    assert venues == "VenueList" and down.startswith("deleteSurface:venues-")
    # The name is the one the model read: masked for a roster the caller did not pick (FR-021d of
    # the tools spec), so it may repeat. Real names on the card are in BACKLOG.md.
    assert all(p["professional"]["name"] for p in pickers)
    for picker in pickers:
        assert picker["venueName"] and picker["timeZone"]
        assert picker["slots"] and all(slot["id"] and slot["startAt"] for slot in picker["slots"])
        hold = picker["holdAction"]["event"]
        assert hold["name"] == "hold_slot" and hold["context"]["staff_id"].startswith("h_")
        # A time's id is the handles the model's hold tool takes, never a real staff id.
        staff = hold["context"]["staff_id"]
        assert all(slot["id"].startswith(f"{staff}@") for slot in picker["slots"])


def test_tc009_tc014_tc021_a_gate_sends_its_confirm_card_and_the_gate_event() -> None:
    client, _ = _client([AIMessage(content="", tool_calls=[HOLD])])
    body = {"session_id": "s-gate", "message": BOOK_WORDS, "a2ui_capabilities": CAPS}

    asked = _events(client, body)

    gate = next(data for name, data in asked if name == "confirm")
    # FR-042: the gate event is unchanged, its own type included.
    assert gate["type"] == "confirm_booking" and gate["hold_id"] and gate["summary"]
    [card] = _actions(asked)
    [create] = a2ui_messages(card)
    assert create["createSurface"]["surfaceId"] == confirm_surface_id(gate["hold_id"])
    assert create["createSurface"]["components"] == [
        {
            "id": "root",
            "component": "ConfirmBooking",
            "holdId": gate["hold_id"],
            "holdAction": "create",
        }
    ]
    # INV-002: nothing the model or the backend wrote as words is on the card.
    assert gate["summary"] not in json.dumps(card)

    # A re-ask of the same hold draws the same card (same surface id) again: taken down first, as a
    # message of its own, so the app draws it beside the re-ask rather than where it first stood.
    again = _events(client, {**body, "message": "how much is it?"})
    down, card_again = _actions(again)
    surface = confirm_surface_id(gate["hold_id"])
    assert a2ui_messages(down) == [{"version": "1.0", "deleteSurface": {"surfaceId": surface}}]
    assert a2ui_messages(card_again)[0]["createSurface"]["surfaceId"] == surface


def test_tc010_a_commit_sends_a_booking_summary_with_the_hold_id_only() -> None:
    client, backend = _client([AIMessage(content="", tool_calls=[HOLD])])
    body = {"session_id": "s-sum", "a2ui_capabilities": CAPS}
    gate = next(d for n, d in _events(client, {**body, "message": BOOK_WORDS}) if n == "confirm")

    booked = _events(client, {**body, "a2ui_action": book(gate["hold_id"])})

    [card] = _actions(booked)
    [create] = a2ui_messages(card)
    assert create["createSurface"]["surfaceId"] == f"booking-{gate['hold_id']}"
    assert create["createSurface"]["components"] == [
        {"id": "root", "component": "BookingSummary", "holdId": gate["hold_id"]}
    ]


def test_tc014_two_cards_of_one_kind_get_two_surface_ids() -> None:
    client, _ = _client(
        [
            AIMessage(content="", tool_calls=[SEARCH]),
            AIMessage(content="Found."),
            AIMessage(content="", tool_calls=[{**SEARCH, "id": "call_search_2"}]),
            AIMessage(content="Found again."),
        ]
    )
    body = {"session_id": "s-two", "message": "find a salon", "a2ui_capabilities": CAPS}
    first = _actions(_events(client, body, **LOCATED))
    second = _actions(_events(client, {**body, "message": "and another"}, **LOCATED))

    ids = [a2ui_messages(a)[0]["createSurface"]["surfaceId"] for a in first + second]
    assert len(ids) == 2 and ids[0] != ids[1]


# --- dependency and cut-over -------------------------------------------------------------------


def test_tc022_the_sdk_is_pinned_and_the_catalog_vendored_by_its_id() -> None:
    project = tomllib.loads((REPO / "pyproject.toml").read_text())
    assert "a2ui-agent-sdk==0.11.0" in project["project"]["dependencies"]
    assert CATALOG_PATH.name == f"{CATALOG_ID}.json"
    assert json.loads(CATALOG_PATH.read_text())["catalogId"] == CATALOG_ID
    assert catalog().catalog_id == CATALOG_ID


def test_tc019_no_old_card_type_is_left_in_the_source() -> None:
    gone = ["show_provider", "show_slot", "booking_result", "confirm_cleared", "confirm_tap"]
    found: list[str] = []
    # The eval grader speaks the owner's golden-set run.json vocabulary (``confirm_tap`` is a UI
    # event there, ``confirm_booking`` a reference tool name), not the agent UI's card types.
    grading = REPO / "src" / "concierge" / "evals" / "grading"
    for path in (REPO / "src").rglob("*.py"):
        if grading in path.parents:
            continue
        text = path.read_text()
        found += [f"{path.name}: {name}" for name in gone if name in text]
        if "ActionType" in text:
            found.append(f"{path.name}: ActionType")
        # `confirm_booking` survives only as the gate event's own type (FR-042).
        for match in re.finditer(r"[\"']confirm_booking[\"']", text):
            line = text[: match.start()].rsplit("\n", 1)[-1]
            if '"type":' not in line:
                found.append(f"{path.name}: {line.strip()}confirm_booking")
    assert found == []


def test_history_takes_a2ui_only_within_squoot_be_limits() -> None:
    from concierge.agent_ui import HISTORY_MAX_BYTES, HISTORY_MAX_MESSAGES, for_history

    one = {"version": "1.0", "deleteSurface": {"surfaceId": "x"}}
    assert for_history([]) is None
    assert for_history([one] * HISTORY_MAX_MESSAGES) == [one] * HISTORY_MAX_MESSAGES
    assert for_history([one] * (HISTORY_MAX_MESSAGES + 1)) is None
    big = {"version": "1.0", "deleteSurface": {"surfaceId": "x" * HISTORY_MAX_BYTES}}
    assert for_history([big]) is None


def test_proactive_card_seams_build_cards_the_catalog_accepts() -> None:
    """Proactive cards are built behind a seam, wired to no trigger yet (BACKLOG.md); each passes
    the catalog check as built."""
    from concierge.agent_ui import proactive

    built = {
        "reminder": proactive.reminder("bk_1", policy_note="Free to change until 21:00 today."),
        "reschedule": proactive.reschedule_proposal(
            "bk_1",
            venue_name="Cuts",
            time_zone="Australia/Brisbane",
            was="2026-11-23T07:00:00Z",
            now="2026-11-23T08:00:00Z",
            note="Mia is out sick.",
        ),
        "leave": proactive.leave_in_badge(
            "2026-11-23T06:40:00Z", logo_url="https://example.com/logo.png"
        ),
        "route": proactive.route_map(
            booking_id="bk_1",
            latitude=-27.47,
            longitude=153.02,
            venue_name="Cuts",
            start_at="2026-11-23T07:00:00Z",
        ),
    }
    for kind, messages in built.items():
        assert checked(messages, card=kind) is not None, kind
    roots = [m[0]["createSurface"]["components"][0]["component"] for m in built.values()]
    assert roots == ["Column", "RescheduleProposal", "LeaveInBadge", "RouteMap"]
