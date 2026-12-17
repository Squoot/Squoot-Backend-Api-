"""Book on a time card carries the choice (dev chat 66016a6d, 2026-12-02).

Happy Pets offers "Pet Grooming" and "Prepayment Service". The caller typed "Prepayment servise",
then tapped Hold on the SlotPicker four times; each hold was refused with ``unpicked=['service']``
and the concierge said the tap "didn't come through with a service attached". The card's Hold
context carried only the venue's name, the staff and the location: no service, no venue handle.

Now the SlotPicker names the service its times were read for (``serviceName``) and its Hold
context carries that service and the venue's handle, so the tap is the caller's pick of both; and
a hold whose ``business_id`` is not the handle the menu was read under (the location's, say) is
read against the venue a result paired that location with, never against another venue.

The ids below are the ones that chat used on dev (from ``concierge_messages.a2ui``).
"""

from __future__ import annotations

import json
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.agent_ui.actions import action_words, read_renderer_message
from concierge.agent_ui.cards import HOLD_SLOT_ACTION_NAME, opening_cards, slot_pickers
from concierge.agent_ui.catalog import CATALOG_PATH, checked
from concierge.api import create_app
from concierge.brain.caller_pick import REFUSAL_PREFIX, unpicked_fields
from concierge.brain.graph import build_graph
from concierge.memory import thread_id
from concierge.tools.backend import StubBackend
from concierge.tools.handles import _handle_for

from ._a2ui import CAPS, card_kinds, components, ordinary
from .test_agent_ui_cards import LOCATED, NOW, SEARCH, _actions, _events
from .test_caller_picks import ScriptedModel, _config
from .test_conversation_log_agents import StreamingScriptedModel

# Dev chat 66016a6d: Happy Pets, Liverpool, as the model read it (handles, never real ids).
HAPPY_PETS = "h_866991db4250b01c0bbf0d93"
HAPPY_PETS_LOCATION = "h_c0b27fc96809ee6e13ed3295"
STYLIST = "h_e1f311a5cd483e053fb131c6"
PREPAID = "Prepayment Service"
GROOMING = "Pet Grooming"
FRIDAY_1130 = "2026-12-04T11:30:00Z"

# A second venue in the same search, with a service of the same name.
OTHER_VENUE = "h_0a1b2c3d4e5f60718293a4b5"
OTHER_LOCATION = "h_9f8e7d6c5b4a39281706f5e4"


def _call(name: str, call_id: str, **args: Any) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}]
    )


def _result(name: str, call_id: str, body: Any) -> ToolMessage:
    return ToolMessage(content=json.dumps(body), name=name, tool_call_id=call_id)


AVAILABILITY_ARGS = {
    "business_id": HAPPY_PETS,
    "service": PREPAID,
    "date_from": "2026-12-02",
    "date_to": "2026-12-05",
}
AVAILABILITY = {
    "timezone": "Europe/London",
    "location_id": HAPPY_PETS_LOCATION,
    "days": [
        {
            "day": "Friday 2026-12-04",
            "slots": [
                {
                    "start_at": "2026-12-04T11:15:00Z",
                    "end_at": "2026-12-04T12:15:00Z",
                    "staff_id": STYLIST,
                    "staff_name": "a stylist",
                    "when": "quarter past eleven in the morning",
                },
                {
                    "start_at": FRIDAY_1130,
                    "end_at": "2026-12-04T12:30:00Z",
                    "staff_id": STYLIST,
                    "staff_name": "a stylist",
                    "when": "half past eleven in the morning",
                },
            ],
        }
    ],
}


def _dev_thread() -> list[AnyMessage]:
    """The chat up to the times card: the search, the menu, the typo, the availability read."""
    return [
        HumanMessage(content="Happy pets in liverpool london"),
        _call("search_providers", "c_search", query="Happy Pets", area="Liverpool"),
        _result(
            "search_providers",
            "c_search",
            [
                {
                    "name": "Happy Pets",
                    "business_id": HAPPY_PETS,
                    "location_id": HAPPY_PETS_LOCATION,
                },
                {
                    "name": "Muddy Paws",
                    "business_id": OTHER_VENUE,
                    "location_id": OTHER_LOCATION,
                },
            ],
        ),
        AIMessage(content="Found it: Happy Pets."),
        HumanMessage(content="What are the servises ?"),
        _call("get_service_pricing", "c_menu", business_id=HAPPY_PETS),
        _result(
            "get_service_pricing",
            "c_menu",
            [
                {"service": GROOMING, "duration_minutes": 90, "price": 100, "currency": "GBP"},
                {"service": PREPAID, "duration_minutes": 60, "price": 180, "currency": "GBP"},
            ],
        ),
        AIMessage(content="Happy Pets offers Pet Grooming and the Prepayment Service."),
        HumanMessage(content="Prepayment servise"),
        _call("get_availability", "c_slots", **AVAILABILITY_ARGS),
        _result("get_availability", "c_slots", AVAILABILITY),
        AIMessage(content="Here are the free times."),
    ]


def _the_card(**override: Any) -> dict[str, Any]:
    """The SlotPicker the API builds for the availability read, as the app receives it."""
    args = {**AVAILABILITY_ARGS, **override}
    [card] = slot_pickers(
        AVAILABILITY,
        "Happy Pets",
        new_id=lambda kind: f"{kind}-1",
        service=args.get("service"),
        business_id=args.get("business_id"),
    )
    return dict(card[0]["createSurface"]["components"][0])


def _hold_tap(picker: dict[str, Any], start: str = FRIDAY_1130) -> HumanMessage:
    """Hold tapped on ``start``: the app adds the slot's id to the card's own context."""
    event = picker["holdAction"]["event"]
    slot = next(s for s in picker["slots"] if s["startAt"] == start)
    tap = ordinary(event["name"], **event["context"], slotId=slot["id"])
    return HumanMessage(content=action_words(read_renderer_message(tap)))


def _hold(business: str, service: str = PREPAID, **extra: Any) -> dict[str, Any]:
    return {
        "name": "hold_create_booking",
        "args": {"business_id": business, "service": service, "start_at": FRIDAY_1130, **extra},
        "id": "c_hold",
        "type": "tool_call",
    }


# --- the card ----------------------------------------------------------------------------------


def test_the_time_card_names_its_service_and_its_hold_carries_service_and_venue() -> None:
    picker = _the_card()

    assert picker["serviceName"] == PREPAID
    event = picker["holdAction"]["event"]
    assert event["name"] == HOLD_SLOT_ACTION_NAME
    assert event["context"] == {
        "venue": "Happy Pets",
        "staff_id": STYLIST,
        "location_id": HAPPY_PETS_LOCATION,
        "business_id": HAPPY_PETS,
        "service": PREPAID,
    }
    # The catalog accepts it: serviceName is a property the app knows.
    [card] = slot_pickers(AVAILABILITY, "Happy Pets", service=PREPAID, business_id=HAPPY_PETS)
    assert checked(card, card="SlotPicker") is not None


def test_a_time_card_read_for_no_service_names_none() -> None:
    [card] = slot_pickers(AVAILABILITY, "Happy Pets")
    picker = card[0]["createSurface"]["components"][0]
    assert "serviceName" not in picker
    assert set(picker["holdAction"]["event"]["context"]) == {"venue", "staff_id", "location_id"}
    assert checked(card, card="SlotPicker") is not None


def test_the_catalog_gives_slot_picker_an_optional_service_name() -> None:
    component = json.loads(CATALOG_PATH.read_text())["components"]["SlotPicker"]
    assert component["properties"]["serviceName"]["type"] == "string"
    assert "serviceName" not in component["required"]


def test_the_booking_search_time_card_names_its_service_too() -> None:
    result = {
        "offer": "times",
        "openings": [
            {
                "name": "Happy Pets",
                "business_id": HAPPY_PETS,
                "location_id": HAPPY_PETS_LOCATION,
                "timezone": "Europe/London",
                "services": [
                    {
                        "service": PREPAID,
                        "slots": [
                            {"start_at": "2026-12-04T11:15:00Z", "staff_id": STYLIST},
                            {"start_at": FRIDAY_1130, "staff_id": STYLIST},
                        ],
                    }
                ],
            }
        ],
    }
    card = opening_cards(result, {})
    assert card is not None and checked(card, card="SlotPicker") is not None
    picker = card[0]["createSurface"]["components"][0]
    assert picker["serviceName"] == PREPAID
    assert picker["holdAction"]["event"]["context"]["service"] == PREPAID


# --- the tap, read back as the caller's pick ---------------------------------------------------


def test_the_dev_chat_hold_tap_is_the_pick_of_the_service_it_was_read_for() -> None:
    thread = [*_dev_thread(), _hold_tap(_the_card())]

    assert unpicked_fields(_hold(HAPPY_PETS), thread) == []


def test_the_dev_chat_tap_picks_the_service_even_when_the_hold_names_the_location() -> None:
    """The likely dev failure: the hold's ``business_id`` was not the handle the menu was read
    under. The location belongs to Happy Pets, so it is Happy Pets' menu and tap."""
    thread = [*_dev_thread(), _hold_tap(_the_card())]

    assert unpicked_fields(_hold(HAPPY_PETS_LOCATION), thread) == []


def test_the_old_card_with_the_typo_passes_once_the_location_names_the_venue() -> None:
    """The dev chat exactly: an old card (no service on the tap), "Prepayment servise" typed, and
    a hold naming the location as the venue. The typed word names one service of Happy Pets'
    menu, which is now read for that hold; before, it was read against no menu and refused."""
    old_card = _the_card(service=None, business_id=None)
    thread = [*_dev_thread(), _hold_tap(old_card)]

    assert unpicked_fields(_hold(HAPPY_PETS_LOCATION), thread) == []
    assert (
        unpicked_fields(_hold(HAPPY_PETS_LOCATION, location_id=HAPPY_PETS_LOCATION), thread) == []
    )


def test_the_venue_s_name_never_names_one_of_its_services() -> None:
    """ "Happy pets in liverpool london" shares "pet" with "Pet Grooming": read as words, it made
    "Prepayment servise" one of two candidates, so even a hold naming the right venue was refused.
    The venue's name is taken out of the caller's words before the menu is matched."""
    old_card = _the_card(service=None, business_id=None)
    thread = [*_dev_thread(), _hold_tap(old_card)]

    assert unpicked_fields(_hold(HAPPY_PETS), thread) == []
    # Words that name only the venue still pick no service.
    no_service = [m for m in thread if m.content != "Prepayment servise"]
    assert unpicked_fields(_hold(HAPPY_PETS), no_service) == ["service"]


def test_without_the_service_on_the_tap_the_other_service_is_still_not_picked() -> None:
    old_card = _the_card(service=None, business_id=None)
    thread = [*_dev_thread(), _hold_tap(old_card)]

    assert unpicked_fields(_hold(HAPPY_PETS, GROOMING), thread) == ["service"]


def test_a_tap_on_one_service_s_times_does_not_pick_the_other_service() -> None:
    thread = [*_dev_thread(), _hold_tap(_the_card())]

    assert unpicked_fields(_hold(HAPPY_PETS, GROOMING), thread) == ["service"]


def test_one_venue_s_tap_never_picks_a_service_at_another_venue() -> None:
    thread = [*_dev_thread(), _hold_tap(_the_card())]

    assert unpicked_fields(_hold(OTHER_VENUE), thread) == ["service"]
    assert unpicked_fields(_hold(OTHER_LOCATION), thread) == ["service"]
    assert unpicked_fields(_hold("h_never_issued", location_id=OTHER_LOCATION), thread) == [
        "service"
    ]


async def test_the_dev_chat_tap_goes_through_the_gate_unrefused() -> None:
    """Through the real graph: the gate's guard lets the hold through to the tool. (The stub
    backend never issued these dev handles, so the tool itself refuses them, in its own words:
    what is asserted is that the refusal is not the caller-pick one.)"""
    model = ScriptedModel([AIMessage(content="", tool_calls=[_hold(HAPPY_PETS)])])
    graph = build_graph(
        StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=lambda t, x: model
    )
    result = await graph.ainvoke(
        {"messages": [*_dev_thread(), _hold_tap(_the_card())], "pending_confirmation": None},
        config=_config("u1:dev-66016a6d"),
    )

    answer = next(
        str(m.content)
        for m in result["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "c_hold"
    )
    assert not answer.startswith(REFUSAL_PREFIX), answer


# --- the whole flow over /v1/chat: the card the app gets, tapped back --------------------------


def test_the_app_s_time_card_tapped_back_holds_the_service_it_names() -> None:
    """The real app over the real graph and stub backend: the caller asks for "a haircut" (two
    services fit), the times card comes up for one of them, named on the card; Hold on it holds
    that service at that time. Before, the tap named no service and the hold was refused."""
    session = "s-slot-service"
    tid = thread_id("u1", session)
    business = _handle_for(tid, "business_id", "biz_salon_1")
    location = _handle_for(tid, "location_id", "loc_bne_valley")
    beard = "Haircut & Beard Trim"
    availability = {
        "name": "get_availability",
        "args": {
            "business_id": business,
            "location_id": location,
            "service": beard,
            "date_from": "2026-07-21",
            "date_to": "2026-07-22",
        },
        "id": "call_slots",
        "type": "tool_call",
    }
    pricing = {
        "name": "get_service_pricing",
        "args": {"business_id": business},
        "id": "call_menu",
        "type": "tool_call",
    }
    model = StreamingScriptedModel(
        replies=[
            AIMessage(content="", tool_calls=[SEARCH]),
            AIMessage(content="", tool_calls=[pricing]),
            AIMessage(content="", tool_calls=[availability]),
            AIMessage(content="Here are the times."),
        ]
    )
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)
    client = TestClient(create_app(graph=graph, backend=backend))

    first = _events(
        client,
        {"session_id": session, "message": "book me a haircut", "a2ui_capabilities": CAPS},
        **LOCATED,
    )
    pickers = [c for a in _actions(first) for c in components(a) if c["component"] == "SlotPicker"]
    assert pickers, card_kinds(_actions(first))
    picker = pickers[0]
    assert picker["serviceName"] == beard
    context = picker["holdAction"]["event"]["context"]
    assert context["service"] == beard and context["business_id"] == business
    slot = picker["slots"][0]

    model.replies.append(
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "hold_create_booking",
                    "args": {
                        "business_id": context["business_id"],
                        "location_id": context["location_id"],
                        "service": context["service"],
                        "staff_id": context["staff_id"],
                        "start_at": slot["startAt"],
                    },
                    "id": "call_hold",
                    "type": "tool_call",
                }
            ],
        )
    )
    tap = ordinary(HOLD_SLOT_ACTION_NAME, **context, slotId=slot["id"])
    second = _events(
        client, {"session_id": session, "a2ui_action": tap, "a2ui_capabilities": CAPS}, **LOCATED
    )

    assert any(name == "confirm" for name, _ in second), [n for n, _ in second]
    ((_, hold),) = backend._holds.values()
    assert hold.service == beard
