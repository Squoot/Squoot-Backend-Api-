"""Accepting the usual (``brain/caller_pick.py``), from the code record of 2026-12-11 (…221257…).

CQ-10: "Same again, four weeks from my last one." The hold for the usual service at the last
visit's time was refused for its time, so the hold landed a turn late (every rep). "Same again"
is the whole booking again, its time included. Since the owner's decision of 2026-12-12 ("book my
usual", G-D32) that holds once the caller accepts the usual put back to them: turn 1 confirms it
in one short question and holds nothing, and their "Yes." makes the last visit's time theirs.

RE-02: "Book with Marco Monday 3." (Marco is the ASR's Marcus.) The caller named the staff member,
the day and the time but no service; their usual with Marcus is one service. The hold was refused
for its service (every rep).

Threads are cut from those runs: caller lines, tool arguments and results are copied from them.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

from concierge.brain.caller_memory import Usual
from concierge.brain.caller_pick import unpicked_fields

BUSINESS = "h_86fe3d5f7742add1d2e3dfc5"
LOCATION = "h_3eb69b3d3cbdb68236e912be"
CARD_USUAL = Usual(
    service="Men's Haircut",
    venue="Sharp and Co. Barbers",
    location="Fortitude Valley",
    staff="Marcus",
    count=3,
)

SEARCH = [
    {
        "area": "Fortitude Valley, Brisbane",
        "business_id": BUSINESS,
        "category": "Barbershops",
        "distance_km": 1.2,
        "location_id": LOCATION,
        "matching_services": ["Men's Haircut", "Skin Fade", "Beard Trim", "Kids Cut"],
        "name": "Sharp and Co. Barbers",
        "rating": 4.8,
        "timezone": "Australia/Brisbane",
    }
]
PAST = [
    {
        "booking_ref": "h_3801601fa6c28ec46b5f8b0c",
        "business_id": BUSINESS,
        "business_name": "Sharp and Co. Barbers",
        "end_at": "2026-07-17T12:30:00+10:00",
        "location_id": LOCATION,
        "rescheduled_from_ref": None,
        "service": "Men's Haircut",
        "staff_name": "Marcus",
        "start_at": "2026-07-17T11:45:00+10:00",
        "status": "completed",
        "timezone": "Australia/Brisbane",
    }
]


def _slots(day: str, start: str, end: str, when: str) -> dict[str, Any]:
    return {
        "days": [
            {
                "day": day,
                "slots": [
                    {
                        "end_at": end,
                        "staff_id": "h_e9f1b1d85f07387f0d5488b4",
                        "staff_name": "Marcus",
                        "start_at": start,
                        "when": when,
                    }
                ],
            }
        ],
        "location_id": LOCATION,
        "timezone": "Australia/Brisbane",
    }


def _read(name: str, args: dict[str, Any], result: Any, call_id: str) -> list[AnyMessage]:
    return [
        AIMessage(
            content="",
            tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
        ),
        ToolMessage(content=json.dumps(result), name=name, tool_call_id=call_id),
    ]


def _hold(start: str, staff: str = "Marcus") -> dict[str, Any]:
    return {
        "name": "hold_create_booking",
        "args": {
            "business_id": BUSINESS,
            "location_id": LOCATION,
            "service": "Men's Haircut",
            "staff_name": staff,
            "start_at": start,
        },
        "id": "c_hold",
        "type": "tool_call",
    }


def _cq10(words: str) -> list[AnyMessage]:
    return [
        HumanMessage(content=words),
        *_read("my_bookings", {"include_past": True}, PAST, "c_past"),
        *_read(
            "get_availability",
            {
                "business_id": BUSINESS,
                "location_id": LOCATION,
                "date_from": "2026-08-14",
                "date_to": "2026-08-14",
                "from_time": "11:00",
                "service": "Men's Haircut",
                "staff": "Marcus",
            },
            _slots(
                "Friday 2026-08-14",
                "2026-08-14T11:45:00+10:00",
                "2026-08-14T12:30:00+10:00",
                "quarter to twelve in the morning",
            ),
            "c_slots",
        ),
    ]


CQ10_HOLD = _hold("2026-08-14T11:45:00+10:00")
CQ10_OFFER = AIMessage(
    content="Your usual Men's Haircut with Marcus at Sharp and Co. Barbers, Friday 14 August, "
    "the same time as last time?"
)
"""Turn 1's one question (G-D32). It names no clock time, so a time it makes theirs is the last
visit's, read from "same again"."""


def _accepted(thread: list[AnyMessage], answer: str = "Yes.") -> list[AnyMessage]:
    return [*thread, CQ10_OFFER, HumanMessage(content=answer)]


def test_cq10_same_again_is_confirmed_first_then_picks_the_last_visits_time() -> None:
    thread = _cq10("Same again, four weeks from my last one.")
    # Turn 1: from history alone, neither the service nor the time is theirs yet.
    assert unpicked_fields(CQ10_HOLD, thread, CARD_USUAL) == ["service", "time"]
    assert unpicked_fields(CQ10_HOLD, thread) == ["service", "time"], "with no card"
    # Turn 2: "Yes." to the usual put back to them.
    assert unpicked_fields(CQ10_HOLD, _accepted(thread), CARD_USUAL) == []
    assert unpicked_fields(CQ10_HOLD, _accepted(thread)) == [], "from the history read, no card"
    # A no is not an acceptance.
    assert unpicked_fields(CQ10_HOLD, _accepted(thread, "No, the week after.")) == [
        "service",
        "time",
    ]


def test_same_as_before_and_same_as_last_time_pick_it_too_once_accepted() -> None:
    for words in ("Same as before, four weeks on.", "Same as last time, four weeks from then."):
        thread = _cq10(words)
        assert unpicked_fields(CQ10_HOLD, thread, CARD_USUAL) == ["service", "time"], words
        assert unpicked_fields(CQ10_HOLD, _accepted(thread), CARD_USUAL) == [], words


def test_same_again_never_picks_another_time() -> None:
    """A time that is not the last visit's is still the caller's to pick, accepted or not."""
    thread = _cq10("Same again, four weeks from my last one.")
    other = _hold("2026-08-14T13:00:00+10:00")
    thread[-1] = ToolMessage(
        content=json.dumps(
            _slots(
                "Friday 2026-08-14",
                "2026-08-14T13:00:00+10:00",
                "2026-08-14T13:45:00+10:00",
                "one in the afternoon",
            )
        ),
        name="get_availability",
        tool_call_id="c_slots",
    )
    assert unpicked_fields(other, _accepted(thread), CARD_USUAL) == ["time"]


def test_the_usual_alone_still_picks_no_time() -> None:
    """ "The usual" names a service and a venue, never a time: accepted, the time is still open."""
    thread = _cq10("The usual, four weeks from my last one.")
    assert unpicked_fields(CQ10_HOLD, thread, CARD_USUAL) == ["service", "time"]
    assert unpicked_fields(CQ10_HOLD, _accepted(thread), CARD_USUAL) == ["time"]


async def test_cq10_through_the_graph_turn_one_asks_and_the_yes_holds() -> None:
    """CQ-10 through the real graph with its history and times as the thread (G-D32)."""
    from langgraph.checkpoint.memory import InMemorySaver

    from concierge.brain.graph import build_graph
    from concierge.tools.backend import StubBackend

    from .test_caller_picks import ScriptedModel, _config

    def _stub_ids(message: AnyMessage) -> AnyMessage:
        # The run's handles, as the stub's own venue and location.
        text = json.dumps(message.model_dump())
        text = text.replace(BUSINESS, "biz_salon_1").replace(LOCATION, "loc_bne_valley")
        return type(message).model_validate(json.loads(text))

    thread = [_stub_ids(m) for m in _cq10("Same again, four weeks from my last one.")]
    hold = _stub_ids(AIMessage(content="", tool_calls=[CQ10_HOLD])).tool_calls[0]
    backend = StubBackend(now=datetime(2026, 7, 17, 0, 0, tzinfo=UTC))
    model = ScriptedModel(
        [
            AIMessage(content="", tool_calls=[{**hold, "id": "c_hold_1"}]),
            CQ10_OFFER,
            AIMessage(content="", tool_calls=[{**hold, "id": "c_hold_2"}]),
        ]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)
    config = _config("u1:cq10")
    one = await graph.ainvoke({"messages": thread, "pending_confirmation": None}, config=config)
    assert "__interrupt__" not in one and backend._holds == {}
    assert one["messages"][-1].text == CQ10_OFFER.text and model.calls == 2
    refused = [
        m for m in one["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "c_hold_1"
    ]
    assert len(refused) == 1 and "history alone" in str(refused[0].content)

    two = await graph.ainvoke({"messages": [HumanMessage(content="Yes.")]}, config=config)
    answered = [
        m for m in two["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "c_hold_2"
    ]
    assert answered == [], "held: the confirm node answers it, once"
    assert "__interrupt__" in two and len(backend._holds) == 1
    assert model.calls == 3


def _re02(words: str) -> list[AnyMessage]:
    return [
        HumanMessage(content=words),
        *_read("search_providers", {"query": "Sharp and Co. Barbers"}, SEARCH, "c_search"),
        *_read(
            "get_availability",
            {
                "business_id": BUSINESS,
                "location_id": LOCATION,
                "date_from": "2026-07-20",
                "date_to": "2026-07-20",
                "from_time": "15:00",
                "service": "Men's Haircut",
                "staff": "Marcus",
            },
            _slots(
                "Monday 2026-07-20",
                "2026-07-20T15:00:00+10:00",
                "2026-07-20T15:45:00+10:00",
                "three in the afternoon",
            ),
            "c_slots",
        ),
    ]


RE02_HOLD = _hold("2026-07-20T15:00:00+10:00")


def test_re02_staff_day_and_time_with_one_usual_service_picks_the_service() -> None:
    thread = _re02("Book with Marco Monday 3.")
    assert unpicked_fields(RE02_HOLD, thread, CARD_USUAL) == []
    assert unpicked_fields(RE02_HOLD, _re02("Book with Marcus Monday 3."), CARD_USUAL) == []


def test_re02_from_the_history_read_with_no_card() -> None:
    thread = [
        *_re02("Book with Marcus Monday 3."),
        *_read("my_bookings", {"include_past": True}, PAST, "c_past"),
    ]
    assert unpicked_fields(RE02_HOLD, thread) == []


def test_the_service_is_not_picked_without_the_staff_day_or_time() -> None:
    # No staff named.
    assert unpicked_fields(RE02_HOLD, _re02("Book Monday 3."), CARD_USUAL) == ["service"]
    # No day named.
    assert unpicked_fields(RE02_HOLD, _re02("Book with Marcus at 3."), CARD_USUAL) == ["service"]
    # Another staff member than the usual's.
    jade = _hold("2026-07-20T15:00:00+10:00", staff="Jade")
    assert unpicked_fields(jade, _re02("Book with Jade Monday 3."), CARD_USUAL) == ["service"]
    # A name merely like it.
    assert unpicked_fields(RE02_HOLD, _re02("Book with Mark Monday 3."), CARD_USUAL) == ["service"]


def test_no_usual_service_with_that_staff_member_picks_nothing() -> None:
    no_staff = Usual(
        service="Men's Haircut",
        venue="Sharp and Co. Barbers",
        location="Fortitude Valley",
        staff=None,
        count=3,
    )
    assert unpicked_fields(RE02_HOLD, _re02("Book with Marcus Monday 3."), no_staff) == ["service"]
    # Two services with Marcus in the history: not one usual.
    two = [*PAST, {**PAST[0], "service": "Skin Fade", "booking_ref": "h_2"}]
    thread = [
        *_re02("Book with Marcus Monday 3."),
        *_read("my_bookings", {"include_past": True}, two, "c_past"),
    ]
    assert unpicked_fields(RE02_HOLD, thread) == ["service"]


# --- Through the real graph: the hold is made in turn 1, not after a second yes ---------------


async def test_re02_through_the_graph_the_hold_is_made_in_turn_one() -> None:
    from datetime import UTC, datetime

    from langgraph.checkpoint.memory import InMemorySaver

    from concierge.brain.graph import build_graph
    from concierge.evals.grading.fixture_v3 import GoldenV3Backend
    from concierge.tools.contracts import BookingStatus, DataConsentKind
    from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

    backend = GoldenV3Backend(now=datetime(2026, 7, 17, 0, 0, tzinfo=UTC))
    backend.set_data_consent(DataConsentKind.PREVIOUS_BOOKINGS, True)
    for day in ("2026-06-19", "2026-05-22"):
        backend.seed_booking(
            owner="caller",
            business_id="biz_salon_1",
            location_id="loc_bne_valley",
            service="Men's Haircut",
            staff_name="Marcus",
            start_at=datetime.fromisoformat(f"{day}T15:00:00+10:00"),
            status=BookingStatus.COMPLETED,
        )
    held: list[str] = []

    class _Model:
        calls = 0

        async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
            self.calls += 1
            last = messages[-1]
            done = {m.name: m for m in messages if isinstance(m, ToolMessage)}
            if isinstance(last, ToolMessage) and last.name == "hold_create_booking":
                held.append(str(last.content))
                return AIMessage(content="Your usual Men's Haircut with Marcus, Monday at three?")
            if "search_providers" not in done:
                return _call("search_providers", {"query": "Sharp", "area": "Fortitude Valley"})
            found = json.loads(str(done["search_providers"].content))[0]
            ids = {"business_id": found["business_id"], "location_id": found["location_id"]}
            if "my_bookings" not in done:
                return _call("my_bookings", {"include_past": True})
            if "get_availability" not in done or "nobody called" in str(
                done["get_availability"].content
            ):
                staff = "Marco" if "get_availability" not in done else "Marcus"
                if staff == "Marcus":
                    miss = str(done["get_availability"].content)
                    assert "nobody called 'Marco'" in miss and "Marcus" in miss
                    assert "Ask the user which" not in miss
                    assert "a single close match from their booking history" in miss
                return _call(
                    "get_availability",
                    {
                        **ids,
                        "service": "Men's Haircut",
                        "staff_name": staff,
                        "date_from": "2026-07-20",
                        "date_to": "2026-07-20",
                    },
                    suffix=staff,
                )
            return _call(
                "hold_create_booking",
                {
                    **ids,
                    "service": "Men's Haircut",
                    "staff_name": "Marcus",
                    "start_at": "2026-07-20T15:00:00+10:00",
                },
            )

    def _call(name: str, args: dict[str, Any], *, suffix: str = "") -> AIMessage:
        return AIMessage(
            content="",
            tool_calls=[
                {"name": name, "args": args, "id": f"c_{name}{suffix}", "type": "tool_call"}
            ],
        )

    model = _Model()
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, s: model)
    config: dict[str, Any] = {
        "configurable": {PRINCIPAL_CONFIG_KEY: Principal(user_id="u1"), "thread_id": "re02"}
    }
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="Book with Marco Monday 3.")]}, config=config
    )
    assert "__interrupt__" in result, held
    assert not any(h.startswith("Not held") for h in held)
    assert model.calls == 5
