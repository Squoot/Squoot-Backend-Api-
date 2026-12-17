"""A slot ``find_openings`` offered can be held as given, and a malformed tool call is answered,
not fatal (#283).

Dev call 2026-12-02 04:10 UTC (``457dffc3``): the caller picked an offered time and the model
called ``hold_create_booking(business_id=h_…, service=…, start_at=…)`` with no ``staff_name``. The
tool required one, so it raised a pydantic ``ValidationError``; the gate ran the held tool with no
handling, the turn died with "the concierge hit an error on this turn", the model never saw why,
and the same call was repeated three times. The earlier tests passed because they hand-supplied a
``staff_name`` the search never gave the model.

Driven through the real graph (``build_graph(..., model_factory=...)``) against the stub backend,
with a scripted model that records what it was shown. Nothing reaches a network.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.graph import build_graph
from concierge.config import LOCATION_CONFIG_KEY
from concierge.tools.backend import StubBackend
from concierge.tools.backend_http import HttpBackend, HttpxTransport
from concierge.tools.contracts import UNSELECTED_STAFF_NAME, Provider, ServicePrice, Slot
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from .test_ask_first_booking import _config, _find, _result, _stub_day
from .test_backend_http_writes import (
    ALICE,
    BASE,
    BIZ,
    LOC,
    STAFF_PATH,
    STAFF_PRIYA,
    Server,
    _go_hold,
    _line,
)

# The slot fields a hold takes as they come; nothing is added by hand.
_SLOT_FIELDS = ("start_at", "staff_id", "staff_name")


class RecordingModel:
    """Scripted replies; records every message list it was handed."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.seen: list[list[BaseMessage]] = []

    @property
    def calls(self) -> int:
        return len(self.seen)

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.seen.append(list(messages))
        return self._responses.pop(0) if self._responses else AIMessage(content="Done.")


async def _offered(thread: str) -> tuple[Any, dict, RecordingModel, dict]:
    """A turn where ``find_openings`` offered the stub's one QuickClips time; returns the graph,
    its config, the model and the offered slot's venue/service/slot records."""
    backend = StubBackend()
    day, weekday = _stub_day()
    find = _find(what="Barbershops", date=day.isoformat(), around="16:30", any_service=True)
    model = RecordingModel(
        [AIMessage(content="", tool_calls=[find]), AIMessage(content="QuickClips at four. Book?")]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    config = _config(thread)
    first = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(content=f"any haircut {weekday} around half past four near me")
            ]
        },
        config=config,
    )
    answer = _result(first)
    assert answer["offer"] == "one_time", answer
    venue = answer["openings"][0]
    [service] = venue["services"]
    [slot] = service["slots"]
    return graph, config, model, {"venue": venue, "service": service, "slot": slot}


def _hold(offer: dict, call_id: str = "call_hold", **override: Any) -> dict[str, Any]:
    """``hold_create_booking`` built ONLY from the records the search returned."""
    venue, service, slot = offer["venue"], offer["service"], offer["slot"]
    args = {
        "business_id": venue["business_id"],
        "location_id": venue["location_id"],
        "service": service["service"],
        **{field: slot[field] for field in _SLOT_FIELDS if field in slot},
    }
    args.update(override)
    return {
        "name": "hold_create_booking",
        "args": {k: v for k, v in args.items() if v is not None},
        "id": call_id,
        "type": "tool_call",
    }


def _answers(messages: list[BaseMessage]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for message in messages:
        if isinstance(message, ToolMessage):
            counts[message.tool_call_id] = counts.get(message.tool_call_id, 0) + 1
    return counts


async def test_a_find_openings_slot_carries_its_staff_and_no_unselected_name() -> None:
    _, _, _, offer = await _offered("u1:slot-shape")
    slot = offer["slot"]

    assert slot["staff_id"].startswith("h_"), "the staff reference reaches the model as a handle"
    # FR-021d: nobody was selected, so the name is the stand-in, never a roster name.
    assert slot["staff_name"] == "a stylist"


async def test_the_offered_slot_fed_straight_into_the_hold_reaches_a_hold() -> None:
    graph, config, model, offer = await _offered("u1:fed-straight")
    hold = _hold(offer)
    model._responses = [AIMessage(content="", tool_calls=[hold])]

    second = await graph.ainvoke({"messages": [HumanMessage(content="yes")]}, config=config)

    assert "__interrupt__" in second, "the offered slot, as given, proposed the hold"
    state = await graph.aget_state(config)
    assert state.values["pending_confirmation"]["tool_call_id"] == "call_hold"
    third = await graph.ainvoke(Command(resume="yes"), config=config)
    assert "__interrupt__" not in third
    assert all(n == 1 for n in _answers(third["messages"]).values())


async def test_the_dev_call_shape_with_no_staff_at_all_reaches_a_hold() -> None:
    """Exactly the 457dffc3 call: venue, service and start only."""
    graph, config, model, offer = await _offered("u1:dev-shape")
    hold = _hold(offer, location_id=None, staff_id=None, staff_name=None)
    assert set(hold["args"]) == {"business_id", "service", "start_at"}
    model._responses = [AIMessage(content="", tool_calls=[hold])]
    calls_before = model.calls

    second = await graph.ainvoke({"messages": [HumanMessage(content="yes")]}, config=config)

    assert "__interrupt__" in second
    assert model.calls - calls_before == 1, "held on the first try, no retry needed"
    state = await graph.aget_state(config)
    assert state.values["pending_confirmation"] is not None


async def test_a_hold_missing_a_required_arg_is_answered_and_retried_in_the_same_turn() -> None:
    graph, config, model, offer = await _offered("u1:retry")
    broken = _hold(offer, call_id="call_broken", business_id=None)
    assert "business_id" not in broken["args"]
    fixed = _hold(offer, call_id="call_fixed")
    model._responses = [
        AIMessage(content="", tool_calls=[broken]),
        AIMessage(content="", tool_calls=[fixed]),
    ]
    calls_before = model.calls

    second = await graph.ainvoke({"messages": [HumanMessage(content="yes")]}, config=config)

    assert "__interrupt__" in second, "the turn lived on and the retry was held"
    assert model.calls - calls_before == 2, "one failed proposal, one retry, nothing more"
    error = next(
        m
        for m in second["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "call_broken"
    )
    assert error.status == "error"
    assert "business_id" in str(error.content)
    assert error in model.seen[-1], "the model saw why its call failed before retrying"
    # Every tool_call_id answered exactly once; the held one is left for confirm.
    answers = _answers(second["messages"])
    assert answers.get("call_broken") == 1
    assert "call_fixed" not in answers
    third = await graph.ainvoke(Command(resume="yes"), config=config)
    assert _answers(third["messages"]).get("call_fixed") == 1
    assert all(n == 1 for n in _answers(third["messages"]).values())


async def test_a_bad_read_and_an_unknown_tool_are_answered_beside_a_good_read() -> None:
    backend = StubBackend()
    bad_read = {
        "name": "get_availability",
        "args": {"service": "Haircut"},
        "id": "call_bad_read",
        "type": "tool_call",
    }
    unknown = {"name": "book_it_now", "args": {}, "id": "call_unknown", "type": "tool_call"}
    good = {"name": "current_date", "args": {}, "id": "call_date", "type": "tool_call"}
    model = RecordingModel(
        [AIMessage(content="", tool_calls=[bad_read, unknown, good]), AIMessage(content="Ok.")]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="what's free?")]}, config=_config("u1:bad-read")
    )

    assert model.calls == 2, "the model got all three answers back in the same turn"
    assert _answers(result["messages"]) == {"call_bad_read": 1, "call_unknown": 1, "call_date": 1}
    by_id = {m.tool_call_id: m for m in result["messages"] if isinstance(m, ToolMessage)}
    assert by_id["call_bad_read"].status == "error"
    assert "business_id" in str(by_id["call_bad_read"].content)
    assert by_id["call_unknown"].status == "error"
    assert "book_it_now" in str(by_id["call_unknown"].content)
    assert by_id["call_date"].status == "success"


# --- The stand-in name is no preference, on the real client too (#283 follow-up) ----------------

_BRISBANE = "Australia/Brisbane"


class _OpeningsOverGo(HttpBackend):
    """The real Go client against the fake Go server, with only the reads ``find_openings``
    composes answered from a fixture: the server's own venue, one free time, for Priya."""

    def __init__(self, server: Server, start: datetime) -> None:
        transport = HttpxTransport(
            session_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(server))
        )
        super().__init__(base_url=BASE, transport=transport)
        self.start = start

    async def search_providers(  # type: ignore[override]
        self, principal: Principal, query: str, category: str | None, *a: Any, **k: Any
    ) -> list[Provider]:
        venue = Provider(
            business_id=BIZ,
            location_id=LOC,
            timezone=_BRISBANE,
            name="QuickClips Express",
            distance_km=1.0,
            rating=4.5,
            matching_services=["Men's Haircut"],
        )
        return [venue]

    async def get_service_pricing(  # type: ignore[override]
        self, principal: Principal, business_id: str
    ) -> list[ServicePrice]:
        return [
            ServicePrice(service="Men's Haircut", duration_minutes=30, price=65, currency="AUD")
        ]

    async def get_availability(  # type: ignore[override]
        self,
        principal: Principal,
        business_id: str,
        service: str,
        staff_name: str | None,
        date_from: datetime,
        date_to: datetime,
        location_id: str | None = None,
    ) -> list[Slot]:
        slot = Slot(
            start_at=self.start,
            end_at=self.start + timedelta(minutes=30),
            location_id=LOC,
            timezone=_BRISBANE,
            staff_id=STAFF_PRIYA,
            staff_name="Priya",
        )
        return [slot]


def _utc(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


async def test_the_stand_in_name_with_no_staff_id_holds_over_the_real_go_client() -> None:
    """A model that drops ``staff_id`` and keeps the masked ``staff_name`` still books: the
    stand-in names nobody, so Go is asked with no staff, never refused "nobody called …"."""
    day = datetime.now(ZoneInfo(_BRISBANE)).date() + timedelta(days=2)
    start = datetime.combine(day, time(12, 0), tzinfo=ZoneInfo(_BRISBANE))
    start_utc, end_utc = _utc(start), _utc(start + timedelta(minutes=30))
    line = {**_line(65.0, 1), "start_at": start_utc, "end_at": end_utc}
    server = Server(hold=_go_hold(start_at=start_utc, end_at=end_utc, lines=[line]))
    backend = _OpeningsOverGo(server, start)
    find = _find(what="Haircuts", date=day.isoformat(), around="12:00", any_service=True)
    model = RecordingModel(
        [AIMessage(content="", tool_calls=[find]), AIMessage(content="QuickClips at noon. Book?")]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    config = {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: ALICE,
            "thread_id": "alice:stand-in",
            LOCATION_CONFIG_KEY: (-27.47, 153.02),
        }
    }
    first = await graph.ainvoke(
        {"messages": [HumanMessage(content=f"any haircut {day:%A} around midday near me")]},
        config=config,
    )
    answer = _result(first)
    assert answer["offer"] == "one_time", answer
    venue = answer["openings"][0]
    [service] = venue["services"]
    [slot] = service["slots"]
    hold = _hold({"venue": venue, "service": service, "slot": slot}, staff_id=None)
    assert "staff_id" not in hold["args"]
    assert hold["args"]["staff_name"] == UNSELECTED_STAFF_NAME, "as the search returned it"
    model._responses = [AIMessage(content="", tool_calls=[hold])]
    calls_before = model.calls

    second = await graph.ainvoke({"messages": [HumanMessage(content="yes")]}, config=config)

    assert "__interrupt__" in second, _result(second, "call_hold")
    assert model.calls - calls_before == 1
    [proposal] = server.proposals
    assert "staff_id" not in json.loads(proposal.content), "no preference: Go picks who is free"
    assert all(r.url.path != STAFF_PATH for r in server.requests), "the stand-in was not looked up"
