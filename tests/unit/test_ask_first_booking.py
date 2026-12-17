"""Ask first, then offer only real free times (`_spec/features/concierge-ask-first-booking`,
TC-001..TC-016).

Dev call 2026-12-01 (``9364835e``): "Just need to book the haircut for tomorrow" got a venue named
at once, a venue card, then an 8-button menu, then service-by-service checks that found nothing.

Driven through the real graph (``build_graph(..., model_factory=...)``) and the real ``/v1/chat``
app with a scripted model; the backend is the stub with its search, menus and availability
replaced by a fixture that counts every read. Nothing reaches a network.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.api import create_app
from concierge.brain.caller_pick import REFUSAL_PREFIX, unpicked_fields
from concierge.brain.graph import build_graph
from concierge.brain.prompt_rules import rule_by_id
from concierge.brain.prompts import system_prompt_for
from concierge.config import LOCATION_CONFIG_KEY
from concierge.tools import TOOL_SCOPES, build_tools, capabilities
from concierge.tools.ask_first import ASK_FIRST_PREFIX, ask_first_question, missing_for_booking
from concierge.tools.backend import StubBackend
from concierge.tools.contracts import Provider, SearchWindow, ServicePrice, Slot
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.openings import MAX_SERVICES_PER_VENUE, MAX_TIMES, MAX_VENUES
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from ._a2ui import CAPS, card_kinds, components
from .test_agent_ui_cards import LOCATED, _actions, _events
from .test_conversation_log_agents import StreamingScriptedModel

USER = Principal(user_id="u1")
DAY: date = (datetime.now(UTC) + timedelta(days=2)).date()
WEEKDAY = DAY.strftime("%A")
ZONE = "UTC"


def at(hour: int, minute: int = 0, day: date = DAY) -> datetime:
    return datetime.combine(day, time(hour, minute), tzinfo=UTC)


def _venue(name: str, distance: float = 1.0, matching: list[str] | None = None) -> Provider:
    return Provider(
        business_id=str(uuid.uuid5(uuid.NAMESPACE_DNS, name)),
        location_id=str(uuid.uuid5(uuid.NAMESPACE_URL, name)),
        timezone=ZONE,
        name=name,
        distance_km=distance,
        rating=4.5,
        matching_services=matching or [],
    )


def _price(service: str, price: float, minutes: int = 30) -> ServicePrice:
    return ServicePrice(service=service, duration_minutes=minutes, price=price, currency="AUD")


class OpeningsBackend(StubBackend):
    """The stub, with search, menus and availability from a fixture, every read counted."""

    def __init__(
        self,
        venues: list[tuple[Provider, list[ServicePrice], dict[str, list[datetime]]]],
        *,
        windowed_hits: bool = True,
    ) -> None:
        super().__init__()
        self.venues = venues
        self.windowed_hits = windowed_hits
        self.searches: list[SearchWindow | None] = []
        self.menu_reads: list[str] = []
        self.availability_reads: list[tuple[str, str]] = []
        self.in_flight = 0
        self.max_in_flight = 0

    async def search_providers(  # type: ignore[override]
        self, principal: Principal, query: str, category: str | None, *a: Any, **k: Any
    ) -> list[Provider]:
        window = k.get("window")
        self.searches.append(window)
        if window is not None and not self.windowed_hits:
            return []
        return [provider for provider, _, _ in self.venues]

    def _of(self, business_id: str) -> tuple[Provider, list[ServicePrice], dict]:
        return next(v for v in self.venues if v[0].business_id == business_id)

    async def get_service_pricing(  # type: ignore[override]
        self, principal: Principal, business_id: str
    ) -> list[ServicePrice]:
        self.menu_reads.append(business_id)
        return list(self._of(business_id)[1])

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
        self.availability_reads.append((business_id, service))
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        await asyncio.sleep(0.01)
        self.in_flight -= 1
        provider, _, times = self._of(business_id)
        return [
            Slot(
                start_at=t,
                end_at=t + timedelta(minutes=30),
                location_id=provider.location_id,
                timezone=ZONE,
                staff_id="staff-1",
                staff_name="Sam",
            )
            for t in times.get(service, [])
            if date_from <= t <= date_to
        ]


BLADE = _venue("Blade & Bone", 1.2, ["Classic Cut", "Skin Fade"])
KWIK = _venue("Kwik Cuts", 2.0, ["Kwik Cut"])
MENU = [_price("Classic Cut", 45), _price("Skin Fade", 55), _price("Beard Trim", 20)]


def one_time() -> OpeningsBackend:
    return OpeningsBackend([(BLADE, MENU, {"Classic Cut": [at(12, 15)], "Skin Fade": []})])


def many_times() -> OpeningsBackend:
    times = [at(9), at(11), at(11, 30), at(12), at(12, 15), at(12, 30), at(13), at(15)]
    return OpeningsBackend([(BLADE, [_price("Classic Cut", 45)], {"Classic Cut": times})])


def two_venues() -> OpeningsBackend:
    return OpeningsBackend(
        [
            (BLADE, [_price("Classic Cut", 45)], {"Classic Cut": [at(12, 15)]}),
            (KWIK, [_price("Kwik Cut", 30)], {"Kwik Cut": [at(11, 30)]}),
        ]
    )


def two_kinds() -> OpeningsBackend:
    return OpeningsBackend(
        [(BLADE, MENU, {"Classic Cut": [at(12, 15)], "Skin Fade": [at(12, 30)], "Beard Trim": []})]
    )


def nothing_free() -> OpeningsBackend:
    return OpeningsBackend(
        [
            (
                BLADE,
                [_price("Classic Cut", 45)],
                {"Classic Cut": [at(9), at(14, 30), at(12, day=DAY + timedelta(days=1))]},
            )
        ]
    )


ASKED = f"Book a haircut on {WEEKDAY} around midday near me"


def _find(call_id: str = "call_find", **args: Any) -> dict[str, Any]:
    base = {"what": "Haircuts", "date": DAY.isoformat(), "around": "12:00", "near_me": True}
    return {"name": "find_openings", "args": {**base, **args}, "id": call_id, "type": "tool_call"}


class ScriptedModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.calls += 1
        return self._responses.pop(0) if self._responses else AIMessage(content="Done.")


def _config(thread: str = "u1:ask", located: bool = True) -> dict:
    configurable: dict[str, Any] = {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread}
    if located:
        configurable[LOCATION_CONFIG_KEY] = (-27.47, 153.02)
    return {"configurable": configurable}


async def _turn(
    backend: StubBackend, said: list[Any], calls: list[dict], thread: str = "u1:ask"
) -> tuple[dict, ScriptedModel]:
    model = ScriptedModel([AIMessage(content="", tool_calls=calls), AIMessage(content="Reply.")])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    result = await graph.ainvoke(
        {"messages": said, "pending_confirmation": None}, config=_config(thread)
    )
    return result, model


def _result(result: dict, call_id: str = "call_find") -> Any:
    content = next(
        m.content
        for m in result["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == call_id
    )
    try:
        return json.loads(content)
    except ValueError:
        return content


# --- FR-001 / FR-002: ask first ------------------------------------------------------------


async def test_tc001_the_dev_call_asks_one_question_and_searches_nothing() -> None:
    """SC-001: "Just need to book the haircut for tomorrow" names no time and no place. With the
    caller's device sharing no location, where is the one thing missing: a day alone is when
    (golden round 5, FX-04), so only the suburb is asked."""
    backend = one_time()
    said = [HumanMessage(content="Just need to book the haircut for tomorrow")]
    model = ScriptedModel([AIMessage(content="", tool_calls=[_find()]), AIMessage(content="R.")])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    result = await graph.ainvoke(
        {"messages": said, "pending_confirmation": None},
        config=_config("u1:ask-dev", located=False),
    )

    answer = _result(result)
    assert isinstance(answer, str) and answer.startswith(ASK_FIRST_PREFIX)
    assert '"Which suburb?"' in answer
    assert backend.searches == [] and backend.menu_reads == [] and backend.availability_reads == []
    assert model.calls == 2, "the model reads the question and asks it, in the same turn"


async def test_tc001_the_dev_call_with_a_known_location_searches_the_whole_day() -> None:
    """The same words with the device located: what, when (a day) and where are all said."""
    backend = one_time()
    said = [HumanMessage(content="Just need to book the haircut for tomorrow")]
    result, model = await _turn(backend, said, [_find(around=None)])

    assert isinstance(_result(result), dict)
    assert len(backend.searches) == 1
    assert model.calls == 2


@pytest.mark.parametrize(
    ("words", "question"),
    [
        ("book a haircut", "Which area, and when?"),
        ("a haircut near me", "When suits you?"),
        (f"a haircut {WEEKDAY} at 3pm", "Which suburb?"),
        ("a haircut at noon nearby", "What day suits you?"),
    ],
)
def test_tc001_only_the_missing_parts_are_asked(words: str, question: str) -> None:
    # ``remembered``: a last-known position is on file, so "near me" said is a where.
    missing = missing_for_booking(
        [HumanMessage(content=words)], what="Haircuts", area=None, remembered=True
    )
    assert ask_first_question(missing) == question


def test_tc001_a_place_counts_only_when_the_caller_said_it() -> None:
    said = [HumanMessage(content=f"haircut {WEEKDAY} morning in Newstead")]
    assert missing_for_booking(said, what="Haircuts", area="Newstead") == []
    assert missing_for_booking(said, what="Haircuts", area="Paddington") == ["where"]


DEV_CALL_B = (
    Path(__file__).resolve().parents[2]
    / "src/concierge/evals/scenarios/dev_call_b_haircut_near_my_location_friday.json"
)


def test_dev_call_b_near_my_location_is_where() -> None:
    """Dev call B (2 Dec 2026, ``385d883e``): "near my location" was asked "near you or somewhere
    else?" anyway. Its first line, word for word from the scenario, says what, when and where."""
    line = json.loads(DEV_CALL_B.read_text(encoding="utf-8"))["turns"][0]["content"]
    assert "near my location" in line
    assert (
        missing_for_booking(
            [HumanMessage(content=line)], what="Haircuts", area=None, remembered=True
        )
        == []
    )


@pytest.mark.parametrize(
    "where",
    [
        "near my location",
        "around my location",
        "at my location",
        "near my current location",
        "my current location",
        "My location, what's wrong?",
        "close to where I'm at",
        "where im at",
        "near my place",
        "near my house",
        "close to my work",
        "around my office",
        "close to me",
        "nearby",
    ],
)
def test_near_the_caller_in_their_own_words_is_where(where: str) -> None:
    # Near the caller is a where only when their position is known (golden LT-10): here a
    # last-known one is on file.
    said = [HumanMessage(content=f"a haircut {WEEKDAY} at 3pm {where}")]
    assert missing_for_booking(said, what="Haircuts", area=None, remembered=True) == []
    assert missing_for_booking(said, what="Haircuts", area=None) == ["where"]


@pytest.mark.parametrize(
    "words",
    [
        # Names a place, not "near me": counts only as an ``area`` the caller said.
        "my location is Paddington",
        "my location's Paddington",
        "at the location you like",
        "where I'm going",
        "my place is nice",
    ],
)
def test_not_near_the_caller_is_still_asked_where(words: str) -> None:
    said = [HumanMessage(content=f"a haircut {WEEKDAY} at 3pm, {words}")]
    assert missing_for_booking(said, what="Haircuts", area=None) == ["where"]


def test_my_location_is_a_place_counts_when_the_area_is_that_place() -> None:
    said = [HumanMessage(content=f"a haircut {WEEKDAY} at 3pm, my location is Paddington")]
    assert missing_for_booking(said, what="Haircuts", area="Paddington") == []


async def test_tc002_all_three_given_means_no_question_and_one_search() -> None:
    backend = one_time()
    result, model = await _turn(backend, [HumanMessage(content=ASKED)], [_find()])

    answer = _result(result)
    assert isinstance(answer, dict), answer
    assert answer["offer"] == "one_time"
    assert len(backend.searches) == 1 and backend.searches[0] is not None
    assert model.calls == 2


async def test_tc002_once_asked_and_answered_the_search_goes_ahead() -> None:
    """Asked once, never in a loop: "whenever" is not a time the check reads, but it is an
    answer."""
    backend = one_time()
    said = [
        HumanMessage(content="book a haircut"),
        AIMessage(content="", tool_calls=[_find("call_0")]),
        ToolMessage(content=f"{ASK_FIRST_PREFIX} ...", tool_call_id="call_0", name="find_openings"),
        AIMessage(content="Which area, and when?"),
        HumanMessage(content="whenever, wherever"),
    ]
    result, _ = await _turn(backend, said, [_find()])

    assert isinstance(_result(result), dict)
    assert backend.searches


# --- FR-003 / FR-004: one bounded step, real slots only --------------------------------------


async def test_tc003_the_step_is_bounded_and_parallel() -> None:
    venues = [
        (
            _venue(f"Venue {i}", i),
            [_price(f"Cut {j}", 30 + j) for j in range(5)],
            {f"Cut {j}": [at(12)] for j in range(5)},
        )
        for i in range(6)
    ]
    backend = OpeningsBackend(venues)
    window = SearchWindow(day=DAY, from_time=time(11), to_time=time(13))

    found = await capabilities.find_openings(USER, backend, what="Cut", window=window, near=(0, 0))

    assert len(backend.searches) == 1
    assert len(backend.menu_reads) == MAX_VENUES
    assert len(backend.availability_reads) == MAX_VENUES * MAX_SERVICES_PER_VENUE
    assert backend.max_in_flight > 1, "availability reads run at once, not one by one"
    assert found.checked == MAX_VENUES


async def test_tc003_a_time_list_is_cut_to_the_nearest_few() -> None:
    backend = many_times()
    window = SearchWindow(day=DAY, from_time=time(9), to_time=time(15))

    found = await capabilities.find_openings(USER, backend, what="Cut", window=window, near=(0, 0))

    [venue] = found.openings
    assert len(venue.services[0].slots) == MAX_TIMES


async def test_tc004_a_search_hit_with_no_slot_for_the_service_is_not_an_opening() -> None:
    """The search says someone at Blade & Bone is free at midday; nobody is, for a haircut."""
    backend = nothing_free()
    result, _ = await _turn(backend, [HumanMessage(content=ASKED)], [_find()])

    answer = _result(result)
    assert answer["offer"] == "none" and answer["openings"] == []
    assert "Blade & Bone" not in json.dumps(answer["openings"])


async def test_tc004_an_empty_timed_search_falls_back_to_the_place_for_alternatives() -> None:
    backend = nothing_free()
    backend.windowed_hits = False
    result, _ = await _turn(backend, [HumanMessage(content=ASKED)], [_find()])

    answer = _result(result)
    assert len(backend.searches) == 2 and backend.searches[1] is None
    assert answer["offer"] == "none" and answer["nearest"]


# --- FR-005 / FR-006: "any haircut" ---------------------------------------------------------


async def test_tc005_any_haircut_checks_only_the_standard_service_and_draws_no_menu() -> None:
    backend = two_kinds()
    said = [HumanMessage(content=f"any haircut {WEEKDAY} around midday near me")]
    result, _ = await _turn(backend, said, [_find(any_service=True)])

    answer = _result(result)
    assert backend.availability_reads == [(BLADE.business_id, "Classic Cut")]
    [venue] = answer["openings"]
    [only] = venue["services"]
    assert only["standard_for_caller"] is True
    assert answer["offer"] != "services"


async def test_tc005_the_standard_is_the_cheapest_matching_service() -> None:
    backend = OpeningsBackend(
        [(BLADE, MENU, {"Classic Cut": [at(12)], "Skin Fade": [at(12)], "Beard Trim": [at(12)]})]
    )
    window = SearchWindow(day=DAY, from_time=time(11), to_time=time(13))

    found = await capabilities.find_openings(
        USER, backend, what="Cuts", window=window, near=(0, 0), any_service=True
    )

    assert backend.availability_reads == [(BLADE.business_id, "Classic Cut")]
    assert found.openings[0].services[0].standard is True


def _hold_for(result: dict, service: str, start: datetime) -> dict[str, Any]:
    """The hold the model makes of the offered slot: every value from the search's own records,
    none added by hand (#283)."""
    answer = _result(result)
    venue = answer["openings"][0]
    [entry] = [s for s in venue["services"] if s["service"] == service]
    [slot] = [s for s in entry["slots"] if s["start_at"] == start.isoformat()]
    return {
        "name": "hold_create_booking",
        "args": {
            "business_id": venue["business_id"],
            "location_id": venue["location_id"],
            "service": entry["service"],
            "staff_id": slot["staff_id"],
            "staff_name": slot["staff_name"],
            "start_at": slot["start_at"],
        },
        "id": "call_hold",
        "type": "tool_call",
    }


async def test_tc005_any_haircut_said_is_the_standard_whatever_the_model_passed() -> None:
    """The caller's words decide, not the model's flag: no menu for "any haircut"."""
    backend = two_kinds()
    said = [HumanMessage(content=f"any haircut {WEEKDAY} around midday near me")]
    result, _ = await _turn(backend, said, [_find(any_service=False)])

    answer = _result(result)
    assert answer["offer"] == "one_time"
    assert backend.availability_reads == [(BLADE.business_id, "Classic Cut")]
    events = _app_turn(two_kinds(), _find_then_say(any_service=False), message=said[0].content)
    assert _actions(events) == [], "no service menu for a caller who left the kind to us"


def _guard_thread(words: str) -> list[Any]:
    """A thread where find_openings picked Blade & Bone's standard cut for the caller, and the
    venue's whole menu was read after it (so the menu in play has three services)."""
    opening = {
        "offer": "one_time",
        "openings": [
            {
                "business_id": "h_biz",
                "name": "Blade & Bone",
                "services": [
                    {
                        "service": "Classic Cut",
                        "standard_for_caller": True,
                        "slots": [{"start_at": at(12, 15).isoformat()}],
                    }
                ],
            }
        ],
    }
    menu = [{"service": e.service, "price": e.price} for e in MENU]
    pricing = {"name": "get_service_pricing", "args": {"business_id": "h_biz"}, "id": "c_menu"}
    return [
        HumanMessage(content=words),
        AIMessage(content="", tool_calls=[{**_find("c_find"), "type": "tool_call"}]),
        ToolMessage(content=json.dumps(opening), tool_call_id="c_find", name="find_openings"),
        AIMessage(content="", tool_calls=[{**pricing, "type": "tool_call"}]),
        ToolMessage(content=json.dumps(menu), tool_call_id="c_menu", name="get_service_pricing"),
        HumanMessage(content="12:15 please"),
    ]


def _proposal(service: str) -> dict[str, Any]:
    return {
        "name": "hold_create_booking",
        "args": {"business_id": "h_biz", "service": service, "start_at": at(12, 15).isoformat()},
    }


def test_tc006_the_guard_takes_the_delegated_standard_as_the_callers_pick() -> None:
    delegated = _guard_thread(f"any haircut {WEEKDAY} at 12:15 near me")
    assert unpicked_fields(_proposal("Classic Cut"), delegated) == []
    # Delegating the kind is not a pick of every kind: another service is still refused.
    assert unpicked_fields(_proposal("Skin Fade"), delegated) == ["service"]
    # Without the caller's "any", the standard is the concierge's choice, and is refused.
    named_type = _guard_thread(f"a haircut {WEEKDAY} at 12:15 near me")
    assert unpicked_fields(_proposal("Classic Cut"), named_type) == ["service"]


async def test_tc006_the_delegated_standard_hold_is_not_refused_in_the_graph() -> None:
    backend = two_kinds()
    said: list[Any] = [HumanMessage(content=f"any haircut {WEEKDAY} at 12:15 near me")]
    first, _ = await _turn(backend, said, [_find(any_service=True)])
    standard = _result(first)["openings"][0]["services"][0]["service"]
    hold = _hold_for(first, standard, at(12, 15))

    second, _ = await _turn(
        backend, [*first["messages"], HumanMessage(content="12:15 please")], [hold]
    )

    # The guard let it through: the hold was asked of the backend (this fixture's venue is not
    # one the stub can hold, so the backend answers; TC-014 holds for real against the stub).
    answer = str(_result(second, "call_hold"))
    assert not answer.startswith(REFUSAL_PREFIX)
    assert answer == "that location does not belong to that business"


async def test_tc006_the_guard_still_refuses_a_service_nobody_picked() -> None:
    backend = two_kinds()
    said: list[Any] = [HumanMessage(content=f"a haircut {WEEKDAY} at 12:30 near me")]
    first, _ = await _turn(backend, said, [_find()])
    hold = _hold_for(first, "Skin Fade", at(12, 30))

    second, _ = await _turn(
        backend, [*first["messages"], HumanMessage(content="12:30 is good")], [hold]
    )

    assert "__interrupt__" not in second
    assert "Not held" in str(_result(second, "call_hold"))


# --- FR-007..FR-012: cards through the real app ---------------------------------------------


def _app_turn(backend: StubBackend, replies: list[AIMessage], message: str = ASKED) -> list:
    model = StreamingScriptedModel(replies=list(replies))
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    client = TestClient(create_app(graph=graph, backend=backend))
    body = {"session_id": "s-ask", "message": message, "a2ui_capabilities": CAPS}
    return _events(client, body, **LOCATED)


def _find_then_say(**args: Any) -> list[AIMessage]:
    return [AIMessage(content="", tool_calls=[_find(**args)]), AIMessage(content="Said.")]


def test_tc007_one_venue_one_time_draws_no_card_and_the_line_asks_to_book() -> None:
    events = _app_turn(one_time(), _find_then_say())

    assert _actions(events) == []
    model_reads = [d for n, d in events if n == "tool_activity"]
    assert model_reads


async def test_tc007_the_say_line_names_venue_service_time_and_price() -> None:
    result, _ = await _turn(one_time(), [HumanMessage(content=ASKED)], [_find()])

    say = _result(result)["say"]
    assert say == (
        "Blade & Bone, Classic Cut at quarter past twelve in the afternoon, "
        "forty-five Australian dollars. Book it?"
    )


def test_tc008_one_venue_several_times_draws_one_time_picker_of_real_times() -> None:
    events = _app_turn(many_times(), _find_then_say())

    actions = _actions(events)
    assert card_kinds(actions) == ["SlotPicker"]
    [picker] = [c for c in components(actions[0]) if c["id"] == "root"]
    offered = {datetime.fromisoformat(s["startAt"]) for s in picker["slots"]}
    assert 2 <= len(offered) <= MAX_TIMES
    assert offered <= {at(11), at(11, 30), at(12), at(12, 15), at(12, 30), at(13)}
    assert picker["venueName"] == "Blade & Bone"


def test_tc009_several_venues_draw_one_venue_list_with_time_and_price() -> None:
    events = _app_turn(two_venues(), _find_then_say())

    actions = _actions(events)
    assert card_kinds(actions) == ["VenueList"]
    [root] = [c for c in components(actions[0]) if c["id"] == "root"]
    rows = {row["name"]: row for row in root["venues"]}
    assert set(rows) == {"Blade & Bone", "Kwik Cuts"}
    assert datetime.fromisoformat(rows["Blade & Bone"]["startAt"]) == at(12, 15)
    assert rows["Blade & Bone"]["price"] == {"amount": 45.0, "currency": "AUD"}
    assert rows["Kwik Cuts"]["businessId"] == KWIK.business_id


def test_tc010_a_named_type_with_several_kinds_free_draws_only_those_buttons() -> None:
    events = _app_turn(two_kinds(), _find_then_say())

    actions = _actions(events)
    assert card_kinds(actions) == ["Card"]
    labels = [c["text"] for c in components(actions[0]) if c["id"].endswith("_label")]
    assert len(labels) == 2
    assert any(label.startswith("Classic Cut") for label in labels)
    assert any(label.startswith("Skin Fade") for label in labels)
    assert not any(label.startswith("Beard Trim") for label in labels)


async def test_tc011_nothing_free_is_said_once_with_the_nearest_and_no_card() -> None:
    result, _ = await _turn(nothing_free(), [HumanMessage(content=ASKED)], [_find()])

    say = _result(result)["say"]
    assert say == (
        f"Nothing free around midday on {WEEKDAY}. Closest is Blade & Bone at half past two in "
        "the afternoon, or Blade & Bone at midday the day after. Either?"
    )
    events = _app_turn(nothing_free(), _find_then_say())
    assert _actions(events) == []


def test_tc012_one_option_card_per_reply() -> None:
    """A browse search beside the booking search in one reply: one card, the first drawn."""
    browse = {"name": "search_providers", "args": {"query": ""}, "id": "c_s", "type": "tool_call"}
    replies = [
        AIMessage(content="", tool_calls=[_find(), browse]),
        AIMessage(content="Said."),
    ]
    events = _app_turn(many_times(), replies)

    kinds = card_kinds(_actions(events))
    assert kinds[0] == "SlotPicker" and kinds[1].startswith("deleteSurface:slots-")
    assert kinds[2:] == ["VenueList"], "the later card replaces the earlier: one is up"


def test_tc012_a_timed_search_draws_no_venue_list() -> None:
    search = {
        "name": "search_providers",
        "args": {"query": "", "date": DAY.isoformat(), "from_time": "11:00", "to_time": "13:00"},
        "id": "call_search",
        "type": "tool_call",
    }
    events = _app_turn(
        StubBackend(), [AIMessage(content="", tool_calls=[search]), AIMessage(content="Ok.")]
    )

    assert _actions(events) == []


def test_tc012_an_untimed_search_still_draws_its_venue_list() -> None:
    search = {
        "name": "search_providers",
        "args": {"query": ""},
        "id": "call_s",
        "type": "tool_call",
    }
    events = _app_turn(
        StubBackend(), [AIMessage(content="", tool_calls=[search]), AIMessage(content="Ok.")]
    )

    assert card_kinds(_actions(events)) == ["VenueList"]


# --- INV-001 / INV-002 -----------------------------------------------------------------------


async def test_tc013_no_principal_fails_closed_and_ids_reach_the_model_as_handles() -> None:
    tool = next(
        t for t in build_tools(one_time(), InMemoryHandleStore()) if t.name == "find_openings"
    )
    with pytest.raises(PermissionError):
        await tool.ainvoke({"what": "Haircuts"}, config={"configurable": {"thread_id": "t"}})
    assert TOOL_SCOPES["find_openings"] == "availability:read"

    result, _ = await _turn(one_time(), [HumanMessage(content=ASKED)], [_find()])
    text = json.dumps(_result(result))
    assert BLADE.business_id not in text and BLADE.location_id not in text
    assert "staff-1" not in text
    # FR-021d: the slot carries a staff name for the hold, but never the unselected person's.
    assert '"staff_name": "a stylist"' in text and "Sam" not in text


def _stub_day() -> tuple[date, str]:
    """The stub's QuickClips is free from tomorrow on its own clock, every day but Sunday."""
    from zoneinfo import ZoneInfo

    today = datetime.now(ZoneInfo("Australia/Brisbane")).date()
    day = next(
        today + timedelta(days=n) for n in (1, 2) if (today + timedelta(days=n)).weekday() != 6
    )
    return day, day.strftime("%A")


async def test_tc014_one_offer_then_yes_holds_and_still_waits_for_the_confirm() -> None:
    """The gate is unchanged: a yes to the one offer proposes the hold, the confirm still asks."""
    backend = StubBackend()
    day, weekday = _stub_day()
    find = _find(what="Barbershops", date=day.isoformat(), around="16:30", any_service=True)
    model = ScriptedModel(
        [
            AIMessage(content="", tool_calls=[find]),
            AIMessage(content="QuickClips, Buzz Cut at four. Book it?"),
        ]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    config = _config("u1:offer")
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
    hold = {
        "name": "hold_create_booking",
        "args": {
            "business_id": venue["business_id"],
            "location_id": venue["location_id"],
            "service": service["service"],
            "staff_id": slot["staff_id"],
            "staff_name": slot["staff_name"],
            "start_at": slot["start_at"],
        },
        "id": "call_hold",
        "type": "tool_call",
    }
    model._responses = [AIMessage(content="", tool_calls=[hold])]
    second = await graph.ainvoke({"messages": [HumanMessage(content="yes")]}, config=config)

    assert "__interrupt__" in second, "the yes to the one offer proposed the hold"
    assert backend._committed.get("SQ_0001") is None
    state = await graph.aget_state(config)
    assert state.values["pending_confirmation"] is not None
    third = await graph.ainvoke(Command(resume="yes"), config=config)
    assert "__interrupt__" not in third


# --- prompts back the code -------------------------------------------------------------------


def test_tc015_the_prompt_says_ask_first_and_real_openings_only() -> None:
    rule = rule_by_id("discovery.ask-first-then-real-openings")
    for phrase in (
        "`find_openings`",
        "ONE short question",
        "`any_service`",
    ):
        assert phrase in rule.text
    # One question per reply is now said once, for every reply (2026-12-12 streamline).
    assert "One question per reply" in rule_by_id("conduct.say-it-once").text
    for modality in ("text", "voice"):
        assert rule.text in system_prompt_for(modality)
    assert "to browse, do NOT ask which area" in rule_by_id("discovery.know-where-to-search").text
    assert '"Any haircut"' in rule_by_id("proposing.the-caller-picks-never-you").text


def test_tc016_the_tool_is_in_the_catalog_with_intent_only_args() -> None:
    tool = next(t for t in build_tools(StubBackend()) if t.name == "find_openings")
    args = set(tool.args)
    assert args >= {"what", "date", "around", "near_me", "area", "any_service"}
    assert not args & {"user_id", "principal", "lat", "lng", "position", "business_id"}


# --- #287: a child service only when the caller asks for a child -----------------------------

LATROBE = _venue("Latrobe Barbers", 0.8, ["Men's Cut", "Kids Cut"])


def latrobe() -> OpeningsBackend:
    """Dev call 2026-12-02 (``457dffc3``, ``385d883e``): Latrobe's Kids Cut is its cheapest cut,
    and the spoken line names only each venue's first service."""
    return OpeningsBackend(
        [
            (
                LATROBE,
                [_price("Men's Cut", 60), _price("Kids Cut", 40)],
                {"Men's Cut": [at(12)], "Kids Cut": [at(12)]},
            ),
            (KWIK, [_price("Kwik Cut", 30)], {"Kwik Cut": [at(11, 30)]}),
        ]
    )


def _services_at(answer: dict, name: str) -> list[str]:
    [venue] = [v for v in answer["openings"] if v["name"] == name]
    return [s["service"] for s in venue["services"]]


async def test_287_a_haircut_is_never_offered_as_the_kids_cut() -> None:
    backend = latrobe()
    result, _ = await _turn(backend, [HumanMessage(content=ASKED)], [_find()])

    answer = _result(result)
    assert answer["offer"] == "venues"
    assert _services_at(answer, "Latrobe Barbers") == ["Men's Cut"]
    assert "Latrobe Barbers at midday for sixty Australian dollars" in answer["say"], answer["say"]
    assert (LATROBE.business_id, "Kids Cut") not in backend.availability_reads


async def test_287_a_kids_haircut_is_offered_as_the_kids_cut() -> None:
    backend = latrobe()
    said = [HumanMessage(content=f"Book a kids haircut on {WEEKDAY} around midday near me")]
    result, _ = await _turn(backend, said, [_find()])

    answer = _result(result)
    assert answer["offer"] == "venues"
    assert _services_at(answer, "Latrobe Barbers")[0] == "Kids Cut"
    assert "Latrobe Barbers at midday for forty Australian dollars" in answer["say"], answer["say"]
