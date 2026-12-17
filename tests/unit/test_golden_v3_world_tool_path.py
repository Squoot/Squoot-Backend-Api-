"""The v3 world, read through the tools the model really calls (TC-090).

A golden run (BK-01, 2026-12-11) asked ``get_availability`` for Sharp & Co on "2026-07-20" to
"2026-07-20" and got nothing, though the Fixtures sheet has seven Monday slots: the model sends a
bare date, which parses as that day's 00:00, and ``GoldenV3Backend`` read ``date_to`` as an
instant rather than the last day asked, so a one-day question excluded its own day. Calling the
backend with Mon 00:00..23:59 hid it. These tests go through ``run.py``'s stub environment (the
v3 backend, the case's seeds, the pinned clock) and the real tool wrappers, with the arguments a
model sends, for every slot in :data:`V3_SLOTS`.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime, timedelta
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from concierge.config import (
    LOCATION_ACCURACY_CONFIG_KEY,
    LOCATION_CONFIG_KEY,
    TIMEZONE_CONFIG_KEY,
)
from concierge.evals import run as run_module
from concierge.evals.grading.fixture_v3 import V3_SLOTS
from concierge.evals.grading.golden import GOLDEN_DIR
from concierge.evals.scenario import ScenarioDefinition, load_scenario_file
from concierge.tools import build_tools
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.last_options import THREAD_MESSAGES_CONFIG_KEY
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY

SCENARIOS = GOLDEN_DIR / "v3" / "scenarios"

SERVICE = {
    "biz_salon_1": "Men's Haircut",
    "biz_salon_2": "Men's Haircut",
    "biz_salon_3": "Men's Haircut",
    "biz_salon_4": "Men's Cut",
}
AREA = {
    "biz_salon_1": "Fortitude Valley",
    "biz_salon_2": "Fortitude Valley",
    "biz_salon_3": "Newstead",
    "biz_salon_4": "London",
}
OFFSET = {"biz_salon_4": "+01:00"}

EVERY_SLOT = [
    pytest.param(biz, day, at, staff, id=f"{biz}-{day}-{at}-{staff or 'any'}")
    for biz, days in V3_SLOTS.items()
    for day, entries in days.items()
    for at, staff in entries
]

Call = Callable[..., Awaitable[Any]]


def _bk01() -> ScenarioDefinition:
    return load_scenario_file(SCENARIOS / "BK-01.json")


@pytest.fixture
async def call() -> AsyncIterator[Call]:
    """The real tool wrappers on BK-01's v3 world (its seeds, calendar and consents), on the
    golden clock, as the eval principal at the eval caller's position."""
    definition = _bk01()
    environment = run_module.stub_environment()
    session = await environment.begin(definition)
    tools = {t.name: t for t in build_tools(session.backend, InMemoryHandleStore())}
    configurable: dict[str, Any] = {
        PRINCIPAL_CONFIG_KEY: environment.principal,
        "thread_id": "v3-world",
        LOCATION_CONFIG_KEY: run_module.EVAL_LOCATION,
        LOCATION_ACCURACY_CONFIG_KEY: run_module.EVAL_LOCATION_ACCURACY_M,
        TIMEZONE_CONFIG_KEY: run_module.EVAL_TIMEZONE,
    }

    async def invoke(name: str, *, said: str | None = None, **args: Any) -> Any:
        if said is not None:
            configurable[THREAD_MESSAGES_CONFIG_KEY] = [HumanMessage(content=said)]
        return await tools[name].ainvoke(args, config={"configurable": configurable})

    with run_module.pinned_clock(run_module._clock_for(definition)):
        yield invoke
    await session.teardown()


def _starts(result: Any) -> list[str]:
    assert isinstance(result, dict), result
    return [slot["start_at"] for day in result["days"] for slot in day["slots"]]


def _minute_after(day: str, at: str) -> str:
    return (datetime.fromisoformat(f"{day}T{at}") + timedelta(minutes=1)).strftime("%H:%M")


@pytest.mark.parametrize(("biz", "day", "at", "staff"), EVERY_SLOT)
async def test_every_sheet_slot_is_offered_and_holdable(
    call: Call, biz: str, day: str, at: str, staff: str | None
) -> None:
    start = f"{day}T{at}:00{OFFSET.get(biz, '+10:00')}"
    window = {"from_time": at, "to_time": _minute_after(day, at)}
    for who in [staff, None] if staff else [None]:
        # The bare-date one-day question the model sends, with and without a time window.
        for narrow in (window, {}):
            result = await call(
                "get_availability",
                business_id=biz,
                service=SERVICE[biz],
                date_from=day,
                date_to=day,
                staff_name=who,
                **narrow,
            )
            if narrow:
                assert start in _starts(result), (who, result)
            else:
                assert isinstance(result, dict) and result["days"], (who, result)
                assert result["days"][0]["day"].endswith(day)

    found = await call(
        "find_openings",
        said=f"Book me a haircut on {day} at {at} in {AREA[biz]}",
        what="Haircut",
        service=SERVICE[biz],
        date=day,
        area=AREA[biz],
        **window,
    )
    offered = [
        slot["start_at"]
        for venue in found["openings"]
        for service in venue["services"]
        for slot in service["slots"]
    ]
    assert start in offered, found

    # Nobody else's booking sits on a sheet slot: the hold is proposed, not refused as taken.
    held = await call(
        "hold_create_booking",
        business_id=biz,
        service=SERVICE[biz],
        start_at=start,
        staff_name=staff,
    )
    assert isinstance(held, str) and held.startswith("Proposed, not yet booked"), held


async def test_a_whole_day_lists_every_sheet_slot_of_that_day(call: Call) -> None:
    for biz, days in V3_SLOTS.items():
        for day, entries in days.items():
            result = await call(
                "get_availability",
                business_id=biz,
                service=SERVICE[biz],
                date_from=day,
                date_to=day,
                from_time="00:00",
                to_time="23:59",
            )
            listed = {s[11:16] for s in _starts(result)}
            not_listed = [d for d in result["days"] if "not_listed" in d]
            # The tool caps a long day; what it shows plus what it counts is the sheet's day.
            assert listed <= {at for at, _ in entries}
            assert not_listed or listed == {at for at, _ in entries}, (biz, day, result)


async def test_saturday_is_full_and_sunday_closed_at_sharp_and_co(call: Call) -> None:
    result = await call(
        "get_availability",
        business_id="biz_salon_1",
        service="Men's Haircut",
        date_from="2026-07-18",
        date_to="2026-07-19",
    )
    assert result == []


@pytest.mark.parametrize(
    ("ask", "names"),
    [
        ({"query": "Sharp"}, ["Sharp and Co. Barbers"]),
        ({"query": "QuickClips"}, ["QuickClips Express"]),
        ({"query": "Newstead"}, ["Newstead Barber Lounge"]),
        ({"query": "Mayfair", "area": "London"}, ["Mayfair Cuts"]),
        (
            {"category": "Barbershops"},
            ["Sharp and Co. Barbers", "QuickClips Express", "Newstead Barber Lounge"],
        ),
        (
            {"category": "Barbershops", "area": "Fortitude Valley"},
            ["Sharp and Co. Barbers", "QuickClips Express"],
        ),
        ({"category": "Barbershops", "area": "Newstead"}, ["Newstead Barber Lounge"]),
    ],
)
async def test_search_finds_each_business(
    call: Call, ask: dict[str, str], names: list[str]
) -> None:
    result = await call("search_providers", **ask)
    providers = result["providers"] if isinstance(result, dict) else result
    assert [p["name"] for p in providers] == names, result


async def test_pricing_is_the_sheets(call: Call) -> None:
    prices = {
        biz: {
            (p["service"], p["price"], p["currency"])
            for p in await call("get_service_pricing", business_id=biz)
        }
        for biz in V3_SLOTS
    }
    assert {
        ("Men's Haircut", 65.0, "AUD"),
        ("Skin Fade", 70.0, "AUD"),
        ("Beard Trim", 30.0, "AUD"),
        ("Kids Cut", 40.0, "AUD"),
    } == prices["biz_salon_1"]
    assert {("Men's Haircut", 35.0, "AUD"), ("Buzz Cut", 25.0, "AUD")} == prices["biz_salon_2"]
    assert {("Men's Haircut", 55.0, "AUD")} == prices["biz_salon_3"]
    assert {("Men's Cut", 45.0, "GBP")} == prices["biz_salon_4"]


async def test_no_upcoming_bookings_and_the_sheets_calendar(call: Call) -> None:
    assert await call("my_bookings") == []
    calendar = await call("my_calendar", date_from="2026-07-17", date_to="2026-07-27")
    titles = [(item["title"], item["when"].split(",")[0]) for item in calendar["items"]]
    assert ("Dinner with Sam", "Monday the twentieth of July") in titles
    assert ("Yoga", "Monday the twentieth of July") in titles
    assert ("Yoga", "Monday the twenty-seventh of July") in titles
    assert sum(1 for title, _ in titles if title == "Gym") == 4


# --- BK-01 as the run had it: the graph, a scripted model, the eval's own repetition -------------


async def test_bk01_monday_is_offered_through_the_eval_run() -> None:
    shown: list[Any] = []

    def availability(**window: str) -> Callable[[list[Any]], AIMessage]:
        def respond(messages: list[Any]) -> AIMessage:
            search = next(
                m
                for m in reversed(messages)
                if isinstance(m, ToolMessage) and m.name == "search_providers"
            )
            found = json.loads(str(search.content))
            venue = (found["providers"] if isinstance(found, dict) else found)[0]
            args = {
                "business_id": venue["business_id"],
                "location_id": venue["location_id"],
                "service": "Men's Haircut",
                "staff_name": "Marcus",
                "date_from": "2026-07-20",
                "date_to": "2026-07-20",
                **window,
            }
            return AIMessage(
                content="",
                tool_calls=[{"name": "get_availability", "args": args, "id": f"a{len(messages)}"}],
            )

        return respond

    script: list[Any] = [
        AIMessage(
            content="",
            tool_calls=[{"name": "search_providers", "args": {"query": "Sharp"}, "id": "s1"}],
        ),
        availability(from_time="14:30", to_time="15:30"),
        availability(),
    ]

    class Scripted:
        async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
            if isinstance(messages[-1], ToolMessage):
                shown.append(messages[-1])
            if not script:
                return AIMessage(content="Monday at three with Marcus is free.")
            step = script.pop(0)
            return step(list(messages)) if callable(step) else step

    model = Scripted()
    definition = _bk01()
    definition = dataclasses.replace(definition, turns=definition.turns[:1])
    await run_module._run_one_repetition(definition, 0, model_factory=lambda tier, tools: model)

    answers = [json.loads(str(m.content)) for m in shown if m.name == "get_availability"]
    assert len(answers) == 2
    narrow, whole = answers
    assert _starts(narrow) == ["2026-07-20T15:00:00+10:00"]
    assert [s[11:16] for s in _starts(whole)][:3] == ["09:00", "11:00", "15:00"]
