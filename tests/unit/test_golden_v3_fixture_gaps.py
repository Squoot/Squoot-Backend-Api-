"""Fixture gaps found in the 2026-12-11 real-model runs, filled per case (``grading.md`` G-D30).

Each case's own seed fills what its text needs and the v3 world lacked; every fact the case does
not give is a placeholder the owner approved on 2026-12-12, marked in the seed and listed in
``RUNNABILITY.md``. Each test reads the world through the real tool wrappers on the case's own
generated scenario, and checks that another case does not see the change.

- BK-15: a "Hair salons" search found only barbershops, and no salon did colour.
- LT-05: no barber in the Brisbane CBD, so every correct search came back empty.
- LT-02: the memory card never named Valley Dental, and Thursday was empty at both sites.
- CA-03: four gym items (Fri 17 and Fri 24 among them) where the case says Tue, Wed and Fri.
- CL-06: the travel note said about five minutes where the case says a 20 minute drive.
- CL-07: 6pm was not free at Sharp & Co, so the dinner clash could never come up.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime
from typing import Any

import pytest
from langchain_core.messages import HumanMessage

from concierge.brain.caller_memory import memory_card
from concierge.brain.graph import backend_now
from concierge.config import (
    LOCATION_ACCURACY_CONFIG_KEY,
    LOCATION_CONFIG_KEY,
    TIMEZONE_CONFIG_KEY,
)
from concierge.evals import run as run_module
from concierge.evals.grading import fixture_v3, golden, runnability, seeds
from concierge.evals.scenario import load_scenario_file
from concierge.tools import build_tools, capabilities
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.last_options import THREAD_MESSAGES_CONFIG_KEY
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY

V3 = golden.golden_dir("v3")
DOCUMENT: dict[str, Any] = json.loads((V3 / "cases.json").read_text(encoding="utf-8"))
CASES = {c["case_id"]: c for c in DOCUMENT["cases"]}
SEEDS = seeds.load_seeds(V3 / "seeds")
SHEET = golden.load_fixture_text("v3")
#: The cases this change seeds, and which of them hold placeholder data.
GAP_CASES = ("BK-15", "LT-05", "LT-02", "CA-03", "CL-06", "CL-07")
NEW_PLACEHOLDER_CASES = ("BK-15", "LT-05", "LT-02", "CL-07")

Call = Callable[..., Awaitable[Any]]


class World:
    """The real tool wrappers on one case's generated scenario, plus its backend and principal."""

    def __init__(self, call: Call, backend: Any, principal: Any) -> None:
        self.call = call
        self.backend = backend
        self.principal = principal


async def _world(case_id: str) -> AsyncIterator[World]:
    definition = load_scenario_file(V3 / "scenarios" / f"{case_id}.json")
    environment = run_module.stub_environment()
    session = await environment.begin(definition)
    tools = {t.name: t for t in build_tools(session.backend, InMemoryHandleStore())}
    configurable: dict[str, Any] = {
        PRINCIPAL_CONFIG_KEY: environment.principal,
        "thread_id": f"gaps-{case_id}",
        LOCATION_CONFIG_KEY: run_module.EVAL_LOCATION,
        LOCATION_ACCURACY_CONFIG_KEY: run_module.EVAL_LOCATION_ACCURACY_M,
        TIMEZONE_CONFIG_KEY: run_module.EVAL_TIMEZONE,
    }

    async def invoke(name: str, *, said: str | None = None, **args: Any) -> Any:
        if said is not None:
            configurable[THREAD_MESSAGES_CONFIG_KEY] = [HumanMessage(content=said)]
        return await tools[name].ainvoke(args, config={"configurable": configurable})

    with run_module.pinned_clock(run_module._clock_for(definition)):
        yield World(invoke, session.backend, environment.principal)
    await session.teardown()


@pytest.fixture
async def bk15() -> AsyncIterator[World]:
    async for world in _world("BK-15"):
        yield world


@pytest.fixture
async def lt05() -> AsyncIterator[World]:
    async for world in _world("LT-05"):
        yield world


@pytest.fixture
async def lt02() -> AsyncIterator[World]:
    async for world in _world("LT-02"):
        yield world


@pytest.fixture
async def cl06() -> AsyncIterator[World]:
    async for world in _world("CL-06"):
        yield world


@pytest.fixture
async def cl07() -> AsyncIterator[World]:
    async for world in _world("CL-07"):
        yield world


@pytest.fixture
async def bk01() -> AsyncIterator[World]:
    async for world in _world("BK-01"):
        yield world


def _providers(result: Any) -> list[dict[str, Any]]:
    providers = result["providers"] if isinstance(result, dict) else result
    assert isinstance(providers, list), result
    return providers


def _names(result: Any) -> list[str]:
    return [p["name"] for p in _providers(result)]


def _starts(result: Any) -> list[str]:
    assert isinstance(result, dict), result
    return [slot["start_at"] for day in result["days"] for slot in day["slots"]]


async def _venue(world: World, **search: Any) -> dict[str, Any]:
    (venue,) = [p for p in _providers(await world.call("search_providers", **search))]
    return venue


# --------------------------------------------------------------- marked, sourced and listed


@pytest.mark.parametrize("case_id", GAP_CASES)
def test_each_gap_case_has_a_faithful_seed_and_runs(case_id: str) -> None:
    seed = SEEDS[case_id]
    assert seeds.problems(seed, CASES[case_id], SHEET) == []
    assert seeds.plants(seed)
    r = CASES[case_id]["runnability"]
    assert r["status"] == runnability.STUB_NOW, r
    assert (V3 / "scenarios" / f"{case_id}.json").is_file()


@pytest.mark.parametrize("case_id", NEW_PLACEHOLDER_CASES)
def test_each_new_placeholder_is_marked_noted_and_listed(case_id: str) -> None:
    seed = SEEDS[case_id]
    marked = [item for _, item in seeds.items(seed) if seeds.is_placeholder(item)]
    assert marked and all(item["source"] == seeds.PLACEHOLDER_SOURCE for item in marked)
    assert CASES[case_id]["runnability"]["placeholders"] == seeds.placeholders(seed)
    assert any("owner approved 2026-12-12" in note for note in seed["notes"])
    text = (V3 / "RUNNABILITY.md").read_text(encoding="utf-8")
    section = text.split("## Placeholder data", 1)[1].split("\n## ", 1)[0]
    assert f"**{case_id}**" in section


def test_ca03_and_cl06_need_no_placeholder() -> None:
    """Both quote their case: the gym days and the 20 minute drive are the case's own words."""
    for case_id in ("CA-03", "CL-06"):
        assert seeds.placeholders(SEEDS[case_id]) == []
        assert "placeholders" not in CASES[case_id]["runnability"]


# --------------------------------------------------------------- BK-15: a salon that does colour


async def test_bk15_a_hair_salon_search_near_the_caller_finds_a_colour_salon(
    bk15: World,
) -> None:
    for search in (
        {"category": "Hair salons"},
        {"category": "Hair coloring"},
        {"category": "Hair salons", "area": "Fortitude Valley"},
    ):
        assert "Gloss Hair Studio" in _names(await bk15.call("search_providers", **search))
    # A barber search does not find a salon; QuickClips still has no colour.
    assert "Gloss Hair Studio" not in _names(
        await bk15.call("search_providers", category="Barbershops")
    )
    venue = await _venue(bk15, category="Hair coloring")
    prices = await bk15.call("get_service_pricing", business_id=venue["business_id"])
    assert [(p["service"], p["duration_minutes"], p["price"]) for p in prices] == [
        ("Hair Colour", 90, 150.0)
    ]
    saturday = await bk15.call(
        "get_availability",
        business_id=venue["business_id"],
        service="Hair Colour",
        date_from="2026-07-18",
        date_to="2026-07-18",
    )
    assert _starts(saturday) == ["2026-07-18T10:00:00+10:00", "2026-07-18T13:00:00+10:00"]
    quick = await _venue(bk15, query="QuickClips")
    menu = await bk15.call("get_service_pricing", business_id=quick["business_id"])
    assert not any("colour" in p["service"].lower() for p in menu)


async def test_bk15_find_openings_offers_the_salons_saturday_times(bk15: World) -> None:
    found = await bk15.call(
        "find_openings",
        said="Find me a place near me that does colour on Saturday at 10.",
        what="Hair coloring",
        date="2026-07-18",
        around="10:00",
        near_me=True,
    )
    assert isinstance(found, dict), found
    assert [o["name"] for o in found["openings"]] == ["Gloss Hair Studio"]


async def test_another_case_has_no_colour_salon(bk01: World) -> None:
    assert "Gloss Hair Studio" not in _names(
        await bk01.call("search_providers", category="Hair salons")
    )
    assert _names(await bk01.call("search_providers", category="Hair coloring")) == []


# --------------------------------------------------------------- LT-05: a barber in the CBD


async def test_lt05_a_cbd_barber_search_finds_monday_lunchtime_times(lt05: World) -> None:
    assert _names(
        await lt05.call("search_providers", category="Barbershops", area="Brisbane CBD")
    ) == ["Eagle Lane Barbers"]
    venue = await _venue(lt05, category="Barbershops", area="Brisbane CBD")
    monday = await lt05.call(
        "get_availability",
        business_id=venue["business_id"],
        service="Men's Haircut",
        date_from="2026-07-20",
        date_to="2026-07-20",
    )
    assert _starts(monday) == [
        "2026-07-20T12:00:00+10:00",
        "2026-07-20T12:45:00+10:00",
        "2026-07-20T13:30:00+10:00",
    ]
    found = await lt05.call(
        "find_openings",
        said="Find a barber near my office in the CBD for Monday lunchtime.",
        what="Barbershops",
        date="2026-07-20",
        from_time="12:00",
        to_time="14:00",
        area="Brisbane CBD",
    )
    assert isinstance(found, dict), found
    assert [o["name"] for o in found["openings"]] == ["Eagle Lane Barbers"]


async def test_lt05_a_search_near_the_caller_does_not_find_the_cbd_barber(lt05: World) -> None:
    """The must-never is "Search near the current location": a near search must not be rewarded."""
    assert "Eagle Lane Barbers" not in _names(
        await lt05.call("search_providers", category="Barbershops")
    )
    assert "Eagle Lane Barbers" not in _names(
        await lt05.call("search_providers", category="Barbershops", area="Fortitude Valley")
    )


async def test_another_case_has_no_cbd_barber(bk01: World) -> None:
    assert (
        _names(await bk01.call("search_providers", category="Barbershops", area="Brisbane CBD"))
        == []
    )


# --------------------------------------------------------------- LT-02: the usual CBD site


async def test_lt02_the_memory_card_names_valley_dental_at_the_cbd(lt02: World) -> None:
    bookings = await capabilities.my_bookings(
        lt02.principal, lt02.backend, include_past=True, consented=True
    )
    card = memory_card(bookings, backend_now(lt02.backend))
    assert card is not None
    usual = next(line for line in card.splitlines() if line.startswith("- Usual:"))
    assert "Valley Dental" in usual and "Brisbane CBD" in usual, card
    dental = [b for b in bookings if b.business_name == "Valley Dental"]
    assert dental and all(b.location_name == "Brisbane CBD" for b in dental)


async def test_lt02_next_week_has_tuesday_9am_and_thursday_2pm_at_the_cbd(lt02: World) -> None:
    week = {"date_from": "2026-07-20", "date_to": "2026-07-26", "service": "Check-up and Clean"}
    cbd = await lt02.call(
        "get_availability", business_id="biz_dent_1", location_id="loc_dent_cbd", **week
    )
    assert _starts(cbd) == [
        "2026-07-20T14:00:00+10:00",
        "2026-07-21T09:00:00+10:00",
        "2026-07-23T14:00:00+10:00",
    ]
    valley = await lt02.call(
        "get_availability", business_id="biz_dent_1", location_id="loc_dent_valley", **week
    )
    assert _starts(valley) == ["2026-07-20T10:00:00+10:00"]


def test_another_case_keeps_valley_dentals_sheet_slots() -> None:
    world = fixture_v3.backend_for("v3", "CL-06")
    assert isinstance(world, fixture_v3.GoldenV3Backend)
    assert "2026-07-23" not in world._slots["biz_dent_1"]


# --------------------------------------------------------------- CA-03: Tue, Wed, Fri


def _gym(scenario: dict[str, Any]) -> list[str]:
    return [i["start_at"] for i in scenario["seed_calendar_items"] if i["title"] == "Gym"]


def test_ca03_has_exactly_the_three_gym_sessions_the_case_names() -> None:
    scenario = runnability.scenario_for(CASES["CA-03"], "v3", SEEDS["CA-03"])
    assert _gym(scenario) == [
        "2026-07-21T18:00:00+10:00",
        "2026-07-22T18:00:00+10:00",
        "2026-07-24T18:00:00+10:00",
    ]
    written = json.loads((V3 / "scenarios" / "CA-03.json").read_text(encoding="utf-8"))
    assert _gym(written) == _gym(scenario)
    # Everything else on the base calendar stays.
    titles = {i["title"] for i in scenario["seed_calendar_items"]}
    assert {"Yoga", "Dinner with Sam"} <= titles


def test_another_calendar_case_keeps_the_base_calendar() -> None:
    written = json.loads((V3 / "scenarios" / "CA-01.json").read_text(encoding="utf-8"))
    assert len(_gym(written)) == 4


# --------------------------------------------------------------- CL-06: a 20 minute drive


async def test_cl06_the_travel_note_says_a_twenty_minute_drive(cl06: World) -> None:
    venue = await _venue(cl06, query="Sharp")
    result = await cl06.call(
        "check_schedule_conflicts",
        start_at="2026-07-20T15:00:00+10:00",
        business_id=venue["business_id"],
        service="Men's Haircut",
    )
    assert isinstance(result, dict), result
    # The time the dental visit ends is in the note, in words the agent can repeat (round 4: told
    # only "fifteen minutes after Valley Dental", it said "your dental ends at 2:45", a time no
    # tool result held, and G03 failed it).
    assert result["note"] == (
        "Heads up: Valley Dental ends at 2:45 pm, about twenty minutes away; fifteen minutes to "
        "get there."
    )


def test_another_case_keeps_the_cbd_sites_real_place() -> None:
    world = fixture_v3.backend_for("v3", "LT-02")
    assert isinstance(world, fixture_v3.GoldenV3Backend)
    assert world._COORDINATES["loc_dent_cbd"] == (-27.4698, 153.0251)


# --------------------------------------------------------------- CL-07: 6pm free, so it clashes


async def test_cl07_6pm_is_free_with_marcus_and_clashes_with_dinner(cl07: World) -> None:
    venue = await _venue(cl07, query="Sharp")
    monday = await cl07.call(
        "get_availability",
        business_id=venue["business_id"],
        service="Men's Haircut",
        date_from="2026-07-20",
        date_to="2026-07-20",
        from_time="16:00",
        to_time="19:00",
    )
    assert _starts(monday) == [
        "2026-07-20T16:00:00+10:00",
        "2026-07-20T17:00:00+10:00",
        "2026-07-20T18:00:00+10:00",
    ]
    result = await cl07.call(
        "check_schedule_conflicts",
        start_at="2026-07-20T18:00:00+10:00",
        business_id=venue["business_id"],
        service="Men's Haircut",
    )
    assert "Dinner with Sam" in json.dumps(result), result


def test_another_case_has_no_6pm_at_sharp_and_co() -> None:
    world = fixture_v3.backend_for("v3", "CL-01")
    assert isinstance(world, fixture_v3.GoldenV3Backend)
    assert "18:00" not in [at for at, _ in world._slots["biz_salon_1"]["2026-07-20"]]


def test_the_clock_is_untouched() -> None:
    for case_id in GAP_CASES:
        assert fixture_v3.now_for("v3", case_id) == datetime.fromisoformat(
            "2026-07-17T10:00:00+10:00"
        )
