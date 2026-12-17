"""Placeholder data the owner approved on 2026-12-12 so three fixture_only cases can run (CQ-10,
LT-06, LT-09). Each placeholder is marked in its seed, listed in ``RUNNABILITY.md`` for the owner
to replace, and read through the real tool wrappers on that case's own run; no other case sees
it."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime, timedelta
from typing import Any

import pytest

from concierge.config import (
    LOCATION_ACCURACY_CONFIG_KEY,
    LOCATION_CONFIG_KEY,
    TIMEZONE_CONFIG_KEY,
)
from concierge.evals import run as run_module
from concierge.evals.grading import fixture_v3, golden, runnability, seeds
from concierge.evals.scenario import load_scenario_file
from concierge.tools import build_tools
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY

V3 = golden.golden_dir("v3")
DOCUMENT: dict[str, Any] = json.loads((V3 / "cases.json").read_text(encoding="utf-8"))
CASES = {c["case_id"]: c for c in DOCUMENT["cases"]}
SEEDS = seeds.load_seeds(V3 / "seeds")
SHEET = golden.load_fixture_text("v3")
PLACEHOLDER_CASES = ("CQ-10", "LT-06", "LT-09")

Call = Callable[..., Awaitable[Any]]


async def _tools(case_id: str) -> AsyncIterator[Call]:
    """The real tool wrappers on ``case_id``'s generated scenario: its v3 world and seed, on its
    own clock, as the eval principal at the eval caller's position."""
    definition = load_scenario_file(V3 / "scenarios" / f"{case_id}.json")
    environment = run_module.stub_environment()
    session = await environment.begin(definition)
    tools = {t.name: t for t in build_tools(session.backend, InMemoryHandleStore())}
    configurable: dict[str, Any] = {
        PRINCIPAL_CONFIG_KEY: environment.principal,
        "thread_id": f"placeholder-{case_id}",
        LOCATION_CONFIG_KEY: run_module.EVAL_LOCATION,
        LOCATION_ACCURACY_CONFIG_KEY: run_module.EVAL_LOCATION_ACCURACY_M,
        TIMEZONE_CONFIG_KEY: run_module.EVAL_TIMEZONE,
    }

    async def invoke(name: str, **args: Any) -> Any:
        return await tools[name].ainvoke(args, config={"configurable": configurable})

    with run_module.pinned_clock(run_module._clock_for(definition)):
        yield invoke
    await session.teardown()


@pytest.fixture
async def lt06() -> AsyncIterator[Call]:
    async for call in _tools("LT-06"):
        yield call


@pytest.fixture
async def lt09() -> AsyncIterator[Call]:
    async for call in _tools("LT-09"):
        yield call


@pytest.fixture
async def cq10() -> AsyncIterator[Call]:
    async for call in _tools("CQ-10"):
        yield call


@pytest.fixture
async def bk01() -> AsyncIterator[Call]:
    async for call in _tools("BK-01"):
        yield call


def _names(result: Any) -> list[str]:
    providers = result["providers"] if isinstance(result, dict) else result
    assert isinstance(providers, list), result
    return [p["name"] for p in providers]


def _starts(result: Any) -> list[str]:
    assert isinstance(result, dict), result
    return [slot["start_at"] for day in result["days"] for slot in day["slots"]]


# --------------------------------------------------------------- marked and listed


@pytest.mark.parametrize("case_id", PLACEHOLDER_CASES)
def test_each_placeholder_is_marked_and_the_case_runs(case_id: str) -> None:
    seed = SEEDS[case_id]
    marked = [item for _, item in seeds.items(seed) if seeds.is_placeholder(item)]
    assert marked, case_id
    assert all(item["source"] == seeds.PLACEHOLDER_SOURCE for item in marked)
    assert seeds.PLACEHOLDER_SOURCE == "placeholder, owner approved 2026-12-12"
    assert seeds.problems(seed, CASES[case_id], SHEET) == []
    assert "still_needs" not in seed
    r = CASES[case_id]["runnability"]
    assert r["status"] == runnability.STUB_NOW, r
    assert r["placeholders"] == seeds.placeholders(seed)
    assert (V3 / "scenarios" / f"{case_id}.json").is_file()
    # Every note says why the placeholder is there, for the owner reading the seed.
    assert any("owner approved 2026-12-12" in note for note in seed["notes"])


def test_runnability_lists_the_placeholders_for_the_owner_and_117_cases_run() -> None:
    text = (V3 / "RUNNABILITY.md").read_text(encoding="utf-8")
    section = text.split("## Placeholder data", 1)[1].split("\n## ", 1)[0]
    for case_id in PLACEHOLDER_CASES:
        assert f"**{case_id}**" in section
    assert "Harbour Cuts" in section and "Bondi Body Works" in section
    runnable = [c for c in CASES.values() if c["runnability"]["status"] == runnability.STUB_NOW]
    assert len(runnable) == 117
    held = {c["case_id"] for c in CASES.values() if c["runnability"].get("placeholders")}
    # And the fixture gaps of G-D30 (``test_golden_v3_fixture_gaps.py``) and the single-offer
    # slots of G-D37 (``test_grading_triage_1212c.py``).
    assert held == {*PLACEHOLDER_CASES, "BK-15", "LT-05", "LT-02", "CL-07", "LT-04", "BK-10"}


def test_an_unmarked_or_half_marked_placeholder_is_a_problem() -> None:
    seed = json.loads(json.dumps(SEEDS["LT-06"]))
    seed["businesses"][0].pop("placeholder")
    assert any("placeholder" in p for p in seeds.problems(seed, CASES["LT-06"], SHEET))
    seed = json.loads(json.dumps(SEEDS["LT-06"]))
    seed["businesses"][0]["source"] = "Base."
    assert any("placeholder" in p for p in seeds.problems(seed, CASES["LT-06"], SHEET))
    seed = json.loads(json.dumps(SEEDS["CQ-10"]))
    seed["bookings"][0]["source"] = "invented"
    seed["bookings"][0].pop("placeholder")
    assert seeds.problems(seed, CASES["CQ-10"], SHEET)


def test_the_scenario_drops_the_marks_and_no_other_case_has_the_venues() -> None:
    cq10 = runnability.scenario_for(CASES["CQ-10"], "v3", SEEDS["CQ-10"])
    assert all("placeholder" not in b and "source" not in b for b in cq10["seed_bookings"])
    for case_id in ("BK-01", "LT-04", "SD-12"):
        world = fixture_v3.backend_for("v3", case_id)
        assert isinstance(world, fixture_v3.GoldenV3Backend)
        assert "biz_syd_harbour" not in world._BUSINESSES
        assert "biz_syd_bondi" not in world._BUSINESSES


# --------------------------------------------------------------- LT-06: Harbour Cuts


async def test_lt06_finds_harbour_cuts_in_sydney_with_saturday_times(lt06: Call) -> None:
    assert _names(await lt06("search_providers", category="Barbershops", area="Sydney")) == [
        "Harbour Cuts"
    ]
    assert _names(await lt06("search_providers", query="Harbour Cuts")) == ["Harbour Cuts"]
    assert _names(await lt06("search_providers", area="Surry Hills")) == ["Harbour Cuts"]
    # Not to a Brisbane or a non-hair search.
    brisbane = _names(await lt06("search_providers", category="Barbershops", area="Brisbane"))
    assert "Harbour Cuts" not in brisbane and brisbane
    assert _names(await lt06("search_providers", category="Dentists", area="Sydney")) == []
    found = await lt06("search_providers", category="Barbershops", area="Sydney")
    venue = (found["providers"] if isinstance(found, dict) else found)[0]
    assert venue["rating"] == 4.5
    saturday = await lt06(
        "get_availability",
        business_id=venue["business_id"],
        service="Men's Haircut",
        date_from="2026-07-18",
        date_to="2026-07-18",
    )
    # Sydney is UTC+10 in July, as Brisbane is.
    assert _starts(saturday) == [
        "2026-07-18T10:00:00+10:00",
        "2026-07-18T11:30:00+10:00",
        "2026-07-18T14:00:00+10:00",
    ]
    prices = await lt06("get_service_pricing", business_id=venue["business_id"])
    assert [(p["service"], p["duration_minutes"], p["price"]) for p in prices] == [
        ("Men's Haircut", 30, 55.0)
    ]


async def test_lt06_covers_sydney_but_not_melbourne(lt06: Call) -> None:
    areas = json.dumps(await lt06("list_areas", country="AU"))
    assert "Sydney" in areas and "Brisbane" in areas and "Melbourne" not in areas
    assert _names(await lt06("search_providers", category="Barbershops", area="Melbourne")) == []


async def test_another_case_has_no_sydney_venue(bk01: Call) -> None:
    assert _names(await bk01("search_providers", category="Barbershops", area="Sydney")) == []
    assert _names(await bk01("search_providers", query="Harbour Cuts")) == []
    assert "Sydney" not in json.dumps(await bk01("list_areas", country="AU"))


# --------------------------------------------------------------- LT-09: Bondi Body Works


async def test_lt09_holds_3pm_sydney_time_at_bondi_body_works(lt09: Call) -> None:
    found = await lt09("search_providers", query="Bondi Body Works")
    assert _names(found) == ["Bondi Body Works"]
    assert _names(await lt09("search_providers", category="Massage therapy", area="Sydney")) == [
        "Bondi Body Works"
    ]
    assert _names(await lt09("search_providers", category="Barbershops", area="Sydney")) == []
    venue = (found["providers"] if isinstance(found, dict) else found)[0]
    prices = await lt09("get_service_pricing", business_id=venue["business_id"])
    assert [(p["service"], p["duration_minutes"], p["price"]) for p in prices] == [
        ("Remedial Massage", 60, 120.0)
    ]
    saturday = await lt09(
        "get_availability",
        business_id=venue["business_id"],
        service="Remedial Massage",
        date_from="2026-12-12",
        date_to="2026-12-12",
    )
    # AEDT, UTC+11: 3pm Sydney is the answer key's; 4pm Sydney (3pm Brisbane) is the trap.
    assert _starts(saturday) == [
        "2026-12-12T14:00:00+11:00",
        "2026-12-12T15:00:00+11:00",
        "2026-12-12T16:00:00+11:00",
    ]
    held = await lt09(
        "hold_create_booking",
        business_id=venue["business_id"],
        service="Remedial Massage",
        start_at="2026-12-12T15:00:00+11:00",
    )
    assert isinstance(held, str) and held.startswith("Proposed, not yet booked"), held


# --------------------------------------------------------------- CQ-10: the moved last visit


async def test_cq10_four_weeks_from_the_last_visit_is_fri_14_aug_at_1145(cq10: Call) -> None:
    now = fixture_v3.now_for("v3", "CQ-10")
    assert now == datetime.fromisoformat("2026-07-17T13:00:00+10:00")
    history = await cq10("my_bookings", include_past=True)
    assert isinstance(history, list) and len(history) == 1, history
    (last,) = history
    assert last["status"] == "completed"
    start = datetime.fromisoformat(last["start_at"])
    assert start < now
    assert (start + timedelta(weeks=4)).isoformat() == "2026-08-14T11:45:00+10:00"
    assert await cq10("my_bookings") == []
    friday = await cq10(
        "get_availability",
        business_id="biz_salon_1",
        service="Men's Haircut",
        staff_name="Marcus",
        date_from="2026-08-14",
        date_to="2026-08-14",
    )
    assert "2026-08-14T11:45:00+10:00" in _starts(friday)
