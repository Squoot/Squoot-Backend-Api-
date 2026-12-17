"""FX-18, stub parity: what the R5 golden run measured against a stub that answered differently
from the real search.

- SD-03: a Saturday 12:00-17:00 search returned Sharp & Co, which has nothing on Saturday,
  because the stub dropped the time window. The window now keeps only venues with someone free.
- LT-05 / LT-03: "CBD" and "Soho" were not places. A district word is now the caller's city's
  district, and Soho is the London studio's.
- ME-07: Marcus had "left" only by having no slots. A seeded roster now refuses his name, with
  Go's sentence and who does work there.

Driven through the real tools (``build_tools``) over the case's own v3 world and clock, as a
golden run builds them.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, date, datetime, time
from typing import Any

import pytest

from concierge.config import (
    LOCATION_ACCURACY_CONFIG_KEY,
    LOCATION_CONFIG_KEY,
    TIMEZONE_CONFIG_KEY,
)
from concierge.evals import run as run_module
from concierge.evals.grading import fixture_v3, golden, seeds
from concierge.evals.scenario import load_scenario_file
from concierge.tools import build_tools
from concierge.tools.backend import (
    BackendError,
    PlaceAmbiguous,
    PlaceNotRecognized,
    StubBackend,
)
from concierge.tools.contracts import HoldAction, SearchWindow
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY

V3 = golden.golden_dir("v3")
BRISBANE = run_module.EVAL_LOCATION
SYDNEY = (-33.8688, 151.2093)

Call = Callable[..., Awaitable[Any]]


async def _tools(case_id: str) -> AsyncIterator[Call]:
    definition = load_scenario_file(V3 / "scenarios" / f"{case_id}.json")
    environment = run_module.stub_environment()
    session = await environment.begin(definition)
    tools = {t.name: t for t in build_tools(session.backend, InMemoryHandleStore())}
    configurable: dict[str, Any] = {
        PRINCIPAL_CONFIG_KEY: environment.principal,
        "thread_id": f"fx18-{case_id}",
        LOCATION_CONFIG_KEY: BRISBANE,
        LOCATION_ACCURACY_CONFIG_KEY: run_module.EVAL_LOCATION_ACCURACY_M,
        TIMEZONE_CONFIG_KEY: run_module.EVAL_TIMEZONE,
    }

    async def invoke(name: str, **args: Any) -> Any:
        return await tools[name].ainvoke(args, config={"configurable": configurable})

    with run_module.pinned_clock(run_module._clock_for(definition)):
        yield invoke
    await session.teardown()


def _names(found: Any) -> list[str]:
    rows = found["providers"] if isinstance(found, dict) else found
    assert isinstance(rows, list), found
    return [row["name"] for row in rows]


@pytest.fixture
async def sd03() -> AsyncIterator[Call]:
    async for call in _tools("SD-03"):
        yield call


@pytest.fixture
async def lt05() -> AsyncIterator[Call]:
    async for call in _tools("LT-05"):
        yield call


@pytest.fixture
async def lt03() -> AsyncIterator[Call]:
    async for call in _tools("LT-03"):
        yield call


@pytest.fixture
async def me07() -> AsyncIterator[Call]:
    async for call in _tools("ME-07"):
        yield call


# ------------------------------------------------------------------------ the search window


async def test_sd03s_window_returns_quickclips_and_newstead_only(sd03: Call) -> None:
    """R5's SD-03 call: Saturday 18 Jul, 12:00-17:00. QuickClips has 14:00 and Newstead 15:30;
    Sharp & Co has nothing that day (the sheet's Sat 18 is full)."""
    found = await sd03(
        "search_providers",
        category="Barbershops",
        date="2026-07-18",
        from_time="12:00",
        to_time="17:00",
    )
    assert sorted(_names(found)) == ["Newstead Barber Lounge", "QuickClips Express"]

    without = await sd03("search_providers", category="Barbershops")
    assert "Sharp and Co. Barbers" in _names(without), "the window is what took it out"


async def test_a_window_reads_the_times_not_just_the_day(sd03: Call) -> None:
    """Saturday morning: QuickClips' 14:00 and Newstead's 15:30 are both outside it."""
    found = await sd03(
        "search_providers",
        category="Barbershops",
        date="2026-07-18",
        from_time="08:00",
        to_time="12:00",
    )
    assert _names(found) == []


async def test_a_range_lists_each_venue_once_by_its_first_free_day(sd03: Call) -> None:
    """Mon 20 to Fri 24 Jul: QuickClips and Sharp & Co are free Monday, Newstead only Friday."""
    found = await sd03(
        "search_providers",
        category="Barbershops",
        date_from="2026-07-20",
        date_to="2026-07-24",
    )
    names = _names(found)
    assert sorted(names[:2]) == ["QuickClips Express", "Sharp and Co. Barbers"]
    assert names[2:] == ["Newstead Barber Lounge"]


async def test_the_plain_stub_honours_the_window_too() -> None:
    """Outside the v3 world: Sharp & Co is booked out for three days, so tomorrow it is left out
    and three days on it is in."""
    backend = StubBackend(now=datetime(2026, 7, 13, 0, 0, tzinfo=UTC))  # Mon 10:00 Brisbane
    principal = run_module.stub_environment().principal
    tomorrow = date(2026, 7, 14)

    found = await backend.search_providers(
        principal,
        "",
        None,
        area="Brisbane",
        window=SearchWindow(day=tomorrow, from_time=time(9), to_time=time(17)),
    )
    names = [p.name for p in found]
    assert "QuickClips Express" in names
    assert not any("Sharp" in name for name in names)
    unfiltered = await backend.search_providers(principal, "", None, area="Brisbane")
    assert any("Sharp" in p.name for p in unfiltered)


# --------------------------------------------------------------------- "CBD" and "Soho"


async def test_cbd_resolves_to_brisbane_cbd_for_a_brisbane_caller(lt05: Call) -> None:
    """R5's LT-05: ``find_openings(area="CBD")`` was "couldn't find a place called 'CBD'". The
    case's placeholder Eagle Lane Barbers is in the Brisbane CBD."""
    for said in ("CBD", "the CBD", "cbd"):
        found = await lt05("search_providers", category="Barbershops", area=said)
        assert _names(found) == ["Eagle Lane Barbers"], said


def test_a_district_word_is_read_in_the_callers_city() -> None:
    backend = fixture_v3.GoldenV3Backend()
    assert backend._resolve_area("CBD", BRISBANE) == "brisbane cbd"
    assert backend._resolve_area("CBD") == "brisbane cbd", "the only CBD the world has"

    backend._AREAS = {**backend._AREAS, "sydney cbd": "Australia/Sydney"}
    assert backend._resolve_area("CBD", BRISBANE) == "brisbane cbd"
    assert backend._resolve_area("CBD", SYDNEY) == "sydney cbd"
    with pytest.raises(PlaceAmbiguous):
        backend._resolve_area("CBD")
    with pytest.raises(PlaceNotRecognized):
        backend._resolve_area("Docklands", BRISBANE)


async def test_soho_finds_mayfair_cuts(lt03: Call) -> None:
    """R5's LT-03: ``area="Soho"`` was not found, though Mayfair Cuts is in "Soho, London"."""
    found = await lt03("search_providers", category="Barbershops", area="Soho")
    assert _names(found) == ["Mayfair Cuts"]


# --------------------------------------------------------------------------- ME-07's roster


async def test_me07_refuses_marcus_by_name_and_says_who_works_there(me07: Call) -> None:
    found = await me07("search_providers", query="Sharp")
    (sharp,) = found["providers"] if isinstance(found, dict) else found
    refused = await me07(
        "get_availability",
        business_id=sharp["business_id"],
        service="Men's Haircut",
        staff_name="Marcus",
        date_from="2026-07-20",
        date_to="2026-07-24",
    )
    assert isinstance(refused, str), refused
    assert "nobody called 'Marcus'" in refused and "Jade" in refused

    anyone = await me07(
        "get_availability",
        business_id=sharp["business_id"],
        service="Men's Haircut",
        date_from="2026-07-20",
        date_to="2026-07-24",
    )
    starts = [slot["start_at"][:16] for day in anyone["days"] for slot in day["slots"]]
    assert starts == ["2026-07-20T10:00", "2026-07-20T14:00", "2026-07-24T12:30"], "Jade's"


async def test_me07_refuses_a_hold_with_marcus() -> None:
    backend = fixture_v3.backend_for("v3", "ME-07")
    assert isinstance(backend, fixture_v3.GoldenV3Backend)
    principal = run_module.stub_environment().principal
    with pytest.raises(BackendError, match="nobody called 'Marcus'"):
        await backend.create_hold(
            principal,
            HoldAction.CREATE,
            business_id="biz_salon_1",
            service="Men's Haircut",
            staff_name="Marcus",
            start_at=datetime.fromisoformat("2026-07-20T10:00:00+10:00"),
        )
    held = await backend.create_hold(
        principal,
        HoldAction.CREATE,
        business_id="biz_salon_1",
        service="Men's Haircut",
        staff_name="Jade",
        start_at=datetime.fromisoformat("2026-07-20T10:00:00+10:00"),
    )
    assert held.staff_name == "Jade"


async def test_without_the_seed_marcus_still_works_at_sharp_and_co() -> None:
    backend = fixture_v3.GoldenV3Backend()
    principal = run_module.stub_environment().principal
    slots = await backend.get_availability(
        principal,
        "biz_salon_1",
        "Men's Haircut",
        "Marcus",
        datetime.fromisoformat("2026-07-20T00:00:00+10:00"),
        datetime.fromisoformat("2026-07-20T00:00:00+10:00"),
    )
    assert slots and {s.staff_name for s in slots} == {"Marcus"}
    with pytest.raises(BackendError, match="It can be done by: Marcus, Jade"):
        await backend.get_availability(
            principal,
            "biz_salon_1",
            "Men's Haircut",
            "Devon",
            datetime.fromisoformat("2026-07-20T00:00:00+10:00"),
            datetime.fromisoformat("2026-07-20T00:00:00+10:00"),
        )


def test_the_roster_seed_is_sourced_from_the_case_not_a_placeholder() -> None:
    seed = seeds.load_seed("v3", "ME-07")
    assert seed is not None
    case = golden.load_cases("v3")["ME-07"]
    assert seeds.problems(seed, case) == []
    (staff,) = seed["staff"]
    assert staff["roster"] == ["Jade"] and not seeds.is_placeholder(staff)
    assert "Marcus has since left Sharp & Co" in case["fixture"]
