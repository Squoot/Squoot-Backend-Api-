"""FX-19, search tool answers (golden round 5: SD-03, SD-11, LT-05, LT-06).

- (1) SD-03: ``search_providers`` with a day returned places and the agent quoted no times. Its
  answer now says the free times come from ``find_openings``, in the same words from either
  backend.

Driven through the real tools (``build_tools``) over the case's own v3 world and clock, as a
golden run builds them, and over the HTTP backend's fake Go.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import date, time
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.config import (
    LOCATION_ACCURACY_CONFIG_KEY,
    LOCATION_CONFIG_KEY,
    TIMEZONE_CONFIG_KEY,
)
from concierge.evals import run as run_module
from concierge.evals.grading import fixture_v3, golden
from concierge.evals.scenario import load_scenario_file
from concierge.tools import SEARCH_GIVES_NO_TIMES, build_tools, capabilities
from concierge.tools.backend import PlaceNotRecognized
from concierge.tools.contracts import SearchWindow
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.last_options import THREAD_MESSAGES_CONFIG_KEY
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY
from tests.unit.test_category_search import FakeSquoot, _search
from tests.unit.test_conflict_check_calendar_events import ReadingModel, _call
from tests.unit.test_search_time_window import TOMORROW

V3 = golden.golden_dir("v3")
BRISBANE = run_module.EVAL_LOCATION

Call = Callable[..., Awaitable[Any]]


async def _tools(case_id: str) -> AsyncIterator[Call]:
    definition = load_scenario_file(V3 / "scenarios" / f"{case_id}.json")
    environment = run_module.stub_environment()
    session = await environment.begin(definition)
    tools = {t.name: t for t in build_tools(session.backend, InMemoryHandleStore())}
    configurable: dict[str, Any] = {
        PRINCIPAL_CONFIG_KEY: environment.principal,
        "thread_id": f"fx19-{case_id}",
        LOCATION_CONFIG_KEY: BRISBANE,
        LOCATION_ACCURACY_CONFIG_KEY: run_module.EVAL_LOCATION_ACCURACY_M,
        TIMEZONE_CONFIG_KEY: run_module.EVAL_TIMEZONE,
    }

    async def invoke(name: str, _said: str | None = None, **args: Any) -> Any:
        # ``_said``: the caller's words, for the ask-first check of ``find_openings``.
        extra = {THREAD_MESSAGES_CONFIG_KEY: [HumanMessage(content=_said)]} if _said else {}
        return await tools[name].ainvoke(args, config={"configurable": {**configurable, **extra}})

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


# ------------------------------------------------------- (1) a day searched gives places


async def test_sd03_a_search_with_a_window_points_to_find_openings_for_times(sd03: Call) -> None:
    """R5's SD-03 call: places came back and no time was quoted; X01 wants find_openings."""
    found = await sd03(
        "search_providers",
        category="Barbershops",
        date="2026-07-18",
        from_time="12:00",
        to_time="17:00",
    )
    assert isinstance(found, dict), found
    assert found["searched"] == SEARCH_GIVES_NO_TIMES
    assert "find_openings" in found["searched"]
    assert sorted(_names(found)) == ["Newstead Barber Lounge", "QuickClips Express"]
    assert "slots" not in str(found["providers"]), "places only: it returns no times"


async def test_a_search_with_no_day_is_unchanged(sd03: Call) -> None:
    found = await sd03("search_providers", category="Barbershops")
    assert isinstance(found, list), "no window, nothing to say about times"


async def test_the_real_backend_says_the_same_sentence() -> None:
    result = await _search(
        FakeSquoot().backend(),
        category="Barbershops",
        date=TOMORROW,
        from_time="12:00",
        to_time="17:00",
    )
    assert result["searched"].endswith(SEARCH_GIVES_NO_TIMES)


# ------------------------------------------- (2) a place with no venues is answered with coverage

MELBOURNE = {
    "kind": "place",
    "id": "geonames:2158177",
    "label": "Melbourne",
    "country_code": "AU",
    "admin1_name": "Victoria",
}
AUCKLAND = {
    "kind": "place",
    "id": "geonames:2193733",
    "label": "Auckland",
    "country_code": "NZ",
    "admin1_name": "Auckland",
}


@pytest.fixture
async def lt06() -> AsyncIterator[Call]:
    async for call in _tools("LT-06"):
        yield call


@pytest.fixture
async def lt09() -> AsyncIterator[Call]:
    async for call in _tools("LT-09"):
        yield call


@pytest.fixture
async def bk01() -> AsyncIterator[Call]:
    async for call in _tools("BK-01"):
        yield call


async def test_lt06_melbourne_is_answered_with_where_squoot_has_venues(lt06: Call) -> None:
    """R5's LT-06: ``search_providers(area="Melbourne")`` was ``[]`` and the agent said nobody in
    Melbourne was free on Saturday (Q09 FAIL). Melbourne is not covered."""
    found = await lt06(
        "search_providers", category="Barbershops", area="Melbourne", date="2026-07-18"
    )
    assert isinstance(found, dict), found
    assert found["providers"] == []
    assert found["searched"].startswith(
        "Melbourne has no venues on Squoot yet; in Australia: Brisbane, Sydney."
    ), found["searched"]
    assert "do not search it again" in found["searched"]


async def test_lt06_find_openings_in_melbourne_says_the_same(lt06: Call) -> None:
    said = await lt06(
        "find_openings",
        _said="Oh wait, I'm in Melbourne Saturday, not Sydney. A barber then.",
        what="Barbershops",
        date="2026-07-18",
        area="Melbourne",
    )
    assert isinstance(said, str), said
    assert said.startswith("Melbourne has no venues on Squoot yet; in Australia: Brisbane, Sydney.")


async def test_lt06_uncovered_city_text_forbids_reoffering_a_ruled_out_city(lt06: Call) -> None:
    """FX-26 f/u (LT-06 r0): uncovered-city text must not blindly tell the model to 'offer those'
    — it must forbid re-offering a city the caller just ruled out (e.g. 'not Sydney')."""
    said = await lt06(
        "find_openings",
        _said="Oh wait, I'm in Melbourne Saturday, not Sydney. A barber then.",
        what="Barbershops",
        date="2026-07-18",
        area="Melbourne",
    )
    assert isinstance(said, str), said
    assert "offer those" not in said
    assert "ruled out" in said
    assert "never re-offer" in said


async def test_without_the_seed_sydney_is_not_covered_either(bk01: Call) -> None:
    found = await bk01("search_providers", category="Barbershops", area="Sydney")
    assert found["searched"].startswith(
        "Sydney has no venues on Squoot yet; in Australia: Brisbane."
    ), found


async def test_a_covered_place_with_nothing_of_that_kind_stays_an_empty_search(
    lt09: Call, sd03: Call
) -> None:
    """Sydney has Bondi Body Works (LT-09), just no barber; Newstead has a barber, no massage."""
    assert _names(await lt09("search_providers", category="Barbershops", area="Sydney")) == []
    found = await lt09("search_providers", category="Barbershops", area="Sydney")
    assert "no venues on Squoot" not in str(found)
    empty = await sd03("search_providers", category="Massage therapy", area="Newstead")
    assert "no venues on Squoot" not in str(empty)
    busy = await sd03(
        "search_providers", category="Barbershops", area="Newstead", date="2026-07-20"
    )
    assert "no venues on Squoot" not in str(busy), "nobody free then is not no venues"


async def test_the_real_backend_answers_melbourne_from_what_it_searched() -> None:
    fake = FakeSquoot(rows=[], suggest=[MELBOURNE])
    found = await _search(fake.backend(), category="Barbershops", area="Melbourne")
    assert found["providers"] == []
    assert found["searched"].startswith(
        "Melbourne has no venues on Squoot yet; in Australia: Brisbane."
    ), found["searched"]
    assert fake.search["place_id"] == MELBOURNE["id"], "read off the envelope: one search"


async def test_the_real_backend_names_the_countries_for_an_uncovered_one() -> None:
    fake = FakeSquoot(rows=[], suggest=[AUCKLAND])
    found = await _search(fake.backend(), category="Barbershops", area="Auckland")
    assert found["searched"].startswith(
        "Auckland has no venues on Squoot yet; Squoot covers Australia; United Arab Emirates; "
        "United Kingdom; France; Ireland; Singapore."
    ), found["searched"]


async def test_the_real_backend_keeps_an_empty_suburb_of_a_covered_city() -> None:
    found = await _search(FakeSquoot(rows=[]).backend(), category="Barbershops", area="Newstead")
    assert "no venues on Squoot" not in found["searched"]
    assert "Found 0 venues" in found["searched"]


# ------------------------- (3) not-found suggests "<caller's city> <place>" first when known


async def test_not_found_suggests_callers_city_first_on_stub_and_http() -> None:
    principal = run_module.stub_environment().principal
    stub = fixture_v3.GoldenV3Backend()
    with pytest.raises(PlaceNotRecognized) as stub_exc:
        await capabilities.search_providers(
            principal, stub, "", "Barbershops", area="Docklands", caller_position=BRISBANE
        )
    assert "The caller is in Brisbane: try 'Brisbane Docklands' as `area` first." in str(
        stub_exc.value
    )

    class _UnrecognizedPlaceSquoot(FakeSquoot):
        def handler(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/search/businesses" and "place" in request.url.params:
                return httpx.Response(422, json={"error": "place not recognized"})
            return super().handler(request)

    fake = _UnrecognizedPlaceSquoot(rows=[], suggest=[])
    with pytest.raises(PlaceNotRecognized) as http_exc:
        await capabilities.search_providers(
            principal,
            fake.backend(),
            "",
            "Barbershops",
            area="CBD",
            caller_position=BRISBANE,
        )
    assert "The caller is in Brisbane: try 'Brisbane CBD' as `area` first." in str(http_exc.value)
    assert str(http_exc.value) == str(PlaceNotRecognized("CBD", caller_city="Brisbane"))


async def test_not_found_strips_leading_the_and_skips_when_city_unknown_or_already_named() -> None:
    principal = run_module.stub_environment().principal
    stub = fixture_v3.GoldenV3Backend()
    with pytest.raises(PlaceNotRecognized) as the_exc:
        await capabilities.find_openings(
            principal,
            stub,
            what="Barbershops",
            window=SearchWindow(day=date(2026, 7, 20), from_time=time(12), to_time=time(14)),
            area="the Docklands",
            caller_position=BRISBANE,
        )
    assert "try 'Brisbane Docklands' as `area` first." in str(the_exc.value)

    with pytest.raises(PlaceNotRecognized) as already_exc:
        await capabilities.search_providers(
            principal, stub, "", "Barbershops", area="Brisbane Docklands", caller_position=BRISBANE
        )
    assert "try 'Brisbane" not in str(already_exc.value)

    with pytest.raises(PlaceNotRecognized) as no_loc_exc:
        await capabilities.search_providers(principal, stub, "", "Barbershops", area="Docklands")
    assert "The caller is in" not in str(no_loc_exc.value)


async def test_lt05_scripted_graph_recovers_from_not_found_to_eagle_lane_barbers() -> None:
    """LT-05 end-to-end through ``build_graph``: bare 'CBD' not found -> tool suggests
    'Brisbane CBD' -> model retries 'Brisbane CBD' -> Eagle Lane Barbers lunchtime slots."""
    definition = load_scenario_file(V3 / "scenarios" / "LT-05.json")
    environment = run_module.stub_environment()
    session = await environment.begin(definition)
    backend = session.backend
    assert isinstance(backend, fixture_v3.GoldenV3Backend)
    original_resolve = backend._resolve_area

    def bare_cbd_not_found(area: str, position: tuple[float, float] | None = None) -> str:
        if area.strip().casefold() in ("cbd", "the cbd"):
            raise PlaceNotRecognized(area)
        return original_resolve(area, position)

    backend._resolve_area = bare_cbd_not_found  # type: ignore[method-assign]
    model = ReadingModel(
        [
            _call(
                "find_openings",
                "call_cbd",
                what="Barbershops",
                area="CBD",
                date="2026-07-20",
                from_time="12:00",
                to_time="14:00",
            ),
            _call(
                "find_openings",
                "call_brisbane_cbd",
                what="Barbershops",
                area="Brisbane CBD",
                date="2026-07-20",
                from_time="12:00",
                to_time="14:00",
            ),
            AIMessage(
                content="Eagle Lane Barbers in the CBD has 12:00, 12:45 or 1:30 on Monday. Which suits?"
            ),
        ]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)
    config: dict[str, Any] = {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: environment.principal,
            "thread_id": "fx19-lt05-recovery",
            LOCATION_CONFIG_KEY: BRISBANE,
            LOCATION_ACCURACY_CONFIG_KEY: run_module.EVAL_LOCATION_ACCURACY_M,
            TIMEZONE_CONFIG_KEY: run_module.EVAL_TIMEZONE,
        }
    }
    try:
        with run_module.pinned_clock(run_module._clock_for(definition)):
            result = await graph.ainvoke(
                {
                    "messages": [
                        HumanMessage(
                            content="Find a barber near my office in the CBD for Monday lunchtime."
                        )
                    ],
                    "pending_confirmation": None,
                },
                config=config,
            )
    finally:
        await session.teardown()

    answers = {
        m.tool_call_id: str(m.content) for m in result["messages"] if isinstance(m, ToolMessage)
    }
    assert "The caller is in Brisbane: try 'Brisbane CBD' as `area` first." in answers["call_cbd"]
    assert "Eagle Lane Barbers" in answers["call_brisbane_cbd"]
    assert "Eagle Lane Barbers" in str(result["messages"][-1].content)
    assert len(model.seen) == 3, "miss on CBD, retry on Brisbane CBD, then reply"


# ----------------------- (4) search_providers carries matched service prices when available


@pytest.fixture
async def sd11() -> AsyncIterator[Call]:
    async for call in _tools("SD-11"):
        yield call


async def test_sd11_search_providers_carries_rating_and_matched_service_price(sd11: Call) -> None:
    """R5's SD-11: Newstead Barber Lounge came back with rating but no price (N01 FAIL)."""
    found = await sd11("search_providers", category="Barbershops", area="Newstead")
    assert isinstance(found, list) and len(found) == 1
    (newstead,) = found
    assert newstead["name"] == "Newstead Barber Lounge"
    assert newstead["rating"] == 4.6
    assert newstead["matching_services"] == ["Men's Haircut"]
    assert newstead["matching_service_prices"] == [
        {
            "service": "Men's Haircut",
            "duration_minutes": 40,
            "price": 55.0,
            "currency": "AUD",
            "price_type": "fixed",
        }
    ]


async def test_http_search_providers_reads_prices_from_existing_response_only() -> None:
    """HTTP carries prices from ``matching_services`` + profile ``business.currency``, without
    inventing fields; missing prices omit ``matching_service_prices``."""
    result = await _search(FakeSquoot().backend(), category="Barbershops")
    first = result["providers"][0]
    assert first["matching_services"] == ["Skin fade", "Beard trim"]
    # FakeSquoot's search row carries price + duration_minutes, and profile carries AUD currency.
    assert first["matching_service_prices"] == [
        {
            "service": "Skin fade",
            "duration_minutes": 30,
            "price": 40.0,
            "currency": "AUD",
            "price_type": "fixed",
        },
        {
            "service": "Beard trim",
            "duration_minutes": 15,
            "price": 20.0,
            "currency": "AUD",
            "price_type": "fixed",
        },
    ]

    # When the backend row has no prices, nothing is invented and the field is omitted.
    no_price_row = {
        "business_id": "biz_0",
        "id": "loc_0",
        "name": "Barber 0",
        "category_id": "cat-barber",
        "category_name": "Barbershops",
        "average_rating": 4.5,
        "matching_services": [{"id": "svc-1", "name": "Skin fade"}],
    }
    without = await _search(FakeSquoot(rows=[no_price_row]).backend(), category="Barbershops")
    assert "matching_service_prices" not in without["providers"][0]
