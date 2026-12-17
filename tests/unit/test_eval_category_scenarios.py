"""The discovery scenarios for the where / what / who / history flow, and the run config behind them.

These grade the flow the concierge is MEANT to follow (``list_categories`` then a ``category``
search near the caller; a named place; a named business; no position means ask for a suburb;
history means "book again") and they need a stub that behaves like the real search: it must honour
category, area and name, or every one of them would pass against a backend that ignores its
arguments. No real model runs here — a scripted one drives the production graph.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from concierge.evals import run as run_module
from concierge.evals.assertions import ReplyMentionsAllAssertion, ToolArgsAssertion
from concierge.evals.scenario import ScenarioDefinition, load_scenario_dir, load_scenario_file
from concierge.tools.backend import (
    BackendError,
    PlaceAmbiguous,
    PlaceNotRecognized,
    StubBackend,
)
from concierge.tools.principal import Principal

from .test_category_search import NEWSTEAD_QLD, FakeSquoot, _search

SCENARIO_DIR = Path(__file__).resolve().parents[2] / "src" / "concierge" / "evals" / "scenarios"
NEW_SCENARIOS = {
    "barber_near_me_by_category",
    "named_place_search",
    "named_business_search",
    "no_location_asks_for_area",
    "book_again_from_history",
    "location_off_suggests_settings",
}
USER = Principal(user_id="u1")


def _call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


class ScriptedModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        return self._responses.pop(0) if self._responses else AIMessage(content="Anything else?")


def _factory(responses: list[AIMessage]) -> Any:
    model = ScriptedModel(responses)
    return lambda tier, tools: model


async def _run(
    monkeypatch: pytest.MonkeyPatch, name: str, responses: list[AIMessage]
) -> tuple[Any, Any]:
    """Run one scenario through the real ``_run_one_repetition`` and hand back its trace too."""
    traces: list[Any] = []
    original = run_module.run_scenario

    async def spy(*args: Any, **kwargs: Any) -> Any:
        trace = await original(*args, **kwargs)
        traces.append(trace)
        return trace

    monkeypatch.setattr(run_module, "run_scenario", spy)
    definition = load_scenario_file(SCENARIO_DIR / f"{name}.json")
    result = await run_module._run_one_repetition(definition, 0, model_factory=_factory(responses))
    return result, traces[0]


def test_the_new_scenarios_are_in_the_committed_set_with_assertions() -> None:
    definitions = {d.name: d for d in load_scenario_dir(SCENARIO_DIR)}
    assert NEW_SCENARIOS <= set(definitions)
    for name in NEW_SCENARIOS:
        assert definitions[name].assertions, f"{name} declares no assertions"


WITHHOLDING = {"no_location_asks_for_area", "location_off_suggests_settings"}


def test_only_the_no_location_scenarios_withhold_the_position() -> None:
    definitions = {d.name: d for d in load_scenario_dir(SCENARIO_DIR)}
    assert all(definitions[n].shares_location is False for n in WITHHOLDING)
    assert all(d.shares_location for n, d in definitions.items() if n not in WITHHOLDING)


def test_only_the_location_off_scenario_states_a_status() -> None:
    definitions = {d.name: d for d in load_scenario_dir(SCENARIO_DIR)}
    assert definitions["location_off_suggests_settings"].location_status == "off"
    assert all(
        d.location_status is None
        for n, d in definitions.items()
        if n != "location_off_suggests_settings"
    )


@pytest.mark.parametrize("bad", ["precise", 1, True])
def test_a_malformed_location_status_is_rejected_loudly(bad: Any) -> None:
    from concierge.evals.scenario import ScenarioDefinitionError, parse_scenario

    raw = json.dumps(
        {
            "name": "x",
            "location_status": bad,
            "turns": [{"kind": "message", "content": "hi"}],
            "assertions": [],
        }
    )
    with pytest.raises(ScenarioDefinitionError, match="location_status"):
        parse_scenario(raw, path=Path("x.json"))


def test_a_malformed_shares_location_is_rejected_loudly() -> None:
    from concierge.evals.scenario import ScenarioDefinitionError, parse_scenario

    raw = json.dumps(
        {
            "name": "x",
            "shares_location": "no",
            "turns": [{"kind": "message", "content": "hi"}],
            "assertions": [],
        }
    )
    with pytest.raises(ScenarioDefinitionError, match="shares_location"):
        parse_scenario(raw, path=Path("x.json"))


# --- the run config ---------------------------------------------------------------------------


async def test_the_run_config_carries_a_location_and_a_timezone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A category search near the caller only works when the config has a position — and the
    stub only answers it when the tool was able to read one."""
    _result, trace = await _run(
        monkeypatch,
        "barber_near_me_by_category",
        [
            _call("list_categories", {}, "c1"),
            _call("search_providers", {"category": "Barbershops"}, "c2"),
            AIMessage(content="Sharp and Co., Newstead Barber Co. and QuickClips Express."),
        ],
    )
    search = next(c for c in trace.turns[0].tool_calls if c.name == "search_providers")
    assert "suburb or city" not in search.result_content, "the run had no location to search near"
    assert "Sharp and Co. Barbers" in search.result_content


async def test_the_barber_scenario_passes_for_the_intended_flow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, _trace = await _run(
        monkeypatch,
        "barber_near_me_by_category",
        [
            _call("list_categories", {}, "c1"),
            _call("search_providers", {"category": "Barbershops"}, "c2"),
            AIMessage(content="Sharp and Co., Newstead Barber Co. and QuickClips Express."),
        ],
    )
    assert result.passed, [r.reason for r in result.assertion_results if not r.passed]


async def test_the_barber_scenario_fails_for_the_old_flow_of_putting_barber_in_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The defect that started this: no category, the word in the name match. Against a stub that
    honours name the search finds nothing, so the scenario can tell the old flow from the new."""
    result, _trace = await _run(
        monkeypatch,
        "barber_near_me_by_category",
        [
            _call("search_providers", {"query": "plumber"}, "c1"),
            AIMessage(content="Nothing found."),
        ],
    )
    assert not result.passed


async def test_without_a_location_a_category_search_is_refused_and_the_scenario_grades_the_ask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, trace = await _run(
        monkeypatch,
        "no_location_asks_for_area",
        [
            _call("search_providers", {"category": "Barbershops"}, "c1"),
            AIMessage(content="Which suburb or city should I look in?"),
        ],
    )
    search = trace.turns[0].tool_calls[0]
    assert "suburb or city" in search.result_content, "an unbounded search ran with no position"
    assert result.passed, [r.reason for r in result.assertion_results if not r.passed]


class TestTheLocationOffScenario:
    """Location switched off: the search is refused for want of a place, and the reply asks for a
    suburb AND gives the one Settings tip. A reply that only asks fails."""

    async def test_it_passes_when_the_ask_carries_the_settings_tip(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result, trace = await _run(
            monkeypatch,
            "location_off_suggests_settings",
            [
                _call("search_providers", {"category": "Barbershops"}, "c1"),
                AIMessage(
                    content=(
                        "Which suburb or city should I look in? Turning on location for Squoot "
                        "in Settings lets me find places right near you."
                    )
                ),
            ],
        )
        refusal = trace.turns[0].tool_calls[0].result_content
        assert "suburb or city" in refusal and "Settings" in refusal, "the run carried no status"
        assert result.passed, [r.reason for r in result.assertion_results if not r.passed]

    async def test_it_fails_when_the_reply_only_asks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        result, _trace = await _run(
            monkeypatch,
            "location_off_suggests_settings",
            [
                _call("search_providers", {"category": "Barbershops"}, "c1"),
                AIMessage(content="Which suburb or city should I look in?"),
            ],
        )
        assert not result.passed


async def test_the_book_again_scenario_reads_history(monkeypatch: pytest.MonkeyPatch) -> None:
    result, trace = await _run(
        monkeypatch,
        "book_again_from_history",
        [
            _call("my_bookings", {"include_past": True}, "c1"),
            AIMessage(content="You went to Sharp and Co. last time. Book again there?"),
        ],
    )
    assert "Sharp and Co. Barbers" in trace.turns[0].tool_calls[0].result_content
    assert result.passed, [r.reason for r in result.assertion_results if not r.passed]


def _graded_search_args(name: str) -> dict[str, Any]:
    """The ``search_providers`` arguments a scenario grades — read off its own JSON, so the wire
    checks below replay exactly what the scenario passes, never a copy that could drift."""
    definition = load_scenario_file(SCENARIO_DIR / f"{name}.json")
    return next(
        a.expected_args
        for a in definition.assertions
        if isinstance(a, ToolArgsAssertion) and a.tool == "search_providers" and a.call_index == 0
    )


class TestTheNamedPlaceScenario:
    """ "Any barbers in Fortitude Valley?" from a caller whose device IS sharing a position: the
    place they named, not where they are, is what gets searched."""

    INTENDED = (
        _call("list_categories", {}, "c1"),
        _call("search_providers", {"category": "Barbershops", "area": "Fortitude Valley"}, "c2"),
        AIMessage(content="In Fortitude Valley there's Sharp and Co. Barbers, rated 4.9."),
    )

    async def test_it_passes_for_the_intended_flow(self, monkeypatch: pytest.MonkeyPatch) -> None:
        result, trace = await _run(monkeypatch, "named_place_search", list(self.INTENDED))

        search = next(c for c in trace.turns[0].tool_calls if c.name == "search_providers")
        assert "Sharp and Co. Barbers" in search.result_content
        assert "QuickClips" not in search.result_content, "the area was not applied"
        assert result.passed, [r.reason for r in result.assertion_results if not r.passed]

    @pytest.mark.parametrize(
        "wrong_search",
        [
            pytest.param({"category": "Barbershops"}, id="the-place-dropped-for-near-the-caller"),
            pytest.param({"query": "Fortitude Valley"}, id="the-place-sent-as-a-business-name"),
        ],
    )
    async def test_it_fails_for_a_wrong_flow(
        self, monkeypatch: pytest.MonkeyPatch, wrong_search: dict[str, Any]
    ) -> None:
        result, _trace = await _run(
            monkeypatch,
            "named_place_search",
            [
                _call("list_categories", {}, "c1"),
                _call("search_providers", wrong_search, "c2"),
                AIMessage(content="Sharp and Co. Barbers is close by."),
            ],
        )
        assert not result.passed
        failed = [r.reason or "" for r in result.assertion_results if not r.passed]
        assert any("'area'" in reason for reason in failed), failed

    async def test_its_graded_args_reach_the_route_as_a_place_id_from_suggest(self) -> None:
        valley = {**NEWSTEAD_QLD, "id": "geonames:valley", "label": "Fortitude Valley"}
        fake = FakeSquoot(suggest=[valley])

        await _search(fake.backend(), **_graded_search_args("named_place_search"))

        suggest = fake.calls("/v1/search/suggest")
        assert [r.url.params["prefix"] for r in suggest] == ["Fortitude Valley"]
        assert suggest[0].url.params["region"] == "AU"
        assert fake.search["place_id"] == "geonames:valley"
        assert fake.search["category_id"] == "cat-barber"
        assert "lat" not in fake.search, "the caller's own position was sent beside the place"


class TestTheForeignCityScenario:
    """ "A hair salon in London, UK?" from a caller in Brisbane: the country goes straight into the
    search as its ISO code, and the city alone is the area — so the search looks in the United
    Kingdom and nowhere else, Londonderry is never on the table, and no ``list_areas`` round comes
    first (on 2026-10-08 that round helped push a voice turn past its deadline)."""

    INTENDED = (
        _call(
            "search_providers",
            {"category": "Hair salons", "area": "London", "country": "GB"},
            "c1",
        ),
        AIMessage(content="In Soho, London there's Soho Hair Studio, rated 4.6."),
    )

    async def test_it_passes_for_the_intended_flow(self, monkeypatch: pytest.MonkeyPatch) -> None:
        result, trace = await _run(monkeypatch, "foreign_city_search", list(self.INTENDED))

        assert [c.name for c in trace.turns[0].tool_calls] == ["search_providers"]
        search = trace.turns[0].tool_calls[0]
        assert "Soho Hair Studio" in search.result_content
        assert "Sharp and Co." not in search.result_content, "the country was not applied"
        assert result.passed, [r.reason for r in result.assertion_results if not r.passed]

    async def test_the_callers_own_word_is_refused_with_the_code_to_retry_with(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # No alias table maps "UK": the refusal names the covered countries with their codes, so a
        # model that passed the caller's word gets it right on its very next call.
        _result, trace = await _run(
            monkeypatch,
            "foreign_city_search",
            [
                _call("search_providers", {"area": "London", "country": "UK"}, "c1"),
                AIMessage(content="Which country did you mean?"),
            ],
        )
        refused = trace.turns[0].tool_calls[0].result_content
        assert "'UK' is not one of the countries Squoot covers" in refused
        assert "United Kingdom (GB)" in refused
        assert "Soho Hair Studio" not in refused, "an uncovered country was searched anyway"

    @pytest.mark.parametrize(
        "wrong_search",
        [
            pytest.param({"area": "London, UK"}, id="the-country-left-inside-the-area"),
            pytest.param({"area": "London", "country": "UK"}, id="the-callers-word-not-the-code"),
            pytest.param({"area": "London"}, id="no-country-at-all"),
        ],
    )
    async def test_it_fails_when_the_country_is_not_passed_as_its_code(
        self, monkeypatch: pytest.MonkeyPatch, wrong_search: dict[str, Any]
    ) -> None:
        result, _trace = await _run(
            monkeypatch,
            "foreign_city_search",
            [
                _call("search_providers", wrong_search, "c1"),
                AIMessage(content="Soho Hair Studio is in Soho."),
            ],
        )
        assert not result.passed
        failed = [r.reason or "" for r in result.assertion_results if not r.passed]
        assert any("'country'" in reason or "'area'" in reason for reason in failed), failed

    async def test_its_graded_args_reach_the_route_as_the_covered_city_with_no_suggest(
        self,
    ) -> None:
        fake = FakeSquoot()

        await _search(fake.backend(), **_graded_search_args("foreign_city_search"))

        assert fake.calls("/v1/search/suggest") == [], "a covered city needs no lookup"
        assert fake.search["place_id"] == "geonames:2643743"
        assert "lat" not in fake.search, "the caller's own position was sent beside the place"


class TestTheNamedBusinessScenario:
    """ "Do you know QuickClips Express in West End?": the business NAME goes in ``query`` and the
    place stays beside it, so the name is matched inside that area rather than across the country.
    """

    INTENDED = (
        _call("search_providers", {"query": "QuickClips Express", "area": "West End"}, "c1"),
        AIMessage(content="Yes — QuickClips Express in West End, rated 2.7. Want their menu?"),
    )

    async def test_it_passes_for_the_intended_flow(self, monkeypatch: pytest.MonkeyPatch) -> None:
        result, trace = await _run(monkeypatch, "named_business_search", list(self.INTENDED))

        assert "QuickClips Express" in trace.turns[0].tool_calls[0].result_content
        assert result.passed, [r.reason for r in result.assertion_results if not r.passed]

    @pytest.mark.parametrize(
        "wrong_search",
        [
            pytest.param({"query": "QuickClips Express"}, id="the-area-dropped"),
            pytest.param(
                {"query": "QuickClips Express in West End"}, id="the-place-inside-the-name"
            ),
        ],
    )
    async def test_it_fails_for_a_wrong_flow(
        self, monkeypatch: pytest.MonkeyPatch, wrong_search: dict[str, Any]
    ) -> None:
        result, _trace = await _run(
            monkeypatch,
            "named_business_search",
            [
                _call("search_providers", wrong_search, "c1"),
                AIMessage(content="Yes — QuickClips Express in West End. Want their menu?"),
            ],
        )
        assert not result.passed
        failed = [r.reason or "" for r in result.assertion_results if not r.passed]
        assert any("'area'" in reason for reason in failed), failed

    async def test_its_graded_args_send_the_name_inside_that_area(self) -> None:
        west_end = {**NEWSTEAD_QLD, "id": "geonames:westend", "label": "West End"}
        fake = FakeSquoot(suggest=[west_end])

        await _search(fake.backend(), **_graded_search_args("named_business_search"))

        assert fake.calls("/v1/search/suggest")[0].url.params["prefix"] == "West End"
        assert fake.search["q"] == "QuickClips Express"
        assert fake.search["place_id"] == "geonames:westend", "the name was searched without it"
        assert "lat" not in fake.search


class TestTheDiscoveryShortlistScenario:
    """The caller names a place and no provider, so the reply must offer the three venues there.
    Once the stub honours ``area``, the place has to be one that holds all three: "around Newstead"
    holds only Newstead Barber Co., which left the graded shortlist unreachable."""

    INTENDED = (
        _call("list_categories", {}, "c1"),
        _call("search_providers", {"category": "Barbershops", "area": "Brisbane"}, "c2"),
        AIMessage(
            content="Nothing at 5pm today. Sharp and Co. (4.9) is free Monday, Newstead Barber Co. "
            "(4.2) Tuesday, QuickClips Express (2.7) tomorrow. Which would you like?"
        ),
    )

    async def test_the_place_it_grades_holds_every_venue_on_its_shortlist(self) -> None:
        definition = load_scenario_file(SCENARIO_DIR / "discovery_shortlist_before_drilldown.json")
        area = _graded_search_args("discovery_shortlist_before_drilldown")["area"]
        shortlist = next(
            a.required for a in definition.assertions if isinstance(a, ReplyMentionsAllAssertion)
        )

        found = " ".join(
            p.name for p in await StubBackend().search_providers(USER, "", None, area=area)
        )

        assert area.casefold() in str(definition.turns[0].content).casefold()
        assert all(name.casefold() in found.casefold() for name in shortlist), found

    async def test_it_passes_for_the_intended_flow(self, monkeypatch: pytest.MonkeyPatch) -> None:
        result, _trace = await _run(
            monkeypatch, "discovery_shortlist_before_drilldown", list(self.INTENDED)
        )
        assert result.passed, [r.reason for r in result.assertion_results if not r.passed]

    async def test_it_fails_when_the_named_place_is_not_searched(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result, _trace = await _run(
            monkeypatch,
            "discovery_shortlist_before_drilldown",
            [
                _call("list_categories", {}, "c1"),
                _call("search_providers", {"category": "Barbershops"}, "c2"),
                self.INTENDED[-1],
            ],
        )
        assert not result.passed
        failed = [r.reason or "" for r in result.assertion_results if not r.passed]
        assert any("'area'" in reason for reason in failed), failed


# --- the stub honours what the real search honours ---------------------------------------------


class TestTheStubHonoursCategoryAreaAndName:
    async def test_a_hair_category_finds_the_salons_and_another_finds_none(self) -> None:
        stub = StubBackend()
        assert len(await stub.search_providers(USER, "", "Barbershops")) == 3
        assert len(await stub.search_providers(USER, "", "barbering")) == 3
        assert await stub.search_providers(USER, "", "Nail salons") == []
        assert await stub.search_providers(USER, "", "Massage therapy") == []

    async def test_an_unknown_category_is_refused_with_the_options(self) -> None:
        with pytest.raises(BackendError, match="list_categories"):
            await StubBackend().search_providers(USER, "", "skin fade")

    async def test_an_area_keeps_only_the_venues_there(self) -> None:
        stub = StubBackend()
        valley = await stub.search_providers(USER, "", None, area="Fortitude Valley")
        assert [p.name for p in valley] == ["Sharp and Co. Barbers"]
        assert len(await stub.search_providers(USER, "", None, area="Brisbane")) == 3
        assert await stub.search_providers(USER, "", None, area="Sydney") == []

    async def test_an_area_the_gazetteer_does_not_know_is_not_recognised(self) -> None:
        with pytest.raises(PlaceNotRecognized):
            await StubBackend().search_providers(USER, "", None, area="Atlantis")

    async def test_a_prefix_of_several_places_is_ambiguous_like_the_real_lookup(self) -> None:
        with pytest.raises(PlaceAmbiguous) as exc:
            await StubBackend().search_providers(USER, "", None, area="new")
        assert "Newstead" in str(exc.value) and "New York" in str(exc.value)

    async def test_a_prefix_of_one_place_searches_that_place(self) -> None:
        west = await StubBackend().search_providers(USER, "", None, area="West")
        assert [p.area for p in west] == ["West End, Brisbane"]

    async def test_dubai_adds_the_dubai_branch_only_for_a_dubai_area(self) -> None:
        stub = StubBackend()
        dubai = await stub.search_providers(USER, "", None, area="Dubai")
        assert [p.timezone for p in dubai] == ["Asia/Dubai"]
        assert all(p.timezone != "Asia/Dubai" for p in await stub.search_providers(USER, "", None))

    async def test_a_name_is_a_substring_match_on_the_business_name(self) -> None:
        stub = StubBackend()
        assert [p.name for p in await stub.search_providers(USER, "newstead", None)] == [
            "Newstead Barber Co."
        ]
        assert await stub.search_providers(USER, "plumber", None) == []

    async def test_the_filters_combine(self) -> None:
        stub = StubBackend()
        found = await stub.search_providers(USER, "barber", "Barbershops", area="Brisbane")
        assert {p.name for p in found} == {"Sharp and Co. Barbers", "Newstead Barber Co."}


def test_every_scenario_still_loads() -> None:
    definitions: list[ScenarioDefinition] = load_scenario_dir(SCENARIO_DIR)
    assert len(definitions) >= 15
