"""`search_providers` finds businesses by WHERE + WHAT + WHO, and never searches everywhere.

The defect that started this: the concierge could not find a barber on dev. The tool sent only
``q`` (a business-NAME match) and dropped its ``service`` argument, so "a barber near me" matched
no business called "barber" and came back empty. The route has real filters — ``category_id`` (a
parent rolls up over its children) and ``treatment_type_id`` — that nothing used.

Every test drives the REAL assembly: the real tool wrapper, the real ``HttpBackend``, a genuine
``httpx.AsyncClient`` — only the socket is replaced by ``httpx.MockTransport``. Assertions read the
query string httpx actually built.
"""

from __future__ import annotations

import re
from typing import Any

import httpx
import pytest

from concierge.config import LOCATION_ACCURACY_CONFIG_KEY, LOCATION_CONFIG_KEY
from concierge.location import InMemoryLastLocationStore, reset_last_location_store
from concierge.tools import build_tools
from concierge.tools.backend_http import HttpBackend, HttpxTransport
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

BASE_URL = "http://squoot-be.squoot.local:8080"
CALLER = Principal(user_id="u1", access_token="t")
POSITION = (-27.4689, 153.0254)

CATEGORIES = [
    {"id": "cat-personal", "slug": "personal", "name": "Personal"},
    {"id": "cat-barber", "parent_id": "cat-personal", "slug": "barbershops", "name": "Barbershops"},
    {"id": "cat-nail", "parent_id": "cat-personal", "slug": "nail-salons", "name": "Nail salons"},
]
TREATMENTS = [{"id": "tt-barbering", "slug": "barbering", "name": "Barbering"}]
NEWSTEAD_QLD = {
    "kind": "place",
    "id": "geonames:2155392",
    "label": "Newstead",
    "country_code": "AU",
    "admin1_name": "Queensland",
}
NEWSTEAD_TAS = {**NEWSTEAD_QLD, "id": "geonames:2155391", "admin1_name": "Tasmania"}
PLACE_ENVELOPE = {"id": "geonames:2155392", "name": "Newstead", "country_code": "AU"}

# `GET /v1/search/coverage`: the countries with bookable venues (key None), then each one's cities.
# A code that is not a key is unsupported (422, with the contract's own body). A city row may omit
# `admin1_name` when the place has none (Singapore).
COVERAGE: dict[str | None, list[dict[str, Any]]] = {
    None: [
        {"country_code": "AU", "name": "Australia", "venue_count": 40},
        {"country_code": "AE", "name": "United Arab Emirates", "venue_count": 3},
        {"country_code": "GB", "name": "United Kingdom", "venue_count": 12},
        {"country_code": "FR", "name": "France", "venue_count": 4},
        {"country_code": "IE", "name": "Ireland", "venue_count": 2},
        {"country_code": "SG", "name": "Singapore", "venue_count": 5},
    ],
    "SG": [{"place_id": "geonames:1880252", "name": "Singapore", "venue_count": 5}],
    "AU": [
        {
            "place_id": "geonames:2174003",
            "name": "Brisbane",
            "admin1_name": "Queensland",
            "venue_count": 40,
        }
    ],
    "AE": [
        {"place_id": "geonames:292223", "name": "Dubai", "admin1_name": "Dubai", "venue_count": 3}
    ],
    "GB": [
        {
            "place_id": "geonames:2643743",
            "name": "London",
            "admin1_name": "England",
            "venue_count": 12,
        }
    ],
    "FR": [
        {
            "place_id": "geonames:2988507",
            "name": "Paris",
            "admin1_name": "Île-de-France",
            "venue_count": 4,
        }
    ],
    "IE": [
        {
            "place_id": "geonames:2964574",
            "name": "Dublin",
            "admin1_name": "Leinster",
            "venue_count": 2,
        }
    ],
}


def _row(i: int, *, business: str | None = None) -> dict[str, Any]:
    return {
        "business_id": business or f"biz_{i}",
        "id": f"loc_{i}",
        "name": f"Barber {i}",
        "category_id": "cat-barber",
        "category_name": "Barbershops",
        "distance_km": round(0.4 * i, 2),
        "average_rating": 4.5,
        "matching_services": [
            {"id": "svc-1", "name": "Skin fade", "duration_minutes": 30, "price": 40},
            {"id": "svc-2", "name": "Beard trim", "duration_minutes": 15, "price": 20},
        ],
        "matching_services_count": 2,
    }


class FakeSquoot:
    def __init__(
        self,
        rows: list[dict[str, Any]] | None = None,
        *,
        suggest: list[dict[str, Any]] | None = None,
        country: str | None = "AU",
        broken_profiles: frozenset[str] = frozenset(),
        here: str = "Queensland",
        here_country: str = "AU",
        suggest_by_region: dict[str | None, list[dict[str, Any]]] | None = None,
        coverage: dict[str | None, list[dict[str, Any]]] | None = None,
    ) -> None:
        self.rows = rows if rows is not None else [_row(i) for i in range(8)]
        self.suggest_items = suggest if suggest is not None else [NEWSTEAD_QLD]
        self.country = country
        self.broken = broken_profiles
        # The state the caller's position lies in: what a point search reports as its nearest place.
        self.here = here
        self.here_country = here_country
        # Suggest answers per `region` (None = unscoped), when a test needs them to differ.
        self.suggest_by_region = suggest_by_region
        self.coverage = coverage if coverage is not None else COVERAGE
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == "/v1/categories":
            return httpx.Response(200, json=CATEGORIES)
        if path == "/v1/treatment-types":
            return httpx.Response(200, json=TREATMENTS)
        if path == "/v1/auth/me":
            return httpx.Response(200, json={"country_code": self.country} if self.country else {})
        if path == "/v1/search/suggest":
            if self.suggest_by_region is not None:
                items = self.suggest_by_region.get(request.url.params.get("region"), [])
                return httpx.Response(200, json={"items": items})
            return httpx.Response(200, json={"items": self.suggest_items})
        if path == "/v1/search/coverage":
            # Case-insensitive, and empty means no country — as the route reads it.
            code = (request.url.params.get("country") or "").upper() or None
            if code is None and None not in self.coverage:
                return httpx.Response(503, json={"error": "unavailable"})
            if code not in self.coverage:
                return httpx.Response(422, json={"error": "country must be a supported country"})
            return httpx.Response(200, json={"items": self.coverage[code]})
        if path == "/v1/search/businesses":
            return httpx.Response(
                200,
                json={
                    "items": self.rows,
                    "pgs": 1,
                    "cnt": len(self.rows),
                    "radius_km": 5,
                    "place": self._place_for(request.url.params),
                },
            )
        match = re.fullmatch(r"/v1/marketplace/businesses/([^/]+)/profile", path)
        if match:
            business_id = match.group(1)
            if business_id in self.broken:
                return httpx.Response(404, json={"error": "not found"})
            return httpx.Response(
                200,
                json={
                    "business": {"id": business_id, "currency": "AUD"},
                    "location": {
                        "id": business_id.replace("biz_", "loc_"),
                        "timezone": "Australia/Brisbane",
                        "city": "Brisbane",
                    },
                    "services": [],
                },
            )
        return httpx.Response(404, json={"error": "not found"})

    def _place_for(self, params: Any) -> dict[str, Any]:
        """The place the route reports it searched: the suggested place a ``place_id`` names, or
        for a point the nearest place it knows, in ``here``."""
        if "lat" in params:
            return {
                "id": "geonames:bne",
                "name": "Brisbane",
                "country_code": self.here_country,
                "admin1_name": self.here,
            }
        every = [*self.suggest_items, *sum((self.suggest_by_region or {}).values(), [])]
        for item in every:
            if item.get("id") == params.get("place_id"):
                return {
                    "id": item["id"],
                    "name": item["label"],
                    "country_code": item["country_code"],
                    "admin1_name": item["admin1_name"],
                }
        for code, cities in self.coverage.items():
            for city in cities if code is not None else []:
                if city["place_id"] == params.get("place_id"):
                    return {
                        "id": city["place_id"],
                        "name": city["name"],
                        "country_code": code,
                        "admin1_name": city.get("admin1_name"),
                    }
        return PLACE_ENVELOPE

    def backend(self, **kwargs: Any) -> HttpBackend:
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
        return HttpBackend(
            base_url=BASE_URL, transport=HttpxTransport(session_factory=lambda: client), **kwargs
        )

    def calls(self, path: str) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path == path]

    @property
    def search(self) -> dict[str, str]:
        sent = [r for r in self.calls("/v1/search/businesses") if r not in self.probes]
        assert len(sent) == 1, f"expected one search request, saw {len(sent)}"
        return dict(sent[0].url.params)

    @property
    def probes(self) -> list[httpx.Request]:
        """Point searches asking only which place a position lies in (one row, no filter)."""
        return [
            r for r in self.calls("/v1/search/businesses") if r.url.params.get("page_size") == "1"
        ]

    def profile_calls(self) -> int:
        return len([r for r in self.requests if r.url.path.endswith("/profile")])


def _config(
    location: tuple[float, float] | None = POSITION, accuracy_m: float | None = None
) -> dict[str, Any]:
    configurable: dict[str, Any] = {PRINCIPAL_CONFIG_KEY: CALLER, "thread_id": "cat-thread"}
    if location is not None:
        configurable[LOCATION_CONFIG_KEY] = location
    if accuracy_m is not None:
        configurable[LOCATION_ACCURACY_CONFIG_KEY] = accuracy_m
    return {"configurable": configurable}


async def _search(backend: Any, config: dict[str, Any] | None = None, **args: Any) -> Any:
    tools = {t.name: t for t in build_tools(backend, handle_store=InMemoryHandleStore())}
    return await tools["search_providers"].ainvoke(args, config=config or _config())


class TestWhatIsACategoryNameResolvedToTheRoutesFilter:
    async def test_a_business_category_name_becomes_category_id(self) -> None:
        fake = FakeSquoot()
        await _search(fake.backend(), category="barbershops")
        assert fake.search["category_id"] == "cat-barber"
        assert "treatment_type_id" not in fake.search
        assert "q" not in fake.search, "a category must never be sent as a business-name match"

    async def test_a_parent_category_rolls_up_by_its_own_id(self) -> None:
        fake = FakeSquoot()
        await _search(fake.backend(), category="Personal")
        assert fake.search["category_id"] == "cat-personal"

    async def test_a_treatment_name_becomes_treatment_type_id(self) -> None:
        fake = FakeSquoot()
        await _search(fake.backend(), category="  BARBERING ")
        assert fake.search["treatment_type_id"] == "tt-barbering"
        assert "category_id" not in fake.search

    async def test_an_unknown_name_is_refused_with_the_options_and_nothing_is_searched(
        self,
    ) -> None:
        fake = FakeSquoot()
        result = await _search(fake.backend(), category="skin fade")

        assert isinstance(result, str)
        assert "list_categories" in result
        assert "Barbershops" in result and "Barbering" in result
        assert "cat-barber" not in result, "an identifier reached the model"
        assert fake.calls("/v1/search/businesses") == []

    async def test_the_result_says_what_category_was_searched(self) -> None:
        result = await _search(FakeSquoot().backend(), category="Barbershops")
        assert "in the category 'Barbershops'" in result["searched"]


class TestAnEmptyTreatmentSearchPointsAtTheBusinessType:
    """Real services often carry no treatment type, so "Haircut" can find nothing while barbers sit
    a street away. An empty TREATMENT search must not read as "nobody does that here": it says no
    venue LISTS that treatment and sends the model back to search by business type."""

    async def test_it_says_no_venue_lists_it_and_to_search_by_business_type(self) -> None:
        fake = FakeSquoot(rows=[])
        result = await _search(fake.backend(), category="Barbering")

        searched = result["searched"]
        assert "lists the treatment 'Barbering'" in searched
        assert "list_categories" in searched and "business type" in searched
        assert "offer to look wider" not in searched, "it still told the model to give up"

    async def test_an_empty_business_category_search_is_still_an_ordinary_empty_answer(
        self,
    ) -> None:
        result = await _search(FakeSquoot(rows=[]).backend(), category="Barbershops")
        assert "offer to look wider" in result["searched"]
        assert "lists the treatment" not in result["searched"]

    async def test_the_stub_gives_the_same_pointer(self) -> None:
        from concierge.tools.backend import StubBackend

        result = await _search(StubBackend(), category="Hair coloring")

        assert isinstance(result, dict) and result["providers"] == []
        assert "lists the treatment 'Hair coloring'" in result["searched"]
        assert "list_categories" in result["searched"]


class TestAnEmptyNameSearchSaysTheNameMayBeWrittenDifferently:
    """The route matches a business name letter for letter, as a substring: "Sharp & Co Barbers"
    finds nothing when the venue is listed as "Sharp and Co. Barbers". A caller says a name however
    they say it, so an empty NAME search must not read as "no such business": it says the name may
    be written differently and sends the model back with the name's most distinctive word."""

    async def test_it_says_to_try_the_most_distinctive_word(self) -> None:
        result = await _search(FakeSquoot(rows=[]).backend(), query="Sharp & Co Barbers")

        searched = result["searched"]
        assert "'Sharp & Co Barbers'" in searched and "letter for letter" in searched
        assert "most distinctive word" in searched
        assert "offer to look wider" not in searched, "it told the model to give up on the name"

    async def test_it_says_so_inside_a_named_area_too(self) -> None:
        result = await _search(
            FakeSquoot(rows=[]).backend(), query="Sharp & Co Barbers", area="Newstead"
        )
        assert "most distinctive word" in result["searched"]

    async def test_a_one_word_name_has_no_shorter_form_to_try(self) -> None:
        result = await _search(FakeSquoot(rows=[]).backend(), query="Kwikcuts")
        assert "most distinctive word" not in result["searched"]
        assert "offer to look wider" in result["searched"]

    async def test_the_stub_gives_the_same_pointer_and_the_word_finds_it(self) -> None:
        from concierge.tools.backend import StubBackend

        stub = StubBackend()
        result = await _search(stub, query="Sharp & Co Barbers")

        assert isinstance(result, dict) and result["providers"] == []
        assert "most distinctive word" in result["searched"]
        found = await _search(stub, query="Sharp")
        assert [p["name"] for p in found] == ["Sharp and Co. Barbers"]


class TestWhoIsABusinessNameOnly:
    async def test_a_named_business_is_sent_as_q_beside_its_category_and_place(self) -> None:
        fake = FakeSquoot()
        await _search(
            fake.backend(), query="Sharp and Co.", category="Barbershops", area="Newstead"
        )
        assert fake.search["q"] == "Sharp and Co."
        assert fake.search["category_id"] == "cat-barber"
        assert fake.search["place_id"] == "geonames:2155392"

    async def test_a_name_only_search_with_no_origin_is_still_allowed(self) -> None:
        fake = FakeSquoot()
        result = await _search(fake.backend(), config=_config(None), query="Sharp and Co.")
        assert isinstance(result, dict)
        assert fake.search == {"page_size": "100", "q": "Sharp and Co."}


class TestACategorySearchNeverRunsEverywhere:
    async def test_no_area_no_live_location_no_last_known_asks_for_a_suburb(self) -> None:
        fake = FakeSquoot()
        result = await _search(fake.backend(), config=_config(None), category="Barbershops")

        assert isinstance(result, str)
        assert "suburb or city" in result
        assert fake.requests == [], "it searched anyway"

    async def test_no_name_no_area_and_no_position_is_the_same_refusal(self) -> None:
        fake = FakeSquoot()
        result = await _search(fake.backend(), config=_config(None))
        assert isinstance(result, str) and "suburb or city" in result
        assert fake.requests == [], "it searched every business in the country"

    async def test_a_named_business_with_its_category_and_no_origin_is_a_name_search(
        self,
    ) -> None:
        fake = FakeSquoot()
        result = await _search(
            fake.backend(), config=_config(None), query="Sharp and Co.", category="Barbershops"
        )
        assert isinstance(result, dict), "a named business is findable anywhere"
        assert fake.search == {
            "page_size": "100",
            "q": "Sharp and Co.",
            "category_id": "cat-barber",
        }

    async def test_near_caller_false_with_no_area_is_the_same_refusal(self) -> None:
        fake = FakeSquoot()
        result = await _search(fake.backend(), category="Barbershops", near_caller=False)
        assert isinstance(result, str) and "suburb or city" in result
        assert fake.calls("/v1/search/businesses") == []

    async def test_a_named_area_needs_no_device_location(self) -> None:
        fake = FakeSquoot()
        result = await _search(
            fake.backend(), config=_config(None), category="Barbershops", area="Newstead"
        )
        assert isinstance(result, dict)

    async def test_the_last_known_location_stands_in_and_the_say_back_says_so(self) -> None:
        store = InMemoryLastLocationStore()
        reset_last_location_store(store)
        await store.remember("u1", POSITION, 800.0)
        fake = FakeSquoot()

        result = await _search(fake.backend(), config=_config(None), category="Barbershops")

        assert fake.search["lat"] == str(POSITION[0])
        assert fake.search["lng"] == str(POSITION[1])
        assert "where the caller was last time" in result["searched"]
        assert str(POSITION[0]) not in result["searched"]


class TestAnAreaIsLookedUpNotGuessed:
    async def test_a_named_area_is_searched_by_place_id_from_suggest(self) -> None:
        fake = FakeSquoot()
        await _search(fake.backend(), area="Newstead", category="Barbershops")

        suggest = fake.calls("/v1/search/suggest")
        assert len(suggest) == 1
        assert suggest[0].url.params["prefix"] == "Newstead"
        assert fake.search["place_id"] == "geonames:2155392"
        assert "place" not in fake.search
        assert "lat" not in fake.search

    async def test_suggest_is_scoped_to_the_callers_country(self) -> None:
        fake = FakeSquoot(country="au")
        await _search(fake.backend(), area="Newstead", category="Barbershops")
        assert fake.calls("/v1/search/suggest")[0].url.params["region"] == "AU"

    async def test_an_unknown_country_leaves_the_lookup_unscoped(self) -> None:
        fake = FakeSquoot(country=None)
        await _search(fake.backend(), config=_config(None), area="Newstead", category="Barbershops")
        assert "region" not in fake.calls("/v1/search/suggest")[0].url.params

    async def test_the_exact_label_wins_over_a_higher_ranked_prefix_hit(self) -> None:
        heights = {**NEWSTEAD_QLD, "id": "geonames:1", "label": "Newstead Heights"}
        fake = FakeSquoot(suggest=[heights, NEWSTEAD_QLD])
        await _search(fake.backend(), area="newstead", category="Barbershops")
        assert fake.search["place_id"] == "geonames:2155392"

    async def test_several_places_and_none_exact_asks_which_and_searches_nothing(self) -> None:
        springwood = {**NEWSTEAD_QLD, "id": "geonames:11", "label": "Springwood"}
        spring_hill = {**NEWSTEAD_QLD, "id": "geonames:12", "label": "Spring Hill"}
        fake = FakeSquoot(suggest=[springwood, spring_hill])

        result = await _search(fake.backend(), area="Spring", category="Barbershops")

        assert isinstance(result, str)
        assert "Springwood, Queensland" in result and "Spring Hill, Queensland" in result
        assert "which" in result.lower()
        assert "geonames" not in result, "a place identifier reached the model"
        searched = [r for r in fake.calls("/v1/search/businesses") if r not in fake.probes]
        assert searched == [], "it guessed one and searched it"

    async def test_one_place_that_is_not_an_exact_match_is_still_searched(self) -> None:
        heights = {**NEWSTEAD_QLD, "id": "geonames:1", "label": "Newstead Heights"}
        fake = FakeSquoot(suggest=[heights])
        await _search(fake.backend(), area="Newstead", category="Barbershops")
        assert fake.search["place_id"] == "geonames:1"

    async def test_an_answer_with_its_state_picks_that_place(self) -> None:
        """The ambiguity refusal lists "Newstead, Tasmania"; the model passes that back as the
        area, and it must resolve — searching "Newstead" again would only ask again."""
        fake = FakeSquoot(suggest=[NEWSTEAD_QLD, NEWSTEAD_TAS])
        await _search(fake.backend(), area="Newstead, Tasmania", category="Barbershops")

        assert fake.calls("/v1/search/suggest")[0].url.params["prefix"] == "Newstead"
        assert fake.search["place_id"] == NEWSTEAD_TAS["id"]
        assert len(fake.probes) <= 1, "only the position's country is looked up, never a tie-break"

    async def test_a_suburb_given_with_its_city_picks_that_section(self) -> None:
        west_end_bne = {
            **NEWSTEAD_QLD,
            "id": "geonames:we-bne",
            "label": "West End",
            "settlement_name": "Brisbane",
        }
        west_end_tsv = {**west_end_bne, "id": "geonames:we-tsv", "settlement_name": "Townsville"}
        fake = FakeSquoot(suggest=[west_end_tsv, west_end_bne])

        await _search(fake.backend(), area="West End, Brisbane", category="Barbershops")

        assert fake.search["place_id"] == "geonames:we-bne"

    async def test_a_state_that_names_none_of_them_falls_back_to_the_place_text(self) -> None:
        fake = FakeSquoot(suggest=[NEWSTEAD_QLD, NEWSTEAD_TAS])
        await _search(fake.backend(), area="Newstead, Victoria", category="Barbershops")
        assert fake.search["place"] == "Newstead, Victoria"
        assert "place_id" not in fake.search

    async def test_venues_and_categories_in_suggest_are_not_places(self) -> None:
        not_places = [
            {"kind": "venue", "id": "v1", "label": "Newstead Barber Co."},
            {"kind": "category", "id": "c1", "label": "Newstead"},
        ]
        fake = FakeSquoot(suggest=not_places)
        await _search(fake.backend(), area="Newstead", category="Barbershops")
        assert fake.search["place"] == "Newstead"
        assert "place_id" not in fake.search

    async def test_no_place_from_suggest_falls_back_to_place_text(self) -> None:
        fake = FakeSquoot(suggest=[])
        await _search(fake.backend(), area="Newstead", category="Barbershops")
        assert fake.search["place"] == "Newstead"

    async def test_a_one_character_area_skips_suggest_and_falls_back(self) -> None:
        fake = FakeSquoot()
        await _search(fake.backend(), area="X", category="Barbershops")
        assert fake.calls("/v1/search/suggest") == []
        assert fake.search["place"] == "X"

    async def test_the_place_id_never_reaches_the_model(self) -> None:
        result = await _search(FakeSquoot().backend(), area="Newstead", category="Barbershops")
        assert "geonames" not in str(result)


class TestSameNamePlacesArePickedByWhereTheCallerIs:
    """Two places share the name the caller said — Newstead in Queensland and in Tasmania. The
    route reports places by state, not coordinates, so the one nearest the caller is the one in
    the state their position lies in: asked once, with a one-row point search."""

    async def test_a_live_position_picks_the_place_in_the_callers_state(self) -> None:
        fake = FakeSquoot(suggest=[NEWSTEAD_TAS, NEWSTEAD_QLD])
        result = await _search(fake.backend(), area="Newstead", category="Barbershops")

        assert fake.search["place_id"] == NEWSTEAD_QLD["id"], "the more populous namesake won"
        assert "lat" not in fake.search, "the position was sent as a second origin"
        [probe] = fake.probes
        assert (probe.url.params["lat"], probe.url.params["lng"]) == tuple(map(str, POSITION))
        assert "category_id" not in probe.url.params
        assert "Newstead, Queensland" in result["searched"], "the state was not said back"

    async def test_a_last_known_position_picks_it_too(self) -> None:
        store = InMemoryLastLocationStore()
        reset_last_location_store(store)
        await store.remember("u1", POSITION, None)
        fake = FakeSquoot(suggest=[NEWSTEAD_TAS, NEWSTEAD_QLD])

        await _search(fake.backend(), config=_config(None), area="Newstead", category="Barbershops")

        assert fake.search["place_id"] == NEWSTEAD_QLD["id"]

    async def test_no_position_asks_which_state_and_searches_nothing(self) -> None:
        fake = FakeSquoot(suggest=[NEWSTEAD_TAS, NEWSTEAD_QLD])
        result = await _search(
            fake.backend(), config=_config(None), area="Newstead", category="Barbershops"
        )

        assert isinstance(result, str)
        assert "Newstead, Tasmania" in result and "Newstead, Queensland" in result
        assert "geonames" not in result
        assert fake.calls("/v1/search/businesses") == []

    async def test_a_position_in_neither_state_asks_rather_than_guessing(self) -> None:
        fake = FakeSquoot(suggest=[NEWSTEAD_TAS, NEWSTEAD_QLD], here="Victoria")
        result = await _search(fake.backend(), area="Newstead", category="Barbershops")

        assert isinstance(result, str)
        assert "Newstead, Tasmania" in result and "Newstead, Queensland" in result
        assert fake.probes and len(fake.calls("/v1/search/businesses")) == 1

    async def test_one_exact_name_needs_no_position_at_all(self) -> None:
        fake = FakeSquoot(suggest=[NEWSTEAD_QLD])
        await _search(fake.backend(), config=_config(None), area="Newstead", category="Barbershops")
        assert fake.probes == []
        assert fake.search["place_id"] == NEWSTEAD_QLD["id"]


MARINA_AE = {
    "kind": "place",
    "id": "geonames:dxb-marina",
    "label": "Marina",
    "country_code": "AE",
    "admin1_name": "Dubai",
}
MARINA_US = {
    **MARINA_AE,
    "id": "geonames:us-marina",
    "country_code": "US",
    "admin1_name": "California",
}
MARINA_AU = {
    **MARINA_AE,
    "id": "geonames:au-marina",
    "country_code": "AU",
    "admin1_name": "Queensland",
}


class TestTheCountryComesFromWhereTheCallerIs:
    """A traveller — profile in Brisbane, phone in Dubai — says "the Marina". The place lookup is
    scoped to the country their POSITION lies in, then their profile's, then none at all."""

    BY_REGION = {"AE": [MARINA_AE], "AU": [MARINA_AU], None: [MARINA_AE, MARINA_US]}

    async def test_a_traveller_is_searched_in_the_country_they_are_in(self) -> None:
        fake = FakeSquoot(suggest_by_region=self.BY_REGION, here="Dubai", here_country="AE")
        await _search(fake.backend(), area="Marina", category="Barbershops")

        assert fake.calls("/v1/search/suggest")[0].url.params["region"] == "AE"
        assert fake.search["place_id"] == MARINA_AE["id"], "the profile's country won"

    async def test_a_last_known_position_sets_the_country_too(self) -> None:
        store = InMemoryLastLocationStore()
        reset_last_location_store(store)
        await store.remember("u1", (25.08, 55.14), None)
        fake = FakeSquoot(suggest_by_region=self.BY_REGION, here="Dubai", here_country="AE")

        await _search(fake.backend(), config=_config(None), area="Marina", category="Barbershops")

        assert fake.search["place_id"] == MARINA_AE["id"]

    async def test_with_no_position_the_profile_country_scopes_it(self) -> None:
        fake = FakeSquoot(suggest_by_region=self.BY_REGION)
        await _search(fake.backend(), config=_config(None), area="Marina", category="Barbershops")

        assert fake.calls("/v1/search/suggest")[0].url.params["region"] == "AU"
        assert fake.search["place_id"] == MARINA_AU["id"]
        assert fake.probes == [], "there was no position to look a country up from"

    async def test_unscoped_and_in_several_countries_asks_with_the_country(self) -> None:
        fake = FakeSquoot(suggest_by_region=self.BY_REGION, country=None)
        result = await _search(
            fake.backend(), config=_config(None), area="Marina", category="Barbershops"
        )

        assert isinstance(result, str)
        assert "Marina, Dubai, AE" in result and "Marina, California, US" in result
        assert fake.calls("/v1/search/businesses") == []

    async def test_the_answer_with_its_country_resolves(self) -> None:
        fake = FakeSquoot(suggest_by_region=self.BY_REGION, country=None)
        await _search(
            fake.backend(), config=_config(None), area="Marina, Dubai, AE", category="Barbershops"
        )

        assert fake.calls("/v1/search/suggest")[0].url.params["region"] == "AE"
        assert fake.search["place_id"] == MARINA_AE["id"]


class TestTheRadiusPolicy:
    async def test_near_the_caller_the_default_is_five_km(self) -> None:
        fake = FakeSquoot()
        await _search(fake.backend(), category="Barbershops")
        assert fake.search["radius_km"] == "5.0"

    async def test_a_coarse_fix_widens_the_default_to_its_accuracy(self) -> None:
        fake = FakeSquoot()
        await _search(fake.backend(), config=_config(accuracy_m=7500), category="Barbershops")
        assert fake.search["radius_km"] == "7.5"

    async def test_a_precise_fix_does_not_shrink_the_default(self) -> None:
        fake = FakeSquoot()
        await _search(fake.backend(), config=_config(accuracy_m=30), category="Barbershops")
        assert fake.search["radius_km"] == "5.0"

    async def test_a_stated_radius_wins_even_over_a_coarse_fix(self) -> None:
        fake = FakeSquoot()
        await _search(
            fake.backend(), config=_config(accuracy_m=7500), category="Barbershops", radius_km=2
        )
        assert fake.search["radius_km"] == "2.0"

    async def test_the_widened_default_is_still_held_to_the_backend_maximum(self) -> None:
        fake = FakeSquoot()
        await _search(fake.backend(), config=_config(accuracy_m=100_000), category="Barbershops")
        assert fake.search["radius_km"] == "100.0"

    async def test_a_named_area_sends_no_radius_unless_stated(self) -> None:
        fake = FakeSquoot()
        await _search(fake.backend(), area="Newstead", category="Barbershops")
        assert "radius_km" not in fake.search


class TestWhatTheResultCarries:
    async def test_the_category_name_and_matching_service_names_reach_the_model(self) -> None:
        result = await _search(FakeSquoot().backend(), category="Barbershops")
        first = result["providers"][0]
        assert first["category"] == "Barbershops"
        assert first["matching_services"] == ["Skin fade", "Beard trim"]

    async def test_no_service_id_or_category_id_crosses_the_boundary(self) -> None:
        result = await _search(FakeSquoot().backend(), category="Barbershops")
        blob = str(result)
        assert "svc-1" not in blob and "cat-barber" not in blob

    async def test_a_business_with_two_locations_is_listed_once_nearest_first(self) -> None:
        rows = [_row(0, business="biz_a"), _row(1, business="biz_a"), _row(2)]
        fake = FakeSquoot(rows=rows)
        result = await _search(fake.backend(), category="Barbershops")

        names = [p["name"] for p in result["providers"]]
        assert names == ["Barber 0", "Barber 2"], "the duplicate was kept, or the nearest was lost"
        assert fake.profile_calls() == 2, "the duplicate location was enriched"


class TestEnrichmentWalksDownTheList:
    async def test_a_broken_profile_is_skipped_and_the_next_row_takes_its_place(self) -> None:
        fake = FakeSquoot(broken_profiles=frozenset({"biz_0", "biz_1"}))
        result = await _search(fake.backend(), category="Barbershops")

        assert [p["name"] for p in result["providers"]] == [f"Barber {i}" for i in range(2, 7)]

    async def test_it_never_tries_more_than_ten_rows(self) -> None:
        fake = FakeSquoot(
            rows=[_row(i) for i in range(30)],
            broken_profiles=frozenset(f"biz_{i}" for i in range(30)),
        )
        with pytest.raises(Exception, match="could not be read"):
            await fake.backend().search_providers(CALLER, "", "Barbershops", near=POSITION)
        assert fake.profile_calls() == 10

    async def test_a_healthy_page_is_one_wave_of_five(self) -> None:
        fake = FakeSquoot(rows=[_row(i) for i in range(30)])
        result = await _search(fake.backend(), category="Barbershops")
        assert len(result["providers"]) == 5
        assert fake.profile_calls() == 5


def _place(place_id: str, label: str, country: str, state: str, **extra: Any) -> dict[str, Any]:
    return {
        "kind": "place",
        "id": place_id,
        "label": label,
        "country_code": country,
        "admin1_name": state,
        **extra,
    }


LONDONDERRY = _place("geonames:au-londonderry", "Londonderry", "AU", "New South Wales")
LONDON_LAKES = _place("geonames:au-london-lakes", "London Lakes", "AU", "Tasmania")
PARIS_CREEK = _place("geonames:au-paris-creek", "Paris Creek", "AU", "South Australia")
DUBLIN_SA = _place("geonames:au-dublin", "Dublin", "AU", "South Australia")
SOHO = _place("geonames:gb-soho", "Soho", "GB", "England", settlement_name="London")
LONDON_GB = "geonames:2643743"
PARIS_FR = "geonames:2988507"


def _regions(fake: FakeSquoot) -> list[str | None]:
    return [r.url.params.get("region") for r in fake.calls("/v1/search/suggest")]


class TestACityInAnotherCountryIsFoundWhereItHasVenues:
    """A caller in Brisbane asks for "a hair salon in London". The home-scoped lookup offers only
    Londonderry and London Lakes; the city they meant is one Squoot covers in the United Kingdom.
    With no country named, home comes first and an exact match there wins — and only when home
    has none are the cities with venues abroad consulted. Nothing ever asks the backend for a
    region that is not a covered ISO code."""

    BY_REGION: dict[str | None, list[dict[str, Any]]] = {
        "AU": [LONDONDERRY, LONDON_LAKES, PARIS_CREEK, DUBLIN_SA],
        "GB": [SOHO],
    }

    def _fake(
        self, by_region: dict[str | None, list[dict[str, Any]]] | None = None, **kwargs: Any
    ) -> FakeSquoot:
        regions = by_region if by_region is not None else self.BY_REGION
        return FakeSquoot(suggest_by_region=regions, **kwargs)

    async def test_london_with_no_country_is_the_covered_london_not_a_home_prefix(self) -> None:
        fake = self._fake(by_region={"AU": [LONDONDERRY, LONDON_LAKES]})
        result = await _search(fake.backend(), area="London", category="Barbershops")

        assert fake.search["place_id"] == LONDON_GB
        assert _regions(fake) == ["AU"], "home must be asked first, and only home"
        assert fake.calls("/v1/search/coverage"), "the coverage route was never consulted"
        assert "London, England" in result["searched"]
        assert "geonames" not in str(result), "a place identifier reached the model"

    async def test_paris_is_paris_france_not_the_lone_home_prefix(self) -> None:
        fake = self._fake(by_region={"AU": [PARIS_CREEK]})
        await _search(fake.backend(), area="Paris", category="Barbershops")
        assert fake.search["place_id"] == PARIS_FR, "the lone Paris Creek was accepted silently"

    async def test_an_exact_place_at_home_wins_over_a_covered_city_abroad(self) -> None:
        fake = self._fake(by_region={"AU": [DUBLIN_SA]})
        await _search(fake.backend(), area="Dublin", category="Barbershops")

        assert fake.search["place_id"] == DUBLIN_SA["id"], "Dublin, Ireland beat Dublin at home"
        assert fake.calls("/v1/search/coverage") == [], "coverage was read with an answer at home"

    async def test_a_city_named_with_its_region_is_found_abroad(self) -> None:
        fake = self._fake(by_region={"AU": [LONDONDERRY]})
        await _search(fake.backend(), area="London, England", category="Barbershops")
        assert fake.search["place_id"] == LONDON_GB

    async def test_a_name_covered_in_two_countries_asks_which_with_the_country(self) -> None:
        coverage = {
            **COVERAGE,
            None: [
                *COVERAGE[None],
                {"country_code": "US", "name": "United States", "venue_count": 9},
            ],
            "GB": [
                *COVERAGE["GB"],
                {
                    "place_id": "geonames:gb-newport",
                    "name": "Newport",
                    "admin1_name": "Wales",
                    "venue_count": 1,
                },
            ],
            "US": [
                {
                    "place_id": "geonames:us-newport",
                    "name": "Newport",
                    "admin1_name": "Rhode Island",
                    "venue_count": 2,
                }
            ],
        }
        fake = self._fake(by_region={"AU": []}, coverage=coverage)
        result = await _search(fake.backend(), area="Newport", category="Barbershops")

        assert isinstance(result, str)
        assert "Newport, Wales, GB" in result and "Newport, Rhode Island, US" in result
        assert "geonames" not in result
        assert fake.calls("/v1/search/businesses") == [fake.probes[0]], "it guessed one"

    async def test_the_option_given_back_resolves_in_that_country(self) -> None:
        newport_gb = _place("geonames:gb-newport", "Newport", "GB", "Wales")
        fake = self._fake(by_region={"AU": [], "GB": [newport_gb]})
        await _search(fake.backend(), area="Newport, Wales, GB", category="Barbershops")

        assert _regions(fake) == ["GB"], "the country in the option did not scope the lookup"
        assert fake.search["place_id"] == "geonames:gb-newport"

    async def test_a_country_word_that_is_not_a_code_is_never_sent_as_a_region(self) -> None:
        fake = self._fake(by_region={"AU": [LONDONDERRY, LONDON_LAKES]})
        await _search(fake.backend(), area="London, UK", category="Barbershops")

        assert "UK" not in _regions(fake)
        assert "place_id" not in fake.search, "a guessed place was searched"

    async def test_a_search_near_the_caller_never_reads_coverage(self) -> None:
        fake = self._fake()
        await _search(fake.backend(), category="Barbershops")
        assert fake.calls("/v1/search/coverage") == []
        assert fake.calls("/v1/search/suggest") == []

    async def test_a_covered_city_with_no_region_is_found_and_said_back_by_name(self) -> None:
        # The contract lets a city row omit `admin1_name` (a city-state has none).
        fake = self._fake(by_region={"AU": []})
        result = await _search(fake.backend(), area="Singapore", category="Barbershops")

        assert fake.search["place_id"] == "geonames:1880252"
        assert "Singapore" in result["searched"]
        assert "None" not in result["searched"], "a missing region was said back as a value"

    async def test_an_option_with_no_region_is_listed_as_name_and_country(self) -> None:
        coverage = {
            **COVERAGE,
            None: [
                *COVERAGE[None],
                {"country_code": "SC", "name": "Seychelles", "venue_count": 1},
                {"country_code": "CA", "name": "Canada", "venue_count": 4},
            ],
            "SC": [{"place_id": "geonames:sc-victoria", "name": "Victoria", "venue_count": 1}],
            "CA": [
                {
                    "place_id": "geonames:ca-victoria",
                    "name": "Victoria",
                    "admin1_name": "British Columbia",
                    "venue_count": 4,
                }
            ],
        }
        fake = self._fake(by_region={"AU": []}, coverage=coverage)
        result = await _search(fake.backend(), area="Victoria", category="Barbershops")

        assert isinstance(result, str)
        assert "Victoria, SC; Victoria, British Columbia, CA" in result
        assert "None" not in result

    async def test_a_country_the_route_refuses_is_skipped_and_the_rest_still_answer(self) -> None:
        coverage = {
            **COVERAGE,
            None: [*COVERAGE[None], {"country_code": "DE", "name": "Germany", "venue_count": 3}],
        }
        fake = self._fake(by_region={"AU": [LONDONDERRY]}, coverage=coverage)
        await _search(fake.backend(), area="London", category="Barbershops")

        assert "DE" in [r.url.params.get("country") for r in fake.calls("/v1/search/coverage")]
        assert fake.search["place_id"] == LONDON_GB


class TestACountryTheCallerNamedIsTheOnlyOneSearched:
    """The caller said the country ("London, UK", "Soho in the United Kingdom"). The model maps
    their word onto a row of ``list_areas`` and passes it as ``country``; the search then looks in
    that country alone — a covered city directly by its id, anything else through suggest scoped
    to that country's code — and never falls back to the caller's own country."""

    async def test_a_covered_city_is_searched_by_its_own_id_with_no_suggest(self) -> None:
        fake = FakeSquoot(suggest_by_region={"AU": [LONDONDERRY]})
        result = await _search(fake.backend(), country="GB", area="London", category="Barbershops")

        assert fake.search["place_id"] == LONDON_GB
        assert fake.calls("/v1/search/suggest") == [], "a covered city needs no lookup"
        assert [r.url.params.get("country") for r in fake.calls("/v1/search/coverage")] == [
            None,
            "GB",
        ]
        assert "geonames" not in str(result)

    async def test_the_country_is_matched_by_name_and_any_case(self) -> None:
        fake = FakeSquoot()
        await _search(fake.backend(), country="united kingdom", area="london")
        assert fake.search["place_id"] == LONDON_GB

    async def test_a_suburb_is_suggested_in_that_country_never_at_home(self) -> None:
        fake = FakeSquoot(suggest_by_region={"GB": [SOHO], "AU": [LONDONDERRY]})
        await _search(fake.backend(), country="United Kingdom", area="Soho", category="Barbershops")

        assert _regions(fake) == ["GB"]
        assert fake.search["place_id"] == SOHO["id"]

    async def test_a_place_not_found_there_says_so_and_searches_nothing(self) -> None:
        fake = FakeSquoot(suggest_by_region={"GB": [], "AU": [LONDONDERRY]})
        result = await _search(fake.backend(), country="GB", area="Narnia", category="Barbershops")

        assert isinstance(result, str)
        assert "couldn't find a place called 'Narnia' in United Kingdom" in result
        assert _regions(fake) == ["GB"], "it fell back to the caller's own country"
        assert fake.calls("/v1/search/businesses") == [], "it fell back to place="

    async def test_an_uncovered_country_is_refused_with_the_covered_ones(self) -> None:
        fake = FakeSquoot()
        result = await _search(
            fake.backend(), country="Japan", area="Tokyo", category="Barbershops"
        )

        assert isinstance(result, str)
        assert "'Japan' is not one of the countries Squoot covers" in result
        assert "United Kingdom (GB)" in result and "Australia (AU)" in result
        assert "Nothing was searched" in result
        assert fake.calls("/v1/search/businesses") == []
        assert fake.calls("/v1/search/suggest") == []

    async def test_a_word_that_is_not_a_code_or_name_is_refused_not_guessed(self) -> None:
        fake = FakeSquoot()
        result = await _search(fake.backend(), country="UK", area="London", category="Barbershops")

        assert isinstance(result, str) and "United Kingdom (GB)" in result
        assert fake.calls("/v1/search/businesses") == []
        assert "UK" not in _regions(fake)

    async def test_a_country_with_no_city_asks_which_city_and_sends_nothing(self) -> None:
        fake = FakeSquoot()
        result = await _search(fake.backend(), country="GB", category="Barbershops")

        assert isinstance(result, str)
        assert "needs a city" in result and "list_areas" in result
        assert fake.requests == [], "it searched near the caller, or the whole country"

    async def test_an_outage_reading_coverage_is_an_outage_not_a_guess(self) -> None:
        fake = FakeSquoot(coverage={})
        result = await _search(fake.backend(), country="GB", area="London", category="Barbershops")

        assert isinstance(result, str)
        assert "reported an error" in result
        assert fake.calls("/v1/search/businesses") == []

    async def test_a_country_the_route_refuses_is_not_covered_never_an_outage(self) -> None:
        """The list said Germany; its cities read 422s ("country must be a supported country").
        That is an answer about Germany — no venues there — not a reason to try again."""
        coverage = {
            **COVERAGE,
            None: [*COVERAGE[None], {"country_code": "DE", "name": "Germany", "venue_count": 3}],
        }
        fake = FakeSquoot(coverage=coverage)
        result = await _search(
            fake.backend(), country="Germany", area="Berlin", category="Barbershops"
        )

        assert isinstance(result, str)
        assert "'Germany' is not one of the countries Squoot covers" in result
        assert "no bookable venues in Germany" in result
        assert "try again" not in result and "reported an error" not in result
        assert fake.calls("/v1/search/businesses") == []
        assert fake.calls("/v1/search/suggest") == []

    async def test_a_city_with_no_region_is_searched_in_its_named_country(self) -> None:
        fake = FakeSquoot()
        result = await _search(fake.backend(), country="SG", area="Singapore")

        assert fake.search["place_id"] == "geonames:1880252"
        assert fake.calls("/v1/search/suggest") == []
        assert "None" not in result["searched"]


class TestTheStubHonoursACountry:
    async def test_a_covered_country_finds_its_city(self) -> None:
        from concierge.tools.backend import StubBackend

        found = await _search(StubBackend(), country="GB", area="London", category="Hair salons")
        assert [p["name"] for p in found] == ["Soho Hair Studio"]

    async def test_london_with_no_country_finds_it_too(self) -> None:
        from concierge.tools.backend import StubBackend

        found = await _search(StubBackend(), area="London", category="Hair salons")
        assert [p["name"] for p in found] == ["Soho Hair Studio"]

    async def test_an_uncovered_country_is_refused_like_the_real_one(self) -> None:
        from concierge.tools.backend import StubBackend

        result = await _search(StubBackend(), country="Japan", area="Tokyo")
        assert isinstance(result, str)
        assert "'Japan' is not one of the countries Squoot covers" in result

    async def test_a_city_in_another_country_is_not_in_this_one(self) -> None:
        from concierge.tools.backend import StubBackend

        result = await _search(StubBackend(), country="AE", area="Brisbane")
        assert isinstance(result, dict) and result["providers"] == []
        assert "in United Arab Emirates: Dubai" in result["searched"]
