"""Coverage: where Squoot has bookable venues, read from the backend, cached, shown as NAMES only.

A caller in Brisbane who asks for "a salon in London, UK" needs the concierge to know two things
it cannot know alone: that the United Kingdom is covered, and that its code is GB. Both come from
the backend's coverage route — there is deliberately no country list or alias table on this side,
so the model maps "UK" onto the "United Kingdom (GB)" row itself. What these tests pin is the
boundary around that list: city place ids never leave the process, a country resolves by name or
code (case- and accent-insensitively) and by nothing looser, and the lists are not re-read on
every turn.

Driven through a genuine ``httpx.AsyncClient`` over ``httpx.MockTransport`` — only the socket is
replaced — so a route that is computed and then not requested fails here.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from concierge.config import get_settings
from concierge.tools import build_tools
from concierge.tools.backend import BackendError, StubBackend
from concierge.tools.backend_http import (
    COVERAGE_WARM_TIMEOUT_SECONDS,
    HttpBackend,
    HttpxTransport,
)
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

BASE_URL = "http://squoot-be.squoot.local:8080"
CALLER = Principal(user_id="u1", access_token="caller-bearer")

COUNTRIES = [
    {"country_code": "GB", "name": "United Kingdom", "venue_count": 12},
    {"country_code": "AU", "name": "Australia", "venue_count": 40},
    {"country_code": "CI", "name": "Côte d'Ivoire", "venue_count": 1},
]
CITIES = {
    "GB": [
        {
            "place_id": "geonames:2643743",
            "name": "London",
            "admin1_name": "England",
            "venue_count": 10,
        },
        {
            "place_id": "geonames:2653822",
            "name": "Cardiff",
            "admin1_name": "Wales",
            "venue_count": 2,
        },
    ],
    "AU": [
        {
            "place_id": "geonames:2174003",
            "name": "Brisbane",
            "admin1_name": "Queensland",
            "venue_count": 40,
        }
    ],
    "CI": [{"place_id": "geonames:2293538", "name": "Abidjan", "venue_count": 1}],
}


class FakeCoverageRoutes:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.fail = False
        # What the country list says; a test can name a country whose cities read then 422s.
        self.countries = list(COUNTRIES)

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.fail:
            return httpx.Response(500, json={"error": "boom"})
        if request.url.path != "/v1/search/coverage":
            return httpx.Response(404, json={"error": "not found"})
        # Case-insensitive, and empty means no country — as the route reads it.
        country = (request.url.params.get("country") or "").upper()
        if not country:
            return httpx.Response(200, json={"items": self.countries})
        if country not in CITIES:
            return httpx.Response(422, json={"error": "country must be a supported country"})
        return httpx.Response(200, json={"items": CITIES[country]})

    def backend(self, **kwargs: Any) -> HttpBackend:
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
        return HttpBackend(
            base_url=BASE_URL, transport=HttpxTransport(session_factory=lambda: client), **kwargs
        )

    def asked(self) -> list[str | None]:
        """The ``country`` each coverage request carried (``None`` = the country list)."""
        return [r.url.params.get("country") for r in self.requests]


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class TestHttpCoverage:
    async def test_reads_the_country_list_with_the_callers_bearer(self) -> None:
        fake = FakeCoverageRoutes()
        countries = await fake.backend().coverage(CALLER)

        assert fake.asked() == [None]
        assert fake.requests[0].headers["Authorization"] == "Bearer caller-bearer"
        assert [(c.code, c.name, c.venue_count) for c in countries] == [
            ("GB", "United Kingdom", 12),
            ("AU", "Australia", 40),
            ("CI", "Côte d'Ivoire", 1),
        ]

    async def test_a_countrys_cities_are_read_by_its_code(self) -> None:
        fake = FakeCoverageRoutes()
        cities = await fake.backend().coverage(CALLER, "GB")

        assert fake.asked() == ["GB"]
        assert [(c.name, c.region, c.venue_count) for c in cities] == [
            ("London", "England", 10),
            ("Cardiff", "Wales", 2),
        ]
        assert cities[0].place_id == "geonames:2643743"

    async def test_each_list_is_cached_within_the_ttl_and_refreshed_after_it(self) -> None:
        fake, clock = FakeCoverageRoutes(), Clock()
        backend = fake.backend(coverage_ttl_seconds=60, clock=clock)

        await backend.coverage(CALLER)
        await backend.coverage(CALLER, "GB")
        clock.now += 59
        await backend.coverage(CALLER)
        await backend.coverage(CALLER, "GB")
        assert fake.asked() == [None, "GB"], "within the TTL nothing must be read again"

        await backend.coverage(CALLER, "AU")
        assert fake.asked() == [None, "GB", "AU"], "another country is its own cache entry"

        clock.now += 2
        await backend.coverage(CALLER)
        assert fake.asked() == [None, "GB", "AU", None], "past the TTL it is read again"

    async def test_a_failed_read_is_not_cached(self) -> None:
        fake = FakeCoverageRoutes()
        backend = fake.backend()
        fake.fail = True
        with pytest.raises(BackendError):
            await backend.coverage(CALLER)

        fake.fail = False
        assert await backend.coverage(CALLER), "the outage must not be served from the cache"

    async def test_a_stale_list_is_not_served_when_the_refresh_fails(self) -> None:
        fake, clock = FakeCoverageRoutes(), Clock()
        backend = fake.backend(coverage_ttl_seconds=60, clock=clock)
        await backend.coverage(CALLER)

        clock.now += 61
        fake.fail = True
        with pytest.raises(BackendError):
            await backend.coverage(CALLER)

    async def test_a_malformed_row_is_skipped_not_fatal(self) -> None:
        fake = FakeCoverageRoutes()
        rows = [
            {"country_code": "NZ", "name": "No count"},
            {"country_code": "GBR", "name": "Three letters", "venue_count": 1},
            {"name": "No code", "venue_count": 1},
            {"country_code": "FR", "venue_count": 1},
            {"country_code": "DE", "name": "Germany", "venue_count": True},
            "not an object",
            COUNTRIES[0],
        ]
        fake.handler = lambda request: httpx.Response(200, json={"items": rows})  # type: ignore[method-assign]
        countries = await fake.backend().coverage(CALLER)
        assert [c.code for c in countries] == ["GB"]

    async def test_a_malformed_city_is_skipped_not_fatal(self) -> None:
        fake = FakeCoverageRoutes()
        rows = [
            {"name": "No id", "venue_count": 1},
            {"place_id": "geonames:1", "venue_count": 1},
            {"place_id": "geonames:2", "name": "No count"},
            CITIES["CI"][0],
        ]
        fake.handler = lambda request: httpx.Response(200, json={"items": rows})  # type: ignore[method-assign]
        cities = await fake.backend().coverage(CALLER, "CI")
        assert [(c.name, c.region) for c in cities] == [("Abidjan", None)]

    async def test_an_unreadable_body_raises(self) -> None:
        fake = FakeCoverageRoutes()
        fake.handler = lambda request: httpx.Response(200, json={"items": {"GB": 1}})  # type: ignore[method-assign]
        with pytest.raises(BackendError, match="unreadable"):
            await fake.backend().coverage(CALLER)

    async def test_a_city_without_admin1_name_is_kept_with_no_region(self) -> None:
        # The contract lets a city row omit `admin1_name` when the place has none.
        cities = await FakeCoverageRoutes().backend().coverage(CALLER, "CI")
        assert [(c.name, c.region, c.place_id) for c in cities] == [
            ("Abidjan", None, "geonames:2293538")
        ]

    async def test_a_lowercase_code_is_asked_for_and_cached_as_one(self) -> None:
        fake = FakeCoverageRoutes()
        backend = fake.backend()
        await backend.coverage(CALLER, "gb")
        await backend.coverage(CALLER, "GB")
        assert fake.asked() == ["GB"]

    async def test_a_blank_code_is_never_sent(self) -> None:
        # The route reads an empty `country` as no country and answers with the country list,
        # which would parse here as no cities at all.
        fake = FakeCoverageRoutes()
        assert await fake.backend().coverage(CALLER, "  ") == []
        assert fake.requests == []

    async def test_a_code_the_route_refuses_is_not_covered_never_an_outage(self) -> None:
        fake = FakeCoverageRoutes()
        fake.countries = [*COUNTRIES, {"country_code": "DE", "name": "Germany", "venue_count": 3}]
        backend = fake.backend()
        await backend.coverage(CALLER)
        fake.countries = list(COUNTRIES)

        with pytest.raises(BackendError) as refused:
            await backend.coverage(CALLER, "DE")

        text = str(refused.value)
        assert "'Germany' is not one of the countries Squoot covers" in text
        assert "Germany (DE)" not in text, "the refused country was listed as covered"
        assert "try again" not in text and "reported an error" not in text
        assert fake.asked() == [None, "DE", None], "the stale country list was not re-read"


class TestCoverageIsKeptWarm:
    """On 2026-10-08 a Brisbane caller's "haircut in London" spent its first model round on a cold
    coverage read that overran the 2.5s bound. The lists are now read before anyone asks and again
    before they expire, so a caller is never the one who waits on them."""

    async def test_warming_reads_every_list_with_no_caller_and_callers_then_read_none(
        self,
    ) -> None:
        fake = FakeCoverageRoutes()
        backend = fake.backend()
        await backend.warm_coverage()

        assert fake.asked() == [None, "GB", "AU", "CI"]
        assert all("Authorization" not in r.headers for r in fake.requests), (
            "a background read carried a token; the route is public and there is no caller"
        )
        await backend.coverage(CALLER)
        await backend.coverage(CALLER, "GB")
        assert len(fake.requests) == 4, "a caller waited on a list the warm-up had read"

    async def test_warming_refreshes_a_fresh_entry_so_it_never_expires_under_a_caller(
        self,
    ) -> None:
        fake, clock = FakeCoverageRoutes(), Clock()
        backend = fake.backend(coverage_ttl_seconds=60, clock=clock)
        await backend.coverage(CALLER)
        clock.now += 40
        await backend.warm_coverage()
        clock.now += 40  # 80s after the caller's read, 40s after the warm-up's

        reads = len(fake.requests)
        await backend.coverage(CALLER)
        assert len(fake.requests) == reads, "the warm-up did not restart the entry's TTL"

    async def test_a_background_read_waits_longer_than_a_caller_would(self) -> None:
        fake = FakeCoverageRoutes()
        bounds: list[float] = []

        def handler(request: httpx.Request) -> httpx.Response:
            bounds.append(request.extensions["timeout"]["read"])
            return FakeCoverageRoutes.handler(fake, request)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        backend = HttpBackend(
            base_url=BASE_URL,
            transport=HttpxTransport(session_factory=lambda: client),
            timeout=2.5,
        )
        await backend.warm_coverage()
        assert set(bounds) == {COVERAGE_WARM_TIMEOUT_SECONDS}

        bounds.clear()
        await backend.coverage(CALLER, "  ")  # never sent
        backend._coverage = {}
        await backend.coverage(CALLER)
        assert bounds == [2.5], "a caller's read took the background bound"

    async def test_one_countrys_failed_cities_do_not_cost_the_others(self) -> None:
        fake = FakeCoverageRoutes()
        fake.countries = [*COUNTRIES, {"country_code": "DE", "name": "Germany", "venue_count": 3}]
        backend = fake.backend()
        await backend.warm_coverage()  # DE's cities 422: logged, not raised

        reads = len(fake.requests)
        await backend.coverage(CALLER, "GB")
        await backend.coverage(CALLER, "CI")
        assert len(fake.requests) == reads

    async def test_the_keeper_survives_an_outage_and_warms_once_the_backend_answers(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        fake = FakeCoverageRoutes()
        fake.fail = True
        backend = fake.backend(coverage_ttl_seconds=0.02)  # a round every 10ms
        keeper = asyncio.create_task(backend.keep_coverage_warm())
        try:
            await _until(lambda: len(fake.requests) >= 2)
            assert not keeper.done(), "an outage ended the keeper"
            assert "coverage warm-up: country list not read" in caplog.text

            fake.fail = False
            await _until(lambda: "CI" in fake.asked())
        finally:
            keeper.cancel()
        reads = len(fake.requests)
        await backend.coverage(CALLER, "CI")
        assert len(fake.requests) == reads


async def _until(condition: Any, *, seconds: float = 2.0) -> None:
    async with asyncio.timeout(seconds):
        while not condition():  # noqa: ASYNC110 - polling a plain list, no event exists
            await asyncio.sleep(0.005)


class TestTheServiceKeepsCoverageWarm:
    """Through ``api.lifespan`` — the function uvicorn actually runs — so the warm-up is proved to
    be started by the service, and startup proved not to wait on it."""

    @pytest.fixture(autouse=True)
    def _settings(self) -> Iterator[None]:
        get_settings.cache_clear()
        yield
        get_settings.cache_clear()

    async def test_startup_warms_coverage_without_waiting_for_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import concierge.api as api

        answer = asyncio.Event()
        fake = FakeCoverageRoutes()

        async def slow_handler(request: httpx.Request) -> httpx.Response:
            await answer.wait()
            return FakeCoverageRoutes.handler(fake, request)

        client = httpx.AsyncClient(transport=httpx.MockTransport(slow_handler))
        backend = HttpBackend(
            base_url=BASE_URL, transport=HttpxTransport(session_factory=lambda: client)
        )
        monkeypatch.setattr(api, "_build_backend", lambda: backend)

        app = api.create_app()
        async with asyncio.timeout(2), api.lifespan(app):
            # Started while the backend has not answered: startup did not wait on it.
            answer.set()
            await _until(lambda: "CI" in fake.asked())
        assert await backend.coverage(CALLER, "GB")
        assert fake.asked().count("GB") == 1, "the caller's read was not served warm"

    async def test_a_backend_that_is_down_at_startup_does_not_stop_the_service(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import concierge.api as api

        fake = FakeCoverageRoutes()
        fake.fail = True
        monkeypatch.setattr(api, "_build_backend", lambda: fake.backend())

        app = api.create_app()
        async with asyncio.timeout(2), api.lifespan(app):
            await _until(lambda: bool(fake.requests))
            assert app.state.graph is not None


class TestTheTool:
    def _tool(self, backend: Any) -> Any:
        tools = {t.name: t for t in build_tools(backend, handle_store=InMemoryHandleStore())}
        return tools["list_areas"]

    def _config(self, principal: Principal = CALLER) -> dict[str, Any]:
        return {"configurable": {PRINCIPAL_CONFIG_KEY: principal, "thread_id": "t"}}

    async def test_no_country_lists_the_countries_by_name_code_and_venues(self) -> None:
        result = await self._tool(FakeCoverageRoutes().backend()).ainvoke({}, config=self._config())
        assert result == {
            "countries": [
                {"country": "United Kingdom", "code": "GB", "venues": 12},
                {"country": "Australia", "code": "AU", "venues": 40},
                {"country": "Côte d'Ivoire", "code": "CI", "venues": 1},
            ]
        }

    @pytest.mark.parametrize("country", ["United Kingdom", "united kingdom", "GB", " gb "])
    async def test_a_country_by_name_or_code_lists_its_cities_and_never_a_place_id(
        self, country: str
    ) -> None:
        fake = FakeCoverageRoutes()
        result = await self._tool(fake.backend()).ainvoke(
            {"country": country}, config=self._config()
        )

        assert result == {
            "country": "United Kingdom",
            "cities": [
                {"city": "London", "region": "England", "venues": 10},
                {"city": "Cardiff", "region": "Wales", "venues": 2},
            ],
        }
        assert "geonames" not in json.dumps(result), "a place identifier reached the model"
        assert fake.asked() == [None, "GB"], "the model's word was sent instead of the code"

    async def test_a_country_matches_without_its_accents(self) -> None:
        result = await self._tool(FakeCoverageRoutes().backend()).ainvoke(
            {"country": "Cote d'Ivoire"}, config=self._config()
        )
        assert result["country"] == "Côte d'Ivoire"
        assert result["cities"] == [{"city": "Abidjan", "region": None, "venues": 1}]

    @pytest.mark.parametrize("country", ["Japan", "UK"])
    async def test_an_uncovered_country_is_a_recovery_listing_the_covered_ones(
        self, country: str
    ) -> None:
        fake = FakeCoverageRoutes()
        result = await self._tool(fake.backend()).ainvoke(
            {"country": country}, config=self._config()
        )

        assert isinstance(result, str)
        assert f"'{country}' is not one of the countries Squoot covers" in result
        assert "United Kingdom (GB); Australia (AU); Côte d'Ivoire (CI)" in result
        assert "geonames" not in result and "London" not in result
        assert fake.asked() == [None], "an uncovered country was asked for anyway"

    async def test_a_scope_that_omits_availability_read_is_refused(self) -> None:
        fake = FakeCoverageRoutes()
        principal = Principal(user_id="u1", scopes=frozenset({"bookings:read"}))
        result = await self._tool(fake.backend()).ainvoke({}, config=self._config(principal))

        assert isinstance(result, str) and "scope" in result.lower()
        assert fake.requests == [], "the refusal was decided after the read"

    async def test_a_backend_failure_is_text_for_the_model(self) -> None:
        fake = FakeCoverageRoutes()
        fake.fail = True
        result = await self._tool(fake.backend()).ainvoke({}, config=self._config())
        assert isinstance(result, str)

    async def test_the_stub_offers_the_same_shape_and_only_what_it_can_find(self) -> None:
        tool = self._tool(StubBackend())
        countries = await tool.ainvoke({}, config=self._config())
        assert [c["code"] for c in countries["countries"]] == ["AU", "AE", "GB"]

        london = await tool.ainvoke({"country": "United Kingdom"}, config=self._config())
        assert london == {
            "country": "United Kingdom",
            "cities": [{"city": "London", "region": "England", "venues": 1}],
        }

    async def test_the_stub_refuses_a_code_it_does_not_cover_like_the_route(self) -> None:
        with pytest.raises(BackendError, match="'JP' is not one of the countries Squoot covers"):
            await StubBackend().coverage(CALLER, "JP")
        assert await StubBackend().coverage(CALLER, " ") == []

    async def test_a_blank_country_lists_the_countries(self) -> None:
        fake = FakeCoverageRoutes()
        result = await self._tool(fake.backend()).ainvoke({"country": "  "}, config=self._config())
        assert [c["code"] for c in result["countries"]] == ["GB", "AU", "CI"]
        assert fake.asked() == [None]

    async def test_a_country_the_route_refuses_reaches_the_model_as_not_covered(self) -> None:
        fake = FakeCoverageRoutes()
        fake.countries = [*COUNTRIES, {"country_code": "DE", "name": "Germany", "venue_count": 3}]
        result = await self._tool(fake.backend()).ainvoke(
            {"country": "Germany"}, config=self._config()
        )

        assert isinstance(result, str)
        assert "no bookable venues in Germany yet" in result
        assert "try again" not in result


class TestTheTtlComesFromSettings:
    """Through ``_build_backend()`` — the function the service actually calls — so the setting is
    proved to reach the client, not merely to exist on ``Settings``."""

    @pytest.fixture(autouse=True)
    def _real_backend(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
        monkeypatch.setenv("CONCIERGE_USE_STUB_TOOLS", "false")
        monkeypatch.setenv("CONCIERGE_BACKEND_BASE_URL", BASE_URL)
        get_settings.cache_clear()
        yield
        get_settings.cache_clear()

    @staticmethod
    def _built() -> HttpBackend:
        from concierge.api import _build_backend

        backend = _build_backend()
        assert isinstance(backend, HttpBackend)
        return backend

    def test_the_configured_ttl_reaches_the_client(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CONCIERGE_COVERAGE_CACHE_TTL_SECONDS", "42")
        assert self._built()._coverage_ttl_seconds == 42

    def test_unset_it_is_ten_minutes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("CONCIERGE_COVERAGE_CACHE_TTL_SECONDS", raising=False)
        assert self._built()._coverage_ttl_seconds == 600
