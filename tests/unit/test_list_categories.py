"""The preset taxonomy: read from the backend, cached, and shown to the model as NAMES only.

The model cannot find "a barber" by typing it into a business-name search, so the concierge hands
it the booking system's own list of business types and treatments to pick from. What these tests
pin is the boundary around that list: the ids the search route filters on never leave the process,
a name resolves back case-insensitively and exactly, and the list is not re-read on every search.

Driven through a genuine ``httpx.AsyncClient`` over ``httpx.MockTransport`` — only the socket is
replaced — so a route that is computed and then not requested fails here.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from concierge.tools import build_tools
from concierge.tools.backend import (
    BackendError,
    StubBackend,
    resolve_taxonomy_name,
    unknown_category_refusal,
)
from concierge.tools.backend_http import HttpBackend, HttpxTransport
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

BASE_URL = "http://squoot-be.squoot.local:8080"
CALLER = Principal(user_id="u1", access_token="caller-bearer")

CATEGORIES = [
    {"id": "11111111-aaaa", "slug": "personal", "name": "Personal", "sort_order": 1},
    {
        "id": "22222222-bbbb",
        "parent_id": "11111111-aaaa",
        "slug": "barbershops",
        "name": "Barbershops",
        "sort_order": 2,
    },
    {
        "id": "33333333-cccc",
        "parent_id": "11111111-aaaa",
        "slug": "hair-salons",
        "name": "Hair salons",
        "sort_order": 3,
    },
]
TREATMENTS = [
    {"id": "44444444-dddd", "slug": "barbering", "name": "Barbering", "sort_order": 1},
    {"id": "55555555-eeee", "slug": "haircut", "name": "Haircut", "sort_order": 2},
]


class FakeTaxonomyRoutes:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.fail = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.fail:
            return httpx.Response(500, json={"error": "boom"})
        if request.url.path == "/v1/categories":
            return httpx.Response(200, json={"items": CATEGORIES, "pgs": 1, "cnt": 3})
        if request.url.path == "/v1/treatment-types":
            return httpx.Response(200, json=TREATMENTS)
        return httpx.Response(404, json={"error": "not found"})

    def backend(self, **kwargs: Any) -> HttpBackend:
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
        return HttpBackend(
            base_url=BASE_URL, transport=HttpxTransport(session_factory=lambda: client), **kwargs
        )


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class TestHttpTaxonomy:
    async def test_reads_both_routes_with_the_callers_bearer(self) -> None:
        fake = FakeTaxonomyRoutes()
        taxonomy = await fake.backend().taxonomy(CALLER)

        assert {r.url.path for r in fake.requests} == {"/v1/categories", "/v1/treatment-types"}
        assert all(r.headers["Authorization"] == "Bearer caller-bearer" for r in fake.requests)
        assert [c.name for c in taxonomy.categories] == ["Personal", "Barbershops", "Hair salons"]
        assert [t.name for t in taxonomy.treatments] == ["Barbering", "Haircut"]

    async def test_a_child_category_carries_its_parents_name(self) -> None:
        taxonomy = await FakeTaxonomyRoutes().backend().taxonomy(CALLER)
        by_name = {c.name: c for c in taxonomy.categories}
        assert by_name["Barbershops"].parent_name == "Personal"
        assert by_name["Personal"].parent_name is None

    async def test_it_is_cached_within_the_ttl_and_refreshed_after_it(self) -> None:
        fake, clock = FakeTaxonomyRoutes(), Clock()
        backend = fake.backend(taxonomy_ttl_seconds=60, clock=clock)

        await backend.taxonomy(CALLER)
        clock.now += 59
        await backend.taxonomy(CALLER)
        assert len(fake.requests) == 2, "within the TTL it must not be read again"

        clock.now += 2
        await backend.taxonomy(CALLER)
        assert len(fake.requests) == 4, "past the TTL it is read again"

    async def test_a_failed_read_is_not_cached(self) -> None:
        fake = FakeTaxonomyRoutes()
        backend = fake.backend()
        fake.fail = True
        with pytest.raises(BackendError):
            await backend.taxonomy(CALLER)

        fake.fail = False
        taxonomy = await backend.taxonomy(CALLER)
        assert taxonomy.categories, "the outage must not be served back from the cache"

    async def test_a_malformed_row_is_skipped_not_fatal(self) -> None:
        fake = FakeTaxonomyRoutes()
        fake.handler = lambda request: (  # type: ignore[method-assign]
            httpx.Response(200, json=[{"id": "x"}, {"name": "No id"}, CATEGORIES[1]])
            if request.url.path == "/v1/categories"
            else httpx.Response(200, json=[])
        )
        taxonomy = await fake.backend().taxonomy(CALLER)
        assert [c.name for c in taxonomy.categories] == ["Barbershops"]


class TestResolution:
    async def test_a_name_resolves_case_and_whitespace_insensitively(self) -> None:
        taxonomy = await FakeTaxonomyRoutes().backend().taxonomy(CALLER)
        assert resolve_taxonomy_name(taxonomy, "  barbershops ") == ("category", "22222222-bbbb")
        assert resolve_taxonomy_name(taxonomy, "HAIR   SALONS") == ("category", "33333333-cccc")

    async def test_a_treatment_name_resolves_when_no_category_has_it(self) -> None:
        taxonomy = await FakeTaxonomyRoutes().backend().taxonomy(CALLER)
        assert resolve_taxonomy_name(taxonomy, "barbering") == ("treatment", "44444444-dddd")

    async def test_a_near_miss_does_not_resolve(self) -> None:
        taxonomy = await FakeTaxonomyRoutes().backend().taxonomy(CALLER)
        assert resolve_taxonomy_name(taxonomy, "barber") is None
        assert resolve_taxonomy_name(taxonomy, "skin fade") is None

    async def test_the_refusal_names_the_options_and_the_tool_but_no_ids(self) -> None:
        taxonomy = await FakeTaxonomyRoutes().backend().taxonomy(CALLER)
        text = str(unknown_category_refusal(taxonomy, "skin fade"))
        assert "list_categories" in text
        assert "Barbershops" in text and "Barbering" in text
        assert "22222222-bbbb" not in text


class TestTheTool:
    def _tool(self, backend: Any) -> Any:
        tools = {t.name: t for t in build_tools(backend, handle_store=InMemoryHandleStore())}
        return tools["list_categories"]

    def _config(self, principal: Principal = CALLER) -> dict[str, Any]:
        return {"configurable": {PRINCIPAL_CONFIG_KEY: principal, "thread_id": "t"}}

    async def test_it_returns_names_only_and_never_an_id(self) -> None:
        backend = FakeTaxonomyRoutes().backend()
        result = await self._tool(backend).ainvoke({}, config=self._config())

        assert result == {
            "business_types": ["Personal", "Barbershops", "Hair salons"],
            "treatments": ["Barbering", "Haircut"],
        }
        blob = json.dumps(result)
        for row in CATEGORIES + TREATMENTS:
            assert row["id"] not in blob

    async def test_the_stub_offers_the_same_shape(self) -> None:
        result = await self._tool(StubBackend()).ainvoke({}, config=self._config())
        assert {"Barbershops", "Hair salons", "Nail salons", "Massage therapy"} <= set(
            result["business_types"]
        )
        assert result["treatments"] == [
            "Haircut",
            "Hair coloring",
            "Styling",
            "Barbering",
            "Treatment",
        ]

    async def test_a_scope_that_omits_availability_read_is_refused(self) -> None:
        principal = Principal(user_id="u1", scopes=frozenset({"bookings:read"}))
        result = await self._tool(StubBackend()).ainvoke({}, config=self._config(principal))
        assert isinstance(result, str) and "scope" in result.lower()

    async def test_a_backend_failure_is_text_for_the_model(self) -> None:
        fake = FakeTaxonomyRoutes()
        fake.fail = True
        result = await self._tool(fake.backend()).ainvoke({}, config=self._config())
        assert isinstance(result, str)
