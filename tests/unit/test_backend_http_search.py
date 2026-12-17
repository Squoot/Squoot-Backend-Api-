"""T-3b: provider search wired to the backend, with per-row timezone/location enrichment.

Criteria proved here, verbatim by id:

- **FR-001** (TC-001 surface, search half) — answer a caller's provider-search tool requests
  with data obtained from the backend.
- **TC-056** (edge) — given an owned collection larger than the prompt allowance, when it is
  returned, then what reaches the prompt is bounded. Applied here to the fan-out this task adds:
  a search returning many rows must not issue an unbounded number of enrichment calls.

**Route**: ``GET /v1/search/businesses`` (``internal/search/handler.go:146-156``) returns
``id``, ``business_id``, ``name``, ``category_id``, ``average_rating``, ``review_count``,
``from_price``, ``logo``, ``distance_km`` — no ``location_id`` and no ``timezone``. ``Provider``
requires both (``contracts.py:75-90``) and ``IanaTimezone`` rejects any non-zoneinfo string
(``contracts.py:23-37``), so a ``Provider`` cannot be built from the search row alone.

**Enrichment**: ``GET /v1/marketplace/businesses/{id}/profile`` (``MARKETPLACE_PROFILE_PATH``,
already declared by T-3a at ``backend_http.py:66``) carries ``location`` with its ``id`` and
``timezone``. This file reuses that constant rather than declaring a second one.

**The fan-out bound**: search enriches only the first ``_SEARCH_ENRICH_LIMIT`` rows (see
``backend_http.py``), concurrently via ``asyncio.gather`` — the same idiom ``brain/graph.py``
already uses for independent reads in one batch. TC-056 below proves the bound holds against a
search returning many more rows than the limit.

Contract tier only, matching T-1/T-3a's style: a fake HTTP transport pinned to response shapes,
nothing reaching the network. This file is NOT locked — TC-001 (search half)/TC-056 are not in
``tests.lock.json`` (only "T-1" is a key), so it is written test-first here.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from concierge.tools.backend import BackendError
from concierge.tools.backend_http import HttpBackend
from concierge.tools.principal import Principal

CALLER = Principal(user_id="usr_search_1", access_token="inbound-token-search-1")


def _search_row(
    business_id: str, name: str, *, distance_km: float = 1.0, average_rating: float = 4.5
) -> dict[str, Any]:
    """Shaped per ``internal/search/handler.go:146-156`` — no ``location_id``/``timezone``."""
    return {
        "id": f"row_{business_id}",
        "business_id": business_id,
        "name": name,
        "category_id": "cat_hair",
        "average_rating": average_rating,
        "review_count": 12,
        "from_price": 30.0,
        "logo": "https://example.test/logo.png",
        "distance_km": distance_km,
    }


def _profile_body(business_id: str, *, location_id: str, timezone: str) -> dict[str, Any]:
    """Shaped like T-3a's ``PINNED_PROFILE_BODY``, with ``location.timezone`` added."""
    return {
        "business": {"id": business_id, "name": "Tester Salon", "currency": "AUD"},
        "location": {"id": location_id, "timezone": timezone},
        "services": [],
    }


class FakeBackendTransport:
    """Same shape as T-1/T-3a's fixture, duplicated rather than imported: T-1's file is locked
    and must not be depended on for internals that could change under it.

    Routes on the URL suffix so one fake serves both the search call and however many profile
    calls the client makes, each answered from ``profiles`` by business id.
    """

    def __init__(
        self,
        *,
        search_status: int = 200,
        search_body: Any = None,
        profiles: dict[str, dict[str, Any]] | None = None,
        profile_status: int = 200,
        raises: Exception | None = None,
    ) -> None:
        self.search_status = search_status
        self.search_body = [] if search_body is None else search_body
        self.profiles = profiles or {}
        self.profile_status = profile_status
        self.raises = raises
        self.requests: list[dict[str, Any]] = []

    async def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,  # noqa: ASYNC109
    ) -> tuple[int, bytes]:
        self.requests.append(
            {
                "method": method,
                "url": url,
                "headers": dict(headers or {}),
                "params": dict(params or {}),
                "timeout": timeout,
            }
        )
        if self.raises is not None:
            raise self.raises
        if url.endswith("/v1/search/businesses"):
            return self.search_status, json.dumps(self.search_body).encode()
        # /v1/marketplace/businesses/{id}/profile
        business_id = url.rsplit("/profile", 1)[0].rsplit("/", 1)[-1]
        body = self.profiles.get(business_id)
        if body is None:
            return 404, json.dumps({"error": "not found"}).encode()
        return self.profile_status, json.dumps(body).encode()


class RecordingSink:
    def __init__(self) -> None:
        self.records: list[Any] = []

    def record(self, entry: Any) -> None:
        self.records.append(entry)


def _http_backend(transport: Any, recorder: Any = None, **kwargs: Any) -> HttpBackend:
    return HttpBackend(
        base_url="http://squoot-be.squoot.local:8080",
        transport=transport,
        recorder=recorder,
        **kwargs,
    )


# =================================================================================================
# TC-001 (search half) / FR-001 — search answered from the backend, enriched off the profile route
# =================================================================================================


async def test_tc001_search_returns_backend_rows_enriched_with_location_and_timezone() -> None:
    """FR-001: given stub mode disabled and a backend search result, when the caller searches for
    providers, then each returned Provider carries the location/timezone the profile route names,
    not a guessed one."""
    transport = FakeBackendTransport(
        search_body=[_search_row("biz_a", "Tester Salon"), _search_row("biz_b", "Second Salon")],
        profiles={
            "biz_a": _profile_body("biz_a", location_id="loc_a", timezone="Australia/Brisbane"),
            "biz_b": _profile_body("biz_b", location_id="loc_b", timezone="Australia/Sydney"),
        },
    )
    backend = _http_backend(transport)

    providers = await backend.search_providers(CALLER, "salon", None)

    assert [p.business_id for p in providers] == ["biz_a", "biz_b"]
    assert providers[0].name == "Tester Salon"
    assert providers[0].location_id == "loc_a"
    assert providers[0].timezone == "Australia/Brisbane"
    assert providers[1].location_id == "loc_b"
    assert providers[1].timezone == "Australia/Sydney"

    # It searched, then enriched each row off the marketplace profile route — never the
    # staff-catalog route, whose 403 is a by-design refusal (T-3a precedent).
    urls = [r["url"] for r in transport.requests]
    assert urls[0].endswith("/v1/search/businesses")
    assert any(u.endswith("/v1/marketplace/businesses/biz_a/profile") for u in urls[1:])
    assert any(u.endswith("/v1/marketplace/businesses/biz_b/profile") for u in urls[1:])


async def test_tc001_query_rides_as_the_q_param() -> None:
    """FR-001: the caller's query text reaches the backend as the route's own ``q`` param."""
    transport = FakeBackendTransport(search_body=[])
    backend = _http_backend(transport)

    await backend.search_providers(CALLER, "haircut", None)

    assert transport.requests[0]["params"].get("q") == "haircut"


async def test_tc001_empty_search_result_is_an_empty_answer_not_an_invention() -> None:
    """FR-001: no rows from the backend means no providers, not stub fixtures."""
    backend = _http_backend(FakeBackendTransport(search_body=[]))

    assert await backend.search_providers(CALLER, "nothing-matches", None) == []


async def test_tc001_a_row_whose_profile_enrichment_fails_is_a_parse_failure() -> None:
    """FR-001/FR-014: a row this client cannot enrich with a real timezone must not be silently
    dropped or defaulted — IanaTimezone accepts no guess (INV-003), so the call fails outright."""
    transport = FakeBackendTransport(
        search_body=[_search_row("biz_missing", "No Profile Salon")],
        profiles={},  # enrichment 404s
    )
    backend = _http_backend(transport)

    with pytest.raises(BackendError):
        await backend.search_providers(CALLER, "salon", None)


async def test_tc001_a_failed_search_request_is_recorded_and_raises() -> None:
    """FR-001, taxonomy consistency: a search call follows the same recorded-outcome discipline
    as every other backend read (FR-022/FR-023)."""
    sink = RecordingSink()
    backend = _http_backend(FakeBackendTransport(search_status=500), recorder=sink)

    with pytest.raises(BackendError):
        await backend.search_providers(CALLER, "salon", None)

    assert sink.records[0].tool == "search_providers"
    assert sink.records[0].outcome != "ok"
    assert sink.records[0].reason


# =================================================================================================
# TC-056 (edge) — the fan-out bound: enrichment does not scale unboundedly with result count
# =================================================================================================


async def test_tc056_search_enrichment_is_bounded_not_one_call_per_result() -> None:
    """TC-056: an owned collection (here, search results) larger than the bound this task chose
    must not fan out one enrichment call per row — proves the bound in ``backend_http.py`` is
    actually applied, not merely documented."""
    from concierge.tools import backend_http as backend_http_module

    limit = backend_http_module._SEARCH_ENRICH_LIMIT
    row_count = limit + 15
    rows = [_search_row(f"biz_{i}", f"Salon {i}") for i in range(row_count)]
    profiles = {
        f"biz_{i}": _profile_body(f"biz_{i}", location_id=f"loc_{i}", timezone="Australia/Perth")
        for i in range(row_count)
    }
    transport = FakeBackendTransport(search_body=rows, profiles=profiles)
    backend = _http_backend(transport)

    providers = await backend.search_providers(CALLER, "salon", None)

    # Bounded output: at most `limit` enriched providers, never one per backend row.
    assert len(providers) == limit
    # Bounded fan-out: exactly one search call plus at most `limit` profile calls — never
    # `row_count` of them, which is what an unbounded N+1 would issue.
    profile_calls = [r for r in transport.requests if r["url"].endswith("/profile")]
    assert len(profile_calls) == limit
    assert len(transport.requests) == 1 + limit


# =================================================================================================
# location_timezone — also in scope for T-3b (backend.py:60-64), off the same profile route
# =================================================================================================


async def test_location_timezone_reads_it_off_the_profile_routes_location() -> None:
    """FR-001: ``location_timezone`` resolves a real IANA zone off the marketplace profile route's
    ``location.timezone`` — never a default."""
    transport = FakeBackendTransport(
        profiles={
            "loc_bne_valley": _profile_body(
                "loc_bne_valley", location_id="loc_bne_valley", timezone="Australia/Brisbane"
            )
        }
    )
    backend = _http_backend(transport)

    assert await backend.location_timezone("loc_bne_valley") == "Australia/Brisbane"


async def test_location_timezone_raises_rather_than_default_on_a_mismatch() -> None:
    """FR-001/INV-003: if the profile route resolves to a DIFFERENT location than what was asked
    for (the identifier-space caveat documented at the call site), this must raise, never hand
    back that other location's zone as a guess."""
    transport = FakeBackendTransport(
        profiles={
            "loc_bne_valley": _profile_body(
                "loc_bne_valley", location_id="some_other_location", timezone="Australia/Sydney"
            )
        }
    )
    backend = _http_backend(transport)

    with pytest.raises(BackendError):
        await backend.location_timezone("loc_bne_valley")


async def test_location_timezone_raises_for_an_unknown_location() -> None:
    """FR-001: an id with no matching profile is a refusal, not an empty/default zone."""
    backend = _http_backend(FakeBackendTransport(profiles={}))

    with pytest.raises(BackendError):
        await backend.location_timezone("loc_unknown")


# ---------------------------------------------------------------------------
# The list envelope, pinned to what the running backend actually sends.
#
# Every list route on the Go backend answers with a shared envelope, not a bare array
# (`internal/platform/httpx/response.go`'s `ListResponse`, its SPEC.md §4.5):
#
#     {"items": [...], "pgs": 0, "cnt": 0}
#
# This client was written against a bare array — a shape taken from research rather than the
# running service, and recorded as unverified at the time. Against a real backend all four read
# paths failed their `isinstance(rows, list)` check and refused as "unreadable", so no read worked
# at all. The whole suite stayed green because every fixture in this file, `search_body` included,
# was authored in the same assumed shape. These tests pin the real one.
# ---------------------------------------------------------------------------


async def test_search_reads_rows_from_the_list_envelope() -> None:
    """The real shape: rows arrive under ``items``, not as the top-level array."""
    transport = FakeBackendTransport(
        search_body={
            "items": [
                {
                    "business_id": "biz_1",
                    "name": "Sharp and Co. Barbers",
                    "category_id": "cat_hair",
                    "average_rating": 4.9,
                }
            ],
            "pgs": 1,
            "cnt": 1,
        },
        profiles={
            "biz_1": _profile_body("biz_1", location_id="loc_1", timezone="Australia/Brisbane")
        },
    )
    backend = _http_backend(transport)

    providers = await backend.search_providers(CALLER, "barber", None)

    assert [p.name for p in providers] == ["Sharp and Co. Barbers"], (
        "rows under the envelope's `items` key must be read, not refused as unparseable"
    )
    assert providers[0].location_id == "loc_1"


async def test_an_empty_envelope_is_an_empty_answer_not_a_failure() -> None:
    """``{"items": [], ...}`` is what the backend sends for "nothing matched"."""
    backend = _http_backend(FakeBackendTransport(search_body={"items": [], "pgs": 0, "cnt": 0}))

    assert await backend.search_providers(CALLER, "nothing matches this", None) == []


async def test_a_null_items_envelope_is_an_empty_answer() -> None:
    """Go marshals a nil slice as ``null``, so an empty page can arrive as ``"items": null``.

    That is still an empty answer, and must not be confused with a failure.
    """
    backend = _http_backend(FakeBackendTransport(search_body={"items": None, "pgs": 0, "cnt": 0}))

    assert await backend.search_providers(CALLER, "anything", None) == []
