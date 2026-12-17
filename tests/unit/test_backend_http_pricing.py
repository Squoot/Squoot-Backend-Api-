"""T-3a: service pricing wired to the marketplace profile route.

Criterion proved here, verbatim by id:

- **FR-001** — answer a caller's pricing tool requests with data obtained from the backend
  (TC-060)

**Route**: ``GET /v1/marketplace/businesses/{id}/profile`` — registered public with
``OptionalAuthenticate`` (``squoot_be/internal/business/handler.go:206``, per issue #115; not
directly readable from this worktree, taken on the issue's account). Its payload carries
``business``, ``location`` and ``services`` together
(``squoot_be/internal/business/marketplaceprofile.go:295-306``).

**Mapping**: ``services[]`` -> ``ServicePrice``. ``bookableServiceResponse``
(``marketplaceprofile.go:240-248``) carries ``name``, ``price`` and ``duration_minutes`` -
exactly ``ServicePrice``'s fields - with currency read from ``business.currency``
(``publish.go:451-457``), since the per-service payload carries no currency of its own.

**Do not call** ``GET /v1/businesses/{id}/services`` — its 403 is a by-design authorization
refusal (staff catalog behind business-membership middleware), not a missing client route.

Contract tier only, matching T-1/T-2a's style: a fake HTTP transport pinned to a response shape,
nothing reaching the network. This file is NOT locked - it is written test-first for TC-060,
which the lockfile does not carry (only "T-1" is a key in tests.lock.json).
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from concierge.tools.backend import BackendError
from concierge.tools.backend_http import HttpBackend
from concierge.tools.principal import Principal

CALLER = Principal(user_id="usr_pricing_1", access_token="inbound-token-pricing-1")

# Shaped per the issue's account of marketplaceprofile.go:295-306 / :240-248 and publish.go:451-457
# — business/location/services together, currency on `business`, price+duration on each service.
PINNED_PROFILE_BODY: dict[str, Any] = {
    "business": {
        "id": "biz_tester_salon",
        "name": "Tester Salon",
        "currency": "AUD",
    },
    "location": {
        "id": "loc_tester_1",
    },
    "services": [
        {
            "id": "svc_1",
            "name": "Men's Haircut",
            "price": 45.0,
            "duration_minutes": 30,
        },
        {
            "id": "svc_2",
            "name": "Beard Trim",
            "price": 20.0,
            "duration_minutes": 15,
        },
    ],
}


class FakeBackendTransport:
    """Same shape as T-1's fixture, duplicated rather than imported: that module is locked and
    this file must not depend on its internals changing out from under it."""

    def __init__(
        self,
        *,
        status_code: int = 200,
        body: Any = None,
        raises: Exception | None = None,
    ) -> None:
        self.status_code = status_code
        self.body = PINNED_PROFILE_BODY if body is None else body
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
        return self.status_code, json.dumps(self.body).encode()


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
# TC-060 / FR-001 — pricing answered from the backend's marketplace profile route
# =================================================================================================


async def test_tc060_get_service_pricing_returns_backend_services_and_invents_none() -> None:
    """TC-060 (FR-001): given stub mode disabled and a backend profile listing services, when the
    caller asks for pricing, then the answer contains the backend's services and none invented."""
    transport = FakeBackendTransport()
    backend = _http_backend(transport)

    prices = await backend.get_service_pricing(CALLER, "biz_tester_salon")

    assert [p.service for p in prices] == ["Men's Haircut", "Beard Trim"]
    haircut = prices[0]
    assert haircut.price == 45.0
    assert haircut.duration_minutes == 30
    # Currency comes off `business.currency`, not the per-service row (it carries none).
    assert haircut.currency == "AUD"
    assert prices[1].currency == "AUD"
    # Nothing invented: exactly as many records out as the backend listed.
    assert len(prices) == len(PINNED_PROFILE_BODY["services"])

    # It actually asked the backend, at the marketplace profile route named in the issue - not
    # GET /v1/businesses/{id}/services, whose 403 is a by-design refusal of the staff catalog.
    assert len(transport.requests) == 1
    request = transport.requests[0]
    assert request["method"] == "GET"
    assert request["url"].endswith("/v1/marketplace/businesses/biz_tester_salon/profile")


async def test_tc060_empty_service_list_is_an_empty_answer_not_an_invention() -> None:
    """TC-060 (FR-001): a business profile with no services must read back as no prices, not as
    a stub's fixtures."""
    body = {**PINNED_PROFILE_BODY, "services": []}
    transport = FakeBackendTransport(body=body)
    backend = _http_backend(transport)

    assert await backend.get_service_pricing(CALLER, "biz_tester_salon") == []


async def test_tc060_a_failed_pricing_request_is_recorded_and_raises() -> None:
    """TC-060 (FR-001), taxonomy consistency: a pricing call follows the same recorded-outcome
    discipline as every other backend read (FR-022/FR-023)."""
    sink = RecordingSink()
    backend = _http_backend(
        FakeBackendTransport(status_code=404, body={"error": "not found"}), recorder=sink
    )

    with pytest.raises(BackendError):
        await backend.get_service_pricing(CALLER, "biz_missing")

    assert len(sink.records) == 1
    assert sink.records[0].tool == "get_service_pricing"
    assert sink.records[0].outcome != "ok"
    assert sink.records[0].reason


async def test_tc060_a_non_object_service_row_is_a_parse_failure() -> None:
    """TC-060 (FR-001/FR-014): a malformed service entry is a parse failure, not a partially
    populated or silently skipped price."""
    body = {**PINNED_PROFILE_BODY, "services": ["not-an-object"]}
    backend = _http_backend(FakeBackendTransport(body=body))

    with pytest.raises(BackendError):
        await backend.get_service_pricing(CALLER, "biz_tester_salon")
