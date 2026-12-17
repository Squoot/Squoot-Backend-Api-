"""A price is said the way the backend says it, and a shut door is said to be shut.

Two small lies this closes. ``price_type`` (``fixed`` | ``from`` | ``free``) was dropped on the
way in, so "from $40" was spoken as "$40" and the caller was quoted a figure the business never
called exact. And a marketplace profile 404 — a business that is unlisted or whose listing is
incomplete — surfaced as "the booking system reported an error; try again in a moment", which
sends the caller back to a door that stays shut.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from concierge.tools import build_tools
from concierge.tools.backend import BackendError
from concierge.tools.backend_http import HttpBackend, HttpxTransport, _price_type
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

CALLER = Principal(user_id="u1", access_token="t")


def _profile(services: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "business": {"id": "biz_1", "currency": "AUD"},
        "location": {"id": "loc_1", "timezone": "Australia/Brisbane"},
        "services": services,
    }


def _backend(status: int, body: Any) -> HttpBackend:
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(status, json=body))
    )
    return HttpBackend(base_url="http://be.test", transport=HttpxTransport(lambda: client))


class TestPriceType:
    @pytest.mark.parametrize("wire", ["fixed", "from", "free"])
    async def test_each_known_type_is_carried_through(self, wire: str) -> None:
        row = {"id": "s", "name": "Cut", "price": 40, "duration_minutes": 30, "price_type": wire}
        (price,) = await _backend(200, _profile([row])).get_service_pricing(CALLER, "biz_1")
        assert price.price_type == wire

    async def test_a_row_with_no_type_reads_as_fixed(self) -> None:
        row = {"id": "s", "name": "Cut", "price": 40, "duration_minutes": 30}
        (price,) = await _backend(200, _profile([row])).get_service_pricing(CALLER, "biz_1")
        assert price.price_type == "fixed"

    @pytest.mark.parametrize("odd", ["range", "", 7, ["from"]])
    def test_a_type_nobody_knows_reads_as_from_the_safe_wrong_answer(self, odd: Any) -> None:
        assert _price_type(odd) == "from"

    async def test_the_model_sees_the_type(self) -> None:
        row = {"id": "s", "name": "Cut", "price": 40, "duration_minutes": 30, "price_type": "from"}
        tools = {
            t.name: t
            for t in build_tools(_backend(200, _profile([row])), handle_store=InMemoryHandleStore())
        }
        result = await tools["get_service_pricing"].ainvoke(
            {"business_id": "biz_1"},
            config={"configurable": {PRINCIPAL_CONFIG_KEY: CALLER, "thread_id": "t"}},
        )
        assert result[0]["price_type"] == "from"


class TestAShutDoor:
    async def test_pricing_for_an_unlisted_business_says_it_is_not_taking_bookings(self) -> None:
        with pytest.raises(BackendError) as exc:
            await _backend(404, {"error": "not found"}).get_service_pricing(CALLER, "biz_1")
        message = str(exc.value)
        assert "isn't taking online bookings" in message
        assert "try again" not in message.replace("instead of trying this one again", "")

    async def test_availability_for_an_unlisted_business_says_the_same(self) -> None:
        from datetime import UTC, datetime

        day = datetime(2026, 9, 19, 12, tzinfo=UTC)
        with pytest.raises(BackendError, match="isn't taking online bookings"):
            await _backend(404, {"error": "not found"}).get_availability(
                CALLER, "biz_1", "Cut", None, day, day
            )

    async def test_any_other_failure_keeps_the_generic_try_again(self) -> None:
        with pytest.raises(BackendError, match="try again"):
            await _backend(500, {"error": "boom"}).get_service_pricing(CALLER, "biz_1")
