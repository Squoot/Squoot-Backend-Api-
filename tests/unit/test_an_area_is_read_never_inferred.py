"""Where a business is comes off its profile, or is not said at all.

Recorded call, 15 Sep 2026. Asked for a barber, the concierge offered "New Farm Barbers — around
New Farm / Newstead area". `Provider.area` was null on every row: search enriches each result off
the marketplace profile route and simply never read the city out of it. With nothing to say, the
model said something anyway — and the only place a suburb appeared in that turn was inside the
business's own NAME.

That is the same invention INV-003 forbids everywhere else, wearing the clothes of harmless
colour. Both halves are fixed here: the area is now READ from the profile already in hand (no
extra call), and when there is none the agent must say nothing about where rather than infer one.

What the backend actually stores is coarse — `city` is "Brisbane", `region` is "QLD", and there is
no suburb column at all; "New Farm" exists only in the business name. "Brisbane" is less than a
caller might like and is the finest thing that is true.
"""

from __future__ import annotations

import asyncio
from typing import Any

from concierge.tools.backend_http import _profile_area


def _profile(**location: Any) -> dict[str, Any]:
    base: dict[str, Any] = {"id": "loc_1", "timezone": "Australia/Brisbane"}
    base.update(location)
    return {"location": base}


class TestTheAreaIsReadOffTheProfile:
    def test_a_city_becomes_the_area(self) -> None:
        assert _profile_area(_profile(city="Brisbane")) == "Brisbane"

    def test_a_region_qualifies_the_city(self) -> None:
        assert _profile_area(_profile(city="Brisbane", region="QLD")) == "Brisbane, QLD"

    def test_a_region_equal_to_the_city_is_not_repeated(self) -> None:
        """Some rows carry the same value twice; "London, London" helps nobody."""
        assert _profile_area(_profile(city="London", region="london")) == "London"

    def test_no_city_is_no_area_rather_than_a_guess(self) -> None:
        """The incident in one assertion: absent must stay absent."""
        assert _profile_area(_profile()) is None
        assert _profile_area(_profile(city="   ")) is None

    def test_the_street_address_is_never_used_as_an_area(self) -> None:
        """An area is the rough where a concierge says out loud, not a location. A street address
        is both too precise to speak and not what was asked for."""
        area = _profile_area(_profile(address_line1="7 Brunswick Street", postal_code="4005"))
        assert area is None

    def test_an_unreadable_payload_is_no_area_rather_than_an_error(self) -> None:
        """A missing city is an address with no city, not a failure — unlike the id or the
        timezone, which `_parse_profile_location` raises for. A provider with no area is still
        perfectly bookable."""
        assert _profile_area(None) is None
        assert _profile_area({"location": "not a dict"}) is None


class TestSearchPutsTheAreaOnTheProvider:
    def test_the_area_reaches_the_provider_without_a_second_call(self) -> None:
        """Asserted through the real search path: the profile is already fetched for the location
        id and timezone, so the area costs nothing extra."""
        from concierge.tools.backend_http import HttpBackend

        rows = [{"business_id": "b1", "name": "New Farm Barbers", "distance_km": 3.9}]
        calls: list[str] = []

        async def _get(_tool: str, path: str, _principal: Any, **_params: Any) -> Any:
            calls.append(path)
            if "profile" not in path:
                return rows
            return {
                "location": {
                    "id": "loc_1",
                    "timezone": "Australia/Brisbane",
                    "city": "Brisbane",
                    "region": "QLD",
                }
            }

        backend = HttpBackend.__new__(HttpBackend)
        backend._get = _get  # type: ignore[method-assign]

        found = asyncio.run(backend.search_providers(object(), "", None))

        assert [p.area for p in found] == ["Brisbane, QLD"]
        # One search + one profile. The area rides the call that was already being made.
        assert len(calls) == 2

    def test_a_location_with_no_city_yields_a_provider_with_no_area(self) -> None:
        from concierge.tools.backend_http import HttpBackend

        async def _get(_tool: str, path: str, _principal: Any, **_params: Any) -> Any:
            if "profile" not in path:
                return [{"business_id": "b1", "name": "New Farm Barbers"}]
            return {"location": {"id": "loc_1", "timezone": "Australia/Brisbane"}}

        backend = HttpBackend.__new__(HttpBackend)
        backend._get = _get  # type: ignore[method-assign]

        found = asyncio.run(backend.search_providers(object(), "", None))
        assert found[0].area is None
        # The name still carries a suburb. That is not an area, and nothing may read it as one.
        assert found[0].name == "New Farm Barbers"


class TestThePromptForbidsInventingOne:
    @staticmethod
    def _rule() -> str:
        from concierge.brain.prompt_rules import RULES

        # Since the 2026-12-12 streamline the shortlist's wording lives in the find-one rule.
        return next(r.text for r in RULES if r.id == "discovery.no-provider-named-means-find-one")

    def test_no_area_means_say_nothing_about_where(self) -> None:
        assert "only from the result" in self._rule()

    def test_a_suburb_is_never_read_out_of_a_business_name(self) -> None:
        rule = self._rule()
        assert "never read out of its NAME" in rule
        assert "New Farm Barbers" in rule
