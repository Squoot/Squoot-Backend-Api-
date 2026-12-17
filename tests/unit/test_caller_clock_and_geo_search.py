"""The caller's clock, and searching where the caller actually is.

Both behaviours here come from one recorded call (session 5a20967e, 15 Sep 2026) in which the
concierge failed twice against a backend that was working correctly:

1. Asked for "this Friday", it had no date at all. ``current_date`` could not help — with no
   business chosen it falls back to resolving a prose AREA, and ``HttpBackend.area_timezone``
   raises because squoot_be has no geocoding route. So the agent guessed aloud ("if today is 15
   September 2026...") and asked the CALLER to confirm the calendar.
2. It searched for providers by sending "West End Brisbane", then "Brisbane", as ``q``. That
   parameter matches ``b.name ILIKE`` and nothing else, so all three searches returned a correct,
   well-formed empty result — and the caller was told there were no providers, while eight listed
   Brisbane businesses (one of them *West End* Hair Studio) sat in the database.

Neither was a backend bug, which is why both fixes are here. The tests below pin the two rules
that prevent a recurrence: the date is SEEDED (never asked for), and search is bounded by the
caller's COORDINATES (never by a place name in ``q``).
"""

from __future__ import annotations

from typing import Any

from concierge.api.events import VoiceContext
from concierge.voice_preload import VoicePreload, build_seed_conversation_items


def _preload(**kwargs: Any) -> VoicePreload:
    base: dict[str, Any] = {"display_name": "Brian", "bookings": ()}
    base.update(kwargs)
    return VoicePreload(**base)


def _seed_text(preload: VoicePreload) -> str:
    """The prose the fast agent actually receives, not the dataclass it was built from."""
    items = build_seed_conversation_items(preload, instructions="INSTRUCTIONS")
    assert len(items) == 2, "a preload always seeds instructions + one context item"
    return items[1].content[0].text


class TestTheDateIsSeeded:
    def test_the_seed_states_todays_date_so_the_agent_never_has_to_ask(self) -> None:
        text = _seed_text(
            _preload(
                current_date="2026-09-15",
                weekday="Tuesday",
                timezone="Australia/Brisbane",
                timezone_source="profile",
            )
        )
        assert "2026-09-15" in text
        assert "Tuesday" in text
        assert "Australia/Brisbane" in text

    def test_the_seed_says_where_the_clock_came_from(self) -> None:
        """The provenance is the load-bearing half: a profile zone is the caller's own, a device
        zone is unverified, and UTC may be a whole day out. An agent told only the date cannot
        know how much to trust it."""
        profile = _seed_text(
            _preload(
                current_date="2026-09-15", timezone="Australia/Brisbane", timezone_source="profile"
            )
        )
        assert "profile" in profile

        device = _seed_text(
            _preload(
                current_date="2026-09-15",
                timezone="Australia/Brisbane",
                timezone_source="caller_device",
            )
        )
        assert "unverified" in device

        utc = _seed_text(_preload(current_date="2026-09-15", timezone="UTC", timezone_source="utc"))
        assert "no timezone is known" in utc

    def test_the_seed_still_defers_to_the_business_location_before_a_hold(self) -> None:
        """Seeding a date must not license booking against it. The caller's clock and the
        business's can disagree about what day it is, and the business's is the one a booking is
        actually made against."""
        text = _seed_text(
            _preload(
                current_date="2026-09-15", timezone="Australia/Brisbane", timezone_source="profile"
            )
        )
        assert "business" in text.lower()

    def test_no_date_seeds_the_same_item_as_before_rather_than_a_sentence_about_nothing(
        self,
    ) -> None:
        """A context endpoint that resolved no date at all (or an older one that has no such
        field) must degrade to exactly the pre-existing behaviour — not to prose telling the agent
        the day is unknown, which invites it to raise the subject with the caller."""
        text = _seed_text(_preload())
        assert "Brian" in text
        assert "Today is" not in text


class TestTheEnvelopeCarriesTheClock:
    def test_the_date_fields_default_to_absent(self) -> None:
        """Every field is optional so an endpoint that cannot resolve a zone still serializes."""
        envelope = VoiceContext(display_name=None, bookings=[])
        assert envelope.current_date is None
        assert envelope.timezone_source is None


class TestSearchIsBoundedByTheCallersPosition:
    """The rule that keeps a place name out of ``q``.

    ``q`` matches the business NAME (``repository.go``: ``b.name ILIKE $2``). Geography is a
    separate axis — ``lat``/``lng``/``radius_km`` over PostGIS. Sending "Brisbane" as ``q`` is not
    a near-miss; it is a category error that returns zero rows every time.
    """

    def test_the_callers_coordinates_become_geo_parameters_not_a_query_string(self) -> None:
        sent: dict[str, Any] = {}

        class _Recorder:
            async def _get(self, _tool: str, _path: str, _principal: Any, **params: Any) -> Any:
                sent.update(params)
                return []

        from concierge.tools.backend_http import HttpBackend

        recorder = _Recorder()
        backend = HttpBackend.__new__(HttpBackend)
        backend._get = recorder._get  # type: ignore[method-assign]

        import asyncio

        asyncio.run(backend.search_providers(object(), "", None, near=(-27.4833, 153.0117)))

        assert sent["lat"] == -27.4833
        assert sent["lng"] == 153.0117
        assert sent["radius_km"] > 0
        # The incident in one assertion: a location must never travel as a name filter.
        assert "q" not in sent

    def test_an_empty_query_is_omitted_rather_than_sent_as_a_blank_name_filter(self) -> None:
        sent: dict[str, Any] = {}

        class _Recorder:
            async def _get(self, _tool: str, _path: str, _principal: Any, **params: Any) -> Any:
                sent.update(params)
                return []

        from concierge.tools.backend_http import HttpBackend

        backend = HttpBackend.__new__(HttpBackend)
        backend._get = _Recorder()._get  # type: ignore[method-assign]

        import asyncio

        asyncio.run(backend.search_providers(object(), "", None))
        assert "q" not in sent
        # Nothing to bound it by either: no origin of any kind is invented.
        assert not {"lat", "lng", "place", "radius_km"} & sent.keys()

    def test_a_named_business_still_rides_as_q(self) -> None:
        """The fix must not remove name search — a caller who says "Fortitude Hair Co." is naming
        a business, and that is exactly what ``q`` is for."""
        sent: dict[str, Any] = {}

        class _Recorder:
            async def _get(self, _tool: str, _path: str, _principal: Any, **params: Any) -> Any:
                sent.update(params)
                return []

        from concierge.tools.backend_http import HttpBackend

        backend = HttpBackend.__new__(HttpBackend)
        backend._get = _Recorder()._get  # type: ignore[method-assign]

        import asyncio

        asyncio.run(backend.search_providers(object(), "Fortitude Hair Co.", None))
        assert sent["q"] == "Fortitude Hair Co."


class TestOneBadRowDoesNotLoseTheRest:
    """Partial enrichment failure is an ordinary state of real marketplace data.

    ``search_providers`` enriches each result with a second call to the marketplace profile route,
    and that route 404s for a business whose required core data is incomplete
    (``publish.go::GetListingStatus`` demotes such a business on read). Observed against the real
    backend: all eight seeded Brisbane businesses had zero gallery images, so the first profile
    read unlisted them and the search raised — the caller would have been told there were no
    providers at all, which is indistinguishable from the backend being down.
    """

    @staticmethod
    def _backend(profile_results: list[Any]) -> Any:
        from concierge.tools.backend_http import HttpBackend

        rows = [
            {"business_id": f"b{i}", "name": f"Salon {i}", "distance_km": float(i)}
            for i in range(len(profile_results))
        ]
        calls = iter(profile_results)

        async def _get(_tool: str, path: str, _principal: Any, **_params: Any) -> Any:
            if "profile" not in path:
                return rows
            outcome = next(calls)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        backend = HttpBackend.__new__(HttpBackend)
        backend._get = _get  # type: ignore[method-assign]
        return backend

    @staticmethod
    def _profile() -> dict[str, Any]:
        return {
            "location": {"id": "loc_1", "timezone": "Australia/Brisbane"},
            "locations": [{"id": "loc_1", "timezone": "Australia/Brisbane"}],
        }

    def test_a_single_unreadable_profile_does_not_discard_the_readable_ones(self) -> None:
        import asyncio

        from concierge.tools.backend import BackendError

        backend = self._backend([BackendError("404"), self._profile(), self._profile()])
        found = asyncio.run(backend.search_providers(object(), "", None))

        # The incident in one assertion: two good results survive one bad neighbour.
        assert len(found) == 2
        assert [p.name for p in found] == ["Salon 1", "Salon 2"]

    def test_every_profile_failing_raises_rather_than_reporting_an_empty_area(self) -> None:
        """ "Nothing there" and "could not read it" are different answers, and the caller must not
        be told the first when the second is true."""
        import asyncio

        import pytest

        from concierge.tools.backend import BackendError

        backend = self._backend([BackendError("404"), BackendError("404")])
        with pytest.raises(BackendError):
            asyncio.run(backend.search_providers(object(), "", None))

    def test_a_genuinely_empty_search_is_still_an_empty_list_not_an_error(self) -> None:
        """An area with no businesses is an ANSWER (EC-008). Only rows that existed and could not
        be read are a failure."""
        import asyncio

        backend = self._backend([])
        assert asyncio.run(backend.search_providers(object(), "", None)) == []
