"""A search can say WHEN: only venues with someone free in that window come back.

Recorded on dev, 6 Oct 2026: a caller asked for a haircut in New York and the concierge searched
with no time at all, picked Glow Salon, then read availability one staff member at a time. The
booking system's own search already takes ``date``/``from_time``/``to_time`` and DROPS every venue
where nobody is free then (``squoot_be internal/search/service.go``) — the concierge never sent it.

A general search is WHERE + WHAT + WHEN. These tests drive the REAL tool wrapper and ``HttpBackend``
over ``httpx.MockTransport``, asserting on the query string httpx actually built — and, for every
malformed window, that NOTHING was searched: the route answers a past or too-distant date with no
venues rather than an error, and an empty town is the worst thing a model can be told.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from concierge.tools import SEARCH_GIVES_NO_TIMES
from concierge.tools.backend import StubBackend
from tests.unit.test_category_search import NEWSTEAD_QLD, NEWSTEAD_TAS, FakeSquoot, _search

TOMORROW = (datetime.now(UTC).date() + timedelta(days=1)).isoformat()


class TestTheWindowReachesTheRoute:
    async def test_a_day_and_times_are_sent_as_the_routes_own_params(self) -> None:
        fake = FakeSquoot()
        await _search(
            fake.backend(),
            category="Barbershops",
            date=TOMORROW,
            from_time="12:00",
            to_time="17:00",
        )
        assert fake.search["date"] == TOMORROW
        assert fake.search["from_time"] == "12:00"
        assert fake.search["to_time"] == "17:00"

    async def test_a_day_alone_searches_the_whole_day(self) -> None:
        fake = FakeSquoot()
        await _search(fake.backend(), category="Barbershops", date=TOMORROW)
        assert fake.search["date"] == TOMORROW
        assert "from_time" not in fake.search and "to_time" not in fake.search

    async def test_a_single_digit_hour_is_sent_zero_padded(self) -> None:
        fake = FakeSquoot()
        await _search(
            fake.backend(), category="Barbershops", date=TOMORROW, from_time="9:00", to_time="12:00"
        )
        assert fake.search["from_time"] == "09:00"

    async def test_no_window_sends_no_window(self) -> None:
        fake = FakeSquoot()
        await _search(fake.backend(), category="Barbershops")
        assert not {"date", "from_time", "to_time"} & fake.search.keys()

    async def test_the_place_probe_never_carries_the_window(self) -> None:
        """The one-row point search only asks which state the caller is in, to choose between two
        Newsteads; a window there could drop the very row it reads the state from."""
        fake = FakeSquoot(suggest=[NEWSTEAD_TAS, NEWSTEAD_QLD])
        await _search(fake.backend(), area="Newstead", category="Barbershops", date=TOMORROW)
        [probe] = fake.probes  # the probe really fired: this test is not vacuous
        assert "date" not in probe.url.params
        assert fake.search["date"] == TOMORROW


class TestTheSayBackStatesTheWindow:
    async def test_it_names_the_window_in_venue_local_time(self) -> None:
        result = await _search(
            FakeSquoot().backend(),
            category="Barbershops",
            date=TOMORROW,
            from_time="12:00",
            to_time="17:00",
        )
        searched = result["searched"]
        assert "with someone free on " in searched and TOMORROW in searched
        assert "between 12:00 and 17:00 (each venue's local time)" in searched

    async def test_a_hit_is_not_yet_a_time_to_offer(self) -> None:
        """The route's check is "anyone there has a free half-hour" — not this treatment."""
        result = await _search(FakeSquoot().backend(), category="Barbershops", date=TOMORROW)
        assert SEARCH_GIVES_NO_TIMES in result["searched"]

    async def test_empty_with_a_window_is_nobody_free_not_no_venues(self) -> None:
        result = await _search(FakeSquoot(rows=[]).backend(), category="Barbershops", date=TOMORROW)
        searched = result["searched"]
        assert "Nobody was free then" in searched
        assert "says nothing about whether there are venues there" in searched
        assert "offer to look wider" not in searched, "it read as an empty area"

    async def test_empty_because_the_time_has_gone_still_leads_to_a_shortlist(self) -> None:
        """A window already past today answers nobody free. Eval at ecf43a6: the model then asked
        only "tomorrow?" and named no venue, so the say-back sends it to search without the time."""
        result = await _search(FakeSquoot(rows=[]).backend(), category="Barbershops", date=TOMORROW)
        searched = result["searched"]
        assert "already passed today" in searched
        assert "search again without it" in searched
        assert "still gets a shortlist" in searched

    async def test_without_a_window_nothing_about_free_is_said(self) -> None:
        result = await _search(FakeSquoot().backend(), category="Barbershops")
        assert "free" not in result["searched"]


class TestAMalformedWindowIsRefusedBeforeAnythingIsSearched:
    async def _refused(self, **window: str) -> str:
        fake = FakeSquoot()
        result = await _search(fake.backend(), category="Barbershops", **window)
        assert isinstance(result, str), result
        assert "Nothing was searched" in result
        assert fake.calls("/v1/search/businesses") == [], "a malformed window reached the route"
        return result

    async def test_times_without_a_day(self) -> None:
        assert "`date`" in await self._refused(from_time="12:00", to_time="17:00")

    async def test_one_time_without_the_other(self) -> None:
        assert "go together" in await self._refused(date=TOMORROW, from_time="12:00")

    async def test_an_unreadable_day(self) -> None:
        assert "YYYY-MM-DD" in await self._refused(date="Friday")

    async def test_an_unreadable_time(self) -> None:
        assert "HH:MM" in await self._refused(date=TOMORROW, from_time="noon", to_time="17:00")

    async def test_a_window_that_ends_before_it_starts(self) -> None:
        assert "before" in await self._refused(date=TOMORROW, from_time="17:00", to_time="12:00")

    async def test_a_day_that_has_passed(self) -> None:
        past = (datetime.now(UTC).date() - timedelta(days=5)).isoformat()
        assert "already passed" in await self._refused(date=past)

    async def test_a_day_beyond_what_the_booking_system_knows(self) -> None:
        far = (datetime.now(UTC).date() + timedelta(days=90)).isoformat()
        assert "60 days" in await self._refused(date=far)

    async def test_yesterday_in_utc_is_still_today_somewhere(self) -> None:
        """A venue behind UTC can still be on yesterday's date: one day of slack, not a refusal."""
        fake = FakeSquoot()
        yesterday = (datetime.now(UTC).date() - timedelta(days=1)).isoformat()
        await _search(fake.backend(), category="Barbershops", date=yesterday)
        assert fake.search["date"] == yesterday


async def test_the_stub_accepts_a_window_for_signature_parity() -> None:
    result = await _search(StubBackend(), category="Barbershops", date=TOMORROW)
    assert not isinstance(result, str), result
