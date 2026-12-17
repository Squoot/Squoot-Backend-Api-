"""A search can cover a few days: "next week" is a range, not one day and not no day at all.

Local e2e on a9d2cae (12 Oct 2026): asked for a haircut next week, the brain had only a single
``date`` to give ``search_providers``. It searched with none, then sent a day in April, and the
window check refused it. The booking system's search takes ONE day (``date`` plus optional
``from_time``/``to_time``), so a range is asked one day at a time, here on the AI side: at most 7
days, merged into one shortlist, each venue listed once at the earliest day someone is free there.

These drive the REAL tool wrapper and ``HttpBackend`` over ``httpx.MockTransport``, asserting on the
requests httpx actually sent. Every refusal is checked to have searched NOTHING.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime, timedelta, tzinfo
from typing import Any, Self

import httpx
import pytest

import concierge.tools as tools_module
from concierge.config import TIMEZONE_CONFIG_KEY
from concierge.tools import SEARCH_GIVES_NO_TIMES
from concierge.tools.backend import StubBackend
from tests.unit.test_category_search import FakeSquoot, _config, _row, _search

TODAY = datetime.now(UTC).date()
# "Next week", always ahead of today's date in every zone and well inside the horizon.
START = TODAY + timedelta(days=2)
END = START + timedelta(days=6)
WEEK = [START + timedelta(days=n) for n in range(7)]


def _label(day: date) -> str:
    return f"{day.strftime('%A')} {day.isoformat()}"


class _FakeSquootByDay(FakeSquoot):
    """The search route answering each ``date`` with its own rows, as the real one does: only the
    venues with someone free that day come back."""

    def __init__(self, rows_by_day: dict[str, list[dict[str, Any]]], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.rows_by_day = rows_by_day
        self.failing_days: set[str] = set()

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path != "/v1/search/businesses":
            return super().handler(request)
        self.requests.append(request)
        day = request.url.params.get("date", "")
        if day in self.failing_days:
            return httpx.Response(500, json={"error": "internal"})
        rows = self.rows_by_day.get(day, [])
        return httpx.Response(
            200,
            json={
                "items": rows,
                "pgs": 1,
                "cnt": len(rows),
                "radius_km": 5,
                "place": self._place_for(request.url.params),
            },
        )

    @property
    def searched_days(self) -> list[str]:
        return [
            r.url.params["date"]
            for r in self.calls("/v1/search/businesses")
            if r not in self.probes
        ]


def _merging_fake() -> _FakeSquootByDay:
    """Monday: 3 and 1. Tuesday: 1 again and 2. Thursday: 4. Nobody the other days."""
    return _FakeSquootByDay(
        {
            WEEK[0].isoformat(): [_row(3), _row(1)],
            WEEK[1].isoformat(): [_row(1), _row(2)],
            WEEK[3].isoformat(): [_row(4)],
        }
    )


class TestARangeIsAskedOneDayAtATime:
    async def test_next_week_is_seven_searches_one_per_day(self) -> None:
        fake = _merging_fake()
        await _search(
            fake.backend(),
            category="Barbershops",
            date_from=START.isoformat(),
            date_to=END.isoformat(),
        )
        assert sorted(fake.searched_days) == [day.isoformat() for day in WEEK]

    async def test_each_day_carries_the_same_times(self) -> None:
        fake = _merging_fake()
        await _search(
            fake.backend(),
            category="Barbershops",
            date_from=START.isoformat(),
            date_to=END.isoformat(),
            from_time="12:00",
            to_time="17:00",
        )
        sent = [r for r in fake.calls("/v1/search/businesses") if r not in fake.probes]
        assert len(sent) == 7
        assert {(r.url.params["from_time"], r.url.params["to_time"]) for r in sent} == {
            ("12:00", "17:00")
        }
        # Everything else about the search is the same on every day.
        shared = [
            {k: v for k, v in r.url.params.items() if k not in {"date", "from_time", "to_time"}}
            for r in sent
        ]
        assert all(params == shared[0] for params in shared)
        assert shared[0]["category_id"] == "cat-barber"

    async def test_a_range_of_one_day_is_one_search(self) -> None:
        fake = _merging_fake()
        await _search(
            fake.backend(),
            category="Barbershops",
            date_from=START.isoformat(),
            date_to=START.isoformat(),
        )
        assert fake.searched_days == [START.isoformat()]

    async def test_the_days_are_asked_concurrently_but_a_few_at_a_time(self) -> None:
        in_flight = 0
        most = 0

        class _Slow(_FakeSquootByDay):
            async def handler(self, request: httpx.Request) -> httpx.Response:  # type: ignore[override]
                nonlocal in_flight, most
                if request.url.path != "/v1/search/businesses":
                    return super().handler(request)
                in_flight += 1
                most = max(most, in_flight)
                await asyncio.sleep(0.02)
                in_flight -= 1
                return super().handler(request)

        fake = _Slow({})
        await _search(
            fake.backend(),
            category="Barbershops",
            date_from=START.isoformat(),
            date_to=END.isoformat(),
        )
        assert len(fake.searched_days) == 7
        assert 1 < most <= 4, f"{most} day searches were in flight at once"

    async def test_one_day_failing_fails_the_search_rather_than_hiding_that_day(self) -> None:
        """A shortlist missing a day would read as "nobody free" on it. It is not reported."""
        fake = _merging_fake()
        fake.failing_days.add(WEEK[2].isoformat())
        result = await _search(
            fake.backend(),
            category="Barbershops",
            date_from=START.isoformat(),
            date_to=END.isoformat(),
        )
        assert isinstance(result, str), result


class TestTheDaysMergeIntoOneShortlist:
    async def _week(self) -> dict[str, Any]:
        result = await _search(
            _merging_fake().backend(),
            category="Barbershops",
            date_from=START.isoformat(),
            date_to=END.isoformat(),
        )
        assert isinstance(result, dict), result
        return result

    async def test_venues_come_in_order_of_their_earliest_free_day_each_listed_once(self) -> None:
        providers = (await self._week())["providers"]
        assert [p["name"] for p in providers] == ["Barber 3", "Barber 1", "Barber 2", "Barber 4"]

    async def test_each_venue_says_its_first_free_day(self) -> None:
        providers = (await self._week())["providers"]
        assert {p["name"]: p["first_free_day"] for p in providers} == {
            "Barber 3": _label(WEEK[0]),
            "Barber 1": _label(WEEK[0]),
            "Barber 2": _label(WEEK[1]),
            "Barber 4": _label(WEEK[3]),
        }

    async def test_the_say_back_states_the_range_and_counts_each_venue_once(self) -> None:
        searched = (await self._week())["searched"]
        assert f"from {_label(START)} to {_label(END)}" in searched
        assert "Found 4 venues" in searched
        assert "first_free_day" in searched
        assert SEARCH_GIVES_NO_TIMES in searched

    async def test_a_week_with_nobody_free_is_nobody_free_not_no_venues(self) -> None:
        result = await _search(
            _FakeSquootByDay({}).backend(),
            category="Barbershops",
            date_from=START.isoformat(),
            date_to=END.isoformat(),
        )
        assert "Nobody was free then" in result["searched"]


class TestASingleDayIsUnchanged:
    async def test_a_single_date_is_one_search_with_no_first_free_day(self) -> None:
        fake = _merging_fake()
        result = await _search(fake.backend(), category="Barbershops", date=START.isoformat())
        assert fake.searched_days == [START.isoformat()]
        assert [p["name"] for p in result["providers"]] == ["Barber 3", "Barber 1"]
        assert all("first_free_day" not in p for p in result["providers"])
        assert f"with someone free on {_label(START)} within" in result["searched"]


class TestABadRangeIsRefusedBeforeAnythingIsSearched:
    async def _refused(self, **window: str) -> str:
        fake = _merging_fake()
        result = await _search(fake.backend(), category="Barbershops", **window)
        assert isinstance(result, str), result
        assert "Nothing was searched" in result
        assert fake.calls("/v1/search/businesses") == [], "a bad range reached the route"
        return result

    async def test_an_inverted_range(self) -> None:
        refusal = await self._refused(date_from=END.isoformat(), date_to=START.isoformat())
        assert "on or before" in refusal

    async def test_more_than_seven_days(self) -> None:
        refusal = await self._refused(
            date_from=START.isoformat(), date_to=(START + timedelta(days=7)).isoformat()
        )
        assert "at most 7 days" in refusal

    async def test_half_a_range(self) -> None:
        assert "go together" in await self._refused(date_from=START.isoformat())
        assert "go together" in await self._refused(date_to=END.isoformat())

    async def test_a_day_and_a_range_at_once(self) -> None:
        refusal = await self._refused(
            date=START.isoformat(), date_from=START.isoformat(), date_to=END.isoformat()
        )
        assert "not both" in refusal

    async def test_an_unreadable_range_day(self) -> None:
        refusal = await self._refused(date_from="next Monday", date_to=END.isoformat())
        assert "YYYY-MM-DD" in refusal

    async def test_a_range_that_starts_in_the_past(self) -> None:
        refusal = await self._refused(
            date_from=(TODAY - timedelta(days=5)).isoformat(),
            date_to=(TODAY + timedelta(days=1)).isoformat(),
        )
        assert "already passed" in refusal

    async def test_a_range_that_runs_past_the_horizon(self) -> None:
        last = TODAY + timedelta(days=tools_module.SEARCH_WINDOW_HORIZON_DAYS + 2)
        refusal = await self._refused(
            date_from=(last - timedelta(days=3)).isoformat(), date_to=last.isoformat()
        )
        assert "60 days" in refusal


# Monday 12 October 2026, 22:00 in Brisbane: still Monday there, already Monday in UTC.
_NOW = datetime(2026, 10, 12, 12, 0, tzinfo=UTC)


class _Pinned(datetime):
    @classmethod
    def now(cls, tz: tzinfo | None = None) -> Self:
        pinned = _NOW.astimezone(tz) if tz is not None else _NOW
        return cls.fromtimestamp(pinned.timestamp(), tz=pinned.tzinfo)


class TestAPastDayRefusalSaysWhatDayItIs:
    """Local e2e on a9d2cae: the brain sent 2026-04-06 on 12 October. Told only "it has passed",
    it has nothing to correct itself with; told today's date, it does."""

    @pytest.fixture(autouse=True)
    def _pin(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(tools_module, "datetime", _Pinned)

    async def test_it_quotes_today_in_the_callers_zone(self) -> None:
        fake = FakeSquoot()
        config = _config()
        config["configurable"][TIMEZONE_CONFIG_KEY] = "Australia/Brisbane"
        result = await _search(fake.backend(), config, category="Barbershops", date="2026-04-06")
        assert isinstance(result, str), result
        assert "That date is in the past: today is Monday 12 October 2026" in result
        assert "2026-04-06" in result and "Nothing was searched" in result
        assert fake.calls("/v1/search/businesses") == []

    async def test_the_callers_zone_can_already_be_tomorrow(self) -> None:
        """Auckland is 13 hours ahead: at 12:00 UTC on the 12th it is already Tuesday the 13th."""
        config = _config()
        config["configurable"][TIMEZONE_CONFIG_KEY] = "Pacific/Auckland"
        result = await _search(
            FakeSquoot().backend(), config, date="2026-04-06", category="Barbershops"
        )
        assert "today is Tuesday 13 October 2026" in result

    async def test_with_no_zone_known_it_says_utc(self) -> None:
        result = await _search(FakeSquoot().backend(), category="Barbershops", date="2026-04-06")
        assert "today is Monday 12 October 2026 (UTC)" in result

    async def test_a_range_in_the_past_quotes_today_too(self) -> None:
        result = await _search(
            FakeSquoot().backend(),
            category="Barbershops",
            date_from="2026-04-06",
            date_to="2026-04-10",
        )
        assert "today is Monday 12 October 2026" in result


async def test_the_stub_accepts_a_range_for_signature_parity() -> None:
    result = await _search(
        StubBackend(),
        category="Barbershops",
        date_from=START.isoformat(),
        date_to=END.isoformat(),
    )
    assert not isinstance(result, str), result
