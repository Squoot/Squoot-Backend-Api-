"""A day of free slots reaches the model as its earliest few and its last, with the rest counted.

Recorded on dev, 6 Oct 2026: one stylist over three days answered 141 fifteen-minute slots, every
one carrying its own location, zone and two handles. That list was resent on every later model
round of the turn — 10k tokens grew to 41k — to offer the caller two or three times.

So the ``get_availability`` TOOL (never the backend, which keeps returning the whole truth) groups
slots by the venue's local day and shows each day's earliest six plus its last, saying how many
are not listed and between which times. ``from_time``/``to_time`` narrow each day first, so
"after five" still sees every slot after five. These tests drive the REAL tool wrapper and
``HttpBackend`` over ``httpx.MockTransport``.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from concierge.brain.prompt_rules import rule_by_id
from concierge.tools import build_tools
from concierge.tools.backend_http import HttpBackend, HttpxTransport
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

CALLER = Principal(user_id="u1", access_token="t")
THREAD = "slot-cap-thread"
BUSINESS, LOCATION, SERVICE = "biz_glow", "loc_glow", "svc_cut"
DAYS = ("2026-09-19", "2026-09-20", "2026-09-21")
# 08:00 to 19:30 every fifteen minutes: 47 a day, 141 over the three days.
GRID = [f"{h:02d}:{m:02d}" for h in range(8, 20) for m in (0, 15, 30, 45)][:47]
_RAW_IDENTIFIER = re.compile(r"\b(?:biz|loc|svc|stf)_[a-z0-9_]+", re.IGNORECASE)


def _slots(times: list[str]) -> dict[str, Any]:
    return {
        "slots": [
            {"start_at": f"{day}T{t}:00+10:00", "end_at": f"{day}T{t}:00+10:00"}
            for day in DAYS
            for t in times
        ]
    }


class FakeFunnel:
    """The booking funnel's three public reads: profile, service-staff, staff availability."""

    def __init__(self, staff: dict[str, str], times: list[str] | None = None) -> None:
        self.staff = staff  # staff id -> display name
        self.times = GRID if times is None else times
        self.requests: list[httpx.Request] = []

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path.endswith("/profile"):
            return httpx.Response(
                200,
                json={
                    "business": {"id": BUSINESS, "name": "Glow Salon", "currency": "AUD"},
                    "location": {"id": LOCATION, "timezone": "Australia/Brisbane"},
                    "services": [
                        {"id": SERVICE, "name": "Haircut", "price": 50, "duration_minutes": 30}
                    ],
                },
            )
        if path.endswith("/staff"):
            return httpx.Response(
                200, json=[{"id": i, "display_name": n} for i, n in self.staff.items()]
            )
        if path.endswith("/availability"):
            return httpx.Response(200, json=_slots(self.times))
        raise AssertionError(f"unexpected path {path}")

    def backend(self) -> HttpBackend:
        client = httpx.AsyncClient(transport=httpx.MockTransport(self._answer))
        return HttpBackend(base_url="http://be.test", transport=HttpxTransport(lambda: client))


async def _ask(fake: FakeFunnel, store: InMemoryHandleStore | None = None, **extra: str) -> Any:
    tools = {
        t.name: t
        for t in build_tools(
            fake.backend(), handle_store=store if store is not None else InMemoryHandleStore()
        )
    }
    start = datetime(2026, 9, 19, 0, 0, tzinfo=UTC)
    args: dict[str, Any] = {
        "business_id": BUSINESS,
        "service": "Haircut",
        "date_from": start,
        "date_to": start + timedelta(days=2),
        **extra,
    }
    config = {"configurable": {PRINCIPAL_CONFIG_KEY: CALLER, "thread_id": THREAD}}
    return await tools["get_availability"].ainvoke(args, config=config)


def _local_times(day: dict[str, Any]) -> list[str]:
    return [datetime.fromisoformat(s["start_at"]).strftime("%H:%M") for s in day["slots"]]


class TestADayIsCapped:
    async def test_141_slots_over_three_days_come_back_as_at_most_seven_a_day(self) -> None:
        result = await _ask(FakeFunnel({"stf_ruby": "Ruby Nguyen"}))

        assert isinstance(result, dict), result
        assert [d["day"] for d in result["days"]] == [
            "Saturday 2026-09-19",
            "Sunday 2026-09-20",
            "Monday 2026-09-21",
        ]
        for day in result["days"]:
            assert len(day["slots"]) <= 7
            # The earliest six, then the day's last: "latest Friday" is still answerable.
            assert _local_times(day) == [*GRID[:6], "19:30"]

    async def test_every_day_says_how_many_are_not_listed_and_how_to_see_them(self) -> None:
        result = await _ask(FakeFunnel({"stf_ruby": "Ruby Nguyen"}))

        for day in result["days"]:
            note = day["not_listed"]
            assert note.startswith("40 more free times on " + day["day"])
            assert "between 09:30 and 19:15" in note
            assert "`from_time`/`to_time`" in note

    async def test_a_short_day_is_listed_whole_with_nothing_said_about_more(self) -> None:
        result = await _ask(FakeFunnel({"stf_ruby": "Ruby Nguyen"}, times=GRID[:7]))

        for day in result["days"]:
            assert _local_times(day) == GRID[:7]
            assert "not_listed" not in day

    async def test_the_location_and_zone_are_said_once_not_on_every_slot(self) -> None:
        result = await _ask(FakeFunnel({"stf_ruby": "Ruby Nguyen"}))

        assert result["timezone"] == "Australia/Brisbane"
        assert result["location_id"].startswith("h_")
        for day in result["days"]:
            for slot in day["slots"]:
                assert "location_id" not in slot and "timezone" not in slot

    async def test_nothing_free_at_all_is_still_an_empty_list(self) -> None:
        assert await _ask(FakeFunnel({"stf_ruby": "Ruby Nguyen"}, times=[])) == []


class TestHandlesAndMasking:
    async def test_identifiers_still_leave_as_handles_that_resolve(self) -> None:
        store = InMemoryHandleStore()
        result = await _ask(FakeFunnel({"stf_ruby": "Ruby Nguyen"}), store=store)

        assert not _RAW_IDENTIFIER.findall(str(result)), result
        assert await store.resolve(THREAD, result["location_id"]) == LOCATION
        staff = {s["staff_id"] for d in result["days"] for s in d["slots"]}
        assert [await store.resolve(THREAD, h) for h in staff] == ["stf_ruby"]

    async def test_an_unselected_stylist_is_still_masked(self) -> None:
        fake = FakeFunnel({"stf_ruby": "Ruby Nguyen", "stf_grace": "Grace Okafor"})
        result = await _ask(fake)

        names = {s["staff_name"] for d in result["days"] for s in d["slots"]}
        assert names == {"a stylist"}

    async def test_the_selected_stylist_is_named_and_nobody_else(self) -> None:
        fake = FakeFunnel({"stf_ruby": "Ruby Nguyen", "stf_grace": "Grace Okafor"})
        result = await _ask(fake, staff_name="Ruby Nguyen")

        names = {s["staff_name"] for d in result["days"] for s in d["slots"]}
        assert "Ruby Nguyen" in names
        assert "Grace Okafor" not in names


class TestATimeWindow:
    async def test_the_window_filters_before_the_cap(self) -> None:
        """Capped first, "after five" would see only the day's last slot."""
        result = await _ask(
            FakeFunnel({"stf_ruby": "Ruby Nguyen"}), from_time="17:00", to_time="21:00"
        )

        for day in result["days"]:
            assert _local_times(day) == [
                "17:00",
                "17:15",
                "17:30",
                "17:45",
                "18:00",
                "18:15",
                "19:30",
            ]
            assert day["not_listed"].startswith("4 more free times on ")
            assert "between 18:30 and 19:15" in day["not_listed"]

    async def test_the_window_end_is_exclusive(self) -> None:
        result = await _ask(
            FakeFunnel({"stf_ruby": "Ruby Nguyen"}), from_time="16:00", to_time="17:00"
        )

        for day in result["days"]:
            assert _local_times(day) == ["16:00", "16:15", "16:30", "16:45"]

    async def test_a_window_nothing_falls_in_says_times_exist_outside_it(self) -> None:
        result = await _ask(
            FakeFunnel({"stf_ruby": "Ruby Nguyen"}), from_time="20:00", to_time="23:59"
        )

        assert isinstance(result, dict), result
        assert result["days"] == []
        assert "141 free times" in result["outside_window"]
        assert "20:00" in result["outside_window"] and "23:59" in result["outside_window"]

    @pytest.mark.parametrize(
        ("window", "said"),
        [
            ({"from_time": "17:00"}, "go together"),
            ({"to_time": "17:00"}, "go together"),
            ({"from_time": "five", "to_time": "21:00"}, "HH:MM"),
            ({"from_time": "21:00", "to_time": "17:00"}, "before"),
        ],
    )
    async def test_a_malformed_window_is_refused_and_nothing_is_asked(
        self, window: dict[str, str], said: str
    ) -> None:
        fake = FakeFunnel({"stf_ruby": "Ruby Nguyen"})
        result = await _ask(fake, **window)

        assert isinstance(result, str), result
        assert said in result
        assert fake.requests == [], "a malformed window reached the booking system"


class TestThePromptKnowsATimeCanBeUnlisted:
    """Rules in pairs: both rules that send the model to offer times must say an unlisted time is
    asked about again, never called taken."""

    @pytest.mark.parametrize(
        "rule_id",
        [
            # `voice_register.offer-at-most-a-few-times` was merged away (2026-12-12): the
            # shared rule below holds it for both modalities.
            "proposing.offer-a-concrete-alternative-when-unavailable",
        ],
    )
    def test_an_unlisted_time_is_asked_again_with_a_window(self, rule_id: str) -> None:
        text = rule_by_id(rule_id).text
        assert "not listed" in text
        assert "`from_time`/`to_time`" in text

    def test_an_unreturned_time_is_still_never_offered(self) -> None:
        # Merged into the every-fact rule (2026-12-12 streamline).
        text = rule_by_id("grounding.every-fact-comes-from-a-tool-in-this-conversation").text
        assert "Never offer a time no tool has returned to you as free" in text

    def test_the_tool_tells_the_model_the_same(self) -> None:
        from concierge.tools.backend import StubBackend

        description = {t.name: t.description for t in build_tools(StubBackend())}[
            "get_availability"
        ]
        assert "`from_time`" in description and "not_listed" in description
