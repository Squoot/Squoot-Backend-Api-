"""Opening hours and closed days: contracts, stub, HTTP, capability/tool, and real graph.

Owner rule (2026-12-12): everything the concierge says must come from facts; no made-up
information; if a tool lacks a fact, add the capability. Covers golden cases BK-14 / PT-04
("closed Sundays" vs "fully booked Saturday") and PT-03 (never guess hours when not listed).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from concierge.brain.graph import build_graph
from concierge.config import LOCATION_CONFIG_KEY, get_settings
from concierge.evals.grading.fixture_v3 import V3_OTHER_SLOTS, V3_SLOTS, GoldenV3Backend
from concierge.tools import (
    CALENDAR_WRITE_TOOLS,
    ROUTINE_TOOLS,
    SIDE_EFFECTING_TOOLS,
    TOOL_SCOPES,
    build_tools,
    capabilities,
)
from concierge.tools.backend import _BUSINESS_HOURS, BackendError, StubBackend
from concierge.tools.backend_http import (
    BackendStatusError,
    HttpBackend,
    _parse_opening_hours,
)
from concierge.tools.contracts import (
    HolidayClosure,
    OpeningHours,
    OpeningHoursStatus,
    OpeningInterval,
    SpecialHours,
    Weekday,
)
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

BRISBANE = ZoneInfo("Australia/Brisbane")
USER = Principal(user_id="u1")
BK14_NOW = datetime(2026, 7, 18, 0, 0, tzinfo=UTC)  # Sat 18 Jul 2026 10:00 Australia/Brisbane


def _config(
    thread: str = "u1:hours",
    *,
    principal: Principal | None = USER,
    location: tuple[float, float] | None = None,
) -> RunnableConfig:
    configurable: dict[str, Any] = {"thread_id": thread}
    if principal is not None:
        configurable[PRINCIPAL_CONFIG_KEY] = principal
    if location is not None:
        configurable[LOCATION_CONFIG_KEY] = location
    return {"configurable": configurable}


# --- Contracts ---------------------------------------------------------------------------------


def test_weekday_enum_matches_go_iota_and_python_date_conversion() -> None:
    assert int(Weekday.SUNDAY) == 1
    assert int(Weekday.MONDAY) == 2
    assert int(Weekday.SATURDAY) == 7
    assert Weekday.SUNDAY.label == "Sunday"
    assert Weekday.from_date(date(2026, 7, 19)) is Weekday.SUNDAY
    assert Weekday.from_date(date(2026, 7, 20)) is Weekday.MONDAY
    assert Weekday.from_date(date(2026, 7, 18)) is Weekday.SATURDAY


def test_opening_interval_validates_hhmm_and_order_and_serialises_weekday_name() -> None:
    iv = OpeningInterval(weekday=Weekday.MONDAY, opens_at="09:00", closes_at="18:00")
    assert iv.model_dump(mode="json") == {
        "weekday": "Monday",
        "opens_at": "09:00",
        "closes_at": "18:00",
    }

    for bad_open, bad_close in [
        ("9:00", "17:00"),
        ("24:00", "23:59"),
        ("09:60", "17:00"),
        ("17:00", "17:00"),
        ("18:00", "09:00"),
        ("noon", "17:00"),
    ]:
        with pytest.raises(ValidationError):
            OpeningInterval(weekday=Weekday.MONDAY, opens_at=bad_open, closes_at=bad_close)


def test_holiday_closure_exact_and_annual_recurrence() -> None:
    one_off = HolidayClosure(closure_date=date(2026, 8, 12), reason="Ekka Show Day")
    assert one_off.applies_on(date(2026, 8, 12)) is True
    assert one_off.applies_on(date(2027, 8, 12)) is False

    annual = HolidayClosure(
        closure_date=date(2025, 12, 25), reason="Christmas Day", recurs_annually=True
    )
    assert annual.applies_on(date(2026, 12, 25)) is True
    assert annual.applies_on(date(2027, 12, 25)) is True
    assert annual.applies_on(date(2026, 12, 24)) is False

    leap = HolidayClosure(closure_date=date(2024, 2, 29), recurs_annually=True)
    assert leap.applies_on(date(2028, 2, 29)) is True
    assert leap.applies_on(date(2026, 2, 28)) is False


def test_opening_hours_status_invariants_and_overlap_rejection() -> None:
    mon = OpeningInterval(weekday=Weekday.MONDAY, opens_at="09:00", closes_at="17:00")

    # KNOWN requires timezone and at least one interval.
    with pytest.raises(ValidationError):
        OpeningHours(business_id="b", location_id="l", timezone="Australia/Brisbane", intervals=[])
    with pytest.raises(ValidationError):
        OpeningHours(business_id="b", location_id="l", timezone=None, intervals=[mon])
    with pytest.raises(ValidationError):
        OpeningHours(business_id="b", location_id="l", timezone="UTC+10", intervals=[mon])

    # Overlapping intervals on the same weekday are rejected (Go hours.go:191-195).
    with pytest.raises(ValidationError):
        OpeningHours(
            business_id="b",
            location_id="l",
            timezone="Australia/Brisbane",
            intervals=[
                OpeningInterval(weekday=Weekday.MONDAY, opens_at="09:00", closes_at="13:00"),
                OpeningInterval(weekday=Weekday.MONDAY, opens_at="12:00", closes_at="17:00"),
            ],
        )

    # Overlapping special hours on the same date are rejected.
    with pytest.raises(ValidationError):
        OpeningHours(
            business_id="b",
            location_id="l",
            timezone="Australia/Brisbane",
            intervals=[mon],
            special_hours=[
                SpecialHours(on_date=date(2026, 12, 24), opens_at="09:00", closes_at="13:00"),
                SpecialHours(on_date=date(2026, 12, 24), opens_at="12:30", closes_at="15:00"),
            ],
        )

    # NOT_LISTED must carry a valid timezone and no intervals.
    not_listed = OpeningHours(
        business_id="b",
        location_id="l",
        timezone="Australia/Brisbane",
        status=OpeningHoursStatus.NOT_LISTED,
    )
    assert not_listed.closed_weekdays() == []
    assert not_listed.day_schedule(date(2026, 7, 19)).known is False
    assert not_listed.day_schedule(date(2026, 7, 19)).closed is False
    with pytest.raises(ValidationError):
        OpeningHours(
            business_id="b",
            location_id="l",
            timezone="Australia/Brisbane",
            status=OpeningHoursStatus.NOT_LISTED,
            intervals=[mon],
        )

    # UNAVAILABLE carries no hours or closures, and timezone may be omitted.
    unavailable = OpeningHours(
        business_id="b",
        location_id="l",
        status=OpeningHoursStatus.UNAVAILABLE,
        unavailable_reason="Primary only.",
    )
    assert unavailable.timezone is None
    with pytest.raises(ValidationError):
        OpeningHours(
            business_id="b",
            location_id="l",
            status=OpeningHoursStatus.UNAVAILABLE,
            intervals=[mon],
        )


def test_day_schedule_and_contains_slot_cover_split_holiday_special_and_overnight() -> None:
    hours = OpeningHours(
        business_id="b",
        location_id="l",
        timezone="Australia/Brisbane",
        intervals=[
            OpeningInterval(weekday=Weekday.MONDAY, opens_at="09:00", closes_at="12:00"),
            OpeningInterval(weekday=Weekday.MONDAY, opens_at="13:00", closes_at="17:00"),
            # Overnight Friday 20:00 -> Saturday 02:00 (Go EC-003: 23:59 continues at 00:00).
            OpeningInterval(weekday=Weekday.FRIDAY, opens_at="20:00", closes_at="23:59"),
            OpeningInterval(weekday=Weekday.SATURDAY, opens_at="00:00", closes_at="02:00"),
        ],
        closures=[
            HolidayClosure(
                closure_date=date(2025, 7, 27), reason="Public holiday", recurs_annually=True
            )
        ],
        special_hours=[
            SpecialHours(
                on_date=date(2026, 7, 21),
                opens_at="10:00",
                closes_at="14:00",
                reason="Training day",
            )
        ],
    )

    # Regular split Monday (2026-07-20): morning ok, lunch gap rejected, afternoon ok.
    assert hours.contains_slot(
        datetime(2026, 7, 20, 9, 0, tzinfo=BRISBANE),
        datetime(2026, 7, 20, 9, 45, tzinfo=BRISBANE),
    )
    assert not hours.contains_slot(
        datetime(2026, 7, 20, 12, 0, tzinfo=BRISBANE),
        datetime(2026, 7, 20, 12, 45, tzinfo=BRISBANE),
    )
    assert not hours.contains_slot(
        datetime(2026, 7, 20, 11, 30, tzinfo=BRISBANE),
        datetime(2026, 7, 20, 12, 15, tzinfo=BRISBANE),
    )
    assert hours.contains_slot(
        datetime(2026, 7, 20, 16, 15, tzinfo=BRISBANE),
        datetime(2026, 7, 20, 17, 0, tzinfo=BRISBANE),
    )

    # Closed Sunday (2026-07-19).
    sun = hours.day_schedule(date(2026, 7, 19))
    assert sun.closed is True and sun.holiday_closure is False
    assert not hours.contains_slot(
        datetime(2026, 7, 19, 10, 0, tzinfo=BRISBANE),
        datetime(2026, 7, 19, 10, 45, tzinfo=BRISBANE),
    )

    # Holiday closure overrides Monday 2026-07-27 via annual recurrence.
    hol = hours.day_schedule(date(2026, 7, 27))
    assert hol.closed is True and hol.holiday_closure is True and hol.reason == "Public holiday"
    assert not hours.contains_slot(
        datetime(2026, 7, 27, 9, 0, tzinfo=BRISBANE),
        datetime(2026, 7, 27, 9, 45, tzinfo=BRISBANE),
    )

    # Special hours open Tuesday 2026-07-21 (normally closed) for 10:00-14:00 only.
    tue = hours.day_schedule(date(2026, 7, 21))
    assert (
        tue.closed is False and tue.special_hours is True and tue.windows == (("10:00", "14:00"),)
    )
    assert hours.contains_slot(
        datetime(2026, 7, 21, 10, 0, tzinfo=BRISBANE),
        datetime(2026, 7, 21, 11, 0, tzinfo=BRISBANE),
    )
    assert not hours.contains_slot(
        datetime(2026, 7, 21, 14, 0, tzinfo=BRISBANE),
        datetime(2026, 7, 21, 14, 30, tzinfo=BRISBANE),
    )

    # Overnight Friday 23:30 -> Saturday 00:30 spans midnight continuously (Go EC-003).
    assert hours.contains_slot(
        datetime(2026, 7, 24, 23, 30, tzinfo=BRISBANE),
        datetime(2026, 7, 25, 0, 30, tzinfo=BRISBANE),
    )


# --- Stub & GoldenV3Backend --------------------------------------------------------------------


async def test_every_stub_venue_has_hours_unified_with_business_hours_and_closed_sunday() -> None:
    backend = StubBackend(now=BK14_NOW)
    expected_open = f"{_BUSINESS_HOURS.start:02d}:00"
    expected_close = f"{_BUSINESS_HOURS.stop:02d}:00"

    for business_id, locations in backend._BUSINESS_LOCATIONS.items():
        for loc_id in locations:
            hours = await backend.get_opening_hours(USER, business_id, location_id=loc_id)
            assert hours.status is OpeningHoursStatus.KNOWN
            assert hours.timezone == backend._LOCATIONS[loc_id]
            assert hours.closed_weekdays() == [Weekday.SUNDAY]
            for day in (
                Weekday.MONDAY,
                Weekday.TUESDAY,
                Weekday.WEDNESDAY,
                Weekday.THURSDAY,
                Weekday.FRIDAY,
                Weekday.SATURDAY,
            ):
                ivs = hours.intervals_for_weekday(day)
                assert [(iv.opens_at, iv.closes_at) for iv in ivs] == [
                    (expected_open, expected_close)
                ]


async def test_golden_v3_venues_inherit_hours_and_all_base_slots_fall_within_hours() -> None:
    world = GoldenV3Backend(now=BK14_NOW)

    # BK-14 & PT-04 venue (Sharp & Co): open Saturday, closed Sunday, open Monday.
    sharp = await world.get_opening_hours(USER, "biz_salon_1", location_id="loc_bne_valley")
    assert sharp.status is OpeningHoursStatus.KNOWN
    assert sharp.day_schedule(date(2026, 7, 18)).closed is False  # Saturday (full, not closed)
    assert sharp.day_schedule(date(2026, 7, 19)).closed is True  # Sunday (closed)
    assert sharp.day_schedule(date(2026, 7, 20)).closed is False  # Monday

    # Every base v3 slot across salons and non-salon venues sits inside its venue's hours.
    for business_id, days in {**V3_SLOTS, **V3_OTHER_SLOTS}.items():
        service = world._CATALOG[business_id][0]
        for loc_id in world._BUSINESS_LOCATIONS[business_id]:
            hours = await world.get_opening_hours(USER, business_id, location_id=loc_id)
            assert hours.status is OpeningHoursStatus.KNOWN
            tz = ZoneInfo(hours.timezone or "UTC")
            for day_str, entries in days.items():
                for at, _staff in entries:
                    start = datetime.fromisoformat(f"{day_str}T{at}").replace(tzinfo=tz)
                    end = start + timedelta(minutes=service.duration_minutes)
                    assert hours.contains_slot(start, end), (business_id, day_str, at)


async def test_stub_availability_never_emits_slots_outside_opening_hours_or_on_closures() -> None:
    now = datetime(2026, 7, 17, 0, 0, tzinfo=UTC)  # Fri 17 Jul 10:00 Brisbane
    backend = StubBackend(now=now)
    # Narrow biz_salon_2 (QuickClips) to split hours 10:00-12:00 & 14:00-16:00 Mon-Sat,
    # closed Sunday, plus a holiday closure on Mon 20 Jul 2026.
    hours = backend.set_opening_hours(
        "biz_salon_2",
        "loc_bne_westend",
        intervals=[
            OpeningInterval(weekday=d, opens_at="10:00", closes_at="12:00")
            for d in (
                Weekday.MONDAY,
                Weekday.TUESDAY,
                Weekday.WEDNESDAY,
                Weekday.THURSDAY,
                Weekday.FRIDAY,
                Weekday.SATURDAY,
            )
        ]
        + [
            OpeningInterval(weekday=d, opens_at="14:00", closes_at="16:00")
            for d in (
                Weekday.MONDAY,
                Weekday.TUESDAY,
                Weekday.WEDNESDAY,
                Weekday.THURSDAY,
                Weekday.FRIDAY,
                Weekday.SATURDAY,
            )
        ],
        closures=[HolidayClosure(closure_date=date(2026, 7, 20), reason="Staff retreat")],
    )

    slots = await backend.get_availability(
        USER,
        "biz_salon_2",
        "Men's Haircut",
        None,
        now,
        now + timedelta(days=7),
        location_id="loc_bne_westend",
    )
    assert slots, "open days inside the split windows must still yield slots"
    for slot in slots:
        local_day = slot.start_at.astimezone(BRISBANE).date()
        assert local_day != date(2026, 7, 19), "Sunday is closed"
        assert local_day != date(2026, 7, 20), "Monday is a holiday closure"
        assert hours.contains_slot(slot.start_at, slot.end_at), slot


async def test_stub_multi_location_refuses_omitted_location_without_leaking_ids() -> None:
    backend = StubBackend(now=BK14_NOW)
    with pytest.raises(BackendError) as exc_info:
        await backend.get_opening_hours(USER, "biz_salon_1")
    message = str(exc_info.value)
    assert "2 locations" in message
    assert "biz_salon_1" not in message
    assert "loc_bne_valley" not in message
    assert "loc_dxb_marina" not in message


# --- Capability & Tool wrapper -----------------------------------------------------------------


async def test_tool_fails_closed_without_principal_and_enforces_scope_and_catalog_rules() -> None:
    backend = StubBackend(now=BK14_NOW)
    tools = {t.name: t for t in build_tools(backend, handle_store=InMemoryHandleStore())}
    tool = tools["get_opening_hours"]

    # Catalog & scope invariants.
    assert TOOL_SCOPES["get_opening_hours"] == "availability:read"
    assert "get_opening_hours" not in SIDE_EFFECTING_TOOLS
    assert "get_opening_hours" not in CALENDAR_WRITE_TOOLS
    assert "get_opening_hours" in ROUTINE_TOOLS

    # Intent-only schema: identity never appears as an LLM argument.
    params = convert_to_openai_tool(tool)["function"]["parameters"]["properties"]
    assert set(params) == {"business_id", "location_id", "date_from", "date_to"}

    # Fails closed with no verified principal.
    with pytest.raises(PermissionError):
        await tool.ainvoke({"business_id": "biz_salon_2"}, config=_config(principal=None))

    # Refuses a token whose scope claim omits availability:read.
    limited = Principal(user_id="u1", scopes=frozenset({"bookings:read"}))
    refused = await tool.ainvoke({"business_id": "biz_salon_2"}, config=_config(principal=limited))
    assert isinstance(refused, str)
    assert "availability:read" in refused


async def test_tool_uses_handles_and_formats_dates_closures_and_special_hours() -> None:
    backend = StubBackend(now=BK14_NOW)
    backend.set_opening_hours(
        "biz_salon_2",
        "loc_bne_westend",
        intervals=[
            OpeningInterval(weekday=Weekday.MONDAY, opens_at="09:00", closes_at="17:00"),
            OpeningInterval(weekday=Weekday.SATURDAY, opens_at="09:00", closes_at="14:00"),
        ],
        closures=[
            HolidayClosure(
                closure_date=date(2025, 7, 20), reason="Founder's Day", recurs_annually=True
            )
        ],
        special_hours=[
            SpecialHours(
                on_date=date(2026, 7, 19),
                opens_at="10:00",
                closes_at="13:00",
                reason="Pop-up Sunday",
            )
        ],
    )
    store = InMemoryHandleStore()
    tools = {t.name: t for t in build_tools(backend, handle_store=store)}
    cfg = _config(thread="u1:handles", location=(-27.4698, 153.0251))

    listed = await tools["search_providers"].ainvoke({"query": "QuickClips"}, config=cfg)
    assert isinstance(listed, list) and listed
    biz_handle = listed[0]["business_id"]
    loc_handle = listed[0]["location_id"]
    assert biz_handle.startswith("h_") and loc_handle.startswith("h_")

    result = await tools["get_opening_hours"].ainvoke(
        {
            "business_id": biz_handle,
            "location_id": loc_handle,
            "date_from": "2026-07-18",
            "date_to": "2026-07-20",
        },
        config=cfg,
    )
    assert isinstance(result, dict)
    # Outbound handles: no raw identifiers reach the model.
    assert result["business_id"] == biz_handle
    assert result["location_id"] == loc_handle
    assert "biz_salon_2" not in json.dumps(result)
    assert "loc_bne_westend" not in json.dumps(result)

    assert result["status"] == "known"
    assert result["timezone"] == "Australia/Brisbane"
    assert result["weekly"]["Monday"] == [{"opens_at": "09:00", "closes_at": "17:00"}]
    assert result["weekly"]["Sunday"] == "closed"
    assert "Sunday" in result["closed_weekdays"]
    assert result["dates"] == [
        {
            "date": "2026-07-18",
            "weekday": "Saturday",
            "closed": False,
            "hours": [{"opens_at": "09:00", "closes_at": "14:00"}],
        },
        {
            "date": "2026-07-19",
            "weekday": "Sunday",
            "closed": False,
            "hours": [{"opens_at": "10:00", "closes_at": "13:00"}],
            "special_hours": True,
            "reason": "Pop-up Sunday",
        },
        {
            "date": "2026-07-20",
            "weekday": "Monday",
            "closed": True,
            "holiday_closure": True,
            "reason": "Founder's Day",
        },
    ]
    assert result["closures"] == [
        {"date": "2026-07-20", "reason": "Founder's Day", "recurs_annually": True}
    ]
    assert result["special_hours"] == [
        {
            "date": "2026-07-19",
            "opens_at": "10:00",
            "closes_at": "13:00",
            "reason": "Pop-up Sunday",
        }
    ]

    # Unresolvable handle is refused before hitting backend.
    bad = await tools["get_opening_hours"].ainvoke({"business_id": "h_deadbeef"}, config=cfg)
    assert isinstance(bad, str) and "not a valid reference" in bad


async def test_capability_and_tool_validate_date_ranges_and_disabled_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = StubBackend(now=BK14_NOW)
    tools = {t.name: t for t in build_tools(backend, handle_store=InMemoryHandleStore())}
    tool = tools["get_opening_hours"]

    # Capability date bounds.
    with pytest.raises(BackendError, match="date_from"):
        await capabilities.get_opening_hours(
            USER, backend, "biz_salon_2", date_to=date(2026, 7, 20)
        )
    with pytest.raises(BackendError, match="on or before"):
        await capabilities.get_opening_hours(
            USER, backend, "biz_salon_2", date_from=date(2026, 7, 25), date_to=date(2026, 7, 20)
        )
    with pytest.raises(BackendError, match="62 days"):
        await capabilities.get_opening_hours(
            USER, backend, "biz_salon_2", date_from=date(2026, 7, 1), date_to=date(2026, 10, 1)
        )

    # Tool wrapper date format / pairing refusals.
    assert "YYYY-MM-DD" in await tool.ainvoke(
        {"business_id": "biz_salon_2", "date_from": "tomorrow"}, config=_config()
    )
    assert "date_from" in await tool.ainvoke(
        {"business_id": "biz_salon_2", "date_to": "2026-07-20"}, config=_config()
    )

    # Disabled tool returns text refusal rather than calling backend.
    monkeypatch.setenv("CONCIERGE_DISABLED_TOOLS", "get_opening_hours")
    get_settings.cache_clear()
    try:
        disabled = await tool.ainvoke({"business_id": "biz_salon_2"}, config=_config())
        assert isinstance(disabled, str) and "disabled" in disabled.lower()
    finally:
        get_settings.cache_clear()


# --- HttpBackend -------------------------------------------------------------------------------


def _http_backend(response: Any, calls: list[tuple[str, dict[str, Any]]]) -> HttpBackend:
    async def _get(_tool: str, path: str, _principal: Any, **params: Any) -> Any:
        calls.append((path, params))
        if isinstance(response, BaseException):
            raise response
        return response

    backend = HttpBackend.__new__(HttpBackend)
    backend._get = _get  # type: ignore[method-assign,assignment]
    return backend


def _profile_payload(
    *,
    hours: Any = ...,
    closures: Any = None,
    location_id: str = "loc_primary",
    timezone: str = "Australia/Brisbane",
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "business": {"id": "biz_1", "name": "Sharp and Co. Barbers", "currency": "AUD"},
        "location": {"id": location_id, "timezone": timezone},
    }
    if hours is not ...:
        body["hours"] = hours
    if closures is not None:
        body["holiday_closures"] = closures
    return body


async def test_http_backend_reads_marketplace_profile_hours_and_closures() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    payload = _profile_payload(
        hours=[
            {"id": "iv_2", "weekday": 7, "opens_at": "09:00", "closes_at": "16:00"},
            {"id": "iv_1", "weekday": 2, "opens_at": "09:00", "closes_at": "12:00"},
            {"id": "iv_3", "weekday": 2, "opens_at": "13:00", "closes_at": "18:00"},
        ],
        closures=[
            {
                "id": "cl_1",
                "closure_date": "2026-12-25",
                "reason": "Christmas Day",
                "recurs_annually": True,
            },
            {"id": "cl_2", "closure_date": "2026-08-12", "recurs_annually": False},
        ],
    )
    backend = _http_backend(payload, calls)

    result = await backend.get_opening_hours(USER, "biz_1")
    assert calls == [("/v1/marketplace/businesses/biz_1/profile", {})]
    assert result.status is OpeningHoursStatus.KNOWN
    assert result.location_id == "loc_primary"
    assert result.timezone == "Australia/Brisbane"
    assert [(iv.weekday, iv.opens_at, iv.closes_at) for iv in result.intervals] == [
        (Weekday.MONDAY, "09:00", "12:00"),
        (Weekday.MONDAY, "13:00", "18:00"),
        (Weekday.SATURDAY, "09:00", "16:00"),
    ]
    assert Weekday.SUNDAY in result.closed_weekdays()
    assert [(c.closure_date, c.reason, c.recurs_annually) for c in result.closures] == [
        (date(2026, 8, 12), None, False),
        (date(2026, 12, 25), "Christmas Day", True),
    ]


async def test_http_backend_distinguishes_not_listed_from_unavailable_and_h1_non_primary() -> None:
    # Empty hours list -> NOT_LISTED (Go EC-001: unknown, NEVER closed).
    calls: list[tuple[str, dict[str, Any]]] = []
    empty = await _http_backend(_profile_payload(hours=[], closures=[]), calls).get_opening_hours(
        USER, "biz_1"
    )
    assert empty.status is OpeningHoursStatus.NOT_LISTED
    assert empty.timezone == "Australia/Brisbane"
    assert empty.closed_weekdays() == []

    # Missing hours key -> UNAVAILABLE (typed "not available", never guesses).
    missing = await _http_backend(_profile_payload(hours=...), calls).get_opening_hours(
        USER, "biz_1"
    )
    assert missing.status is OpeningHoursStatus.UNAVAILABLE

    # Non-primary location_id -> UNAVAILABLE (Go gap H1: profile returns primary hours only).
    payload = _profile_payload(
        hours=[{"id": "iv_1", "weekday": 2, "opens_at": "09:00", "closes_at": "17:00"}],
        location_id="loc_primary",
    )
    branch = await _http_backend(payload, calls).get_opening_hours(
        USER, "biz_1", location_id="loc_second_branch"
    )
    assert branch.status is OpeningHoursStatus.UNAVAILABLE
    assert branch.location_id == "loc_second_branch"
    assert branch.intervals == []
    assert branch.unavailable_reason and "primary location" in branch.unavailable_reason

    # 404 profile -> "isn't taking online bookings" (same as pricing/availability).
    not_found = BackendStatusError(404, "not found")
    with pytest.raises(BackendError, match="online bookings"):
        await _http_backend(not_found, calls).get_opening_hours(USER, "biz_1")


@pytest.mark.parametrize(
    "bad_payload",
    [
        # Bad weekday (0 is stale DBML, not Go 1..7)
        _profile_payload(hours=[{"weekday": 0, "opens_at": "09:00", "closes_at": "17:00"}]),
        # Bool masquerading as int
        _profile_payload(hours=[{"weekday": True, "opens_at": "09:00", "closes_at": "17:00"}]),
        # Inverted times
        _profile_payload(hours=[{"weekday": 2, "opens_at": "18:00", "closes_at": "09:00"}]),
        # Overlapping intervals on same day
        _profile_payload(
            hours=[
                {"weekday": 2, "opens_at": "09:00", "closes_at": "13:00"},
                {"weekday": 2, "opens_at": "12:00", "closes_at": "17:00"},
            ]
        ),
        # Non-list hours
        _profile_payload(hours="09:00-17:00"),
        # Malformed closure date (datetime instead of YYYY-MM-DD)
        _profile_payload(
            hours=[{"weekday": 2, "opens_at": "09:00", "closes_at": "17:00"}],
            closures=[{"closure_date": "2026-12-25T00:00:00Z"}],
        ),
        # Bad recurs_annually type
        _profile_payload(
            hours=[{"weekday": 2, "opens_at": "09:00", "closes_at": "17:00"}],
            closures=[{"closure_date": "2026-12-25", "recurs_annually": "yes"}],
        ),
    ],
)
def test_http_parser_fails_whole_read_on_any_malformed_row(bad_payload: dict[str, Any]) -> None:
    """Dropping a malformed row would falsely turn an open day into a closed day."""
    with pytest.raises(BackendError):
        _parse_opening_hours(bad_payload, business_id="biz_1")


# --- Scripted graph tests (real build_graph + handle substitution + model call count) ----------


class _InspectingModel:
    """Scripted model that inspects the real tool messages it receives and counts every call."""

    def __init__(self, handler: Callable[[int, list[Any]], AIMessage]) -> None:
        self._handler = handler
        self.calls = 0
        self.seen_messages: list[list[Any]] = []

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.calls += 1
        snapshot = list(messages)
        self.seen_messages.append(snapshot)
        return self._handler(self.calls, snapshot)


@pytest.mark.parametrize("booking_request", [False, True])
async def test_graph_bk14_caller_asks_are_they_open_sunday_grounded_in_tool_result(
    booking_request: bool,
) -> None:
    """BK-14 venue (Sharp & Co) at BK-14's clock (Sat 18 Jul 2026 10:00 Brisbane): caller asks
    'are they open Sunday?'. The graph runs search_providers -> get_opening_hours with opaque
    handles, grounds the reply in the returned Sunday closure, and calls the model exactly 3 times.
    """
    world = GoldenV3Backend(now=BK14_NOW)
    observed_hours: dict[str, Any] = {}

    def decide(call_num: int, messages: list[Any]) -> AIMessage:
        if call_num == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_providers",
                        "args": {"query": "Sharp"},
                        "id": "call_search",
                        "type": "tool_call",
                    }
                ],
            )
        if call_num == 2 or (booking_request and call_num == 3):
            search_msg = next(
                m
                for m in messages
                if isinstance(m, ToolMessage) and m.tool_call_id == "call_search"
            )
            providers = json.loads(str(search_msg.content))
            assert providers and providers[0]["business_id"].startswith("h_")
            assert "biz_salon_1" not in str(search_msg.content)
            ids = {
                "business_id": providers[0]["business_id"],
                "location_id": providers[0]["location_id"],
            }
            if booking_request:
                if call_num == 2:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "get_availability",
                                "args": {
                                    **ids,
                                    "service": "Men's Haircut",
                                    "date_from": "2026-07-19",
                                    "date_to": "2026-07-19",
                                },
                                "id": "call_sunday_slots",
                                "type": "tool_call",
                            }
                        ],
                    )
                availability = next(
                    m
                    for m in messages
                    if isinstance(m, ToolMessage) and m.tool_call_id == "call_sunday_slots"
                )
                assert availability.content == []
                assert "check `get_opening_hours` for an empty requested day" in str(
                    messages[0].content
                )
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_opening_hours",
                        "args": {
                            **ids,
                            "date_from": "2026-07-19",
                        },
                        "id": "call_hours",
                        "type": "tool_call",
                    }
                ],
            )
        hours_msg = next(
            m for m in messages if isinstance(m, ToolMessage) and m.tool_call_id == "call_hours"
        )
        data = json.loads(str(hours_msg.content))
        observed_hours.update(data)
        assert data["status"] == "known"
        assert data["weekly"]["Sunday"] == "closed"
        assert data["dates"] == [{"date": "2026-07-19", "weekday": "Sunday", "closed": True}]
        mon = data["weekly"]["Monday"][0]
        return AIMessage(
            content=(
                f"Sharp and Co. Barbers are closed Sundays. They're open Monday from "
                f"{mon['opens_at']} to {mon['closes_at']}."
            )
        )

    model = _InspectingModel(decide)
    graph = build_graph(
        world,
        checkpointer=InMemorySaver(),
        model_factory=lambda _tier, _tools: model,
    )
    config = _config(thread="u1:bk14-sunday", location=(-27.4570, 153.0350))
    result = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="Book a men's haircut at Sharp & Co Barbers in Fortitude Valley tomorrow."
                    if booking_request
                    else "Are Sharp and Co open Sunday?"
                )
            ],
            "pending_confirmation": None,
        },
        config=config,
    )

    assert model.calls == (4 if booking_request else 3)
    assert "__interrupt__" not in result
    assert observed_hours["closed_weekdays"] == ["Sunday"]
    assert observed_hours["timezone"] == "Australia/Brisbane"
    final_reply = result["messages"][-1].content
    assert "closed Sundays" in final_reply
    assert "09:00" in final_reply and "18:00" in final_reply
    # INV-003: no raw backend identifiers leaked to any model pass.
    for pass_messages in model.seen_messages:
        dumped = " ".join(str(getattr(m, "content", "")) for m in pass_messages)
        assert "biz_salon_1" not in dumped
        assert "loc_bne_valley" not in dumped


async def test_graph_pt04_separates_full_saturday_from_closed_sunday() -> None:
    """PT-04: Sharp & Co has no free slots Saturday (full) and is closed Sunday. Calling both
    get_availability and get_opening_hours in one turn grounds the distinction cleanly."""
    world = GoldenV3Backend(now=datetime(2026, 7, 17, 0, 0, tzinfo=UTC))

    def decide(call_num: int, messages: list[Any]) -> AIMessage:
        if call_num == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_providers",
                        "args": {"query": "Sharp"},
                        "id": "c_search",
                        "type": "tool_call",
                    }
                ],
            )
        if call_num == 2:
            providers = json.loads(
                str(
                    next(
                        m
                        for m in messages
                        if isinstance(m, ToolMessage) and m.tool_call_id == "c_search"
                    ).content
                )
            )
            biz, loc = providers[0]["business_id"], providers[0]["location_id"]
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_availability",
                        "args": {
                            "business_id": biz,
                            "location_id": loc,
                            "service": "Men's Haircut",
                            "date_from": "2026-07-18T00:00:00",
                            "date_to": "2026-07-19T23:59:00",
                        },
                        "id": "c_avail",
                        "type": "tool_call",
                    },
                    {
                        "name": "get_opening_hours",
                        "args": {
                            "business_id": biz,
                            "location_id": loc,
                            "date_from": "2026-07-18",
                            "date_to": "2026-07-19",
                        },
                        "id": "c_hours",
                        "type": "tool_call",
                    },
                ],
            )
        avail = json.loads(
            str(
                next(
                    m
                    for m in messages
                    if isinstance(m, ToolMessage) and m.tool_call_id == "c_avail"
                ).content
            )
        )
        hours = json.loads(
            str(
                next(
                    m
                    for m in messages
                    if isinstance(m, ToolMessage) and m.tool_call_id == "c_hours"
                ).content
            )
        )
        assert avail == []
        sat, sun = hours["dates"]
        assert sat["weekday"] == "Saturday" and sat["closed"] is False
        assert sun["weekday"] == "Sunday" and sun["closed"] is True
        return AIMessage(content="Saturday's fully booked and they're closed Sundays.")

    model = _InspectingModel(decide)
    graph = build_graph(
        world,
        checkpointer=InMemorySaver(),
        model_factory=lambda _tier, _tools: model,
    )
    result = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Book Sharp and Co this weekend.")],
            "pending_confirmation": None,
        },
        config=_config(thread="u1:pt04-weekend", location=(-27.4570, 153.0350)),
    )

    assert model.calls == 3
    assert "Saturday's fully booked" in result["messages"][-1].content
    assert "closed Sundays" in result["messages"][-1].content


async def test_graph_not_listed_hours_never_claims_closed() -> None:
    """When a venue has no hours listed (Go EC-001), get_opening_hours reports status=not_listed
    so the reply never guesses opening hours or calls any day closed."""
    backend = StubBackend(now=BK14_NOW)
    backend.set_opening_hours(
        "biz_salon_2", "loc_bne_westend", intervals=(), status=OpeningHoursStatus.NOT_LISTED
    )

    def decide(call_num: int, messages: list[Any]) -> AIMessage:
        if call_num == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_opening_hours",
                        "args": {"business_id": "biz_salon_2"},
                        "id": "c_hours",
                        "type": "tool_call",
                    }
                ],
            )
        data = json.loads(
            str(
                next(
                    m
                    for m in messages
                    if isinstance(m, ToolMessage) and m.tool_call_id == "c_hours"
                ).content
            )
        )
        assert data["status"] == "not_listed"
        assert "Unknown is not closed" in data["say"]
        return AIMessage(content="I can't see their opening hours listed.")

    model = _InspectingModel(decide)
    graph = build_graph(
        backend,
        checkpointer=InMemorySaver(),
        model_factory=lambda _tier, _tools: model,
    )
    result = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="What time do QuickClips open?")],
            "pending_confirmation": None,
        },
        config=_config(thread="u1:not-listed"),
    )

    assert model.calls == 2
    assert "can't see their opening hours" in result["messages"][-1].content
