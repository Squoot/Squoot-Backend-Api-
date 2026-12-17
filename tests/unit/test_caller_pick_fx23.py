"""FX-23: search_providers matching_services menus and weekday-only pick service acceptance.

Covers round-6 triage cases:
- LT-01: search_providers returns a 1-service venue (Valley Dental, matching_services:
  ["Check-up and Clean"]); caller picks site and time ("Valley, 10.") -> service accepted.
- CL-08: search_providers returns a 1-service venue (Kneaded, matching_services: ["Massage"]);
  caller says "Book Kneaded at 6 Monday, and push dinner with Sam to 8." without naming "massage"
  -> hold_create_booking(Massage) accepted in T1 without a separate get_service_pricing call.
- LT-02: weekday-only pick ("Thursday.") accepts the single service offered for that slot even
  when no service menu was read, completing FX-16.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.caller_pick import unpicked_fields
from concierge.brain.graph import build_graph
from concierge.tools.backend import StubBackend
from concierge.tools.contracts import BookingStatus, DataConsentKind, Provider, ServicePrice, Slot
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from .test_caller_picks import _held

AEST = timezone(timedelta(hours=10))
NOW = datetime(2026, 7, 17, 10, 0, tzinfo=AEST)
MONDAY = datetime(2026, 7, 20, 10, 0, tzinfo=AEST)
TUESDAY = datetime(2026, 7, 21, 9, 0, tzinfo=AEST)
THURSDAY = datetime(2026, 7, 23, 14, 0, tzinfo=AEST)
USER = Principal(user_id="u1")


def _search_providers(call_id: str, rows: list[dict[str, Any]]) -> list[Any]:
    return [
        AIMessage(
            content="",
            tool_calls=[{"id": call_id, "name": "search_providers", "args": {}}],
        ),
        ToolMessage(
            content=json.dumps(rows),
            tool_call_id=call_id,
            name="search_providers",
        ),
    ]


def _pricing(call_id: str, business_id: str, services: list[str]) -> list[Any]:
    return [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": call_id,
                    "name": "get_service_pricing",
                    "args": {"business_id": business_id},
                }
            ],
        ),
        ToolMessage(
            content=json.dumps(
                [{"service": s, "price": 65.0, "currency": "AUD"} for s in services]
            ),
            tool_call_id=call_id,
            name="get_service_pricing",
        ),
    ]


def _availability(
    call_id: str,
    business_id: str,
    location_id: str,
    *starts: datetime,
    staff: str = "Dr Patel",
    service: str | None = None,
) -> list[Any]:
    args: dict[str, Any] = {"business_id": business_id, "location_id": location_id}
    if service is not None:
        args["service"] = service
    return [
        AIMessage(
            content="",
            tool_calls=[{"id": call_id, "name": "get_availability", "args": args}],
        ),
        ToolMessage(
            content=json.dumps(
                {
                    "location_id": location_id,
                    "days": [
                        {
                            "date": start.date().isoformat(),
                            "slots": [
                                {
                                    "start_at": start.isoformat(),
                                    "location_id": location_id,
                                    "staff_name": staff,
                                }
                            ],
                        }
                        for start in starts
                    ],
                }
            ),
            tool_call_id=call_id,
            name="get_availability",
        ),
    ]


def _hold(
    *,
    business_id: str,
    location_id: str,
    service: str,
    start: datetime,
    staff_name: str = "Dr Patel",
) -> dict[str, Any]:
    return {
        "id": "call_hold",
        "name": "hold_create_booking",
        "args": {
            "business_id": business_id,
            "location_id": location_id,
            "service": service,
            "start_at": start.isoformat(),
            "staff_name": staff_name,
        },
    }


# --- Unit tests: search_providers matching_services for 1-service venues -------------------------


def test_lt01_single_service_venue_from_search_providers_populates_menu() -> None:
    """LT-01: search_providers lists Valley Dental (2 sites) with 1 matching_service
    ('Check-up and Clean'). Caller says 'Valley, 10.' on T2 -> service accepted."""
    thread: list[Any] = [
        HumanMessage(content="Book a dental check-up at Valley Dental Monday."),
        *_search_providers(
            "call_search",
            [
                {
                    "business_id": "biz_dent",
                    "location_id": "loc_dent_valley",
                    "name": "Valley Dental",
                    "matching_services": ["Check-up and Clean"],
                },
                {
                    "business_id": "biz_dent",
                    "location_id": "loc_dent_cbd",
                    "name": "Valley Dental",
                    "matching_services": ["Check-up and Clean"],
                },
            ],
        ),
        *_availability(
            "call_avail",
            "biz_dent",
            "loc_dent_valley",
            MONDAY,
            service="Check-up and Clean",
        ),
        AIMessage(content="Fortitude Valley at ten or the CBD at two?"),
        HumanMessage(content="Valley, 10."),
    ]
    call = _hold(
        business_id="biz_dent",
        location_id="loc_dent_valley",
        service="Check-up and Clean",
        start=MONDAY,
    )
    assert unpicked_fields(call, thread) == []


def test_cl08_single_service_venue_matching_services_accepts_service_when_not_spoken() -> None:
    """CL-08: caller says 'Book Kneaded at 6 Monday, and push dinner with Sam to 8.' without saying
    'massage'; search_providers returns Kneaded with matching_services=['Massage']."""
    start = MONDAY.replace(hour=18)
    thread: list[Any] = [
        HumanMessage(content="Book Kneaded at 6 Monday, and push dinner with Sam to 8."),
        *_search_providers(
            "call_search",
            [
                {
                    "business_id": "biz_kneaded",
                    "location_id": "loc_kneaded",
                    "name": "Kneaded Massage",
                    "matching_services": ["Massage"],
                }
            ],
        ),
        *_availability(
            "call_avail",
            "biz_kneaded",
            "loc_kneaded",
            start,
            staff="Sora",
            service="Massage",
        ),
    ]
    call = _hold(
        business_id="biz_kneaded",
        location_id="loc_kneaded",
        service="Massage",
        start=start,
        staff_name="Sora",
    )
    assert unpicked_fields(call, thread) == []


def test_multi_service_venue_in_search_providers_does_not_auto_accept_service() -> None:
    """A venue with 2+ matching_services is not a 1-service venue; unpicked service stays refused."""
    start = MONDAY.replace(hour=15)
    thread: list[Any] = [
        HumanMessage(content="Book me at Sharp and Co Monday at 3."),
        *_search_providers(
            "call_search",
            [
                {
                    "business_id": "biz_salon_1",
                    "location_id": "loc_bne_valley",
                    "name": "Sharp and Co. Barbers",
                    "matching_services": ["Men's Haircut", "Haircut & Beard Trim"],
                }
            ],
        ),
        *_availability(
            "call_avail",
            "biz_salon_1",
            "loc_bne_valley",
            start,
            staff="Marcus",
            service="Men's Haircut",
        ),
    ]
    call = _hold(
        business_id="biz_salon_1",
        location_id="loc_bne_valley",
        service="Men's Haircut",
        start=start,
        staff_name="Marcus",
    )
    assert unpicked_fields(call, thread) == ["service"]


def test_full_pricing_menu_overrides_single_service_search_match() -> None:
    """Once get_service_pricing returns multiple services, it wins over a 1-service search match."""
    start = MONDAY.replace(hour=15)
    thread: list[Any] = [
        HumanMessage(content="Book me at Sharp and Co Monday at 3."),
        *_search_providers(
            "call_search",
            [
                {
                    "business_id": "biz_salon_1",
                    "location_id": "loc_bne_valley",
                    "name": "Sharp and Co. Barbers",
                    "matching_services": ["Men's Haircut"],
                }
            ],
        ),
        *_pricing("call_menu", "biz_salon_1", ["Men's Haircut", "Skin Fade", "Beard Trim"]),
        *_availability(
            "call_avail",
            "biz_salon_1",
            "loc_bne_valley",
            start,
            staff="Marcus",
            service="Men's Haircut",
        ),
    ]
    call = _hold(
        business_id="biz_salon_1",
        location_id="loc_bne_valley",
        service="Men's Haircut",
        start=start,
        staff_name="Marcus",
    )
    assert unpicked_fields(call, thread) == ["service"]


def test_explicitly_named_switch_still_allowed_after_filtered_single_service_search() -> None:
    """A 1-service search_providers match is not a closed full menu: if the caller explicitly names
    another service ('Skin Fade') without get_service_pricing, that explicit pick still passes."""
    start = MONDAY.replace(hour=15)
    thread: list[Any] = [
        HumanMessage(content="Find a place for a beard trim."),
        *_search_providers(
            "call_search",
            [
                {
                    "business_id": "biz_salon_1",
                    "location_id": "loc_bne_valley",
                    "name": "Sharp and Co. Barbers",
                    "matching_services": ["Beard Trim"],
                }
            ],
        ),
        AIMessage(content="Sharp and Co. does a Beard Trim."),
        HumanMessage(content="Actually book a Skin Fade at Sharp and Co Monday at 3."),
        *_availability(
            "call_avail",
            "biz_salon_1",
            "loc_bne_valley",
            start,
            staff="Marcus",
            service="Skin Fade",
        ),
    ]
    call = _hold(
        business_id="biz_salon_1",
        location_id="loc_bne_valley",
        service="Skin Fade",
        start=start,
        staff_name="Marcus",
    )
    assert unpicked_fields(call, thread) == []


# --- Unit tests: weekday-only pick accepts the offered service (LT-02 / FX-16) -------------------


@pytest.mark.parametrize("answer", ["Thursday.", "Thursday", "On Thursday.", "Thursday please."])
def test_lt02_weekday_only_pick_accepts_offered_service_without_menu(answer: str) -> None:
    """LT-02: No search_providers or get_service_pricing; T1 read get_availability for
    Check-up and Clean (Tue 9am, Thu 2pm) and replied without repeating the full service name.
    Caller answers 'Thursday.' -> both time and service accepted."""
    thread: list[Any] = [
        HumanMessage(content="Book a dental check-up at Valley Dental next week."),
        *_availability(
            "call_avail",
            "biz_dent",
            "loc_dent_cbd",
            TUESDAY,
            THURSDAY,
            service="Check-up and Clean",
        ),
        AIMessage(content="At the CBD, like last time? Tuesday 9am or Thursday 2pm."),
        HumanMessage(content=answer),
    ]
    call = _hold(
        business_id="biz_dent",
        location_id="loc_dent_cbd",
        service="Check-up and Clean",
        start=THURSDAY,
    )
    assert unpicked_fields(call, thread) == []


def test_weekday_only_pick_refuses_when_two_services_offered_that_day() -> None:
    """Two different services offered on Thursday -> weekday alone does not pick a service."""
    thread: list[Any] = [
        HumanMessage(content="Book at Sharp and Co next week."),
        *_availability(
            "call_avail_1",
            "biz_salon_1",
            "loc_bne_valley",
            THURSDAY,
            staff="Marcus",
            service="Men's Haircut",
        ),
        *_availability(
            "call_avail_2",
            "biz_salon_1",
            "loc_bne_valley",
            THURSDAY,
            staff="Marcus",
            service="Skin Fade",
        ),
        AIMessage(content="Thursday at two is free. Which service and time suits?"),
        HumanMessage(content="Thursday."),
    ]
    call = _hold(
        business_id="biz_salon_1",
        location_id="loc_bne_valley",
        service="Men's Haircut",
        start=THURSDAY,
        staff_name="Marcus",
    )
    assert "service" in unpicked_fields(call, thread)


def test_weekday_only_pick_refuses_service_when_multi_service_menu_and_reply_omits_service() -> (
    None
):
    """When a multi-service menu is known and the reply never named the service, 'Thursday.' does
    not silently accept a service the model picked behind the scenes."""
    thread: list[Any] = [
        HumanMessage(content="Book at Sharp and Co next week."),
        *_pricing("call_menu", "biz_salon_1", ["Men's Haircut", "Skin Fade"]),
        *_availability(
            "call_avail",
            "biz_salon_1",
            "loc_bne_valley",
            TUESDAY,
            THURSDAY,
            staff="Marcus",
            service="Skin Fade",
        ),
        AIMessage(content="Tuesday at nine or Thursday at two?"),
        HumanMessage(content="Thursday."),
    ]
    call = _hold(
        business_id="biz_salon_1",
        location_id="loc_bne_valley",
        service="Skin Fade",
        start=THURSDAY,
        staff_name="Marcus",
    )
    assert unpicked_fields(call, thread) == ["service"]


def test_weekday_only_pick_refuses_service_when_availability_read_after_weekday() -> None:
    """Slots read AFTER the caller said 'Thursday.' were never offered to them."""
    thread: list[Any] = [
        HumanMessage(content="Book at Valley Dental next week."),
        AIMessage(content="Which day suits you?"),
        HumanMessage(content="Thursday."),
        *_availability(
            "call_avail",
            "biz_dent",
            "loc_dent_cbd",
            THURSDAY,
            service="Check-up and Clean",
        ),
    ]
    call = _hold(
        business_id="biz_dent",
        location_id="loc_dent_cbd",
        service="Check-up and Clean",
        start=THURSDAY,
    )
    assert "service" in unpicked_fields(call, thread)


# --- Scripted graph tests per case shape (asserting model call counts) ---------------------------


class _FX23Backend(StubBackend):
    """StubBackend extended with the 1-service venues from LT-01, LT-02 and CL-08."""

    _LOCATIONS = {
        **StubBackend._LOCATIONS,
        "loc_dent_valley": "Australia/Brisbane",
        "loc_dent_cbd": "Australia/Brisbane",
        "loc_kneaded": "Australia/Brisbane",
    }
    _LOCATION_NAMES = {
        **StubBackend._LOCATION_NAMES,
        "loc_dent_valley": "Fortitude Valley",
        "loc_dent_cbd": "Brisbane CBD",
        "loc_kneaded": "Newstead",
    }
    _BUSINESS_LOCATIONS = {
        **StubBackend._BUSINESS_LOCATIONS,
        "biz_dent": ("loc_dent_valley", "loc_dent_cbd"),
        "biz_kneaded": ("loc_kneaded",),
    }
    _BUSINESSES = {
        **StubBackend._BUSINESSES,
        "biz_dent": "Valley Dental",
        "biz_kneaded": "Kneaded Massage",
    }
    _CATALOG = {
        **StubBackend._CATALOG,
        "biz_dent": (
            ServicePrice(
                service="Check-up and Clean", duration_minutes=45, price=180.0, currency="AUD"
            ),
        ),
        "biz_kneaded": (
            ServicePrice(service="Massage", duration_minutes=60, price=110.0, currency="AUD"),
        ),
    }

    async def search_providers(
        self,
        principal: Principal,
        query: str,
        category: str | None,
        near: tuple[float, float] | None = None,
        radius_km: float | None = None,
        area: str | None = None,
        accuracy_m: float | None = None,
        caller_position: tuple[float, float] | None = None,
        window: Any = None,
        country: str | None = None,
    ) -> list[Provider]:
        folded = query.strip().casefold()
        if "valley" in folded or "dental" in folded:
            return [
                Provider(
                    business_id="biz_dent",
                    location_id="loc_dent_valley",
                    timezone="Australia/Brisbane",
                    name="Valley Dental",
                    category="Dental",
                    rating=4.8,
                    area="Fortitude Valley, Brisbane",
                    matching_services=["Check-up and Clean"],
                ),
                Provider(
                    business_id="biz_dent",
                    location_id="loc_dent_cbd",
                    timezone="Australia/Brisbane",
                    name="Valley Dental",
                    category="Dental",
                    rating=4.8,
                    area="Brisbane CBD, Brisbane",
                    matching_services=["Check-up and Clean"],
                ),
            ]
        if "kneaded" in folded or "massage" in folded:
            return [
                Provider(
                    business_id="biz_kneaded",
                    location_id="loc_kneaded",
                    timezone="Australia/Brisbane",
                    name="Kneaded Massage",
                    category="Massage",
                    rating=4.9,
                    area="Newstead, Brisbane",
                    matching_services=["Massage"],
                )
            ]
        return await super().search_providers(
            principal,
            query,
            category,
            near=near,
            radius_km=radius_km,
            area=area,
            accuracy_m=accuracy_m,
            caller_position=caller_position,
            window=window,
            country=country,
        )

    async def get_availability(
        self,
        principal: Principal,
        business_id: str,
        service: str,
        staff_name: str | None,
        date_from: datetime,
        date_to: datetime,
        location_id: str | None = None,
    ) -> list[Slot]:
        if business_id == "biz_dent":
            if location_id == "loc_dent_valley":
                return [
                    Slot(
                        start_at=MONDAY,
                        end_at=MONDAY + timedelta(minutes=45),
                        staff_id="staff_patel",
                        staff_name="Dr Patel",
                        location_id="loc_dent_valley",
                        timezone="Australia/Brisbane",
                    )
                ]
            if date_to.date() == MONDAY.date():
                mon_cbd = MONDAY.replace(hour=14)
                return [
                    Slot(
                        start_at=mon_cbd,
                        end_at=mon_cbd + timedelta(minutes=45),
                        staff_id="staff_patel",
                        staff_name="Dr Patel",
                        location_id="loc_dent_cbd",
                        timezone="Australia/Brisbane",
                    )
                ]
            return [
                Slot(
                    start_at=TUESDAY,
                    end_at=TUESDAY + timedelta(minutes=45),
                    staff_id="staff_patel",
                    staff_name="Dr Patel",
                    location_id="loc_dent_cbd",
                    timezone="Australia/Brisbane",
                ),
                Slot(
                    start_at=THURSDAY,
                    end_at=THURSDAY + timedelta(minutes=45),
                    staff_id="staff_patel",
                    staff_name="Dr Patel",
                    location_id="loc_dent_cbd",
                    timezone="Australia/Brisbane",
                ),
            ]
        if business_id == "biz_kneaded":
            start = MONDAY.replace(hour=18)
            return [
                Slot(
                    start_at=start,
                    end_at=start + timedelta(minutes=60),
                    staff_id="staff_sora",
                    staff_name="Sora",
                    location_id="loc_kneaded",
                    timezone="Australia/Brisbane",
                )
            ]
        return await super().get_availability(
            principal,
            business_id,
            service,
            staff_name,
            date_from,
            date_to,
            location_id=location_id,
        )


def _call_msg(call_id: str, name: str, args: dict[str, Any]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"id": call_id, "name": name, "args": args, "type": "tool_call"}],
    )


async def test_graph_lt01_search_providers_single_service_holds_on_t2() -> None:
    """LT-01 through build_graph: T1 search + availability + reply, T2 'Valley, 10.' holds in 1
    model call (total 4 calls across both turns, zero refusals)."""
    backend = _FX23Backend(now=NOW)

    class _Model:
        def __init__(self) -> None:
            self.calls = 0

        async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
            self.calls += 1
            done = {m.name: m for m in messages if isinstance(m, ToolMessage)}
            if self.calls == 1:
                return _call_msg("c_search", "search_providers", {"query": "Valley Dental"})
            rows = json.loads(str(done["search_providers"].content))
            valley = next(r for r in rows if "Fortitude Valley" in r["area"])
            cbd = next(r for r in rows if "CBD" in r["area"])
            if self.calls == 2:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "c_av_v",
                            "name": "get_availability",
                            "args": {
                                "business_id": valley["business_id"],
                                "location_id": valley["location_id"],
                                "service": "Check-up and Clean",
                                "date_from": "2026-07-20T00:00:00+10:00",
                                "date_to": "2026-07-20T23:59:00+10:00",
                            },
                            "type": "tool_call",
                        },
                        {
                            "id": "c_av_c",
                            "name": "get_availability",
                            "args": {
                                "business_id": cbd["business_id"],
                                "location_id": cbd["location_id"],
                                "service": "Check-up and Clean",
                                "date_from": "2026-07-20T00:00:00+10:00",
                                "date_to": "2026-07-20T23:59:00+10:00",
                            },
                            "type": "tool_call",
                        },
                    ],
                )
            if self.calls == 3:
                return AIMessage(content="Fortitude Valley at 10 or the CBD at 2?")
            if self.calls == 4:
                return _call_msg(
                    "c_hold",
                    "hold_create_booking",
                    {
                        "business_id": valley["business_id"],
                        "location_id": valley["location_id"],
                        "service": "Check-up and Clean",
                        "staff_name": "Dr Patel",
                        "start_at": MONDAY.isoformat(),
                    },
                )
            return AIMessage(content="Unexpected recovery call.")

    model = _Model()
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    config: dict[str, Any] = {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": "u1:lt01"}}
    t1 = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Book a dental check-up at Valley Dental Monday.")],
            "pending_confirmation": None,
        },
        config=config,
    )
    assert not _held(t1)
    assert model.calls == 3

    t2 = await graph.ainvoke({"messages": [HumanMessage(content="Valley, 10.")]}, config=config)
    assert _held(t2) and len(backend._holds) == 1
    assert model.calls == 4


async def test_graph_cl08_kneaded_single_service_holds_on_t1() -> None:
    """CL-08 through build_graph: T1 'Book Kneaded at 6 Monday...' -> search_providers +
    get_availability -> hold_create_booking(Massage) succeeds with no refusal (3 model calls)."""
    backend = _FX23Backend(now=NOW)

    class _Model:
        def __init__(self) -> None:
            self.calls = 0

        async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
            self.calls += 1
            done = {m.name: m for m in messages if isinstance(m, ToolMessage)}
            if self.calls == 1:
                return _call_msg("c_search", "search_providers", {"query": "Kneaded"})
            row = json.loads(str(done["search_providers"].content))[0]
            if self.calls == 2:
                return _call_msg(
                    "c_av",
                    "get_availability",
                    {
                        "business_id": row["business_id"],
                        "location_id": row["location_id"],
                        "service": "Massage",
                        "date_from": "2026-07-20T00:00:00+10:00",
                        "date_to": "2026-07-20T23:59:00+10:00",
                    },
                )
            if self.calls == 3:
                return _call_msg(
                    "c_hold",
                    "hold_create_booking",
                    {
                        "business_id": row["business_id"],
                        "location_id": row["location_id"],
                        "service": "Massage",
                        "staff_name": "Sora",
                        "start_at": MONDAY.replace(hour=18).isoformat(),
                    },
                )
            return AIMessage(content="Unexpected recovery call.")

    model = _Model()
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    config: dict[str, Any] = {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": "u1:cl08"}}
    res = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(content="Book Kneaded at 6 Monday, and push dinner with Sam to 8.")
            ],
            "pending_confirmation": None,
        },
        config=config,
    )
    assert _held(res) and len(backend._holds) == 1
    assert model.calls == 3


async def test_graph_lt02_weekday_only_pick_holds_without_menu() -> None:
    """LT-02 through build_graph: T1 my_bookings + get_availability (no search_providers, no
    get_service_pricing) -> reply -> T2 'Thursday.' holds Check-up and Clean in 1 call (total 4)."""
    backend = _FX23Backend(now=NOW)
    backend.set_data_consent(DataConsentKind.PREVIOUS_BOOKINGS, True)
    backend.seed_booking(
        owner="caller",
        business_id="biz_salon_1",
        location_id="loc_bne_valley",
        service="Men's Haircut",
        staff_name="Marcus",
        start_at=datetime(2026, 6, 19, 15, 0, tzinfo=AEST),
        status=BookingStatus.COMPLETED,
        user_id="u1",
    )
    backend.seed_booking(
        owner="caller",
        business_id="biz_dent",
        location_id="loc_dent_cbd",
        service="Check-up and Clean",
        staff_name="Dr Patel",
        start_at=datetime(2026, 1, 21, 14, 0, tzinfo=AEST),
        status=BookingStatus.COMPLETED,
        user_id="u1",
    )

    class _Model:
        def __init__(self) -> None:
            self.calls = 0

        async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
            self.calls += 1
            done = {m.name: m for m in messages if isinstance(m, ToolMessage)}
            if self.calls == 1:
                return _call_msg("c_past", "my_bookings", {"include_past": True})
            rows = json.loads(str(done["my_bookings"].content))
            dental = next(r for r in rows if r["service"] == "Check-up and Clean")
            if self.calls == 2:
                return _call_msg(
                    "c_av",
                    "get_availability",
                    {
                        "business_id": dental["business_id"],
                        "location_id": dental["location_id"],
                        "service": "Check-up and Clean",
                        "date_from": "2026-07-20T00:00:00+10:00",
                        "date_to": "2026-07-26T23:59:00+10:00",
                    },
                )
            if self.calls == 3:
                return AIMessage(content="At the CBD, like last time? Tuesday 9am or Thursday 2pm.")
            if self.calls == 4:
                return _call_msg(
                    "c_hold",
                    "hold_create_booking",
                    {
                        "business_id": dental["business_id"],
                        "location_id": dental["location_id"],
                        "service": "Check-up and Clean",
                        "staff_name": "Dr Patel",
                        "start_at": THURSDAY.isoformat(),
                    },
                )
            return AIMessage(content="Unexpected recovery call.")

    model = _Model()
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    config: dict[str, Any] = {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": "u1:lt02"}}
    t1 = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(content="Book a dental check-up at Valley Dental next week.")
            ],
            "pending_confirmation": None,
        },
        config=config,
    )
    assert not _held(t1)
    assert model.calls == 3

    t2 = await graph.ainvoke({"messages": [HumanMessage(content="Thursday.")]}, config=config)
    assert _held(t2) and len(backend._holds) == 1
    assert model.calls == 4
