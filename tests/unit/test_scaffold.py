"""P0/P1 scaffold tests — the skeleton imports and its contracts hold, no AWS/Bedrock needed."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from concierge.tools import SIDE_EFFECTING_TOOLS, build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.principal import BusinessMembership, Principal, StaffRole


def test_app_healthz() -> None:
    from fastapi.testclient import TestClient

    from concierge.api import create_app

    # No lifespan here: /healthz must answer before the graph exists — it is the ECS liveness probe.
    resp = TestClient(create_app()).get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_graph_builds_with_expected_tools() -> None:
    """The graph compiles and the tool set matches the documented catalog."""
    from concierge.brain.graph import build_graph

    graph = build_graph(StubBackend())
    assert graph is not None

    names = {t.name for t in build_tools(StubBackend())}
    assert names == {
        "current_date",
        "where_am_i",
        "end_call",
        "show_last_options",
        "search_providers",
        "list_categories",
        "list_areas",
        "get_service_pricing",
        "get_opening_hours",
        "get_availability",
        "find_openings",
        "my_bookings",
        "my_calendar",
        "find_calendar_items",
        "add_calendar_item",
        "change_calendar_item",
        "mark_calendar_item_done",
        "remove_calendar_item",
        "check_schedule_conflicts",
        "hold_create_booking",
        "hold_reschedule_booking",
        "hold_cancel_booking",
        "hold_join_waitlist",
    }
    # Every side-effecting tool the gate must guard is a real tool.
    assert SIDE_EFFECTING_TOOLS <= names


def test_no_tool_can_commit_a_write() -> None:
    """INV-005, structurally: the model's catalog contains nothing that commits.

    Every write tool only ever *reserves*; the commit lives in the graph behind the interrupt. If a
    change ever adds a committing tool, the gate stops being the only path to a side-effect — so
    this guards the invariant, not merely the naming convention.
    """
    names = {t.name for t in build_tools(StubBackend())}
    assert not {n for n in names if n.startswith(("create_", "confirm_", "cancel_", "reschedule_"))}
    assert all(n.startswith("hold_") for n in SIDE_EFFECTING_TOOLS)


def test_principal_is_never_a_model_visible_argument() -> None:
    """INV-001/FR-011: identity travels out-of-band, never in a tool's schema.

    ``config`` must be *injected* by LangChain, not offered to the model — a ``RunnableConfig``
    parameter carrying a default silently lands in the model-visible args schema instead, which is
    exactly the bug this guards against.
    """
    for tool in build_tools(StubBackend()):
        assert "config" not in tool.args, f"{tool.name} exposes config to the model"
        assert "principal" not in tool.args, f"{tool.name} exposes principal to the model"
        assert "user_id" not in tool.args, f"{tool.name} takes identity as an argument"


def test_principal_rbac_privilege_order() -> None:
    """Lower role number = more privileged (matches backend tenancy.Role)."""
    p = Principal(
        user_id="u1",
        businesses=(BusinessMembership(business_id="biz_salon_1", staff_role=StaffRole.ADMIN),),
    )
    assert p.is_member("biz_salon_1")
    assert p.has_role("biz_salon_1", StaffRole.ADMIN)
    assert p.has_role("biz_salon_1", StaffRole.STAFF)  # admin satisfies a staff-min requirement
    assert not p.has_role("biz_salon_1", StaffRole.OWNER)  # admin is not an owner
    assert not p.is_member("biz_other")


async def test_tool_refuses_without_principal() -> None:
    """A tool invoked with no verified principal fails closed (FR-012)."""
    tools = {t.name: t for t in build_tools(StubBackend())}
    with pytest.raises(PermissionError):
        await tools["search_providers"].ainvoke({"query": ""}, config={"configurable": {}})


async def test_stub_availability_offers_alternatives() -> None:
    """The stub returns free slots within business hours, so alternative-offering flows are testable.

    Searched over a WEEK, not a zero-width range: biz_salon_1 is deliberately booked out for the
    first three days (see StubBackend.get_availability), so a same-day-only query correctly returns
    nothing. That refusal is the scenario, not a bug — the week-long range is what surfaces the
    alternatives the model is supposed to offer.
    """
    # Pin the clock: the stub anchors its free days on "today", so the scenario is only
    # deterministic if the test controls what today is.
    start = datetime(2026, 7, 17, 14, 0, tzinfo=UTC)  # a Friday 2pm
    backend = StubBackend(now=start)
    slots = await backend.get_availability(
        Principal(user_id="u1"),
        "biz_salon_1",
        "Men's Haircut",
        None,
        start,
        start + timedelta(days=7),
        "loc_bne_valley",
    )
    assert slots, "stub should offer at least one free alternative slot"
    # Business hours only — the old grid could emit 1am, which no salon offers.
    assert all(9 <= s.start_at.hour < 17 for s in slots)
    assert all(s.start_at.weekday() != 6 for s in slots), "closed Sundays"


@pytest.mark.asyncio
async def test_stub_scenarios_put_reputation_and_availability_in_tension() -> None:
    """The two salons must disagree: the good one is booked, the available one is poorly rated.

    This is what stops a concierge that always picks result #1 from looking correct.
    """
    start = datetime(2026, 7, 17, 9, 0, tzinfo=UTC)
    backend = StubBackend(now=start)
    providers = await backend.search_providers(Principal(user_id="u1"), "", None)
    by_id = {p.business_id: p for p in providers}
    assert by_id["biz_salon_1"].rating > 4.5
    assert by_id["biz_salon_2"].rating < 3.0

    tomorrow = start + timedelta(days=1)
    good = await backend.get_availability(
        Principal(user_id="u1"),
        "biz_salon_1",
        "Men's Haircut",
        None,
        start,
        tomorrow,
        "loc_bne_valley",
    )
    cheap = await backend.get_availability(
        Principal(user_id="u1"), "biz_salon_2", "Men's Haircut", None, start, tomorrow
    )
    assert not good, "the well-rated salon must have nothing tomorrow"
    assert cheap, "the poorly-rated salon must have slots tomorrow"


@pytest.mark.asyncio
async def test_stub_pricing_is_aud_and_differs_per_business() -> None:
    backend = StubBackend()
    premium = await backend.get_service_pricing(Principal(user_id="u1"), "biz_salon_1")
    budget = await backend.get_service_pricing(Principal(user_id="u1"), "biz_salon_2")
    assert all(p.currency == "AUD" for p in premium + budget)
    assert min(p.price for p in premium) > min(p.price for p in budget)
