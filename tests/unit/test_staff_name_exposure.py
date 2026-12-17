"""TC-034/TC-035 (FR-021d, issue #110) — a staff member's display name reaches a model vendor only
for a staff member the caller has selected, never as part of an enumerated roster.

``get_availability``'s own ``staff_name`` argument IS the caller's selection: the stub's
``biz_salon_1`` roster (``Marcus``/``Devon``, see ``tools/backend.py::StubBackend.get_availability``)
is the fixture built to prove this — an unfiltered query returns slots naming BOTH of them, which is
exactly the unbounded case A-6 forbids.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from concierge.tools import build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

USER = Principal(user_id="u1")
# biz_salon_1 is fully booked for the first 3 days (StubBackend.get_availability's docstring), so
# the window must reach past that to actually get slots back.
NOW = datetime(2026, 8, 21, 9, 0, tzinfo=UTC)


def _tools_by_name() -> dict:
    store = InMemoryHandleStore()
    backend = StubBackend(now=NOW)
    return {t.name: t for t in build_tools(backend, handle_store=store)}


def _config() -> dict:
    return {"configurable": {"thread_id": "t1", PRINCIPAL_CONFIG_KEY: USER}}


def _staff_names(result: dict) -> set[str]:
    """Every staff name the model is shown, across the days the result lists."""
    return {slot["staff_name"] for day in result["days"] for slot in day["slots"]}


async def test_tc034_unfiltered_availability_names_no_staff_member() -> None:
    """TC-034: a result enumerating staff the caller has not selected sends no staff display name."""
    tools = _tools_by_name()

    result = await tools["get_availability"].ainvoke(
        {
            "business_id": "biz_salon_1",
            "location_id": "loc_bne_valley",
            "service": "Men's Haircut",
            "date_from": NOW,
            "date_to": NOW + timedelta(days=10),
            # No staff_name: the caller has selected nobody.
        },
        config=_config(),
    )

    assert isinstance(result, dict), f"expected slots by day, got a refusal: {result}"
    assert result["days"], (
        "fixture must actually return slots for this to be a meaningful assertion"
    )
    names = _staff_names(result)
    # Neither roster member's real name may appear — the whole point of the fixture is that an
    # unfiltered query would otherwise surface BOTH.
    assert "Marcus" not in names
    assert "Devon" not in names


async def test_tc035_selected_staff_members_name_appears() -> None:
    """TC-035: a staff member the caller HAS selected (via the staff_name filter) is named.

    The stub itself never filters ``biz_salon_1``'s roster by the requested name (it always
    alternates Marcus/Devon regardless — see ``StubBackend.get_availability``), so this also
    proves the bound is enforced at the tool boundary rather than merely trusted to the backend:
    Marcus's own slots still name him, and Devon's slots are masked rather than passed through.
    """
    tools = _tools_by_name()

    result = await tools["get_availability"].ainvoke(
        {
            "business_id": "biz_salon_1",
            "location_id": "loc_bne_valley",
            "service": "Men's Haircut",
            "date_from": NOW,
            "date_to": NOW + timedelta(days=10),
            "staff_name": "Marcus",
        },
        config=_config(),
    )

    assert isinstance(result, dict), f"expected slots by day, got a refusal: {result}"
    assert result["days"], (
        "fixture must actually return slots for this to be a meaningful assertion"
    )
    names = _staff_names(result)
    assert "Marcus" in names, "the caller's own selection must still be named"
    assert "Devon" not in names, "a name the caller did not select must not ride along"
