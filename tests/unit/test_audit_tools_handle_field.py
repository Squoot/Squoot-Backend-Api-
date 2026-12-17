"""Audit: a handle stands for one KIND of identifier, and is refused under any other field.

A handle is ``h_`` + sha256(conversation, FIELD, value), so the field it was issued for is part of
its identity. But the store maps only handle -> value, and ``resolve_identifier_args`` looked the
handle up without asking which field it was issued for: a ``business_id`` handle supplied as
``staff_id`` (or a ``location_id`` handle as ``business_id``) resolved, and the capability then
sent a business's id to the backend AS a staff member's.

The handle itself already says which field it belongs to, so the check needs no new storage:
recompute the handle for (conversation, field it was supplied as, value it resolves to) and refuse
when it is not the one supplied, with the same refusal as a handle that never resolved (FR-021).
"""

from __future__ import annotations

from typing import Any

import pytest

from concierge.tools import _unresolvable_refusal, build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.handles import (
    InMemoryHandleStore,
    UnresolvableHandle,
    resolve_identifier_args,
)
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

CONVERSATION = "u1:handles"
CALLER = Principal(user_id="u1", access_token="t")
CALL = {"configurable": {PRINCIPAL_CONFIG_KEY: CALLER, "thread_id": CONVERSATION}}


async def _issued(store: InMemoryHandleStore, **record: str) -> dict[str, Any]:
    return await store.substitute(CONVERSATION, dict(record))


async def test_a_business_handle_supplied_as_a_staff_id_is_refused() -> None:
    store = InMemoryHandleStore()
    handles = await _issued(store, business_id="biz_salon_1")

    with pytest.raises(UnresolvableHandle) as raised:
        await resolve_identifier_args(store, CONVERSATION, {"staff_id": handles["business_id"]})

    assert raised.value.field == "staff_id"


async def test_a_location_handle_supplied_as_a_business_id_is_refused() -> None:
    store = InMemoryHandleStore()
    handles = await _issued(store, business_id="biz_salon_1", location_id="loc_bne_valley")

    with pytest.raises(UnresolvableHandle) as raised:
        await resolve_identifier_args(
            store,
            CONVERSATION,
            {"business_id": handles["location_id"], "location_id": handles["location_id"]},
        )

    assert raised.value.field == "business_id"


async def test_control_each_handle_resolves_under_its_own_field() -> None:
    store = InMemoryHandleStore()
    handles = await _issued(
        store, business_id="biz_salon_1", location_id="loc_bne_valley", staff_id="staff_marcus"
    )

    resolved = await resolve_identifier_args(store, CONVERSATION, dict(handles))

    assert resolved == {
        "business_id": "biz_salon_1",
        "location_id": "loc_bne_valley",
        "staff_id": "staff_marcus",
    }


async def test_control_the_same_value_issued_under_two_fields_resolves_under_each() -> None:
    """The same raw value can be a business id in one record and a location id in another (a
    single-location business keyed alike): each field's own handle still resolves."""
    store = InMemoryHandleStore()
    as_business = await _issued(store, business_id="same_1")
    as_location = await _issued(store, location_id="same_1")

    resolved = await resolve_identifier_args(
        store,
        CONVERSATION,
        {"business_id": as_business["business_id"], "location_id": as_location["location_id"]},
    )

    assert resolved == {"business_id": "same_1", "location_id": "same_1"}


async def test_the_tool_refuses_a_cross_field_handle_in_the_existing_refusal_style() -> None:
    store = InMemoryHandleStore()
    handles = await _issued(store, business_id="biz_salon_1", location_id="loc_bne_valley")
    backend = StubBackend()
    tools = {t.name: t for t in build_tools(backend, handle_store=store)}
    args = {
        "business_id": handles["business_id"],
        "location_id": handles["location_id"],
        "service": "Men's Haircut",
        "staff_name": "Marcus",
        "staff_id": handles["business_id"],  # a business's handle where a staff member's goes
        "start_at": "2026-10-20T10:00:00+10:00",
    }

    message = await tools["hold_create_booking"].ainvoke(
        {"name": "hold_create_booking", "args": args, "id": "c1", "type": "tool_call"}, CALL
    )

    assert message.content == _unresolvable_refusal(
        UnresolvableHandle("staff_id", handles["business_id"])
    )
    assert "biz_salon_1" not in str(message.content)
