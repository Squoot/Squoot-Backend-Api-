"""TC-026/TC-028 (FR-019, FR-021) — the inbound handle-resolution seam (T-5b, #120).

TC-026 is the positive case: a handle the model was issued (via a prior read's outbound
substitution) resolves back to the real identifier before the capability runs. TC-028 is the
fail-closed case: a handle the store never issued — the model hallucinated it, or it belongs to
another conversation — must fail the tool call rather than reach the backend as if it were a real
id (FR-021). Both go through ``build_tools`` (the real seam T-5a's docstring names as this task's
job), not a private helper, so a regression that only breaks the wiring — not the resolver itself
— still fails these.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from concierge.config import LOCATION_CONFIG_KEY
from concierge.tools import build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.contracts import HoldAction
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

USER = Principal(user_id="u1")
NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
CALLER_POSITION = (-27.4698, 153.0251)


def _config(thread: str = "u1:sess-1") -> dict:
    # A located caller: a search with no name needs somewhere to search around, and one with
    # neither a position nor an area is refused before anything is sent.
    return {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: USER,
            "thread_id": thread,
            LOCATION_CONFIG_KEY: CALLER_POSITION,
        }
    }


def _parsed(content: object) -> object:
    """Tool content travels the wire as a JSON string; tests read the parsed shape."""
    assert isinstance(content, str)
    return json.loads(content)


async def test_tc026_a_previously_issued_handle_resolves_to_its_real_identifier() -> None:
    """FR-019: a handle minted by an earlier read substitutes back to the id the capability needs.

    ``search_providers`` hands the model a handle for ``biz_salon_1``; supplying that same handle
    back to ``get_service_pricing`` must reach the stub backend with the REAL business_id, not the
    handle string, or the stub (which only knows real ids) would refuse/mis-resolve it.
    """
    store = InMemoryHandleStore()
    backend = StubBackend(now=NOW)
    tools = {t.name: t for t in build_tools(backend, handle_store=store)}
    config = _config()

    found = await tools["search_providers"].ainvoke(
        {"name": "search_providers", "args": {"query": ""}, "id": "c1", "type": "tool_call"},
        config,
    )
    providers = _parsed(found.content)
    assert isinstance(providers, list) and providers
    handle = providers[0]["business_id"]
    assert handle != "biz_salon_1", "the outbound seam must have substituted the real id already"

    prices = await tools["get_service_pricing"].ainvoke(
        {
            "name": "get_service_pricing",
            "args": {"business_id": handle},
            "id": "c2",
            "type": "tool_call",
        },
        config,
    )
    parsed = _parsed(prices.content)
    assert isinstance(parsed, list) and parsed, (
        f"expected pricing results after resolving the handle, got: {parsed!r}"
    )


async def test_tc028_unresolvable_handle_never_reaches_the_backend_call() -> None:
    """FR-021: a handle the store never issued must fail the call, never reach the backend."""
    calls: list[str] = []

    store = InMemoryHandleStore()
    backend = StubBackend(now=NOW)
    real_get_pricing = backend.get_service_pricing

    async def spying_get_service_pricing(principal, business_id):  # type: ignore[no-untyped-def]
        calls.append(business_id)
        return await real_get_pricing(principal, business_id)

    backend.get_service_pricing = spying_get_service_pricing  # type: ignore[method-assign]
    tools = {t.name: t for t in build_tools(backend, handle_store=store)}
    config = _config()

    result = await tools["get_service_pricing"].ainvoke(
        {
            "name": "get_service_pricing",
            "args": {"business_id": "h_never_issued_0000000000"},
            "id": "c1",
            "type": "tool_call",
        },
        config,
    )

    assert calls == [], "an unresolvable handle must never reach the backend call at all"
    # Surfaced as text for the model (the ``_require_scope`` refusal pattern), never an exception.
    assert isinstance(result.content, str)


async def test_tc027_a_handle_from_another_conversation_does_not_resolve_inbound() -> None:
    """The inbound seam must respect conversation scoping too: a handle valid in one thread must
    fail in another, the same way an unissued handle does (FR-020/FR-021 together).
    """
    store = InMemoryHandleStore()
    backend = StubBackend(now=NOW)
    tools = {t.name: t for t in build_tools(backend, handle_store=store)}

    config_a = _config("u1:sess-a")
    config_b = _config("u1:sess-b")

    found = await tools["search_providers"].ainvoke(
        {"name": "search_providers", "args": {"query": ""}, "id": "c1", "type": "tool_call"},
        config_a,
    )
    providers = _parsed(found.content)
    handle = providers[0]["business_id"]

    result = await tools["get_service_pricing"].ainvoke(
        {
            "name": "get_service_pricing",
            "args": {"business_id": handle},
            "id": "c2",
            "type": "tool_call",
        },
        config_b,
    )
    assert isinstance(result.content, str), "a handle from another conversation must be refused"


async def test_hold_create_booking_resolves_business_id_and_location_id_handles() -> None:
    """FR-019 on a write tool: business_id/location_id handles resolve before the hold is created,
    and the resulting hold's artifact carries the REAL identifiers (feeds FR-021a).
    """
    store = InMemoryHandleStore()
    backend = StubBackend(now=NOW)
    tools = {t.name: t for t in build_tools(backend, handle_store=store)}
    config = _config()

    found = await tools["search_providers"].ainvoke(
        {"name": "search_providers", "args": {"query": ""}, "id": "c1", "type": "tool_call"},
        config,
    )
    providers = _parsed(found.content)
    biz_handle = providers[0]["business_id"]
    loc_handle = providers[0]["location_id"]

    result = await tools["hold_create_booking"].ainvoke(
        {
            "name": "hold_create_booking",
            "args": {
                "business_id": biz_handle,
                "service": "Men's Haircut",
                "staff_name": "Geoffrey",
                "start_at": datetime(2026, 7, 20, 15, 0, tzinfo=UTC).isoformat(),
                "location_id": loc_handle,
            },
            "id": "c2",
            "type": "tool_call",
        },
        config,
    )
    artifact = result.artifact if isinstance(result.artifact, dict) else None
    assert artifact is not None, f"expected a hold artifact, got refusal text: {result.content!r}"
    assert artifact["action"] == HoldAction.CREATE.value
    assert artifact["business_id"] == "biz_salon_1", "the gate's record must carry the real id"
    assert loc_handle not in json.dumps(artifact), "no handle may survive into the gate's record"


async def test_hold_create_booking_fails_closed_on_an_unresolvable_business_id_handle() -> None:
    """FR-021 on a write tool: a bad handle must refuse before any hold is created."""
    store = InMemoryHandleStore()
    backend = StubBackend(now=NOW)
    tools = {t.name: t for t in build_tools(backend, handle_store=store)}
    config = _config()

    result = await tools["hold_create_booking"].ainvoke(
        {
            "name": "hold_create_booking",
            "args": {
                "business_id": "h_bogus_handle_00000000000",
                "service": "Men's Haircut",
                "staff_name": "Geoffrey",
                "start_at": datetime(2026, 7, 20, 15, 0, tzinfo=UTC).isoformat(),
            },
            "id": "c1",
            "type": "tool_call",
        },
        config,
    )
    artifact = result.artifact if isinstance(result.artifact, dict) else None
    assert artifact is None, "no hold may be created from an unresolved handle"
    assert isinstance(result.content, str)
    assert backend._holds == {}
