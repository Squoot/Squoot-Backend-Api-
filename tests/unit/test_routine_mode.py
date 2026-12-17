"""Routine mode: a background run's brain has read tools only (concierge-agent-parity FR-024,
INV-001, TC-034).

Two layers, each asserted through the real graph with a scripted model:

1. build time: ``build_graph(initiator=Initiator.ROUTINE)`` binds only ``ROUTINE_TOOLS``, so the
   model is never shown a ``hold_*`` or a calendar write;
2. run time: ``gate`` refuses every call outside ``ROUTINE_TOOLS`` in a routine graph, and in any
   run whose config carries a routine initiator, even on a caller-built graph.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.config import INITIATOR_CONFIG_KEY, Initiator, get_settings
from concierge.tools import (
    CALENDAR_WRITE_TOOLS,
    ROUTINE_TOOLS,
    SIDE_EFFECTING_TOOLS,
    TOOL_SCOPES,
    build_tools,
    routine_catalog,
)
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from ._caller_picked import caller_picked

USER = Principal(user_id="u1")
NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
SLOT = datetime(2026, 7, 17, 15, 0, tzinfo=UTC)

HOLD_CALL = {
    "name": "hold_create_booking",
    "args": {
        "business_id": "biz_salon_1",
        "service": "Men's Haircut",
        "staff_name": "Geoffrey",
        "start_at": SLOT.isoformat(),
        "location_id": "loc_bne_valley",
    },
    "id": "call_hold_1",
    "type": "tool_call",
}
CALENDAR_CALL = {
    "name": "add_calendar_item",
    "args": {"title": "Haircut", "date": "2026-07-18"},
    "id": "call_cal_1",
    "type": "tool_call",
}
READ_CALL = {"name": "current_date", "args": {}, "id": "call_read_1", "type": "tool_call"}


class _Recorder:
    """A model factory that records every catalog it is asked to bind, then replays replies."""

    def __init__(self, replies: list[AIMessage]) -> None:
        self.catalogs: list[list[str]] = []
        self._replies = list(replies)
        self.calls = 0

    def __call__(self, tier: Any, tools: list[Any]) -> _Recorder:
        self.catalogs.append([t.name for t in tools])
        return self

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.calls += 1
        if self._replies:
            return self._replies.pop(0)
        return AIMessage(content="Nothing to suggest.")


def _config(thread: str, **extra: Any) -> dict:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread, **extra}}


def _answers(messages: list[Any]) -> dict[str, list[ToolMessage]]:
    by_id: dict[str, list[ToolMessage]] = {}
    for message in messages:
        if isinstance(message, ToolMessage):
            by_id.setdefault(message.tool_call_id, []).append(message)
    return by_id


# --- the catalog ---------------------------------------------------------------------------


def test_routine_tools_are_reads_only() -> None:
    """TC-034: every routine tool has a read scope; no hold_*, no calendar write, no hang-up."""
    assert ROUTINE_TOOLS, "a routine must still be able to read"
    for name in ROUTINE_TOOLS:
        assert TOOL_SCOPES[name].endswith(":read"), name
    assert not ROUTINE_TOOLS & SIDE_EFFECTING_TOOLS
    assert not ROUTINE_TOOLS & CALENDAR_WRITE_TOOLS
    assert not any(name.startswith(("hold_", "confirm", "create_")) for name in ROUTINE_TOOLS)
    assert "end_call" not in ROUTINE_TOOLS
    # A7: INV-003 names bookings consent only, and INV-006 keeps location a hint: no calendar
    # read and no caller location in a background run.
    assert not ROUTINE_TOOLS & {"my_calendar", "find_calendar_items", "where_am_i"}
    from concierge.worker.runner import ROUTINE_SCOPES

    assert "calendar:read" not in ROUTINE_SCOPES
    assert ROUTINE_SCOPES == {"availability:read", "bookings:read"}


def test_routine_catalog_is_an_allowlist() -> None:
    """A tool the scope table does not know stays out: a new write cannot slip in unnoticed."""

    class _Unknown:
        name = "book_it_now"

    tools = [*build_tools(StubBackend(now=NOW)), _Unknown()]
    names = [t.name for t in routine_catalog(tools)]
    assert "book_it_now" not in names
    assert set(names) == ROUTINE_TOOLS & {t.name for t in tools}
    assert {"my_bookings", "get_availability", "search_providers"} <= set(names)


async def test_routine_graph_binds_reads_only() -> None:
    """TC-034: given a background run, when the brain is built and called, the model is only
    ever shown read tools."""
    factory = _Recorder([AIMessage(content="Nothing to suggest.")])
    graph = build_graph(
        StubBackend(now=NOW),
        checkpointer=InMemorySaver(),
        model_factory=factory,
        initiator=Initiator.ROUTINE,
    )
    await graph.ainvoke(
        {"messages": [HumanMessage(content="rebook check")], "pending_confirmation": None},
        config=_config("routine:1"),
    )
    assert factory.catalogs, "the model was never asked for"
    for catalog in factory.catalogs:
        assert set(catalog) <= ROUTINE_TOOLS
        assert not set(catalog) & (SIDE_EFFECTING_TOOLS | CALENDAR_WRITE_TOOLS)


async def test_caller_graph_catalog_unchanged() -> None:
    """INV-005: the default (caller) graph still binds the full catalog, holds included."""
    factory = _Recorder([AIMessage(content="Hi.")])
    graph = build_graph(StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=factory)
    await graph.ainvoke(
        {"messages": [HumanMessage(content="hi")], "pending_confirmation": None},
        config=_config("caller:1"),
    )
    assert set(factory.catalogs[0]) == {t.name for t in build_tools(StubBackend(now=NOW))}


# --- the model names a write anyway --------------------------------------------------------


async def test_routine_graph_refuses_a_named_write_and_holds_nothing() -> None:
    """INV-001: a model that names hold_* and a calendar write anyway gets each refused, once,
    on its own id; the read in the same batch still runs; no hold exists and no interrupt."""
    backend = StubBackend(now=NOW)
    factory = _Recorder([AIMessage(content="", tool_calls=[READ_CALL, HOLD_CALL, CALENDAR_CALL])])
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=factory, initiator=Initiator.ROUTINE
    )
    result = await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None},
        config=_config("routine:2"),
    )

    assert "__interrupt__" not in result
    assert result.get("pending_confirmation") is None
    assert backend._holds == {}
    assert await backend.my_bookings(USER) == []
    answers = _answers(result["messages"])
    for call in (HOLD_CALL, CALENDAR_CALL):
        assert len(answers[call["id"]]) == 1
        assert answers[call["id"]][0].status == "error"
        assert "background run" in str(answers[call["id"]][0].content)
    assert len(answers[READ_CALL["id"]]) == 1
    assert answers[READ_CALL["id"]][0].status != "error"


async def test_routine_initiator_in_config_refuses_writes_on_a_caller_graph() -> None:
    """Second layer: a routine run handed a caller-built graph still writes nothing."""
    backend = StubBackend(now=NOW)
    factory = _Recorder([AIMessage(content="", tool_calls=[HOLD_CALL])])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    result = await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None},
        config=_config("routine:3", **{INITIATOR_CONFIG_KEY: Initiator.ROUTINE.value}),
    )

    assert "__interrupt__" not in result
    assert result.get("pending_confirmation") is None
    assert backend._holds == {}
    [answer] = _answers(result["messages"])[HOLD_CALL["id"]]
    assert "background run" in str(answer.content)


async def test_unknown_initiator_value_reads_as_routine() -> None:
    """A garbled initiator is the protective side: no writes."""
    backend = StubBackend(now=NOW)
    factory = _Recorder([AIMessage(content="", tool_calls=[HOLD_CALL])])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    result = await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None},
        config=_config("routine:4", **{INITIATOR_CONFIG_KEY: "robot"}),
    )
    assert "__interrupt__" not in result
    assert backend._holds == {}


async def test_caller_initiator_in_config_still_holds() -> None:
    """The guard is not a blanket refusal: an explicit caller run reaches the confirm gate."""
    backend = StubBackend(now=NOW)
    factory = _Recorder([AIMessage(content="", tool_calls=[HOLD_CALL])])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    result = await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None},
        config=_config("caller:2", **{INITIATOR_CONFIG_KEY: Initiator.CALLER.value}),
    )
    assert "__interrupt__" in result


async def test_routine_graph_binds_reads_only_with_compact_schemas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The compact catalog is derived from the routine-narrowed tools, never the full catalog."""
    monkeypatch.setenv("CONCIERGE_COMPACT_TOOL_SCHEMAS_ENABLED", "true")
    get_settings.cache_clear()
    try:
        await test_routine_graph_binds_reads_only()
    finally:
        get_settings.cache_clear()
