"""Compact tool schemas behind ``compact_tool_schemas_enabled`` (concierge-agent-parity T1.14).

Off: the model is bound exactly the schemas it always was (INV-005), pinned per tool. On: every
tool keeps its name and argument schema (names, types, defaults, required, enums) and only its
description changes, every tool has its own compact text, and the real graph still holds a write
and books it once on a yes.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.graph import build_graph
from concierge.config import LOCATION_CONFIG_KEY, get_settings
from concierge.tools import CALENDAR_WRITE_TOOLS, SIDE_EFFECTING_TOOLS, build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.compact_schemas import (
    COMPACT_DESCRIPTIONS,
    CompactTool,
    compact_catalog,
    model_catalog,
)
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from ._caller_picked import caller_picked

NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
SLOT = datetime(2026, 7, 20, 15, 0, tzinfo=UTC)

# The flag-off schemas, one digest per tool over its serialised entry (name, description,
# parameters). A change here means a tool's schema changed: if that was meant, read its compact
# twin in `tools/compact_schemas.py` beside the new text, bring it in line, then update the digest.
OFF_DIGESTS = {
    "current_date": "84227350868492a2",
    "where_am_i": "ea0961936ef675ca",
    "end_call": "693399a243a1397b",
    "show_last_options": "d380f833fdb1638b",
    "search_providers": "0bb6fe3d3827ca65",
    "list_categories": "b9044a35bce985e1",
    "list_areas": "b7d3aa2882e11d9b",
    "get_service_pricing": "9c72f24bac3c96ae",
    "get_opening_hours": "2b1628b9eb999740",
    "get_availability": "b80979b9d24f5481",
    "find_openings": "17cfdca514b52ce9",
    "my_bookings": "6a7bc70c5b863d89",
    "my_calendar": "6c48292adc29ad24",
    "find_calendar_items": "707f894afd261d35",
    "add_calendar_item": "3cc76f8ce4af1f82",
    "change_calendar_item": "bfbe0169d61a6287",
    "mark_calendar_item_done": "f83271e43e080cf4",
    "remove_calendar_item": "b6e0f9364e12141f",
    "check_schedule_conflicts": "b1068cc008429250",
    "hold_create_booking": "75ba30ca88ce70a3",
    "hold_reschedule_booking": "43e68527a4b36a03",
    "hold_cancel_booking": "f121a1eb6351be94",
    "hold_join_waitlist": "a1175e8ae6fa48f9",
}


@pytest.fixture
def flags(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


@pytest.fixture
def compact_on(flags: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    flags.setenv("CONCIERGE_COMPACT_TOOL_SCHEMAS_ENABLED", "true")
    return flags


def _serialised(catalog: list[Any]) -> str:
    """The catalog as every provider path turns it into schemas (`convert_to_openai_tool`)."""
    return json.dumps([convert_to_openai_tool(t) for t in catalog])


def _without_descriptions(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _without_descriptions(v) for k, v in node.items() if k != "description"}
    if isinstance(node, list):
        return [_without_descriptions(v) for v in node]
    return node


def _real() -> list[Any]:
    return build_tools(StubBackend(now=NOW))


# --- flag off ---------------------------------------------------------------------------------


def test_the_flag_defaults_off(flags: pytest.MonkeyPatch) -> None:
    flags.delenv("CONCIERGE_COMPACT_TOOL_SCHEMAS_ENABLED", raising=False)
    assert get_settings().compact_tool_schemas_enabled is False


def test_off_the_model_catalog_is_the_real_tools(flags: pytest.MonkeyPatch) -> None:
    flags.delenv("CONCIERGE_COMPACT_TOOL_SCHEMAS_ENABLED", raising=False)
    tools = _real()
    assert model_catalog(tools) is tools


def test_off_each_tool_schema_is_pinned() -> None:
    digests = {
        entry["function"]["name"]: hashlib.sha256(
            json.dumps(entry, sort_keys=True).encode()
        ).hexdigest()[:16]
        for entry in (convert_to_openai_tool(t) for t in _real())
    }
    assert digests == OFF_DIGESTS


# --- flag on: structure -----------------------------------------------------------------------


def test_every_tool_has_its_own_compact_description() -> None:
    names = [t.name for t in _real()]
    assert list(COMPACT_DESCRIPTIONS) == names, "one entry per tool, in build_tools order"
    for real, compact in zip(_real(), compact_catalog(_real()), strict=True):
        assert compact.description == COMPACT_DESCRIPTIONS[real.name]
        # Never longer; `hold_reschedule_booking`'s one line is already as short as it gets.
        assert len(compact.description) <= len(real.description or ""), real.name


def test_a_tool_with_no_compact_description_fails_rather_than_falls_back() -> None:
    @tool
    def brand_new_tool(x: str) -> str:
        """A tool nobody wrote a compact text for."""
        return x

    with pytest.raises(KeyError, match="brand_new_tool"):
        compact_catalog([*_real(), brand_new_tool])


def test_on_only_descriptions_change() -> None:
    real = [convert_to_openai_tool(t) for t in _real()]
    compact = [convert_to_openai_tool(t) for t in compact_catalog(_real())]
    assert [e["function"]["name"] for e in compact] == [e["function"]["name"] for e in real]
    for before, after in zip(real, compact, strict=True):
        name = before["function"]["name"]
        params_before, params_after = (
            before["function"]["parameters"],
            after["function"]["parameters"],
        )
        assert set(params_after.get("properties", {})) == set(
            params_before.get("properties", {})
        ), name
        assert params_after.get("required") == params_before.get("required"), name
        assert _without_descriptions(after) == _without_descriptions(before), name


def test_on_the_catalog_is_smaller() -> None:
    assert len(_serialised(compact_catalog(_real()))) < 0.7 * len(_serialised(_real()))


def test_a_compact_tool_is_never_run() -> None:
    entry = compact_catalog(_real())[0]
    assert isinstance(entry, CompactTool)
    with pytest.raises(RuntimeError, match="never run"):
        entry.invoke({})


# --- flag on: the constraints the compact texts must keep -------------------------------------


def test_every_hold_still_says_it_only_proposes() -> None:
    for name in SIDE_EFFECTING_TOOLS:
        text = COMPACT_DESCRIPTIONS[name]
        assert text.startswith("Propose"), name
        assert "pending" in text and ("Does NOT book" in text or "Does NOT commit" in text), name
    create = COMPACT_DESCRIPTIONS["hold_create_booking"]
    assert "explicitly say yes" in create and "not held" in create


def test_no_compact_text_says_a_proposal_reserves_or_names_the_commit() -> None:
    for name, text in COMPACT_DESCRIPTIONS.items():
        assert not re.search(r"reserv", text, re.IGNORECASE), name
        assert "confirm_hold" not in text, name


def test_calendar_writes_still_save_straight_away_and_never_touch_a_booking() -> None:
    for name in CALENDAR_WRITE_TOOLS:
        text = COMPACT_DESCRIPTIONS[name]
        assert "straight away" in text and "booking" in text, name
        assert "Could not confirm" in text and "not" in text, name
    assert "never on a first attempt" in COMPACT_DESCRIPTIONS["add_calendar_item"]


def test_reads_keep_their_grounding_constraints() -> None:
    availability = COMPACT_DESCRIPTIONS["get_availability"]
    assert "Never offer a time that was not listed" in availability
    assert "`not_listed`" in availability and "`start_at` unchanged" in availability
    assert "from $40" in COMPACT_DESCRIPTIONS["get_service_pricing"]
    assert "SOMEONE there is free" in COMPACT_DESCRIPTIONS["find_openings"]
    search = COMPACT_DESCRIPTIONS["search_providers"]
    for part in (
        "ISO 3166-1 alpha-2",
        "do not call `list_areas` first",
        "never put the country inside `area`",
        "never pick one",
        "unless they named the business",
        "never widen without telling them",
        "`matching_service_prices` when available",
        "get prices from `find_openings` or `get_service_pricing`",
    ):
        assert part in search, part
    assert "never guess" in COMPACT_DESCRIPTIONS["where_am_i"]


def test_search_still_says_to_get_category_names_first() -> None:
    # Dropped once: with it gone the model searched by category before it had the names.
    search = COMPACT_DESCRIPTIONS["search_providers"]
    assert "`list_categories` if you have not (in the same turn as `current_date`)" in search


def test_a_location_from_the_search_is_passed_and_asking_is_the_last_resort() -> None:
    # Real-model evals (2026-12-11): told only that a multi-location business "refuses and names
    # its locations to ask about", the model left `location_id` off `get_availability` after a
    # search had returned the location the caller named, and asked the caller needlessly.
    availability = COMPACT_DESCRIPTIONS["get_availability"]
    assert "names its locations to ask about" not in availability
    assert "`location_id` from the search result" in availability
    assert "ask which location only when you have neither" in availability
    for name in ("hold_create_booking", "hold_join_waitlist", "check_schedule_conflicts"):
        assert "`location_id` from the search result" in COMPACT_DESCRIPTIONS[name], name


# --- through the real graph -------------------------------------------------------------------


class _SpyBackend(StubBackend):
    def __init__(self) -> None:
        super().__init__(now=NOW)
        self.calls: list[str] = []

    async def create_hold(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append("create_hold")
        return await super().create_hold(*args, **kwargs)

    async def confirm_hold(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append("confirm_hold")
        return await super().confirm_hold(*args, **kwargs)


class _ScriptedModel:
    def __init__(self) -> None:
        self.responses: list[AIMessage] = []

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        if self.responses:
            return self.responses.pop(0)
        return AIMessage(content="Anything else I can help with?")


def _config(thread: str) -> dict:
    return {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: Principal(user_id="u1"),
            "thread_id": thread,
            LOCATION_CONFIG_KEY: (-27.4698, 153.0251),
        }
    }


async def _search(graph: Any, model: _ScriptedModel, config: dict) -> dict:
    search = {"name": "search_providers", "args": {"query": ""}, "id": "s1", "type": "tool_call"}
    model.responses.append(AIMessage(content="", tool_calls=[search]))
    first = await graph.ainvoke({"messages": [], "pending_confirmation": None}, config=config)
    reply = next(m for m in first["messages"] if getattr(m, "tool_call_id", "") == "s1")
    return dict(json.loads(reply.content)[0])


async def test_off_the_graph_binds_the_model_the_schemas_it_always_did(
    flags: pytest.MonkeyPatch,
) -> None:
    flags.delenv("CONCIERGE_COMPACT_TOOL_SCHEMAS_ENABLED", raising=False)
    model, bound = _ScriptedModel(), []

    def factory(tier: Any, catalog: list[Any]) -> _ScriptedModel:
        bound.append(catalog)
        return model

    graph = build_graph(_SpyBackend(), checkpointer=InMemorySaver(), model_factory=factory)
    await _search(graph, model, _config("u1:compact-off"))

    assert bound
    for catalog in bound:
        assert _serialised(catalog) == _serialised(_real())
        assert not any(isinstance(t, CompactTool) for t in catalog)


async def test_on_the_graph_binds_compact_schemas_and_still_books_once_on_yes(
    compact_on: pytest.MonkeyPatch,
) -> None:
    backend, model, bound = _SpyBackend(), _ScriptedModel(), []

    def factory(tier: Any, catalog: list[Any]) -> _ScriptedModel:
        bound.append(catalog)
        return model

    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    config = _config("u1:compact-on")
    provider = await _search(graph, model, config)
    hold = {
        "name": "hold_create_booking",
        "args": {
            "business_id": provider["business_id"],
            "service": "Men's Haircut",
            "staff_name": "Marcus",
            "start_at": SLOT.isoformat(),
            "location_id": provider["location_id"],
        },
        "id": "h1",
        "type": "tool_call",
    }
    model.responses.append(AIMessage(content="", tool_calls=[hold]))
    proposed = await graph.ainvoke(
        {"messages": caller_picked(hold), "pending_confirmation": None}, config=config
    )

    # The hold is held: proposed once, nothing committed, one interrupt waiting for the caller.
    assert "__interrupt__" in proposed
    assert backend.calls == ["create_hold"]
    assert (await graph.aget_state(config)).values["pending_confirmation"] is not None

    done = await graph.ainvoke(Command(resume={"confirmed": True}), config=config)

    assert backend.calls.count("confirm_hold") == 1
    answers = [m for m in done["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "h1"]
    assert len(answers) == 1
    state = await graph.aget_state(config)
    assert state.values["pending_confirmation"] is None and not state.interrupts

    # Every agent pass was bound the compact catalog: the same names, the compact texts.
    expected = _serialised(compact_catalog(_real()))
    assert bound
    for catalog in bound:
        assert all(isinstance(t, CompactTool) for t in catalog)
        assert _serialised(catalog) == expected
