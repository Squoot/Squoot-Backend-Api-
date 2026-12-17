"""FX-29 (golden CL-08): same-turn calendar writes are announced ahead of a hold readback.

When ``change_calendar_item``, ``add_calendar_item`` or ``remove_calendar_item`` succeeded earlier
in the same caller turn (in an earlier pass or the same tool batch), ``hold_*`` immediately
triggers ``confirm_interrupt`` without another agent text turn. Without prepending a short
past-tense summary of the calendar write to the readback, the caller never hears what was changed.
The combined readback stays within 30 words.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.brain.spoken import SPOKEN_WORD_LIMIT
from concierge.config import TIMEZONE_CONFIG_KEY
from concierge.tools.backend import StubBackend
from concierge.tools.contracts import DataConsentKind
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal
from tests.unit._caller_picked import caller_picked

BRISBANE = ZoneInfo("Australia/Brisbane")
_TODAY = datetime.now(BRISBANE).date()
_TOMORROW = _TODAY + timedelta(days=1)
_NEXT_WEEKDAY = _TODAY + timedelta(days=1)
while _NEXT_WEEKDAY.weekday() >= 5:  # Mon-Fri
    _NEXT_WEEKDAY += timedelta(days=1)
DINNER_START = datetime(_TOMORROW.year, _TOMORROW.month, _TOMORROW.day, 18, 0, tzinfo=BRISBANE)
HOLD_SLOT = datetime(
    _NEXT_WEEKDAY.year, _NEXT_WEEKDAY.month, _NEXT_WEEKDAY.day, 15, 0, tzinfo=BRISBANE
)
LONG_SLOT = datetime(
    _NEXT_WEEKDAY.year, _NEXT_WEEKDAY.month, _NEXT_WEEKDAY.day, 18, 0, tzinfo=BRISBANE
)
USER = Principal(user_id="u1")

HOLD = {
    "business_id": "biz_salon_1",
    "service": "Men's Haircut",
    "start_at": HOLD_SLOT.isoformat(),
    "location_id": "loc_bne_valley",
}


def _config(thread: str) -> dict[str, Any]:
    return {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: USER,
            "thread_id": thread,
            TIMEZONE_CONFIG_KEY: "Australia/Brisbane",
        }
    }


def _tool_call(name: str, call_id: str, **args: Any) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _backend_with_dinner() -> StubBackend:
    backend = StubBackend()
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    backend.seed_calendar_item(
        title="Dinner with Sam",
        start_at=DINNER_START,
        end_at=DINNER_START + timedelta(hours=2),
    )
    return backend


class _DynamicModel:
    """Runs a sequence of ``(messages) -> AIMessage`` steps so a step can read handles returned
    by ``find_calendar_items``."""

    def __init__(self, steps: list[Any]) -> None:
        self._steps = list(steps)
        self.calls = 0

    async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
        step = self._steps[self.calls]
        self.calls += 1
        return step(messages) if callable(step) else step


def _first_match(messages: list[Any]) -> dict[str, Any]:
    for m in reversed(messages):
        if isinstance(m, ToolMessage) and m.name == "find_calendar_items":
            data = json.loads(str(m.content))
            return dict(data["matches"][0])
    raise AssertionError("no find_calendar_items match in messages")


async def test_cl08_moved_calendar_item_leads_the_hold_readback_within_30_words() -> None:
    """Earlier pass in the same turn moves Dinner with Sam to 8; the hold readback starts with
    ``Moved Dinner with Sam to 8.`` and the whole prompt stays <= 30 words."""
    backend = _backend_with_dinner()
    model = _DynamicModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    _tool_call("find_calendar_items", "c_find", query="Dinner with Sam"),
                ],
            ),
            lambda msgs: AIMessage(
                content="",
                tool_calls=[
                    _tool_call(
                        "change_calendar_item",
                        "c_move",
                        item_id=_first_match(msgs)["item_id"],
                        calendar_id=_first_match(msgs)["calendar_id"],
                        start="20:00",
                        end="21:30",
                    ),
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[_tool_call("hold_create_booking", "c_hold", **HOLD)],
            ),
        ]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)

    result = await graph.ainvoke(
        {
            "messages": [
                *caller_picked({"name": "hold_create_booking", "args": HOLD}),
                HumanMessage(content="Move Dinner with Sam to 8 and book the haircut Monday at 3."),
            ],
            "pending_confirmation": None,
        },
        config=_config("u1:fx29-cl08"),
    )

    summary = result["__interrupt__"][0].value["summary"]
    assert summary.startswith("Moved Dinner with Sam to 8. "), summary
    assert "Men's Haircut" in summary and "Sharp and Co" in summary, summary
    assert summary.endswith("?"), summary
    assert len(summary.split()) <= SPOKEN_WORD_LIMIT, summary
    assert model.calls == 3


async def test_same_batch_add_calendar_item_and_hold_prepends_added_summary() -> None:
    """``add_calendar_item`` in the same tool batch as ``hold_create_booking`` also leads the
    readback."""
    backend = _backend_with_dinner()
    model = _DynamicModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    _tool_call(
                        "add_calendar_item",
                        "c_add",
                        kind="event",
                        title="Buy flowers",
                        day=_TOMORROW.isoformat(),
                        start="10:00",
                        end="10:30",
                    ),
                    _tool_call("hold_create_booking", "c_hold", **HOLD),
                ],
            ),
        ]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)

    result = await graph.ainvoke(
        {
            "messages": [
                *caller_picked({"name": "hold_create_booking", "args": HOLD}),
                HumanMessage(
                    content="Add Buy flowers Saturday at 10 and book the haircut Monday at 3."
                ),
            ],
            "pending_confirmation": None,
        },
        config=_config("u1:fx29-add"),
    )

    summary = result["__interrupt__"][0].value["summary"]
    assert summary.startswith("Added Buy flowers"), summary
    assert "Men's Haircut" in summary and summary.endswith("?"), summary
    assert len(summary.split()) <= SPOKEN_WORD_LIMIT, summary


async def test_same_turn_remove_calendar_item_prepends_removed_summary() -> None:
    """``remove_calendar_item`` earlier in the same turn leads the hold readback."""
    backend = _backend_with_dinner()
    model = _DynamicModel(
        [
            AIMessage(
                content="",
                tool_calls=[_tool_call("find_calendar_items", "c_find", query="Dinner with Sam")],
            ),
            lambda msgs: AIMessage(
                content="",
                tool_calls=[
                    _tool_call(
                        "remove_calendar_item",
                        "c_del",
                        item_id=_first_match(msgs)["item_id"],
                        calendar_id=_first_match(msgs)["calendar_id"],
                    ),
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[_tool_call("hold_create_booking", "c_hold", **HOLD)],
            ),
        ]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)

    result = await graph.ainvoke(
        {
            "messages": [
                *caller_picked({"name": "hold_create_booking", "args": HOLD}),
                HumanMessage(content="Delete Dinner with Sam and book the haircut Monday at 3."),
            ],
            "pending_confirmation": None,
        },
        config=_config("u1:fx29-del"),
    )

    summary = result["__interrupt__"][0].value["summary"]
    assert summary.startswith("Removed Dinner with Sam. "), summary
    assert "Men's Haircut" in summary and summary.endswith("?"), summary
    assert len(summary.split()) <= SPOKEN_WORD_LIMIT, summary


async def test_long_readback_with_same_turn_calendar_write_still_fits_30_words() -> None:
    """Even with a long booking readback (staff + venue + evening time + price + zone), prepending
    the calendar summary keeps the whole interrupt prompt <= 30 words and keeps every key fact."""
    backend = _backend_with_dinner()
    long_hold = {
        **HOLD,
        "staff_name": "Marcus",
        "start_at": LONG_SLOT.isoformat(),
    }
    model = _DynamicModel(
        [
            AIMessage(
                content="",
                tool_calls=[_tool_call("find_calendar_items", "c_find", query="Dinner with Sam")],
            ),
            lambda msgs: AIMessage(
                content="",
                tool_calls=[
                    _tool_call(
                        "change_calendar_item",
                        "c_move",
                        item_id=_first_match(msgs)["item_id"],
                        calendar_id=_first_match(msgs)["calendar_id"],
                        day=_TOMORROW.isoformat(),
                        start="20:00",
                        end="21:30",
                    ),
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[_tool_call("hold_create_booking", "c_hold", **long_hold)],
            ),
        ]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)

    result = await graph.ainvoke(
        {
            "messages": [
                *caller_picked({"name": "hold_create_booking", "args": long_hold}),
                HumanMessage(
                    content="Move Dinner with Sam to 8 and book Marcus at Sharp and Co at 6."
                ),
            ],
            "pending_confirmation": None,
        },
        config={
            "configurable": {
                PRINCIPAL_CONFIG_KEY: USER,
                "thread_id": "u1:fx29-long",
                TIMEZONE_CONFIG_KEY: "Europe/London",
            }
        },
    )

    summary = result["__interrupt__"][0].value["summary"]
    assert summary.startswith("Moved Dinner with Sam to "), summary
    assert "8." in summary, summary
    assert "Men's Haircut" in summary and "Marcus" in summary and "Sharp and Co" in summary, summary
    assert "Brisbane time" in summary, summary
    assert summary.endswith("?"), summary
    assert len(summary.split()) <= SPOKEN_WORD_LIMIT, (len(summary.split()), summary)


async def test_failed_calendar_write_is_not_announced_on_hold_readback() -> None:
    """Control: a calendar write that was refused (clash/duplicate or error) is never announced."""
    backend = _backend_with_dinner()
    model = _DynamicModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    # Clashes with seeded Dinner with Sam (18:00-20:00) -> returns saved: False.
                    _tool_call(
                        "add_calendar_item",
                        "c_add_clash",
                        kind="event",
                        title="Team call",
                        day=_TOMORROW.isoformat(),
                        start="18:30",
                        end="19:30",
                    ),
                    _tool_call("hold_create_booking", "c_hold", **HOLD),
                ],
            ),
        ]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)

    result = await graph.ainvoke(
        {
            "messages": [
                *caller_picked({"name": "hold_create_booking", "args": HOLD}),
                HumanMessage(content="Add Team call at 6:30 and book the haircut Monday at 3."),
            ],
            "pending_confirmation": None,
        },
        config=_config("u1:fx29-refused"),
    )

    summary = result["__interrupt__"][0].value["summary"]
    assert "Team call" not in summary and summary.startswith("Shall I book"), summary


async def test_earlier_turn_calendar_write_is_not_reannounced_on_next_turn_hold() -> None:
    """Control: a calendar write from an earlier turn is not repeated on a later turn's hold."""
    backend = _backend_with_dinner()
    model = _DynamicModel(
        [
            AIMessage(
                content="",
                tool_calls=[_tool_call("find_calendar_items", "c_find", query="Dinner with Sam")],
            ),
            lambda msgs: AIMessage(
                content="",
                tool_calls=[
                    _tool_call(
                        "change_calendar_item",
                        "c_move",
                        item_id=_first_match(msgs)["item_id"],
                        calendar_id=_first_match(msgs)["calendar_id"],
                        start="20:00",
                        end="21:30",
                    ),
                ],
            ),
            AIMessage(content="Moved Dinner with Sam to 8."),
            AIMessage(
                content="",
                tool_calls=[_tool_call("hold_create_booking", "c_hold", **HOLD)],
            ),
        ]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)
    cfg = _config("u1:fx29-prev-turn")

    await graph.ainvoke(
        {
            "messages": [
                *caller_picked({"name": "hold_create_booking", "args": HOLD}),
                HumanMessage(content="Move Dinner with Sam to 8."),
            ],
            "pending_confirmation": None,
        },
        config=cfg,
    )
    turn2 = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Book the haircut Monday at 3.")],
            "pending_confirmation": None,
        },
        config=cfg,
    )

    summary = turn2["__interrupt__"][0].value["summary"]
    assert "Dinner with Sam" not in summary and summary.startswith("Shall I book"), summary
