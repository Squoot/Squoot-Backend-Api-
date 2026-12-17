"""Bounding a thread's conversation history (D1).

``ConciergeState.messages`` grew for as long as a ``session_id`` was reused, and the client picks
that — so the prompt, the input bill, and the Redis checkpoint all grew without a ceiling. The
checkpoint is the half that is easy to miss: LangGraph serialises the whole state on every
super-step, so an oversized history is paid several times per turn in write latency.

The interesting cases are all about what trimming must NOT break:

* the Converse API's pair invariant — a ``ToolMessage`` can never outlive the ``AIMessage`` that
  called it, or the next model call fails on the whole thread rather than on the dropped turn;
* the confirm gate's deliberately-unanswered ``tool_call_id`` (``graph.py`` ``gate``), which
  ``confirm`` alone answers — dropping it would break two-phase commit on exactly the longest
  conversations;
* the current turn, which must survive any budget at all. An empty history is not a small prompt,
  it is a Bedrock ``ValidationException`` and a silently discarded user message.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    ToolMessage,
)
from langchain_core.messages.utils import count_tokens_approximately
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from langgraph.types import Command

from concierge.api import _events_for_update
from concierge.brain.context import select_history
from concierge.brain.graph import build_graph
from concierge.config import get_settings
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


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _conversation(turns: int, *, with_tools: bool = True) -> list[Any]:
    """A history in the shape this graph actually produces, with ids assigned as the reducer does."""
    messages: list[Any] = []
    for i in range(turns):
        messages.append(HumanMessage(f"turn {i}: is there anything on Friday afternoon?"))
        if with_tools:
            messages.append(
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "get_availability",
                            "args": {"business_id": "biz_salon_1"},
                            "id": f"call_read_{i}",
                            "type": "tool_call",
                        }
                    ],
                )
            )
            messages.append(
                ToolMessage(
                    content=f"slots for turn {i}: 15:00, 15:30", tool_call_id=f"call_read_{i}"
                )
            )
        messages.append(AIMessage(f"turn {i}: I can offer three o'clock or half past."))
    return list(add_messages([], messages))


# --- The selection rule -----------------------------------------------------------------------


def test_a_short_conversation_is_left_alone() -> None:
    messages = _conversation(2)

    assert select_history(messages, budget_tokens=100_000) == messages


def test_a_budget_of_zero_disables_trimming() -> None:
    messages = _conversation(40)

    assert select_history(messages, budget_tokens=0) == messages


def test_the_kept_window_is_always_a_suffix() -> None:
    """Never a filtered subset. Order and adjacency are what make the history replayable."""
    messages = _conversation(10)

    kept = select_history(messages, budget_tokens=300)

    assert kept == messages[len(messages) - len(kept) :]


@pytest.mark.parametrize("budget", [20, 50, 100, 200, 400, 800, 1600, 3200])
def test_no_budget_ever_orphans_a_tool_result(budget: int) -> None:
    """The Converse pair invariant, swept across cut points rather than probed at one.

    A ``ToolMessage`` whose ``AIMessage`` was trimmed away is not a degraded prompt — Bedrock
    rejects the whole request, so the thread stops working entirely rather than losing some history.
    """
    messages = _conversation(12)

    kept = select_history(messages, budget_tokens=budget)

    called_ids = {call["id"] for m in kept if isinstance(m, AIMessage) for call in m.tool_calls}
    orphans = [
        m.tool_call_id
        for m in kept
        if isinstance(m, ToolMessage) and m.tool_call_id not in called_ids
    ]
    assert orphans == [], f"budget={budget} orphaned tool results {orphans}"


@pytest.mark.parametrize("budget", [1, 5, 20, 100])
def test_the_current_turn_survives_any_budget(budget: int) -> None:
    """An unfittable turn is kept over-budget rather than erased.

    ``trim_messages`` returns nothing at all when the budget cannot fit the last turn. Passing that
    on would mean sending Bedrock an empty message list — a ValidationException — and, functionally,
    deleting the message the user just sent. Over-budget is a cost; erased is a bug.
    """
    messages = _conversation(6)

    kept = select_history(messages, budget_tokens=budget)

    assert kept, "the history must never be trimmed to nothing"
    assert isinstance(kept[0], HumanMessage)
    assert kept[-1] is messages[-1]


def test_a_pending_gates_held_tool_call_is_never_trimmed_away() -> None:
    """The held ``AIMessage`` is unanswered on purpose — ``confirm`` is its sole answerer.

    Trimming it would leave ``confirm`` emitting a ToolMessage against a ``toolUse`` block that is
    no longer in the history, so two-phase commit would break on precisely the long conversations
    this trimming exists to serve.
    """
    held = AIMessage(content="", tool_calls=[HOLD_CALL])
    messages = list(add_messages([], [*_conversation(20), held, HumanMessage("still there?")]))

    kept = select_history(messages, budget_tokens=50, protected_tool_call_ids=("call_hold_1",))

    assert any(
        isinstance(m, AIMessage) and any(c["id"] == "call_hold_1" for c in m.tool_calls)
        for m in kept
    ), "the held tool call was trimmed away"
    assert len(kept) < len(messages), "protection must not disable trimming altogether"


def test_protection_only_extends_the_window_it_never_shrinks_it() -> None:
    """A protected id late in the history must not pull the cut forward."""
    messages = _conversation(8)
    unprotected = select_history(messages, budget_tokens=400)

    protected = select_history(
        messages, budget_tokens=400, protected_tool_call_ids=("call_read_7",)
    )

    assert len(protected) >= len(unprotected)


# --- Through the graph ------------------------------------------------------------------------


class _Chatty:
    """A model that always replies at a fixed size, so growth comes only from turn count."""

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        return AIMessage("Half past three works, or I can look at Saturday morning instead.")


def _config(thread: str = "u1:sess-1") -> dict:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread}}


def _graph(monkeypatch, budget: str):
    monkeypatch.setenv("CONCIERGE_HISTORY_TOKEN_BUDGET", budget)
    get_settings.cache_clear()
    model = _Chatty()
    return build_graph(
        StubBackend(now=NOW),
        checkpointer=InMemorySaver(),
        model_factory=lambda tier, tools: model,
    )


async def test_a_long_conversation_stops_growing(monkeypatch) -> None:
    """The point of the whole exercise: turn 60 costs what turn 20 costs."""
    graph = _graph(monkeypatch, "500")
    config = _config()

    sizes = []
    for i in range(40):
        await graph.ainvoke(
            {"messages": [HumanMessage(f"turn {i}: what about Friday?")]}, config=config
        )
        state = await graph.aget_state(config)
        sizes.append(count_tokens_approximately(state.values["messages"]))

    assert sizes[-1] <= 1000, f"history still {sizes[-1]} tokens against a 500 budget"
    # Steady state, not merely "slower growth": the tail must not be bigger than the middle.
    assert max(sizes[-10:]) <= max(sizes[15:25])


async def test_a_short_conversation_writes_no_removals(monkeypatch) -> None:
    """The common path must not pay a state write it doesn't need."""
    graph = _graph(monkeypatch, "100000")
    config = _config()

    updates = []
    async for chunk in graph.astream(
        {"messages": [HumanMessage("hi")]}, config=config, stream_mode="updates"
    ):
        updates.append(chunk)

    trim_updates = [u["trim"] for u in updates if "trim" in u]
    assert all(not u for u in trim_updates), f"trim wrote state unnecessarily: {trim_updates}"


async def test_a_trimmed_thread_still_commits_a_confirmed_hold(monkeypatch) -> None:
    """The end-to-end consequence of protecting the held tool call: the booking still happens.

    The history here is long enough that the entry trim definitely fires before the write is
    proposed, so this fails if trimming and the gate are ever allowed to interfere.
    """
    backend = StubBackend(now=NOW)
    monkeypatch.setenv("CONCIERGE_HISTORY_TOKEN_BUDGET", "300")
    get_settings.cache_clear()
    scripted = [AIMessage(content="", tool_calls=[HOLD_CALL])]

    async def ainvoke(messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        return scripted.pop(0) if scripted else AIMessage("Anything else?")

    graph = build_graph(
        backend,
        checkpointer=InMemorySaver(),
        model_factory=lambda tier, tools: type("_M", (), {"ainvoke": staticmethod(ainvoke)})(),
    )
    config = _config("u1:sess-trimmed")

    await graph.ainvoke(
        {"messages": [*_conversation(15), *caller_picked(HOLD_CALL)]}, config=config
    )
    await graph.ainvoke(Command(resume={"confirmed": True}), config=config)

    bookings = await backend.my_bookings(USER)
    assert len(bookings) == 1, "a trimmed thread must still be able to commit its held write"


# --- The API's view ---------------------------------------------------------------------------


def test_a_removal_produces_no_client_event() -> None:
    """Trimming is bookkeeping; the client must not see it as tool activity or an action card."""
    events = asyncio.run(_events_for_update("trim", {"messages": [RemoveMessage(id="abc")]}))

    assert events == []
