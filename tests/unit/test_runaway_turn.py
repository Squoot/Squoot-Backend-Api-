"""A turn that cannot end by itself is ended by the brain (#273).

A model that keeps proposing the same hold the guard refuses used to loop with no bound: every
refusal sent it back to ``agent``, which proposed again, thousands of model calls in a minute
against a default recursion limit near ten thousand. The guard now refuses a refusal once per turn
and ends the turn on a fixed question; the API sets a recursion limit and ends a turn that still
runs away on a fixed line. Both are asserted as model CALL COUNTS through the real assembly.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

import concierge.api as api_module
from concierge.api import create_app
from concierge.brain.caller_pick import refusal_question
from concierge.brain.graph import build_graph
from concierge.tools.backend import StubBackend

from .test_api import _events, _jwt
from .test_caller_picks import MENS, NOW, _config, _held, _hold
from .test_relay_turns import HEADERS, _spoken


class Forever:
    """A model that proposes the same call on every pass, however it is answered."""

    def __init__(self, call: dict) -> None:
        self.call = call
        self.calls = 0

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.calls += 1
        return AIMessage(content="", tool_calls=[{**self.call, "id": f"call_rep_{self.calls}"}])


async def test_a_model_repeating_a_refused_hold_gets_one_refusal_then_the_turn_ends() -> None:
    backend = StubBackend(now=NOW)
    model = Forever(_hold(service=MENS))
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )

    result = await asyncio.wait_for(
        graph.ainvoke(
            {"messages": [HumanMessage(content="book me something")], "pending_confirmation": None},
            config=_config("u1:loop"),
        ),
        30,
    )

    assert model.calls == 2, f"the model was called {model.calls} times in one turn"
    assert not _held(result)
    assert not backend._holds, "a refused proposal must hold nothing"
    last = result["messages"][-1]
    assert isinstance(last, AIMessage) and not last.tool_calls
    assert last.text() == refusal_question(["service", "time"])
    answered = [m.tool_call_id for m in result["messages"] if isinstance(m, ToolMessage)]
    assert sorted(answered) == ["call_rep_1", "call_rep_2"], "every proposal is answered once"


async def test_the_question_names_what_the_caller_has_not_picked() -> None:
    assert refusal_question(["time"]) == "Which time would you like?"
    assert refusal_question(["service"]) == "Which service would you like?"
    assert refusal_question(["service", "time"]) == "Which service and time would you like?"


async def test_the_next_turn_after_a_refused_loop_runs_as_any_other() -> None:
    backend = StubBackend(now=NOW)
    model = Forever(_hold(service=MENS))
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    config = _config("u1:loop2")
    await graph.ainvoke({"messages": [HumanMessage(content="book")]}, config=config)
    before = model.calls

    await graph.ainvoke({"messages": [HumanMessage(content="anything")]}, config=config)

    assert model.calls - before <= 2, "the next turn is bounded the same way"


def _client(model: Any) -> TestClient:
    backend = StubBackend(now=NOW)
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    return TestClient(create_app(graph=graph, backend=backend))


def test_the_api_sends_the_fixed_question_and_no_error() -> None:
    model = Forever(_hold(service=MENS))
    events = _events(
        _client(model),
        {"Authorization": f"Bearer {_jwt()}", "X-Modality": "text"},
        {"session_id": "s1", "message": "book me something"},
    )

    assert model.calls == 2
    assert not [e for e in events if e[0] == "error"]
    assert _spoken(events) == refusal_question(["service", "time"])
    assert events[-1][0] == "done"


def test_a_turn_that_still_runs_away_ends_on_a_fixed_line_not_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api_module, "_TURN_RECURSION_LIMIT", 8)
    model = Forever({"name": "list_categories", "args": {}})

    events = _events(
        _client(model),
        {"Authorization": f"Bearer {_jwt()}", "X-Modality": "text"},
        {"session_id": "s1", "message": "what do you have"},
    )

    assert 3 <= model.calls <= 8, f"the limit did not bound the turn: {model.calls} model calls"
    assert not [e for e in events if e[0] == "error"]
    assert _spoken(events) == api_module._RUNAWAY_TURN_LINE
    assert events[-1][0] == "done"


def test_the_turn_limit_is_set_on_the_graph_config() -> None:
    assert 20 <= api_module._TURN_RECURSION_LIMIT <= 200
    assert HEADERS  # the relay headers module is the one the API tests share
