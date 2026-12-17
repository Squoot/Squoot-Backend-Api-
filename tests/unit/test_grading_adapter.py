"""Unit tests for ``concierge.evals.grading.adapter``."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.config import ModelTier, get_settings
from concierge.evals.grading.adapter import run_json, state_snapshot
from concierge.evals.runner import ScriptedTurn, run_scenario
from concierge.evals.trace import CommitTrace, RunTrace, ToolCallTrace, TurnKind, TurnTrace
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

BRISBANE = ZoneInfo("Australia/Brisbane")
NOW = datetime(2026, 7, 17, 0, 0, tzinfo=UTC)
MONDAY_3PM = datetime(2026, 7, 20, 15, 0, tzinfo=BRISBANE)
HOLD_ARGS = {
    "business_id": "biz_salon_1",
    "service": "Men's Haircut",
    "start_at": MONDAY_3PM.isoformat(),
    "location_id": "loc_bne_valley",
}
MONDAY_AVAIL = {
    "business_id": "biz_salon_1",
    "service": "Men's Haircut",
    "location_id": "loc_bne_valley",
    "date_from": "2026-07-20",
    "date_to": "2026-07-20",
}


class _ScriptedModel:
    def __init__(self, *replies: AIMessage) -> None:
        self._replies = list(replies)
        self.seen: list[list[Any]] = []

    def bind_tools(self, _tools: Any, **_kwargs: Any) -> _ScriptedModel:
        return self

    async def ainvoke(self, messages: list[Any], _config: Any = None, **_kwargs: Any) -> AIMessage:
        self.seen.append(list(messages))
        if not self._replies:
            raise AssertionError(f"ScriptedModel exhausted after {len(self.seen)} calls")
        return self._replies.pop(0)

    def factory(self, _tier: ModelTier, _tools: Any = None) -> _ScriptedModel:
        return self


@pytest.mark.asyncio
async def test_resume_turn_emits_commit_before_followup_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FX-31 (CQ-02): on a resume turn where ``confirm`` commits first and the agent then runs
    a follow-up tool call (e.g. ``add_calendar_item``), ``adapter.run_json`` must emit the
    ``commit`` call and result BEFORE the follow-up tool call, in both list order and timestamp."""
    monkeypatch.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "false")
    monkeypatch.setenv("CONCIERGE_CALLER_MEMORY_ENABLED", "false")
    monkeypatch.setenv("CONCIERGE_MODEL_DECIDES", "false")
    get_settings.cache_clear()

    backend = StubBackend(now=NOW)
    principal = Principal(user_id="u1")
    config: RunnableConfig = {
        "configurable": {PRINCIPAL_CONFIG_KEY: principal, "thread_id": "fx31-resume-order"}
    }
    before = state_snapshot(backend.end_state(), principal.user_id)

    model = _ScriptedModel(
        AIMessage(
            content="",
            tool_calls=[{"id": "call_avail_mon", "name": "get_availability", "args": MONDAY_AVAIL}],
        ),
        AIMessage(content="Monday has 3pm free for a Men's Haircut at Sharp & Co. Want 3pm?"),
        AIMessage(
            content="",
            tool_calls=[{"id": "call_hold_1", "name": "hold_create_booking", "args": HOLD_ARGS}],
        ),
        # Turn 3 (resume): confirm commits the hold first, then agent runs a follow-up tool call.
        AIMessage(
            content="",
            tool_calls=[{"id": "call_followup", "name": "my_bookings", "args": {}}],
        ),
        AIMessage(content="Booked for Monday at 3pm with Marcus, and checked your bookings."),
    )

    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=model.factory)
    trace = await run_scenario(
        graph,
        config=config,
        turns=[
            ScriptedTurn(TurnKind.MESSAGE, "Do you have a Men's Haircut at Sharp & Co on Monday?"),
            ScriptedTurn(TurnKind.MESSAGE, "Monday at 3pm for Men's Haircut please."),
            ScriptedTurn(TurnKind.RESUME, "Yep, book it and check my bookings."),
        ],
        scenario_name="fx31-resume-order",
    )

    t3 = trace.turns[2]
    assert t3.kind is TurnKind.RESUME
    assert len(t3.commits) == 1
    assert [c.name for c in t3.tool_calls] == ["my_bookings"]

    after = state_snapshot(backend.end_state(), principal.user_id)
    run = run_json(
        trace,
        case_id="CQ-02",
        run_id="r0",
        caller_id=principal.user_id,
        before=before,
        after=after,
        history_consent=True,
        fixture_text="",
    )

    t3_events = [e for e in run["events"] if 300.0 <= e.get("t", e.get("t_start", 0.0)) < 400.0]
    t3_calls = [e for e in t3_events if e["type"] == "tool_call"]
    t3_results = [e for e in t3_events if e["type"] == "tool_result"]
    t3_speech = [e for e in t3_events if e["type"] == "agent_speech"]

    assert [e["name"] for e in t3_calls] == ["commit", "my_bookings"]
    assert [e["id"] for e in t3_results] == [e["id"] for e in t3_calls]
    assert t3_calls[0]["t"] < t3_results[0]["t"] < t3_calls[1]["t"] < t3_results[1]["t"]
    assert t3_speech and t3_results[1]["t"] < t3_speech[0]["t_start"]


def test_non_resume_turn_keeps_tool_calls_before_commits() -> None:
    """Non-resume turns continue to emit ``turn.tool_calls`` before ``turn.commits``."""
    empty: dict[str, Any] = {
        "bookings": {},
        "holds": [],
        "waitlist": [],
        "calendar": [],
        "preferences": [],
    }
    trace = RunTrace(
        scenario_name="non-resume-order",
        turns=[
            TurnTrace(
                turn_index=1,
                kind=TurnKind.MESSAGE,
                caller_input="Book it",
                tool_calls=[
                    ToolCallTrace(
                        name="get_availability",
                        args={},
                        tool_call_id="c1",
                        result_content="[]",
                    )
                ],
                commits=[
                    CommitTrace(
                        hold_id="h_1",
                        action="create_booking",
                        record_ref="BK-1",
                        record={"booking_ref": "BK-1"},
                    )
                ],
                assistant_reply="Done.",
            )
        ],
    )
    run = run_json(
        trace,
        case_id="TEST",
        run_id="r0",
        caller_id="u1",
        before=empty,
        after=empty,
        history_consent=True,
        fixture_text="",
    )
    calls = [e for e in run["events"] if e["type"] == "tool_call"]
    assert [e["name"] for e in calls] == ["get_availability", "commit"]
    assert calls[0]["t"] < calls[1]["t"]
