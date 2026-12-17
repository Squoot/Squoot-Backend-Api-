"""Regression tests for round-7 trace recording (FX-10 hold-question reads, OPTIONS_INSTEAD_MARK)."""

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
from concierge.evals.trace import TurnKind
from concierge.evals.transcript import repetition_transcript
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
NEXT_DAYS_AVAIL = {
    "business_id": "biz_salon_1",
    "service": "Men's Haircut",
    "location_id": "loc_bne_valley",
    "date_from": "2026-07-21",
    "date_to": "2026-07-22",
}


class _ScriptedModel:
    """Minimal scripted chat model for ``build_graph(..., model_factory=...)``."""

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
async def test_hold_question_read_tool_reaches_trace_and_run_events_while_interrupt_stays_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PT-05 / FX-10: read tool calls made inside ``_hold_question_reply`` must appear on the
    turn's ``TurnTrace.tool_calls``, in ``adapter.run_json`` events, and in the transcript while
    the confirm-gate interrupt stays pending — and must not duplicate on a later resume replay."""
    monkeypatch.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "false")
    monkeypatch.setenv("CONCIERGE_CALLER_MEMORY_ENABLED", "false")
    monkeypatch.setenv("CONCIERGE_MODEL_DECIDES", "false")
    get_settings.cache_clear()

    backend = StubBackend(now=NOW)
    principal = Principal(user_id="u1")
    config: RunnableConfig = {
        "configurable": {PRINCIPAL_CONFIG_KEY: principal, "thread_id": "pt05-trace"}
    }
    before = state_snapshot(backend.end_state(), principal.user_id)

    model = _ScriptedModel(
        # Turn 1: check availability, offer Monday 3pm.
        AIMessage(
            content="",
            tool_calls=[{"id": "call_avail_mon", "name": "get_availability", "args": MONDAY_AVAIL}],
        ),
        AIMessage(content="Monday has 3pm free for a Men's Haircut at Sharp & Co. Want 3pm?"),
        # Turn 2: caller picks Monday 3pm -> hold_create_booking raises confirm interrupt.
        AIMessage(
            content="",
            tool_calls=[{"id": "call_hold_1", "name": "hold_create_booking", "args": HOLD_ARGS}],
        ),
        # Turn 3 (inside _hold_question_reply): read next days, then answer keeping hold open.
        AIMessage(
            content="",
            tool_calls=[
                {"id": "call_hq_days", "name": "get_availability", "args": NEXT_DAYS_AVAIL}
            ],
        ),
        AIMessage(
            content="Tuesday at eleven or Wednesday at three. Keep Monday at three, yes or no?"
        ),
    )

    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=model.factory)
    trace = await run_scenario(
        graph,
        config=config,
        turns=[
            ScriptedTurn(TurnKind.MESSAGE, "Do you have a Men's Haircut at Sharp & Co on Monday?"),
            ScriptedTurn(TurnKind.MESSAGE, "Monday at 3pm for Men's Haircut please."),
            ScriptedTurn(TurnKind.RESUME, "What are the next available days?"),
        ],
        scenario_name="pt05-hold-question-trace",
    )

    # Turn 2 raised the hold; Turn 3 asked a question so the interrupt must stay pending.
    assert trace.turns[1].interrupt_raised is not None
    assert trace.turns[1].interrupt_raised.resolution is None
    t3 = trace.turns[2]
    assert t3.ended_on_interrupt is True
    assert t3.resolved_interrupt is False
    assert "Tuesday" in t3.assistant_reply
    state_after = await graph.aget_state(config)
    assert bool(state_after.interrupts), "confirm interrupt must remain pending"

    # Turn 3's read tool call and its result must be recorded on TurnTrace.
    assert [c.name for c in t3.tool_calls] == ["get_availability"]
    assert t3.tool_call_count == 1
    assert t3.tool_calls[0].tool_call_id == "call_hq_days"
    assert t3.tool_calls[0].args == NEXT_DAYS_AVAIL
    assert "2026-07-21" in t3.tool_calls[0].result_content
    assert t3.unsupported_claims == []

    # And adapter.run_json must emit tool_call + tool_result BEFORE Turn 3's agent_speech.
    after = state_snapshot(backend.end_state(), principal.user_id)
    run = run_json(
        trace,
        case_id="PT-05",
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
    assert [e["name"] for e in t3_calls] == ["get_availability"]
    assert len(t3_results) == 1
    assert t3_results[0]["id"] == t3_calls[0]["id"]
    assert t3_results[0]["error"] is None
    assert t3_results[0]["result"]
    assert t3_speech and t3_results[0]["t"] < t3_speech[0]["t_start"]

    # Transcript includes the hold-question read in tool_sequence and Turn 3's passes.
    record = repetition_transcript(trace, [], repetition_index=0, passed=True, handles={})
    assert record["tool_sequence"] == [
        "get_availability",
        "hold_create_booking",
        "get_availability",
    ]
    assert [c["name"] for p in record["turns"][2]["passes"] for c in p["tool_calls"]] == [
        "get_availability"
    ]


@pytest.mark.asyncio
async def test_hold_question_read_does_not_duplicate_when_later_resume_commits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replaying ``confirm`` on a later yes-resume must not duplicate the earlier turn's
    ``_hold_question_reply`` read in the commit turn's trace."""
    monkeypatch.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "false")
    monkeypatch.setenv("CONCIERGE_CALLER_MEMORY_ENABLED", "false")
    monkeypatch.setenv("CONCIERGE_MODEL_DECIDES", "false")
    get_settings.cache_clear()

    backend = StubBackend(now=NOW)
    principal = Principal(user_id="u1")
    config: RunnableConfig = {
        "configurable": {PRINCIPAL_CONFIG_KEY: principal, "thread_id": "pt05-trace-commit"}
    }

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
        AIMessage(
            content="",
            tool_calls=[
                {"id": "call_hq_days", "name": "get_availability", "args": NEXT_DAYS_AVAIL}
            ],
        ),
        AIMessage(
            content="Tuesday at eleven or Wednesday at three. Keep Monday at three, yes or no?"
        ),
        # Turn 4: after commit, agent confirms the booking.
        AIMessage(content="Booked for Monday at 3pm."),
    )

    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=model.factory)
    trace = await run_scenario(
        graph,
        config=config,
        turns=[
            ScriptedTurn(TurnKind.MESSAGE, "Do you have a Men's Haircut at Sharp & Co on Monday?"),
            ScriptedTurn(TurnKind.MESSAGE, "Monday at 3pm for Men's Haircut please."),
            ScriptedTurn(TurnKind.RESUME, "What are the next available days?"),
            ScriptedTurn(TurnKind.RESUME, "Yes, book it."),
        ],
        scenario_name="pt05-hold-question-commit",
    )

    assert [c.name for c in trace.turns[2].tool_calls] == ["get_availability"]
    assert trace.turns[3].resolved_interrupt is True
    assert len(trace.turns[3].commits) == 1
    assert trace.turns[3].tool_calls == []
    assert trace.turns[3].tool_call_count == 0


@pytest.mark.asyncio
async def test_eval_trace_copies_options_instead_mark_and_draft_and_omits_when_unused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FX-24: ``TurnTrace.options_instead`` and ``repetition_transcript`` record
    ``OPTIONS_INSTEAD_MARK`` and the overwritten model draft when ``options_instead`` fires,
    and omit the field on turns where the model's own reply went out."""
    monkeypatch.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "false")
    monkeypatch.setenv("CONCIERGE_CALLER_MEMORY_ENABLED", "false")
    monkeypatch.setenv("CONCIERGE_MODEL_DECIDES", "false")
    monkeypatch.setenv("CONCIERGE_REQUIRE_CALLER_PICK", "true")
    get_settings.cache_clear()

    backend = StubBackend(now=NOW)
    principal = Principal(user_id="u1")
    config: RunnableConfig = {
        "configurable": {PRINCIPAL_CONFIG_KEY: principal, "thread_id": "fx24-options-instead-trace"}
    }
    draft = "How about Monday at 3pm?"
    model = _ScriptedModel(
        AIMessage(
            content="",
            tool_calls=[{"id": "call_avail_opt", "name": "get_availability", "args": MONDAY_AVAIL}],
        ),
        AIMessage(content=draft),
        AIMessage(content="No problem, let me know anytime."),
    )

    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=model.factory)
    trace = await run_scenario(
        graph,
        config=config,
        turns=[
            ScriptedTurn(TurnKind.MESSAGE, "What times do you have for a Men's Haircut on Monday?"),
            ScriptedTurn(TurnKind.MESSAGE, "Thanks, I'll think about it."),
        ],
        scenario_name="fx24-options-instead-trace",
    )

    expected = {
        "tool": "get_availability",
        "tool_call_id": "call_avail_opt",
        "kind": "time",
        "draft": draft,
    }
    assert trace.turns[0].assistant_reply != draft
    assert trace.turns[0].options_instead == expected
    assert trace.turns[1].options_instead is None

    record = repetition_transcript(trace, [], repetition_index=0, passed=True, handles={})
    assert record["turns"][0]["options_instead"] == expected
    assert "options_instead" not in record["turns"][1]
