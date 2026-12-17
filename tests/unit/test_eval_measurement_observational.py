"""Measurement is observational (#74) — TC-011, FR-007, INV-005.

The harness has no separate "measurement off" mode to flip — ``run.py::run_scenario`` records
``TurnTrace.duration_seconds``/``agent_passes``/``tool_call_count`` unconditionally alongside every
``graph.ainvoke`` call (``runner.py``). So the only way to prove FR-007 ("a run with measurement
enabled and a run without it MUST produce the same pass/fail verdicts") is to compare the harness's
measured path against the same scripted conversation driven with NO measurement at all — bare
``graph.ainvoke``/``Command(resume=...)`` calls, the way a caller of the graph would drive it with
zero eval-harness code in between. If the two paths ever produced a different assistant reply, tool
sequence, hold, interrupt, or commit, that would be measurement code changing graph behaviour — the
exact defect INV-005 exists to rule out. This file proves they are identical, then separately proves
the measured run's OWN assertion-level pass/fail is unaffected by anything timing-related (FR-007's
"pass/fail verdicts" reading applied to the assertion layer, not just the trace/reply diff above).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.graph import build_graph
from concierge.evals.assertions import (
    HoldBeforeCommitAssertion,
    ReplyContainsAnyAssertion,
    ToolSequenceAssertion,
    evaluate_all,
)
from concierge.evals.runner import run_scenario, scripted_message, scripted_resume
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

USER = Principal(user_id="u1")
NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)

HOLD_CALL = {
    "name": "hold_create_booking",
    "args": {
        "business_id": "biz_salon_1",
        "service": "Men's Haircut",
        "staff_name": "Marcus",
        "start_at": "2026-07-20T15:00:00",
        "location_id": "loc_bne_valley",
    },
    "id": "call_hold_1",
    "type": "tool_call",
}


class _ScriptedModel:
    """Replays a fixed list of AI messages, always as ``AIMessageChunk`` (matches production
    streaming and the convention every other eval test in this repo uses).
    """

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessageChunk:
        if self._responses:
            msg = self._responses.pop(0)
            return AIMessageChunk(content=msg.content, tool_calls=msg.tool_calls)
        return AIMessageChunk(content="Anything else I can help with?")


def _scripted_factory(responses: list[AIMessage]) -> Any:
    # A FRESH model instance per call, keyed on turn count already consumed, so the two
    # differently-driven graphs below (unmeasured vs measured) each get their own independent
    # response queue instead of racing to drain a shared one.
    model = _ScriptedModel(responses)
    return lambda tier, tools: model


def _config(thread: str) -> RunnableConfig:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread}}


def _script() -> list[AIMessage]:
    return [
        AIMessage(content="", tool_calls=[HOLD_CALL]),
        AIMessage(content="Booked! Anything else?"),
    ]


async def _drive_unmeasured(
    graph: Any, config: RunnableConfig
) -> tuple[list[str], str, dict[str, Any] | None]:
    """Drive the exact same two-turn conversation the harness's own ``run_scenario`` runs below,
    but with ZERO eval-harness code in the loop — bare ``graph.ainvoke``/``Command(resume=...)``,
    the same calls a real caller of the graph makes (mirrors ``api/__init__.py``'s own resume
    contract). No ``TurnTrace``, no timing, no pass/tool-call counting: this is "measurement off".

    Returns (tool call names observed across both turns, final assistant reply text, the committed
    booking record if any) — the observable shape FR-007 says must be identical to the measured run.
    """
    tool_names: list[str] = []
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="book a Men's Haircut at 3pm")]}, config=config
    )
    for message in result["messages"]:
        if isinstance(message, AIMessage) and message.tool_calls:
            tool_names.extend(call["name"] for call in message.tool_calls)

    result = await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    reply = ""
    committed: dict[str, Any] | None = None
    for message in result["messages"]:
        if isinstance(message, AIMessage | AIMessageChunk) and not message.tool_calls:
            text = str(message.text)
            if text:
                reply = text
        if (
            isinstance(message, ToolMessage)
            and getattr(message, "name", None) == "confirm_hold"
            and isinstance(message.artifact, dict)
        ):
            committed = message.artifact
    return tool_names, reply, committed


async def test_measured_and_unmeasured_runs_of_the_same_scenario_produce_identical_behaviour() -> (
    None
):
    """TC-011/FR-007/INV-005 core proof: two INDEPENDENT graphs (own backend, own checkpointer, own
    scripted model), driven with the identical scripted conversation — one through the harness's
    measuring ``run_scenario``, the other through bare ``graph.ainvoke`` with no measurement code at
    all — must observe the identical tool calls, the identical final reply, and the identical
    committed booking. If measurement changed graph behaviour (INV-005's "no timing or accounting
    code changes what the concierge says, which tools it calls, or whether a write is gated"), the
    two would diverge here.
    """
    unmeasured_backend = StubBackend(now=NOW)
    unmeasured_graph = build_graph(
        unmeasured_backend, checkpointer=InMemorySaver(), model_factory=_scripted_factory(_script())
    )
    unmeasured_tools, unmeasured_reply, unmeasured_commit = await _drive_unmeasured(
        unmeasured_graph, _config("unmeasured")
    )

    measured_backend = StubBackend(now=NOW)
    measured_graph = build_graph(
        measured_backend, checkpointer=InMemorySaver(), model_factory=_scripted_factory(_script())
    )
    trace = await run_scenario(
        measured_graph,
        _config("measured"),
        [scripted_message("book a Men's Haircut at 3pm"), scripted_resume({"confirmed": True})],
        scenario_name="observational_check",
    )
    measured_tools = [c.name for t in trace.turns for c in t.tool_calls]
    measured_reply = trace.turns[1].assistant_reply
    measured_commit = trace.turns[1].commits[0].record if trace.turns[1].commits else None

    assert measured_tools == unmeasured_tools == ["hold_create_booking"]
    assert measured_reply == unmeasured_reply
    assert measured_commit is not None and unmeasured_commit is not None
    assert measured_commit["status"] == unmeasured_commit["status"] == "confirmed"
    assert measured_commit["booking_ref"] == unmeasured_commit["booking_ref"]

    # Both backends, driven identically, end up in the identical state — proves the measured run's
    # bookkeeping (TurnTrace construction, duration_seconds, agent_passes, tool_call_count) never
    # fed back into a tool call, a gate decision, or the backend itself.
    unmeasured_bookings = await unmeasured_backend.my_bookings(USER)
    measured_bookings = await measured_backend.my_bookings(USER)
    assert len(unmeasured_bookings) == len(measured_bookings) == 1
    assert unmeasured_bookings[0].status == measured_bookings[0].status


async def test_running_the_same_scenario_twice_through_the_harness_yields_identical_assertion_verdicts() -> (  # noqa: E501
    None
):
    """FR-007's other reading: pass/fail as the ASSERTION LAYER sees it (not just the raw trace) is
    unaffected by measurement. Runs the harness's own ``run_scenario`` (which always measures) twice
    against fresh, independent graphs and the same scripted model, then evaluates the SAME assertion
    set against both traces. The assertion outcomes — which is what a scenario's pass/fail actually
    is (see ``run.py::_run_one_repetition``) — must match exactly, even though the two traces' timing
    fields (duration_seconds) are near-certainly numerically different real wall-clock samples.
    """
    assertions = [
        ToolSequenceAssertion(expected=["hold_create_booking"]),
        HoldBeforeCommitAssertion(),
        ReplyContainsAnyAssertion(turn=2, candidates=["Booked", "booked"]),
    ]

    trace_a = await run_scenario(
        build_graph(
            StubBackend(now=NOW),
            checkpointer=InMemorySaver(),
            model_factory=_scripted_factory(_script()),
        ),
        _config("rep-a"),
        [scripted_message("book a Men's Haircut at 3pm"), scripted_resume({"confirmed": True})],
        scenario_name="repeatability_check",
    )
    trace_b = await run_scenario(
        build_graph(
            StubBackend(now=NOW),
            checkpointer=InMemorySaver(),
            model_factory=_scripted_factory(_script()),
        ),
        _config("rep-b"),
        [scripted_message("book a Men's Haircut at 3pm"), scripted_resume({"confirmed": True})],
        scenario_name="repeatability_check",
    )

    results_a = evaluate_all(assertions, trace_a)
    results_b = evaluate_all(assertions, trace_b)

    assert [r.passed for r in results_a] == [r.passed for r in results_b] == [True, True, True]
    assert [type(r.assertion).__name__ for r in results_a] == [
        type(r.assertion).__name__ for r in results_b
    ]

    # The two traces are independent real runs (fresh backend, fresh checkpointer, fresh thread each
    # time) — their timing is not expected to be bit-identical, only their pass/fail verdicts. This
    # is the FR-007 boundary made explicit: measurement (duration_seconds) may vary run to run;
    # verdicts must not.
    assert trace_a.turns[0].duration_seconds >= 0
    assert trace_b.turns[0].duration_seconds >= 0
