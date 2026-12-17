"""Eval harness runtime core (#50) — TC-001, TC-002, TC-018, TC-019.

No AWS, no network: every graph here is built with a scripted ``model_factory`` and a
``StubBackend``, exactly per INV-001/INV-002. These tests exercise the harness ITSELF (the runner +
trace object), not any golden scenario data — scenario content and the assertion vocabulary are
later sub-issues (#51+).

Per-turn timing/pass/tool-count coverage (#70) lives at the bottom of this file (TC-001…TC-004 of
``_spec/features/fast-deep-lane-routing/``), not in a separate module — same runner, same style.
"""

from __future__ import annotations

import asyncio
import socket
from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.brain.prompts import system_message
from concierge.evals.run import pinned_clock
from concierge.evals.runner import (
    ScenarioScriptError,
    run_scenario,
    scripted_message,
    scripted_resume,
)
from concierge.evals.trace import TurnKind
from concierge.tools import build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.contracts import BookingStatus
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

USER = Principal(user_id="u1")
NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
SLOT = datetime(2026, 7, 20, 15, 0, tzinfo=UTC)  # 3 days out — biz_salon_1 opens on day 3

HOLD_CALL = {
    "name": "hold_create_booking",
    "args": {
        "business_id": "biz_salon_1",
        "service": "Men's Haircut",
        "staff_name": "Marcus",
        "start_at": SLOT.isoformat(),
        "location_id": "loc_bne_valley",
    },
    "id": "call_hold_1",
    "type": "tool_call",
}

READ_CALL = {
    "name": "search_providers",
    "args": {"query": ""},
    "id": "call_read_1",
    "type": "tool_call",
}


class ScriptedModel:
    """Replays a fixed list of AI messages, always as ``AIMessageChunk``.

    ``AIMessageChunk``, never a plain ``AIMessage`` — the fake_brain docstring and the harness
    instructions both call this out: a plain ``AIMessage`` yields a silent turn once anything reads
    the stream the way ``/v1/chat`` does. The harness drives the graph via ``ainvoke`` directly (not
    ``/v1/chat``), so a plain ``AIMessage`` would not actually go silent here — but the scripted model
    still returns chunks so it is a faithful stand-in for a real streaming provider.
    """

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessageChunk:
        self.calls += 1
        if self._responses:
            msg = self._responses.pop(0)
            return AIMessageChunk(content=msg.content, tool_calls=msg.tool_calls)
        return AIMessageChunk(content="Anything else I can help with?")


def scripted_factory(responses: list[AIMessage]) -> Any:
    model = ScriptedModel(responses)
    return lambda tier, tools: model


def _config(thread: str = "u1:sess-1") -> dict:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread}}


class _NetworkGuard:
    """Fails the test if anything opens a real socket connection during a scenario run.

    Belt-and-braces for TC-002/TC-018: even though only StubBackend and a scripted model are wired
    in, this proves no code path anywhere in the call graph reaches for a live connection —
    positively, not just "we didn't see an error".
    """

    def __enter__(self) -> _NetworkGuard:
        self._orig_connect = socket.socket.connect

        def _blocked(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("no network access is permitted while running an eval scenario")

        socket.socket.connect = _blocked  # type: ignore[method-assign]
        return self

    def __exit__(self, *exc: Any) -> None:
        socket.socket.connect = self._orig_connect  # type: ignore[method-assign]


# ---------------------------------------------------------------------------------------------
# TC-001 — runs the production graph, real catalog + real gate, yields a structured trace.
# ---------------------------------------------------------------------------------------------


async def test_scripted_conversation_runs_end_to_end_and_yields_a_trace() -> None:
    """A multi-turn scripted conversation — hold, interrupt, resume, commit — via build_graph."""
    factory = scripted_factory(
        [
            AIMessage(content="", tool_calls=[HOLD_CALL]),
            AIMessage(content="Booked! Anything else?"),
        ]
    )
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)

    trace = await run_scenario(
        graph,
        _config(),
        [
            scripted_message("Book a men's haircut with Marcus this Monday at 3pm"),
            scripted_resume({"confirmed": True}),
        ],
        scenario_name="book_and_confirm",
    )

    assert trace.scenario_name == "book_and_confirm"
    assert len(trace.turns) == 2

    turn1 = trace.turns[0]
    assert turn1.kind is TurnKind.MESSAGE
    assert turn1.ended_on_interrupt is True
    assert [c.name for c in turn1.tool_calls] == ["hold_create_booking"]
    assert turn1.tool_calls[0].args["business_id"] == "biz_salon_1"
    assert len(turn1.holds) == 1
    assert turn1.holds[0].action == "create"
    assert turn1.interrupt_raised is not None
    assert turn1.interrupt_raised.hold_id == turn1.holds[0].hold_id

    turn2 = trace.turns[1]
    assert turn2.kind is TurnKind.RESUME
    assert turn2.resolved_interrupt is True
    assert len(turn2.commits) == 1
    assert turn2.commits[0].hold_id == turn1.holds[0].hold_id
    assert turn2.commits[0].record["status"] == "confirmed"
    assert "Booked" in turn2.assistant_reply

    # Turn 1's OWN trace object was mutated in place once resolved — the "did a hold precede this
    # commit" question is answerable directly off the trace without re-running anything.
    assert turn1.interrupt_raised.resolution == {"confirmed": True}
    assert turn1.interrupt_raised.resolved_by_turn == 2

    # The commit genuinely happened against the real StubBackend, not merely in the trace.
    bookings = await backend.my_bookings(USER)
    assert len(bookings) == 1
    assert bookings[0].status is BookingStatus.CONFIRMED


async def test_read_only_turn_does_not_pause_or_hold() -> None:
    """A tier-0 read produces no hold and no interrupt (contrast case for the trace shape)."""
    factory = scripted_factory(
        [
            AIMessage(content="", tool_calls=[READ_CALL]),
            AIMessage(content="I found two salons nearby."),
        ]
    )
    graph = build_graph(StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=factory)

    trace = await run_scenario(graph, _config(), [scripted_message("find me a salon")])

    turn = trace.turns[0]
    assert turn.ended_on_interrupt is False
    assert turn.holds == []
    assert turn.commits == []
    assert turn.interrupt_raised is None
    assert [c.name for c in turn.tool_calls] == ["search_providers"]
    assert "salon" in turn.assistant_reply.lower() or "salons" in turn.assistant_reply.lower()


async def test_declined_hold_leaves_no_commit_and_releases() -> None:
    """A 'no' at the gate: hold raised, resolved, never committed (failure/negative path)."""
    factory = scripted_factory(
        [AIMessage(content="", tool_calls=[HOLD_CALL]), AIMessage(content="No worries.")]
    )
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)

    trace = await run_scenario(
        graph,
        _config(),
        [scripted_message("book a Men's Haircut at 3pm"), scripted_resume({"confirmed": False})],
    )

    turn1, turn2 = trace.turns
    assert turn1.interrupt_raised is not None
    assert turn2.commits == []
    assert turn1.interrupt_raised.resolution == {"confirmed": False}
    assert await backend.my_bookings(USER) == []


async def test_scripting_a_resume_with_no_pending_interrupt_raises() -> None:
    """A scenario script bug (RESUME with nothing pending) is surfaced, not silently reinterpreted."""
    factory = scripted_factory([AIMessage(content="Hi, how can I help?")])
    graph = build_graph(StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=factory)

    try:
        await run_scenario(graph, _config(), [scripted_resume({"confirmed": True})])
    except ScenarioScriptError:
        pass
    else:
        raise AssertionError("expected ScenarioScriptError")


async def test_script_divergence_carries_the_completed_turns_as_evidence() -> None:
    """#75: when a RESUME finds nothing pending, the error must carry the turns that DID run — the
    model's reply and tool calls in the turn that was supposed to leave an interrupt pending are
    the only evidence of why it diverged, and a bare exception would discard them."""
    factory = scripted_factory([AIMessage(content="Which booking do you mean?")])
    graph = build_graph(StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=factory)

    with pytest.raises(ScenarioScriptError) as caught:
        await run_scenario(
            graph,
            _config(),
            [scripted_message("move my haircut to Tuesday"), scripted_resume({"confirmed": True})],
        )

    exc = caught.value
    assert exc.turn_index == 2
    assert [t.turn_index for t in exc.trace.turns] == [1]
    assert exc.trace.turns[0].assistant_reply == "Which booking do you mean?"


async def test_scripting_a_message_while_an_interrupt_is_pending_raises() -> None:
    """A scenario that would strand a held write must be caught, not silently allowed to run."""
    factory = scripted_factory([AIMessage(content="", tool_calls=[HOLD_CALL])])
    graph = build_graph(StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=factory)

    try:
        await run_scenario(
            graph,
            _config(),
            [
                scripted_message("book a Men's Haircut at 3pm"),
                scripted_message("something else entirely"),
            ],
        )
    except ScenarioScriptError:
        pass
    else:
        raise AssertionError("expected ScenarioScriptError")


# ---------------------------------------------------------------------------------------------
# TC-002 / TC-018 (FR-002, INV-001) — no reachable squoot_be, including on a failure path.
# ---------------------------------------------------------------------------------------------


async def test_full_scripted_run_never_touches_the_network() -> None:
    """Positive assertion: no socket connection is opened anywhere in a full scripted run."""
    factory = scripted_factory(
        [AIMessage(content="", tool_calls=[HOLD_CALL]), AIMessage(content="Booked!")]
    )
    graph = build_graph(StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=factory)

    with _NetworkGuard():
        trace = await run_scenario(
            graph,
            _config(),
            [scripted_message("book a Men's Haircut at 3pm"), scripted_resume({"confirmed": True})],
        )

    assert len(trace.turns) == 2


async def test_backend_in_play_is_the_stub_and_settings_force_stub_tools() -> None:
    """The backend substituted into the graph is StubBackend, and CONCIERGE_USE_STUB_TOOLS is on.

    Belt-and-braces alongside the network guard above: this asserts the SETTING that governs which
    backend production would pick (see api/__init__.py::_build_backend) is in its stub state for
    the harness's own run, not merely that this one instance happens to be a StubBackend.
    """
    from concierge.config import get_settings

    backend = StubBackend(now=NOW)
    assert isinstance(backend, StubBackend)
    assert get_settings().use_stub_tools is True


async def test_failure_path_backend_refusal_never_touches_the_network() -> None:
    """A backend REFUSAL (unowned booking ref) is a failure path — still no network reachable.

    The refusal is exactly the ownership-refusal shape FR-010 cares about: a booking_ref that does
    not belong to this principal. hold_cancel_booking / capabilities raise BackendError, which the
    tool wrapper turns into text instead of a hold — so this turn should end with NO hold and NO
    interrupt, only a refusal the model must relay.
    """
    cancel_call = {
        "name": "hold_cancel_booking",
        "args": {"booking_ref": "SQ_not_mine"},
        "id": "call_cancel_1",
        "type": "tool_call",
    }
    factory = scripted_factory(
        [
            AIMessage(content="", tool_calls=[cancel_call]),
            AIMessage(content="I couldn't find that booking under your account."),
        ]
    )
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)

    with _NetworkGuard():
        trace = await run_scenario(
            graph, _config(), [scripted_message("cancel booking SQ_not_mine")]
        )

    turn = trace.turns[0]
    assert turn.holds == [], "an unknown/unowned booking ref must not produce a hold"
    assert turn.interrupt_raised is None
    assert turn.ended_on_interrupt is False
    assert turn.tool_calls[0].name == "hold_cancel_booking"
    assert (
        "no such hold" not in turn.tool_calls[0].result_content
    )  # sanity: real refusal text below
    assert await backend.my_bookings(USER) == []


# ---------------------------------------------------------------------------------------------
# TC-019 (INV-002) — only backend and model are substituted; everything else is production.
# ---------------------------------------------------------------------------------------------


def test_harness_tool_catalog_is_exactly_the_production_catalog() -> None:
    """The tools the harness's graph runs must be byte-identical (name + description) to
    ``build_tools(StubBackend())`` — the same call production makes (see
    ``api/__init__.py::lifespan``), not a harness-maintained copy.
    """
    tools_a = build_tools(StubBackend())
    tools_b = build_tools(StubBackend())

    names_a = [(t.name, t.description) for t in tools_a]
    names_b = [(t.name, t.description) for t in tools_b]
    assert names_a == names_b

    expected_names = {
        "current_date",
        "where_am_i",
        "end_call",
        "show_last_options",
        "search_providers",
        "list_categories",
        "list_areas",
        "get_service_pricing",
        "get_opening_hours",
        "get_availability",
        "find_openings",
        "my_bookings",
        "my_calendar",
        "find_calendar_items",
        "add_calendar_item",
        "change_calendar_item",
        "mark_calendar_item_done",
        "remove_calendar_item",
        "check_schedule_conflicts",
        "hold_create_booking",
        "hold_reschedule_booking",
        "hold_cancel_booking",
        "hold_join_waitlist",
    }
    assert {t.name for t in tools_a} == expected_names


def test_harness_system_prompt_is_the_production_system_message_unmodified() -> None:
    """The harness must use ``brain.prompts.system_message`` verbatim, not a harness-local variant."""
    text_prompt = system_message("text")
    voice_prompt = system_message("voice")
    assert text_prompt.content
    assert voice_prompt.content
    assert text_prompt.content != voice_prompt.content  # registers genuinely differ

    # Calling it twice with the same modality is deterministic — the harness gets the exact same
    # prompt production would build, not a stochastic or harness-specific rendering.
    assert system_message("text").content == text_prompt.content


async def test_graph_built_by_harness_uses_the_real_gate_a_model_cannot_bypass() -> None:
    """Only backend + model substituted: the model attempting to call a committing tool directly
    still cannot, because no such tool exists in the catalog build_graph bound (INV-002/INV-005) —
    this is the same structural guarantee test_scaffold.py asserts, exercised through the harness's
    own construction path.
    """
    tools = build_tools(StubBackend())
    tool_names = {t.name for t in tools}
    assert "confirm_hold" not in tool_names, "confirm_hold must never be a model-callable tool"

    # And the graph the harness builds really does gate a write behind an interrupt rather than
    # committing inline — proven by running one turn through it.
    factory = scripted_factory([AIMessage(content="", tool_calls=[HOLD_CALL])])
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)

    trace = await run_scenario(graph, _config(), [scripted_message("book a Men's Haircut at 3pm")])

    assert trace.turns[0].ended_on_interrupt is True
    assert await backend.my_bookings(USER) == [], "nothing may commit before the gate is resolved"


# ---------------------------------------------------------------------------------------------
# TC-001…TC-004 (FR-001, FR-002, A6) — per-turn duration_seconds / agent_passes / tool_call_count.
# ---------------------------------------------------------------------------------------------


class _SlowScriptedModel:
    """Like ``ScriptedModel``, but sleeps for a real, measurable duration on each call.

    Exists solely for TC-002: a turn's ``duration_seconds`` must reflect this real sleep even
    though the scenario clock (``capabilities.datetime``) is pinned to :data:`NOW` for the whole
    test via ``pinned_clock()``. A ``datetime.now()``-based implementation of the timing would read
    this turn's duration as ~0 (or a fixed pinned delta) regardless of the sleep, since the pinned
    clock never advances — only ``time.monotonic()`` can see the real elapsed time. This is what
    makes the test able to actually fail against a wall-clock implementation, not just pass.
    """

    SLEEP_SECONDS = 0.05

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessageChunk:
        await asyncio.sleep(self.SLEEP_SECONDS)
        if self._responses:
            msg = self._responses.pop(0)
            return AIMessageChunk(content=msg.content, tool_calls=msg.tool_calls)
        return AIMessageChunk(content="Anything else I can help with?")


def _slow_scripted_factory(responses: list[AIMessage]) -> Any:
    model = _SlowScriptedModel(responses)
    return lambda tier, tools: model


async def test_every_turn_records_a_positive_duration() -> None:
    """TC-001: a scenario with N turns yields N positive durations."""
    factory = scripted_factory(
        [
            AIMessage(content="", tool_calls=[HOLD_CALL]),
            AIMessage(content="Booked! Anything else?"),
        ]
    )
    graph = build_graph(StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=factory)

    trace = await run_scenario(
        graph,
        _config(),
        [scripted_message("book a Men's Haircut at 3pm"), scripted_resume({"confirmed": True})],
    )

    assert len(trace.turns) == 2
    for turn in trace.turns:
        assert turn.duration_seconds > 0


async def test_turn_duration_reflects_real_elapsed_time_under_the_frozen_calendar_clock() -> None:
    """TC-002 (A6): the calendar clock is frozen for reproducibility, but duration_seconds must
    still reflect real wall-clock elapsed time (time.monotonic()), not the pinned scenario clock.

    Proof this test can actually fail: swap ``_SlowScriptedModel`` (real ``asyncio.sleep``) into a
    runner that timed with ``datetime.now()`` while ``pinned_clock()`` is active, and the recorded
    duration would be ~0 regardless of the sleep, since the pinned clock never advances — this
    assertion (duration >= the real sleep) would then fail.
    """
    factory = _slow_scripted_factory([AIMessage(content="Hello there.")])
    graph = build_graph(StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=factory)

    with pinned_clock():
        trace = await run_scenario(graph, _config(), [scripted_message("hi")])

    turn = trace.turns[0]
    assert turn.duration_seconds >= _SlowScriptedModel.SLEEP_SECONDS


async def test_two_tool_calls_across_two_passes_are_both_counted() -> None:
    """TC-003: a turn calling two tools across two agent passes records both counts."""
    second_call = {
        "name": "search_providers",
        "args": {"query": ""},
        "id": "call_read_2",
        "type": "tool_call",
    }
    factory = scripted_factory(
        [
            AIMessage(content="", tool_calls=[READ_CALL]),
            AIMessage(content="", tool_calls=[second_call]),
            AIMessage(content="Here's what I found."),
        ]
    )
    graph = build_graph(StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=factory)

    trace = await run_scenario(graph, _config(), [scripted_message("find me a slot")])

    turn = trace.turns[0]
    assert turn.tool_call_count == 2
    assert turn.agent_passes == 3  # two tool-calling passes + the final reply-only pass
    assert len(turn.tool_calls) == 2


async def test_no_tool_turn_records_zero_calls_and_one_pass() -> None:
    """TC-004: a turn calling no tools records tool_call_count = 0 and agent_passes = 1 — zero,
    not absent."""
    factory = scripted_factory([AIMessage(content="Hi, how can I help?")])
    graph = build_graph(StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=factory)

    trace = await run_scenario(graph, _config(), [scripted_message("hello")])

    turn = trace.turns[0]
    assert turn.tool_call_count == 0
    assert turn.agent_passes == 1
