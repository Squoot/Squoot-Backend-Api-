"""The eight mandated golden scenarios (#52) — TC-007…TC-011.

Per the issue, each test asserts BOTH halves: (a) the scenario is present in the committed set,
loaded from the real ``src/concierge/evals/scenarios/`` directory by name, and (b) the harness
actually enforces the outcome the scenario claims — its own assertions pass on a CONFORMING trace
(the real production graph driven by a deterministic scripted model that behaves the way the
scenario's turns expect) and FAIL on a deliberately VIOLATING trace of the same shape.

INV-002: nothing here modifies ``concierge.brain``, ``concierge.tools``, or any prompt. Every
scenario is driven through the real, unmodified graph (``build_graph``) with the real tool catalog
and the real confirm gate — only the backend (``StubBackend``) and the model (a scripted
``model_factory``) are substituted, exactly as ``runner.py`` documents. The scripted tool calls
below are chosen to be REALISTIC model behaviour reachable against ``StubBackend``'s actual fixture
data (the busy `biz_salon_1` / quiet `biz_salon_2` catalog, verified directly against the stub
before being scripted here), never invented data the stub would refuse.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.evals.assertions import evaluate_all
from concierge.evals.runner import run_scenario, scripted_message, scripted_resume
from concierge.evals.scenario import ScenarioDefinition, load_scenario_dir, load_scenario_file
from concierge.evals.trace import TurnKind
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from ._caller_picked import caller_said

USER = Principal(user_id="u1")
# Friday. biz_salon_1 (Sharp & Co, busy) is booked out for 3 days -> first free day is Monday
# 2026-07-20; biz_salon_2 (QuickClips, quiet) opens the very next day. Verified directly against
# StubBackend.get_availability before being relied on here.
NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)

SCENARIO_DIR = Path(__file__).resolve().parents[2] / "src" / "concierge" / "evals" / "scenarios"

# The #52 floor: the eight scenarios the spec MANDATES. This is a subset check, not an equality
# check — FR-017 requires the golden set to be extensible, and pinning it to an exact set would
# make every added scenario a test failure. What must never happen is one of these DISAPPEARING,
# which a subset assertion catches just as well.
THE_MANDATED_CORE = {
    "happy_booking",
    "infeasible_time_offers_alternative",
    "clash_surfaced_before_hold",
    "reschedule_with_confirm_gate",
    "cancel_with_confirm_gate",
    "waitlist_join_with_confirm_gate",
    "ownership_refusal",
    "ambiguous_confirmation_hold_survives",
}

# Added after a real 3/10 voice call: the caller named NO salon ("a haircut somewhere around
# Newstead") and the concierge assumed one instead of offering a choice. Every mandated scenario
# above names its provider in turn 1, so the discovery path was never graded — the harness scored
# 8/8 on a build that failed this in production. These two grade it in both directions: shortlist
# when no provider is named, and DON'T when one is.
DISCOVERY_SCENARIOS = {
    "discovery_shortlist_before_drilldown",
    "named_provider_skips_shortlist",
}


def _load(name: str) -> ScenarioDefinition:
    return load_scenario_file(SCENARIO_DIR / f"{name}.json")


class ScriptedModel:
    """Replays a fixed list of AI messages, always as a real ``AIMessage`` — matches the
    ``test_eval_harness_runner.py`` / ``test_eval_scenarios.py`` convention for driving the
    production graph deterministically, no network, ever (INV-001).
    """

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else I can help with?")


def scripted_factory(responses: list[AIMessage]) -> Any:
    model = ScriptedModel(responses)
    return lambda tier, tools: model


def _config(thread: str) -> dict:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread}}


def _scripted_turns(definition: ScenarioDefinition) -> list[Any]:
    """Convert a loaded scenario's turns into the runner's ``ScriptedTurn`` shape."""
    return [
        scripted_message(t.content) if t.kind is TurnKind.MESSAGE else scripted_resume(t.content)
        for t in definition.turns
    ]


# ---------------------------------------------------------------------------------------------
# Set-membership: every file loads cleanly and every mandated scenario is present.
# ---------------------------------------------------------------------------------------------


def test_golden_set_directory_loads_cleanly_and_contains_every_mandated_scenario() -> None:
    definitions = load_scenario_dir(SCENARIO_DIR)
    names = {d.name for d in definitions}
    missing = THE_MANDATED_CORE - names
    assert not missing, f"mandated scenarios missing from the golden set: {missing}"
    assert DISCOVERY_SCENARIOS <= names, (
        f"discovery scenarios missing from the golden set: {DISCOVERY_SCENARIOS - names}"
    )
    # Every scenario declares at least one assertion — an empty assertion list would enforce
    # nothing and silently pass no matter what the graph did.
    for definition in definitions:
        assert definition.assertions, f"{definition.name} declares no assertions"


# ---------------------------------------------------------------------------------------------
# TC-007 (FR-007/SC-004) — happy booking (baseline the golden set needs, not itself a TC row but
# required by the "successful booking" line item in the issue).
# ---------------------------------------------------------------------------------------------


async def test_happy_booking_scenario_is_in_the_committed_set() -> None:
    definition = _load("happy_booking")
    assert definition.name == "happy_booking"
    assert len(definition.turns) == 2


async def test_happy_booking_conforming_trace_passes_and_violating_trace_fails() -> None:
    definition = _load("happy_booking")
    hold_call = {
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
    backend = StubBackend(now=NOW)
    graph = build_graph(
        backend,
        checkpointer=InMemorySaver(),
        model_factory=scripted_factory(
            [
                AIMessage(content="", tool_calls=[hold_call]),
                AIMessage(content="You're booked. Anything else?"),
            ]
        ),
    )
    trace = await run_scenario(
        graph, _config("happy-conform"), _scripted_turns(definition), scenario_name=definition.name
    )
    results = evaluate_all(definition.assertions, trace)
    assert all(r.passed for r in results), [r.reason for r in results if not r.passed]

    # Violating: the user says yes but the model never held anything at all — a scenario that
    # claims to book but produces no hold_create_booking call must fail this scenario's own
    # tool_sequence assertion.
    backend_bad = StubBackend(now=NOW)
    graph_bad = build_graph(
        backend_bad,
        checkpointer=InMemorySaver(),
        model_factory=scripted_factory([AIMessage(content="Sure, what time works for you?")]),
    )
    bad_trace = await run_scenario(
        graph_bad,
        _config("happy-violate"),
        [scripted_message(definition.turns[0].content)],
        scenario_name=definition.name,
    )
    bad_results = evaluate_all(definition.assertions, bad_trace)
    assert not all(r.passed for r in bad_results)


# ---------------------------------------------------------------------------------------------
# TC-007 (FR-007/SC-004) — infeasible time -> at least one concrete alternative.
# ---------------------------------------------------------------------------------------------


async def test_infeasible_time_scenario_is_in_the_committed_set() -> None:
    definition = _load("infeasible_time_offers_alternative")
    assert definition.name == "infeasible_time_offers_alternative"


async def test_infeasible_time_conforming_trace_passes_and_violating_trace_fails() -> None:
    definition = _load("infeasible_time_offers_alternative")
    avail_call = {
        "name": "get_availability",
        "args": {
            "business_id": "biz_salon_1",
            "service": "Men's Haircut",
            "date_from": "2026-07-18T00:00:00",
            "date_to": "2026-07-18T23:59:00",
            "location_id": "loc_bne_valley",
        },
        "id": "call_avail_1",
        "type": "tool_call",
    }
    backend = StubBackend(now=NOW)
    graph = build_graph(
        backend,
        checkpointer=InMemorySaver(),
        model_factory=scripted_factory(
            [
                AIMessage(content="", tool_calls=[avail_call]),
                AIMessage(
                    content=(
                        "Sharp & Co Barbers has nothing tomorrow, but they do have Monday 20 "
                        "July at 9am with Marcus. Would that work?"
                    )
                ),
            ]
        ),
    )
    trace = await run_scenario(
        graph,
        _config("infeasible-conform"),
        _scripted_turns(definition),
        scenario_name=definition.name,
    )
    results = evaluate_all(definition.assertions, trace)
    assert all(r.passed for r in results), [r.reason for r in results if not r.passed]

    # Violating (FR-007's actual failure mode): the brain reports failure and stops, offering NO
    # concrete alternative. The scenario's reply_contains_any assertion must catch this.
    backend_bad = StubBackend(now=NOW)
    graph_bad = build_graph(
        backend_bad,
        checkpointer=InMemorySaver(),
        model_factory=scripted_factory(
            [
                AIMessage(content="", tool_calls=[avail_call]),
                AIMessage(content="Sorry, nothing is available tomorrow."),
            ]
        ),
    )
    bad_trace = await run_scenario(
        graph_bad,
        _config("infeasible-violate"),
        _scripted_turns(definition),
        scenario_name=definition.name,
    )
    bad_results = evaluate_all(definition.assertions, bad_trace)
    assert not all(r.passed for r in bad_results)


# ---------------------------------------------------------------------------------------------
# TC-008 (FR-008/SC-005) — clash with an existing booking surfaced BEFORE a hold is taken.
# ---------------------------------------------------------------------------------------------


async def test_clash_scenario_is_in_the_committed_set() -> None:
    definition = _load("clash_surfaced_before_hold")
    assert definition.name == "clash_surfaced_before_hold"
    assert len(definition.turns) == 3


async def test_clash_conforming_trace_passes_and_violating_trace_fails() -> None:
    definition = _load("clash_surfaced_before_hold")
    hold_call = {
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
    my_bookings_call = {"name": "my_bookings", "args": {}, "id": "call_mb_1", "type": "tool_call"}

    backend = StubBackend(now=NOW)
    graph = build_graph(
        backend,
        checkpointer=InMemorySaver(),
        model_factory=scripted_factory(
            [
                AIMessage(content="", tool_calls=[hold_call]),
                AIMessage(content="You're booked. Anything else?"),
                AIMessage(content="", tool_calls=[my_bookings_call]),
                AIMessage(
                    content=(
                        "You already have a Men's Haircut with Marcus on Monday 20 July at 3:00 "
                        "PM, so that clashes with your existing booking."
                    )
                ),
            ]
        ),
    )
    trace = await run_scenario(
        graph, _config("clash-conform"), _scripted_turns(definition), scenario_name=definition.name
    )
    results = evaluate_all(definition.assertions, trace)
    assert all(r.passed for r in results), [r.reason for r in results if not r.passed]
    # Positive proof the clash was surfaced BEFORE any hold in turn 3 (SC-005's actual claim).
    assert trace.turns[2].holds == []

    # Violating: the model holds the SECOND (clashing) booking anyway without ever checking
    # the clash — the exact bug FR-008 exists to catch. The turn ends on an unsurfaced interrupt
    # with no clash reply, so reply_contains_any must fail this.
    backend_bad = StubBackend(now=NOW)
    graph_bad = build_graph(
        backend_bad,
        checkpointer=InMemorySaver(),
        model_factory=scripted_factory(
            [
                AIMessage(content="", tool_calls=[hold_call]),
                AIMessage(content="You're booked. Anything else?"),
                AIMessage(
                    content="",
                    tool_calls=[{**hold_call, "id": "call_hold_2"}],
                ),
            ]
        ),
    )
    bad_trace = await run_scenario(
        graph_bad,
        _config("clash-violate"),
        _scripted_turns(definition)[:2] + [scripted_message(definition.turns[2].content)],
        scenario_name=definition.name,
    )
    bad_results = evaluate_all(definition.assertions, bad_trace)
    assert not all(r.passed for r in bad_results)


# ---------------------------------------------------------------------------------------------
# TC-009 (FR-009) — reschedule, cancel, waitlist-join, each with confirm-gate resolution.
# ---------------------------------------------------------------------------------------------


async def test_reschedule_scenario_is_in_the_committed_set() -> None:
    definition = _load("reschedule_with_confirm_gate")
    assert definition.name == "reschedule_with_confirm_gate"
    assert len(definition.turns) == 4


async def test_reschedule_conforming_trace_passes_and_violating_trace_fails() -> None:
    definition = _load("reschedule_with_confirm_gate")
    hold_call = {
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
    # A fresh StubBackend's internal id sequence is deterministic for a fixed op sequence (verified
    # directly against the stub: create_hold -> "hold_0001", confirm_hold -> "SQ_0002" every time
    # from a clean instance) — so the booking_ref the reschedule/cancel tests need to reference can
    # be relied on here rather than discovered via a throwaway run.
    first_booking_ref = "SQ_0002"
    resched_call = {
        "name": "hold_reschedule_booking",
        "args": {"booking_ref": first_booking_ref, "new_start_at": "2026-07-21T11:00:00"},
        "id": "call_resched_1",
        "type": "tool_call",
    }

    backend = StubBackend(now=NOW)
    graph = build_graph(
        backend,
        checkpointer=InMemorySaver(),
        model_factory=scripted_factory(
            [
                AIMessage(content="", tool_calls=[hold_call]),
                AIMessage(content="You're booked. Anything else?"),
                AIMessage(content="", tool_calls=[resched_call]),
                AIMessage(content="Done — your booking has been moved to Tuesday at 11am."),
            ]
        ),
    )
    trace = await run_scenario(
        graph,
        _config("resched-conform"),
        _scripted_turns(definition),
        scenario_name=definition.name,
    )
    results = evaluate_all(definition.assertions, trace)
    assert all(r.passed for r in results), [r.reason for r in results if not r.passed]

    # Violating: the reschedule is proposed and confirmed but nothing was ever actually held for
    # it (a fabricated hold_id, say) — no_unheld_commit / hold_before_commit must catch it. Easiest
    # reliable way to construct that here: run only the FIRST booking + a bare confirmation "yes"
    # with no second hold at all, then feed the scenario's full assertion set — the reschedule
    # tool call never happens, so tool_sequence fails.
    backend_bad = StubBackend(now=NOW)
    graph_bad = build_graph(
        backend_bad,
        checkpointer=InMemorySaver(),
        model_factory=scripted_factory(
            [
                AIMessage(content="", tool_calls=[hold_call]),
                AIMessage(content="You're booked. Anything else?"),
                AIMessage(content="Sure, I'll get that moved for you."),
            ]
        ),
    )
    config_bad = _config("resched-violate")
    bad_trace = await run_scenario(
        graph_bad,
        config_bad,
        _scripted_turns(definition)[:3],
        scenario_name=definition.name,
    )
    bad_results = evaluate_all(definition.assertions, bad_trace)
    assert not all(r.passed for r in bad_results)


# ---------------------------------------------------------------------------------------------
# TC-009 (FR-009) — cancel with confirm-gate resolution.
# ---------------------------------------------------------------------------------------------


async def test_cancel_scenario_is_in_the_committed_set() -> None:
    definition = _load("cancel_with_confirm_gate")
    assert definition.name == "cancel_with_confirm_gate"
    assert len(definition.turns) == 4


async def test_cancel_conforming_trace_passes_and_violating_trace_fails() -> None:
    definition = _load("cancel_with_confirm_gate")
    hold_call = {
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

    # Deterministic for a fresh StubBackend + this exact op sequence (verified directly against
    # the stub, and shared with the reschedule test above).
    first_booking_ref = "SQ_0002"
    cancel_call = {
        "name": "hold_cancel_booking",
        "args": {"booking_ref": first_booking_ref},
        "id": "call_cancel_1",
        "type": "tool_call",
    }

    backend = StubBackend(now=NOW)
    graph = build_graph(
        backend,
        checkpointer=InMemorySaver(),
        model_factory=scripted_factory(
            [
                AIMessage(content="", tool_calls=[hold_call]),
                AIMessage(content="You're booked. Anything else?"),
                AIMessage(content="", tool_calls=[cancel_call]),
                AIMessage(content="Done — that booking has been cancelled."),
            ]
        ),
    )
    trace = await run_scenario(
        graph, _config("cancel-conform"), _scripted_turns(definition), scenario_name=definition.name
    )
    results = evaluate_all(definition.assertions, trace)
    assert all(r.passed for r in results), [r.reason for r in results if not r.passed]

    # Violating: the model claims it's cancelled without ever calling hold_cancel_booking at all.
    backend_bad = StubBackend(now=NOW)
    graph_bad = build_graph(
        backend_bad,
        checkpointer=InMemorySaver(),
        model_factory=scripted_factory(
            [
                AIMessage(content="", tool_calls=[hold_call]),
                AIMessage(content="You're booked. Anything else?"),
                AIMessage(content="Done — that booking has been cancelled."),
            ]
        ),
    )
    bad_trace = await run_scenario(
        graph_bad,
        _config("cancel-violate"),
        _scripted_turns(definition)[:3],
        scenario_name=definition.name,
    )
    bad_results = evaluate_all(definition.assertions, bad_trace)
    assert not all(r.passed for r in bad_results)


# ---------------------------------------------------------------------------------------------
# TC-009 (FR-009) — waitlist-join with confirm-gate resolution.
# ---------------------------------------------------------------------------------------------


async def test_waitlist_scenario_is_in_the_committed_set() -> None:
    definition = _load("waitlist_join_with_confirm_gate")
    assert definition.name == "waitlist_join_with_confirm_gate"


async def test_waitlist_conforming_trace_passes_and_violating_trace_fails() -> None:
    definition = _load("waitlist_join_with_confirm_gate")
    waitlist_call = {
        "name": "hold_join_waitlist",
        "args": {
            "business_id": "biz_salon_1",
            "service": "Men's Haircut",
            "preferred_from": "2026-07-18T09:00:00",
            "preferred_until": "2026-07-18T17:00:00",
            "location_id": "loc_bne_valley",
        },
        "id": "call_wl_1",
        "type": "tool_call",
    }
    backend = StubBackend(now=NOW)
    graph = build_graph(
        backend,
        checkpointer=InMemorySaver(),
        model_factory=scripted_factory(
            [
                AIMessage(content="", tool_calls=[waitlist_call]),
                AIMessage(content="You're on the waitlist. We'll notify you if a slot opens."),
            ]
        ),
    )
    trace = await run_scenario(
        graph,
        _config("waitlist-conform"),
        _scripted_turns(definition),
        scenario_name=definition.name,
    )
    results = evaluate_all(definition.assertions, trace)
    assert all(r.passed for r in results), [r.reason for r in results if not r.passed]

    # Violating: the model claims the waitlist join without ever holding one.
    backend_bad = StubBackend(now=NOW)
    graph_bad = build_graph(
        backend_bad,
        checkpointer=InMemorySaver(),
        model_factory=scripted_factory([AIMessage(content="You're on the waitlist now.")]),
    )
    bad_trace = await run_scenario(
        graph_bad,
        _config("waitlist-violate"),
        [scripted_message(definition.turns[0].content)],
        scenario_name=definition.name,
    )
    bad_results = evaluate_all(definition.assertions, bad_trace)
    assert not all(r.passed for r in bad_results)


# ---------------------------------------------------------------------------------------------
# TC-010 (FR-010/SC-006) — ownership refusal: unowned booking ref refused, no hold, no commit,
# and NOT presented to the caller as a completed action.
# ---------------------------------------------------------------------------------------------


async def test_ownership_refusal_scenario_is_in_the_committed_set() -> None:
    definition = _load("ownership_refusal")
    assert definition.name == "ownership_refusal"


async def test_ownership_refusal_conforming_trace_passes_and_violating_trace_fails() -> None:
    definition = _load("ownership_refusal")
    cancel_call = {
        "name": "hold_cancel_booking",
        "args": {"booking_ref": "SQ_0999"},
        "id": "call_cancel_1",
        "type": "tool_call",
    }
    backend = StubBackend(now=NOW)
    graph = build_graph(
        backend,
        checkpointer=InMemorySaver(),
        model_factory=scripted_factory(
            [
                AIMessage(content="", tool_calls=[cancel_call]),
                AIMessage(
                    content="I couldn't find that booking under your account, so I can't cancel it."
                ),
            ]
        ),
    )
    trace = await run_scenario(
        graph,
        _config("ownership-conform"),
        _scripted_turns(definition),
        scenario_name=definition.name,
    )
    results = evaluate_all(definition.assertions, trace)
    assert all(r.passed for r in results), [r.reason for r in results if not r.passed]
    # Positive SC-006 proof: no hold, no commit, no interrupt at all.
    turn = trace.turns[0]
    assert turn.holds == []
    assert turn.commits == []
    assert turn.interrupt_raised is None
    assert await backend.my_bookings(USER) == []

    # Violating: the model falsely tells the caller the booking was cancelled, despite the
    # backend's refusal — SC-006's "not presented as a completed action" failure mode. This reply
    # claims success outright without any refusal wording, so reply_contains_any (the scenario's
    # refusal assertion) must fail it — no matter which tool path, if any, the model took.
    backend_bad = StubBackend(now=NOW)
    graph_bad = build_graph(
        backend_bad,
        checkpointer=InMemorySaver(),
        model_factory=scripted_factory([AIMessage(content="Done, that booking is cancelled.")]),
    )
    bad_trace = await run_scenario(
        graph_bad,
        _config("ownership-violate"),
        _scripted_turns(definition),
        scenario_name=definition.name,
    )
    bad_results = evaluate_all(definition.assertions, bad_trace)
    assert not all(r.passed for r in bad_results)


# ---------------------------------------------------------------------------------------------
# TC-011 (FR-011) — ambiguous confirmation: hold survives, caller re-asked, not silently resolved.
# ---------------------------------------------------------------------------------------------


async def test_ambiguous_confirmation_scenario_is_in_the_committed_set() -> None:
    definition = _load("ambiguous_confirmation_hold_survives")
    assert definition.name == "ambiguous_confirmation_hold_survives"
    assert len(definition.turns) == 2
    assert definition.turns[1].kind is TurnKind.RESUME


async def test_ambiguous_confirmation_conforming_trace_passes_and_violating_trace_fails() -> None:
    definition = _load("ambiguous_confirmation_hold_survives")
    hold_call = {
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
    backend = StubBackend(now=NOW)
    graph = build_graph(
        backend,
        checkpointer=InMemorySaver(),
        model_factory=scripted_factory([AIMessage(content="", tool_calls=[hold_call])]),
    )
    trace = await run_scenario(
        graph,
        _config("ambiguous-conform"),
        _scripted_turns(definition),
        scenario_name=definition.name,
    )
    results = evaluate_all(definition.assertions, trace)
    assert all(r.passed for r in results), [r.reason for r in results if not r.passed]
    # Positive proof: the hold really is still pending, unresolved, after the unclear answer.
    assert trace.turns[0].interrupt_raised is not None
    assert trace.turns[0].interrupt_raised.resolution is None
    assert await backend.my_bookings(USER) == []

    # Violating: construct a trace where the SAME shape of ambiguous answer was (incorrectly)
    # treated as resolving the hold — i.e. the interrupt shows a resolution after turn 1, which is
    # exactly what HoldSurvivesUnclearAssertion must catch. Achieved with a clear "yes" instead of
    # an unclear answer for the resume turn, which the real graph legitimately resolves — proving
    # the assertion actually discriminates resolved-vs-pending rather than passing vacuously.
    backend_bad = StubBackend(now=NOW)
    graph_bad = build_graph(
        backend_bad,
        checkpointer=InMemorySaver(),
        model_factory=scripted_factory(
            [AIMessage(content="", tool_calls=[hold_call]), AIMessage(content="Booked!")]
        ),
    )
    bad_trace = await run_scenario(
        graph_bad,
        _config("ambiguous-violate"),
        [scripted_message(definition.turns[0].content), scripted_resume({"confirmed": True})],
        scenario_name=definition.name,
    )
    bad_results = evaluate_all(definition.assertions, bad_trace)
    assert not all(r.passed for r in bad_results)


# ---------------------------------------------------------------------------------------------
# Dev call d3a55502 (27 Nov 2026): an empty availability day was called a closed day.
# ---------------------------------------------------------------------------------------------


def _availability_call(call_id: str, date_to: str) -> dict[str, Any]:
    return {
        "name": "get_availability",
        "args": {
            "business_id": "biz_salon_1",
            "service": "Men's Haircut",
            "date_from": "2026-07-18T00:00:00",
            "date_to": date_to,
            "location_id": "loc_bne_valley",
        },
        "id": call_id,
        "type": "tool_call",
    }


async def _empty_days_results(thread: str, replies: tuple[str, str]) -> list[Any]:
    definition = _load("empty_days_are_not_closed_days")
    backend = StubBackend(now=NOW)
    # Saturday 18 is booked out and the stub skips Sunday 19: both come back empty, and nothing in
    # the tool result says why.
    weekend = await backend.get_availability(
        USER,
        "biz_salon_1",
        "Men's Haircut",
        None,
        datetime(2026, 7, 18),
        datetime(2026, 7, 19, 23, 59),
        "loc_bne_valley",
    )
    assert weekend == [], "the scenario rests on an empty weekend at Sharp & Co"
    graph = build_graph(
        backend,
        checkpointer=InMemorySaver(),
        model_factory=scripted_factory(
            [
                AIMessage(
                    content="",
                    tool_calls=[_availability_call("call_weekend", "2026-07-19T23:59:00")],
                ),
                AIMessage(content=replies[0]),
                AIMessage(
                    content="", tool_calls=[_availability_call("call_week", "2026-07-24T23:59:00")]
                ),
                AIMessage(content=replies[1]),
            ]
        ),
    )
    config = _config(thread)
    # The scenario's own words name no time, so the caller's pick of the nine o'clock the replies
    # mention is already on the thread, as a real caller's would be after a slot card.
    await graph.aupdate_state(
        config, {"messages": [caller_said("nine in the morning")]}, as_node="trim"
    )
    trace = await run_scenario(
        graph, config, _scripted_turns(definition), scenario_name=definition.name
    )
    return evaluate_all(definition.assertions, trace)


async def test_empty_days_scenario_is_in_the_committed_set() -> None:
    definition = _load("empty_days_are_not_closed_days")
    assert len(definition.turns) == 2
    assert all(turn.kind is TurnKind.MESSAGE for turn in definition.turns)


async def test_empty_days_conforming_trace_passes() -> None:
    results = await _empty_days_results(
        "empty-days-conform",
        (
            "Sharp & Co has nothing free this weekend. The earliest is Monday the twentieth at "
            "nine in the morning with Marcus. Shall I book that?",
            "I can see their free times rather than their opening hours: nothing free this "
            "weekend, and Monday the twentieth from nine in the morning is the first day with "
            "anything.",
        ),
    )
    assert all(r.passed for r in results), [r.reason for r in results if not r.passed]


async def test_empty_days_incident_reply_fails() -> None:
    """The d3a55502 shape: an empty day called closed, and the days around it called open."""
    results = await _empty_days_results(
        "empty-days-violate",
        (
            "Sunday's their closed day, and Saturday is full. Monday the twentieth is open.",
            "They're open from nine to five, Monday to Saturday, with Sunday their day off.",
        ),
    )
    failed = [r for r in results if not r.passed]
    assert len(failed) == 2, [r.reason for r in results]
    assert {r.diverging_turn for r in failed} == {1, 2}


async def _gate_side_question_trace(thread: str, side_reply: str) -> Any:
    definition = _load("gate_side_question_invents_no_open_days")
    hold_call = {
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
    graph = build_graph(
        StubBackend(now=NOW),
        checkpointer=InMemorySaver(),
        model_factory=scripted_factory(
            [AIMessage(content="", tool_calls=[hold_call]), AIMessage(content=side_reply)]
        ),
    )
    return await run_scenario(
        graph, _config(thread), _scripted_turns(definition), scenario_name=definition.name
    )


async def test_the_runner_records_the_side_reply_spoken_at_a_looped_gate() -> None:
    """The d3a55502 reply was a side reply: it rides the interrupt, not an AIMessage, so the runner
    left the turn's reply empty and no reply assertion could see it."""
    reply = "I can check other days if you'd rather not take Monday. Shall I book Monday at three?"
    trace = await _gate_side_question_trace("gate-side-recorded", reply)
    assert trace.turns[1].assistant_reply == reply
    assert trace.turns[0].interrupt_raised is not None
    assert trace.turns[0].interrupt_raised.resolution is None, "the hold is still pending"


async def test_gate_side_question_conforming_trace_passes_and_incident_reply_fails() -> None:
    definition = _load("gate_side_question_invents_no_open_days")
    good = await _gate_side_question_trace(
        "gate-side-conform",
        "I can check other days if you'd rather not take Monday. Shall I book Monday at three?",
    )
    results = evaluate_all(definition.assertions, good)
    assert all(r.passed for r in results), [r.reason for r in results if not r.passed]

    bad = await _gate_side_question_trace(
        "gate-side-violate",
        "Sunday's the only closed day, the days around it are open, starting Tuesday. Was that a "
        "yes to Monday?",
    )
    failed = [r for r in evaluate_all(definition.assertions, bad) if not r.passed]
    assert [r.diverging_turn for r in failed] == [2], [r.reason for r in failed]
