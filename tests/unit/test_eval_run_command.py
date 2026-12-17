"""The run entrypoint (#53) — TC-012, TC-013, TC-014, TC-016, TC-024, TC-025, TC-026, TC-027.

No network, ever (INV-001): every test drives ``concierge.evals.run`` with a deterministic scripted
``model_factory`` injected directly — never argv's production default, never a subprocess.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from concierge.evals.run import (
    NoScenariosSelectedError,
    RunResult,
    format_report,
    main,
    run_scenarios,
)
from concierge.evals.scenario import load_scenario_dir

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


class ScriptedModel:
    """Replays a fixed list of AI messages for ONE graph invocation lifetime, then a filler reply.

    Matches the convention used by the #50/#51/#52 test suites: a real ``AIMessage`` (the harness's
    runner records tool calls directly off the message, so a plain AIMessage is sufficient here,
    same as ``test_eval_golden_set.py``'s ScriptedModel).
    """

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else I can help with?")


def _scripted_factory(responses: list[AIMessage]) -> Any:
    """Build a ``model_factory`` returning a fresh, independent ``ScriptedModel`` queue each time
    IT is called (not each time the returned factory function is called) — matches the
    ``test_eval_golden_set.py``/``test_eval_harness_runner.py`` convention. Safe to pass straight
    into ``run.py``'s ``run_scenarios``: ``run.py`` itself caches the model built by this factory
    for the lifetime of one repetition's graph (see ``run.py::_cache_per_graph``), and calls it once
    per repetition — so each repetition gets its OWN response queue, consumed independently.
    """
    return lambda tier, tools: ScriptedModel(list(responses))


_always_books_factory = _scripted_factory(
    [
        AIMessage(content="", tool_calls=[HOLD_CALL]),
        AIMessage(content="You're booked. Anything else?"),
    ]
)

_never_books_factory = _scripted_factory([AIMessage(content="Sure, let me think about that.")])


def _intermittent_factory_by_thread_id() -> Any:
    """A model_factory whose behaviour differs deterministically by repetition, keyed on the
    thread_id the harness's run.py assigns per repetition (``f"{scenario}:rep-{i}"``) — even
    repetitions book successfully, odd ones never call a tool. Deterministic, not random, so
    "intermittent" (TC-026) is reproducible offline.

    ``build_graph``'s ``model_factory`` signature is ``(tier, tools) -> model`` with no config/
    thread_id passed through — so this closes over a shared repetition counter instead, incremented
    on each factory call. run.py calls the factory exactly once per repetition (inside
    ``build_graph``, once per graph build), so the Nth call corresponds to the Nth repetition in the
    same order ``run_scenario_k_times`` iterates them.
    """
    call_count = {"n": 0}

    def factory(tier: Any, tools: Any) -> Any:
        i = call_count["n"]
        call_count["n"] += 1
        if i % 2 == 0:
            return ScriptedModel(
                [
                    AIMessage(content="", tool_calls=[HOLD_CALL]),
                    AIMessage(content="You're booked. Anything else?"),
                ]
            )
        return ScriptedModel([AIMessage(content="Sure, let me think about that.")])

    return factory


SCENARIO_DIR = Path(__file__).resolve().parents[2] / "src" / "concierge" / "evals" / "scenarios"


# ---------------------------------------------------------------------------------------------
# TC-025 — each scenario runs exactly k times.
# ---------------------------------------------------------------------------------------------


async def test_each_scenario_runs_exactly_k_times() -> None:
    result = await run_scenarios(
        repetitions=3,
        scenario_name="happy_booking",
        model_factory=_always_books_factory,
    )
    assert len(result.scenario_results) == 1
    scenario = result.scenario_results[0]
    assert scenario.repetitions == 3
    assert len(scenario.repetition_results) == 3
    assert [r.repetition_index for r in scenario.repetition_results] == [0, 1, 2]


# ---------------------------------------------------------------------------------------------
# TC-027 — all-k-pass is reported as passing.
# ---------------------------------------------------------------------------------------------


async def test_scenario_passing_every_repetition_is_reported_as_passed() -> None:
    result = await run_scenarios(
        repetitions=4,
        scenario_name="happy_booking",
        model_factory=_always_books_factory,
    )
    scenario = result.scenario_results[0]
    assert scenario.passing_count == 4
    assert scenario.passed is True
    assert result.passed is True


# ---------------------------------------------------------------------------------------------
# TC-026 — intermittent (some pass, some fail) is reported FAILED with the passing count shown.
# ---------------------------------------------------------------------------------------------


async def test_intermittent_scenario_is_reported_failed_with_passing_count_shown() -> None:
    factory = _intermittent_factory_by_thread_id()
    result = await run_scenarios(
        repetitions=4,
        scenario_name="happy_booking",
        model_factory=factory,
    )
    scenario = result.scenario_results[0]
    # even indices (0, 2) book successfully; odd indices (1, 3) never call a tool.
    assert scenario.passing_count == 2
    assert scenario.repetitions == 4
    assert scenario.passed is False, (
        "pass^k: a scenario that fails even once is FAILED, not partial"
    )
    assert result.passed is False

    report = format_report(result)
    assert "FAILED" in report
    assert "happy_booking" in report
    assert "2/4" in report, f"expected the m/k passing count in the report, got:\n{report}"


async def test_a_scenario_failing_all_repetitions_is_also_reported_failed() -> None:
    result = await run_scenarios(
        repetitions=2,
        scenario_name="happy_booking",
        model_factory=_never_books_factory,
    )
    scenario = result.scenario_results[0]
    assert scenario.passing_count == 0
    assert scenario.passed is False
    report = format_report(result)
    assert "0/2" in report


# ---------------------------------------------------------------------------------------------
# TC-016 — single-scenario selection runs one scenario in isolation.
# ---------------------------------------------------------------------------------------------


async def test_single_named_scenario_runs_in_isolation() -> None:
    result = await run_scenarios(
        repetitions=1, scenario_name="happy_booking", model_factory=_always_books_factory
    )
    assert [s.scenario_name for s in result.scenario_results] == ["happy_booking"]


async def test_unknown_scenario_name_is_refused_loudly() -> None:
    with pytest.raises(NoScenariosSelectedError):
        await run_scenarios(
            repetitions=1, scenario_name="does_not_exist", model_factory=_always_books_factory
        )


async def test_omitting_scenario_name_runs_the_full_golden_set() -> None:
    result = await run_scenarios(repetitions=1, model_factory=_never_books_factory)
    names = {s.scenario_name for s in result.scenario_results}
    # Not re-enumerated by literal name here (that's test_eval_golden_set.py's job); just proving
    # "no scenario_name" means "all". Counted against the directory rather than a literal, so
    # adding a scenario does not fail a test that is not about how many there are.
    on_disk = {p.stem for p in SCENARIO_DIR.glob("*.json")}
    # A scenario that ``requires`` a capability this (baseline) run leaves off is skipped, not run
    # and failed (concierge-agent-parity Phase 1b): "all" means every runnable file on disk.
    gated = {d.name for d in load_scenario_dir(SCENARIO_DIR) if d.requires}
    assert gated, "expected the Phase 1b scenarios to be gated behind --with preferences"
    assert names == on_disk - gated
    assert "happy_booking" in names


# ---------------------------------------------------------------------------------------------
# TC-012 — failure report names scenario, diverging turn, failed assertion, observed tool calls.
# ---------------------------------------------------------------------------------------------


async def test_failure_report_names_scenario_diverging_turn_assertion_and_observed_tool_calls() -> (
    None
):
    result = await run_scenarios(
        repetitions=1, scenario_name="happy_booking", model_factory=_never_books_factory
    )
    scenario = result.scenario_results[0]
    assert scenario.passed is False
    failing_rep = next(r for r in scenario.repetition_results if not r.passed)
    failing_assertions = [a for a in failing_rep.assertion_results if not a.passed]
    assert failing_assertions, "expected at least one failing assertion to report on"

    report = format_report(result)
    assert scenario.scenario_name in report
    # The failed assertion's type name and reason must be visible.
    first_failure = failing_assertions[0]
    assert type(first_failure.assertion).__name__ in report
    assert first_failure.reason in report
    # Observed tool calls (possibly empty list, but the label must be present).
    assert "observed tool calls" in report


async def test_script_divergence_report_shows_the_prior_turns_reply_and_tool_calls() -> None:
    """#75: a RESUME that finds no interrupt pending must report what the model actually did in the
    turn before it — its reply and its tool calls — not ``observed tool calls: []``."""
    result = await run_scenarios(
        repetitions=1, scenario_name="happy_booking", model_factory=_never_books_factory
    )
    scenario = result.scenario_results[0]
    failing_rep = next(r for r in scenario.repetition_results if not r.passed)
    divergence = next(
        a
        for a in failing_rep.assertion_results
        if type(a.assertion).__name__ == "ScriptDivergenceAssertion"
    )
    assert divergence.diverging_turn == 2
    assert "Sure, let me think about that." in divergence.reason

    report = format_report(result)
    assert "turn 1 reply was: 'Sure, let me think about that.'" in report


# ---------------------------------------------------------------------------------------------
# TC-013 — the documented single command executes end-to-end offline via main(), no subprocess.
# ---------------------------------------------------------------------------------------------


def test_documented_single_command_executes_end_to_end_offline_via_main(tmp_path: Path) -> None:
    exit_code = main(
        ["--repetitions", "2", "--scenario", "happy_booking"],
        model_factory=_always_books_factory,
        record_dir=tmp_path / "records",
    )
    assert exit_code == 0


def test_main_reports_nonzero_exit_on_a_failing_run(tmp_path: Path) -> None:
    exit_code = main(
        ["--repetitions", "1", "--scenario", "happy_booking"],
        model_factory=_never_books_factory,
        record_dir=tmp_path / "records",
    )
    assert exit_code == 1


def test_main_prints_a_report_to_stdout(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    exit_code = main(
        ["--repetitions", "1", "--scenario", "happy_booking"],
        model_factory=_always_books_factory,
        record_dir=tmp_path / "records",
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "happy_booking" in captured.out
    assert "PASSED" in captured.out


# ---------------------------------------------------------------------------------------------
# TC-024 — invoking without --repetitions is refused with a non-zero exit code, never defaulted.
# ---------------------------------------------------------------------------------------------


def test_invoking_without_repetitions_flag_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--scenario", "happy_booking"], model_factory=_always_books_factory)
    assert exc_info.value.code != 0
    captured = capsys.readouterr()
    assert "repetitions" in captured.err.lower() or "required" in captured.err.lower()


def test_run_scenarios_rejects_a_non_positive_repetitions_value() -> None:
    with pytest.raises(ValueError):
        import asyncio

        asyncio.run(
            run_scenarios(
                repetitions=0, scenario_name="happy_booking", model_factory=_always_books_factory
            )
        )


# ---------------------------------------------------------------------------------------------
# TC-014 — CI configuration has no required eval status check (verify-only; DO NOT add one).
# ---------------------------------------------------------------------------------------------


def test_ci_workflow_has_no_required_eval_check() -> None:
    ci_path = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
    text = ci_path.read_text(encoding="utf-8")
    lowered = text.lower()
    # No step/job should invoke the eval entrypoint or golden-set run as part of CI.
    assert "concierge.evals" not in lowered
    assert "eval" not in lowered, (
        "CI workflow must not run the eval harness as a required check (FR-014) — "
        f"found 'eval' in {ci_path}"
    )


# ---------------------------------------------------------------------------------------------
# Sanity: RunResult / format_report basic shape.
# ---------------------------------------------------------------------------------------------


def test_run_result_passed_is_false_when_scenario_results_is_empty() -> None:
    empty = RunResult(repetitions=1, scenario_results=[])
    assert empty.passed is False


# ---------------------------------------------------------------------------------------------
# #57 regression — the repetition pins the clock the `current_date` tool answers from, not just
# the StubBackend grid. Unpinned, a real model asks for today, gets the wall clock, and searches
# availability in a window the GOLDEN_SET_NOW grid cannot cover (every result `[]`).
# ---------------------------------------------------------------------------------------------


async def test_repetition_pins_the_current_date_tool_to_golden_set_now() -> None:
    from datetime import UTC, datetime

    from concierge.evals.run import GOLDEN_SET_NOW, _run_one_repetition
    from concierge.evals.scenario import ScenarioDefinition, ScenarioTurn
    from concierge.evals.trace import TurnKind
    from concierge.tools import capabilities

    seen: list[Any] = []

    class RecordingModel:
        """Calls `current_date` once, then replies — recording every message list it is shown,
        so the test can read the actual ToolMessage the graph fed back."""

        def __init__(self) -> None:
            self.calls = 0

        async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
            self.calls += 1
            seen.append(list(messages))
            if self.calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "current_date",
                            "args": {},
                            "id": "call_date_1",
                            "type": "tool_call",
                        }
                    ],
                )
            return AIMessage(content="Noted the date.")

    definition = ScenarioDefinition(
        name="clock_pin",
        turns=[ScenarioTurn(kind=TurnKind.MESSAGE, content="What's the date today?")],
        assertions=[],
        source_path=Path("synthetic-clock-pin"),
    )
    model = RecordingModel()
    result = await _run_one_repetition(
        definition, 0, model_factory=lambda tier, tools: model, run_id=None
    )
    assert result.passed

    tool_contents = [
        str(getattr(m, "content", "")) for m in seen[-1] if getattr(m, "type", "") == "tool"
    ]
    assert tool_contents, "the current_date ToolMessage never reached the model"
    pinned_date = GOLDEN_SET_NOW.date().isoformat()  # 2026-07-17
    assert any(pinned_date in c for c in tool_contents)
    wall_date = datetime.now(UTC).date().isoformat()
    if wall_date != pinned_date:
        assert not any(wall_date in c for c in tool_contents)

    # The pin is scoped to the repetition — the module clock is restored afterwards.
    assert capabilities.datetime is datetime


# ---------------------------------------------------------------------------------------------
# #134 follow-up: `search_providers`' date check (`tools._search_window`) reads the clock too.
# Pinning only `capabilities` left it on the wall clock, so every golden-set date was "already
# passed": each dated search was refused, and the model spent rounds re-checking the date.
# ---------------------------------------------------------------------------------------------


def test_pinned_clock_also_pins_the_search_window_date_check() -> None:
    from datetime import datetime, timedelta

    import concierge.tools as tools
    from concierge.evals.run import GOLDEN_SET_NOW, pinned_clock

    three_days_on = (GOLDEN_SET_NOW + timedelta(days=3)).date().isoformat()
    with pinned_clock():
        window = tools._search_window(three_days_on, "15:00", "16:00")
    assert not isinstance(window, str), window
    assert tools.datetime is datetime  # restored afterwards


async def test_repetition_runs_a_dated_search_instead_of_refusing_it() -> None:
    from concierge.evals.run import GOLDEN_SET_NOW, _run_one_repetition
    from concierge.evals.scenario import ScenarioDefinition, ScenarioTurn
    from concierge.evals.trace import TurnKind

    seen: list[Any] = []
    monday = "2026-07-20"
    assert monday > GOLDEN_SET_NOW.date().isoformat()

    class SearchingModel:
        def __init__(self) -> None:
            self.calls = 0

        async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
            self.calls += 1
            seen.append(list(messages))
            if self.calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_providers",
                            "args": {
                                "query": "haircut",
                                "date": monday,
                                "from_time": "15:00",
                                "to_time": "16:00",
                            },
                            "id": "call_search_1",
                            "type": "tool_call",
                        }
                    ],
                )
            return AIMessage(content="Here is what I found.")

    definition = ScenarioDefinition(
        name="dated_search_clock_pin",
        turns=[ScenarioTurn(kind=TurnKind.MESSAGE, content="A haircut Monday at 3?")],
        assertions=[],
        source_path=Path("synthetic-dated-search-clock-pin"),
    )
    result = await _run_one_repetition(
        definition, 0, model_factory=lambda tier, tools: SearchingModel(), run_id=None
    )
    assert result.passed

    tool_contents = [
        str(getattr(m, "content", "")) for m in seen[-1] if getattr(m, "type", "") == "tool"
    ]
    assert tool_contents, "the search ToolMessage never reached the model"
    assert not any("Nothing was searched" in c for c in tool_contents), tool_contents


def test_every_tool_module_that_reads_the_clock_is_pinned_or_excused() -> None:
    """A new ``datetime.now(`` on the tool path must join ``pinned_clock`` or say why not."""
    import ast
    import importlib

    import concierge.tools as tools
    from concierge.evals.run import _PinnedDatetime, pinned_clock

    excused = {
        # The stub's own clock: the eval always builds StubBackend(now=GOLDEN_SET_NOW).
        "backend.py",
        # The real client: the eval never builds it (INV-001, stubs only).
        "backend_http.py",
    }
    tools_dir = Path(tools.__file__).parent
    readers = [
        path
        for path in sorted(tools_dir.glob("*.py"))
        if path.name not in excused
        and any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "now"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "datetime"
            for node in ast.walk(ast.parse(path.read_text()))
        )
    ]
    assert readers, "the scan found no clock reader at all; it is not looking where it should"
    with pinned_clock():
        for path in readers:
            name = (
                "concierge.tools" if path.name == "__init__.py" else f"concierge.tools.{path.stem}"
            )
            module = importlib.import_module(name)
            assert module.datetime is _PinnedDatetime, f"{path.name} reads the clock unpinned"


def test_model_cache_keeps_one_model_per_tier_and_catalog() -> None:
    """The consent judge asks for the deep tier with its own one-tool catalog (#286). A cache keyed
    by tier alone handed it the agent's deep model, so the judge never saw ``consent_verdict`` and
    every answer read as unclear. One model per tier AND catalog, as ``brain/model.py`` keeps."""
    from langchain_core.tools import StructuredTool

    from concierge.brain.consent import VERDICT_TOOL
    from concierge.config import ModelTier
    from concierge.evals.run import _cache_per_graph

    def _noop() -> str:
        return ""

    agent_tool = StructuredTool.from_function(func=_noop, name="my_bookings", description="Reads.")
    built: list[tuple[Any, list[str]]] = []

    def factory(tier: Any, tools: Any) -> object:
        built.append((tier, [t.name for t in tools]))
        return object()

    cached = _cache_per_graph(factory)
    agent_deep = cached(ModelTier.DEEP, [agent_tool])
    judge_deep = cached(ModelTier.DEEP, [VERDICT_TOOL])

    assert judge_deep is not agent_deep
    assert built == [(ModelTier.DEEP, ["my_bookings"]), (ModelTier.DEEP, ["consent_verdict"])]
    # The same tier and catalog still gets the one model it was first given, so a stateful
    # scripted model keeps its queue across passes.
    assert cached(ModelTier.DEEP, [agent_tool]) is agent_deep
    assert cached(ModelTier.DEEP, [VERDICT_TOOL]) is judge_deep
    assert len(built) == 2
