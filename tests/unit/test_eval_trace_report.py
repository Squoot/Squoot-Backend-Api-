"""``--trace``, ``--tag`` and ``python -m concierge.evals report`` (eval harness).

No network (INV-001): every run here is the stub backend with a scripted model.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import types
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from concierge.evals import runner
from concierge.evals.records import (
    RunRecord,
    ScenarioOutcome,
    build_run_record,
    read_run_record,
    write_run_record,
)
from concierge.evals.report import format_sequence, render_html, report_main
from concierge.evals.run import (
    SCENARIOS_DIR,
    NoScenariosSelectedError,
    RunResult,
    main,
    run_scenarios,
)
from concierge.evals.scenario import load_scenario_dir
from concierge.evals.trace import (
    GateInterruptTrace,
    RunTrace,
    ToolCallTrace,
    TurnKind,
    TurnTrace,
)
from concierge.evals.transcript import repetition_transcript, result_gist

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "eval_records"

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
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else?")


def _factory(*responses: AIMessage) -> Any:
    return lambda tier, tools: ScriptedModel(list(responses))


def _books(reply: str = "You're booked.") -> Any:
    return _factory(AIMessage(content="", tool_calls=[HOLD_CALL]), AIMessage(content=reply))


def _fixed_record(result: RunResult) -> RunRecord:
    return build_run_record(
        result,
        run_id="snapshot0001",
        started_at=datetime(2026, 12, 1, tzinfo=UTC),
        git_commit="abc123",
        model_ids={"fast": "m-fast", "deep": "m-deep"},
        tags=["eval-harness"],
        flags={"memory": False},
    )


@pytest.fixture
def ticking_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each turn reads the clock twice; a fixed tick makes every turn last 0.25 s."""
    ticks = itertools.count()
    monkeypatch.setattr(runner, "time", types.SimpleNamespace(monotonic=lambda: next(ticks) * 0.25))


async def _traced_happy_booking(factory: Any) -> ScenarioOutcome:
    result = await run_scenarios(
        repetitions=1, scenario_name="happy_booking", model_factory=factory, record_trace=True
    )
    return _fixed_record(result).scenario_outcomes[0]


# --- trace off: the record is what it always was ------------------------------------------------


async def test_an_untraced_record_is_byte_identical_to_one_written_before_tracing(
    tmp_path: Path, ticking_clock: None
) -> None:
    # The fixture was written by the harness as it stood before --trace existed, from this run.
    result = await run_scenarios(
        repetitions=2, scenario_name="happy_booking", model_factory=_books()
    )
    path = write_run_record(_fixed_record(result), directory=tmp_path)
    expected = (FIXTURE / "untraced_happy_booking.json").read_bytes()
    assert path.read_bytes() == expected
    assert b'"traces"' not in path.read_bytes()


# --- trace on: each turn is recorded ------------------------------------------------------------


async def test_a_traced_run_records_each_turn_and_round_trips(tmp_path: Path) -> None:
    result = await run_scenarios(
        repetitions=2, scenario_name="happy_booking", model_factory=_books(), record_trace=True
    )
    path = write_run_record(_fixed_record(result), directory=tmp_path)
    traces = read_run_record(path).scenario_outcomes[0].traces
    assert traces is not None
    assert traces["expected_tool_sequences"] == [["hold_create_booking"]]
    assert [r["repetition"] for r in traces["repetitions"]] == [0, 1]

    rep = traces["repetitions"][0]
    assert rep["passed"] is True and rep["failures"] == [] and rep["diverged_at_turn"] is None
    assert rep["tool_sequence"] == ["hold_create_booking"]
    first, second = rep["turns"]

    assert first["turn"] == 1 and first["kind"] == "message"
    assert first["caller"].startswith("Book a men's haircut with Marcus")
    assert first["passes"][0]["pass"] == 1
    call = first["passes"][0]["tool_calls"][0]
    assert call["name"] == "hold_create_booking"
    assert call["args"]["business_id"] == "biz_salon_1"
    assert [e["event"] for e in first["gate"]] == ["hold_proposed", "confirm_interrupt"]
    assert "Marcus" in first["gate"][1]["detail"]
    assert first["reply"] == ""
    assert first["model_calls"] == 1
    assert first["prompt_tokens"] is None  # the scripted model reports no usage: never estimated
    assert isinstance(first["seconds"], float)
    assert first["failed_assertions"] == []

    assert second["kind"] == "resume" and second["caller"] == '{"confirmed": true}'
    assert [e["event"] for e in second["gate"]] == ["commit"]
    assert second["gate"][0]["detail"].startswith("create SQ_")
    assert second["reply"] == "You're booked."


async def test_a_failed_assertion_is_marked_on_the_turn_it_failed_at() -> None:
    outcome = await _traced_happy_booking(_books(reply="All sorted for Monday."))
    assert outcome.traces is not None
    rep = outcome.traces["repetitions"][0]
    assert rep["passed"] is False
    turn_two = rep["turns"][1]
    assert [f["assertion"] for f in turn_two["failed_assertions"]] == ["ReplyContainsAnyAssertion"]
    assert rep["turns"][0]["failed_assertions"] == []


async def test_a_diverged_script_records_the_turns_before_it() -> None:
    outcome = await _traced_happy_booking(_factory(AIMessage(content="Which barber?")))
    assert outcome.traces is not None
    rep = outcome.traces["repetitions"][0]
    assert rep["diverged_at_turn"] == 2
    assert [f["assertion"] for f in rep["failures"]] == ["ScriptDivergenceAssertion"]
    assert [t["turn"] for t in rep["turns"]] == [1]
    assert rep["turns"][0]["reply"] == "Which barber?"


async def test_a_refused_and_a_released_hold_are_gate_events() -> None:
    trace = RunTrace(
        scenario_name="s",
        turns=[
            TurnTrace(
                turn_index=1,
                kind=TurnKind.MESSAGE,
                caller_input="book it",
                agent_passes=2,
                tool_calls=[
                    ToolCallTrace("hold_cancel_booking", {}, "c1", "Nothing was proposed: no.", 1),
                    ToolCallTrace("hold_create_booking", {}, "c2", "", 2),
                ],
                interrupt_raised=GateInterruptTrace("hold_1", "create", "Shall I?", "t"),
            ),
            TurnTrace(
                turn_index=2,
                kind=TurnKind.RESUME,
                caller_input="no",
                resolved_interrupt=True,
                held_call_answers=["The caller declined; nothing was booked."],
            ),
            TurnTrace(turn_index=3, kind=TurnKind.RESUME, caller_input="hmm"),
        ],
    )
    rep = repetition_transcript(trace, [], repetition_index=0, passed=True, handles={})
    gates = [[e["event"] for e in t["gate"]] for t in rep["turns"]]
    assert gates == [
        ["hold_refused", "hold_proposed", "confirm_interrupt"],
        ["released"],
        ["unclear"],
    ]
    assert "Nothing was proposed" in rep["turns"][0]["gate"][0]["detail"]
    assert "declined" in rep["turns"][1]["gate"][0]["detail"]
    assert [p["pass"] for p in rep["turns"][0]["passes"]] == [1, 2]


def test_handles_in_arguments_and_results_read_as_the_stub_identifier() -> None:
    handle = "h_0123456789abcdef01234567"
    trace = RunTrace(
        scenario_name="s",
        turns=[
            TurnTrace(
                turn_index=1,
                kind=TurnKind.MESSAGE,
                caller_input="x",
                agent_passes=1,
                tool_calls=[
                    ToolCallTrace(
                        "get_availability",
                        {"business_id": handle},
                        "c1",
                        json.dumps([{"business_id": handle, "name": "Sharp"}]),
                        1,
                    )
                ],
            )
        ],
    )
    rep = repetition_transcript(
        trace, [], repetition_index=0, passed=True, handles={handle: "biz_salon_1"}
    )
    call = rep["turns"][0]["passes"][0]["tool_calls"][0]
    assert call["args"] == {"business_id": "biz_salon_1"}
    assert handle not in json.dumps(rep)


def test_result_gist_counts_lists_and_shortens_prose() -> None:
    providers = [{"name": f"Shop {i}", "business_id": "b"} for i in range(5)]
    assert result_gist(json.dumps(providers)) == "5 result(s): Shop 0; Shop 1; Shop 2; …"
    assert result_gist("[]") == "0 result(s)"
    long = "word " * 100
    gist = result_gist(long)
    assert len(gist) <= 200 and gist.endswith("…")
    assert result_gist("Nothing was proposed: that time clashes.") == (
        "Nothing was proposed: that time clashes."
    )


# --- --trace on the CLI --------------------------------------------------------------------------


def test_main_with_trace_writes_traces_into_the_record(tmp_path: Path) -> None:
    code = main(
        ["-k", "1", "--scenario", "happy_booking", "--trace"],
        model_factory=_books(),
        record_dir=tmp_path,
    )
    assert code == 0
    (path,) = tmp_path.glob("*.json")
    outcome = json.loads(path.read_text())["scenario_outcomes"][0]
    assert outcome["traces"]["repetitions"][0]["turns"][0]["passes"]


def test_main_without_trace_writes_no_traces(tmp_path: Path) -> None:
    main(["-k", "1", "--scenario", "happy_booking"], model_factory=_books(), record_dir=tmp_path)
    (path,) = tmp_path.glob("*.json")
    assert "traces" not in json.loads(path.read_text())["scenario_outcomes"][0]


def test_trace_is_refused_against_a_real_backend(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        ["-k", "1", "--trace", "--backend", "real"],
        model_factory=_books(),
        record_dir=tmp_path,
        environ={},
    )
    assert code == 2
    assert "--trace" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


# --- --tag ---------------------------------------------------------------------------------------

BOOKING = {
    "ambiguous_confirmation_hold_survives",
    "ask_first_any_haircut_real_openings",
    "ask_first_haircut_tomorrow",
    "book_again_from_history",
    "clash_surfaced_before_hold",
    "conflict_blocks_hold_offers_fixes",
    "dev_call_a_haircut_tomorrow_near_me",
    "dev_call_b_haircut_near_my_location_friday",
    "dev_call_d_no_wait",
    "dev_call_d_yeah_actually_make_it_sunday",
    "dev_call_d_yes_but_not_at_that_price",
    "discovery_shortlist_before_drilldown",
    "empty_days_are_not_closed_days",
    "gate_side_question_invents_no_open_days",
    "happy_booking",
    "infeasible_time_offers_alternative",
    "named_provider_skips_shortlist",
    "returning_caller_names_no_place",
    "returning_caller_no_consent",
    "returning_caller_same_as_usual",
    "returning_caller_vague_request",
    "slot_taken_at_commit_offers_nearest",
}
GROUPS = {
    "booking",
    "cancel",
    "reschedule",
    "waitlist",
    "calendar",
    "search",
    "pricing",
    "preferences",
}


def test_every_golden_scenario_is_in_a_group_and_booking_is_the_booking_set() -> None:
    definitions = load_scenario_dir(SCENARIOS_DIR)
    ungrouped = [d.name for d in definitions if not GROUPS & set(d.tags)]
    assert ungrouped == []
    assert {d.name for d in definitions if "booking" in d.tags} == BOOKING


async def test_tag_selects_only_the_scenarios_carrying_it() -> None:
    result = await run_scenarios(
        repetitions=1, tags=["waitlist", "reschedule"], model_factory=_books()
    )
    assert {s.scenario_name for s in result.scenario_results} == {
        "waitlist_join_with_confirm_gate",
        "reschedule_with_confirm_gate",
        "reschedule_into_own_overlapping_slot",
        "dev_call_c_move_to_next_day_same_time",
    }


async def test_a_tag_nothing_carries_is_refused() -> None:
    with pytest.raises(NoScenariosSelectedError, match="no-such-tag"):
        await run_scenarios(repetitions=1, tags=["no-such-tag"], model_factory=_books())


def test_tag_and_scenario_together_are_refused() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["-k", "1", "--tag", "booking", "--scenario", "happy_booking"])
    assert exc.value.code == 2


def test_tag_on_the_cli_runs_the_group(tmp_path: Path) -> None:
    main(["-k", "1", "--tag", "waitlist"], model_factory=_books(), record_dir=tmp_path)
    (path,) = tmp_path.glob("*.json")
    assert json.loads(path.read_text())["scenario_names"] == ["waitlist_join_with_confirm_gate"]


# --- report --------------------------------------------------------------------------------------


async def test_report_renders_one_traced_record() -> None:
    result = await run_scenarios(
        repetitions=2, scenario_name="happy_booking", model_factory=_books(), record_trace=True
    )
    page = render_html([_fixed_record(result)])
    assert page.startswith("<!DOCTYPE html>")
    assert "happy_booking" in page
    assert "2/2" in page
    assert "hold_create_booking" in page and "confirm_interrupt" in page
    assert "Expected tool order" in page and "Most common actual order" in page
    assert "Turn 2 · resume" in page and "You&#x27;re booked." in page
    assert "<details" in page
    # Self-contained: no script, no external asset.
    assert "<script" not in page
    assert "src=" not in page and 'href="http' not in page


async def test_report_shows_two_records_side_by_side_and_highlights_failure() -> None:
    passing = await run_scenarios(
        repetitions=1, scenario_name="happy_booking", model_factory=_books(), record_trace=True
    )
    failing = await run_scenarios(
        repetitions=1,
        scenario_name="happy_booking",
        model_factory=_books(reply="All sorted."),
        record_trace=True,
    )
    page = render_html([_fixed_record(passing), _fixed_record(failing)])
    assert "baseline" in page and "candidate" in page
    assert "--cols: 2" in page
    assert '<div class="turn failed">' in page
    assert "ReplyContainsAnyAssertion" in page
    assert '<details class="failed" open>' in page


def test_report_escapes_html_in_replies_and_callers() -> None:
    record = _fixed_record(RunResult(repetitions=1, scenario_results=[]))
    turn = {
        "turn": 1,
        "kind": "message",
        "caller": "<img src=x onerror=alert(1)>",
        "passes": [],
        "gate": [],
        "reply": "<script>alert('hi')</script>",
        "model_calls": 1,
        "prompt_tokens": None,
        "seconds": 0.1,
        "failed_assertions": [],
    }
    outcome = ScenarioOutcome(
        scenario_name="x<y",
        passed=True,
        passing_count=1,
        repetitions=1,
        traces={
            "expected_tool_sequences": [],
            "repetitions": [
                {
                    "repetition": 0,
                    "passed": True,
                    "diverged_at_turn": None,
                    "tool_sequence": [],
                    "failures": [],
                    "turns": [turn],
                }
            ],
        },
    )
    page = render_html([dataclasses.replace(record, scenario_outcomes=[outcome])])
    assert "<script>" not in page and "&lt;script&gt;" in page
    assert "<img" not in page and "&lt;img src=x" in page
    assert "x&lt;y" in page


def test_report_of_an_untraced_record_says_so() -> None:
    record = read_run_record(FIXTURE / "untraced_happy_booking.json")
    page = render_html([record])
    assert "2/2" in page
    assert "No trace recorded" in page and "(not traced)" in page


def test_report_command_writes_the_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out" / "report.html"
    record = FIXTURE / "untraced_happy_booking.json"
    assert main(["report", str(record), str(record), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    assert str(out) in capsys.readouterr().out


def test_report_command_refuses_a_missing_record(tmp_path: Path) -> None:
    assert report_main([str(tmp_path / "nope.json"), "--out", str(tmp_path / "r.html")]) == 2
    assert not (tmp_path / "r.html").exists()


def test_format_sequence_shows_groups_and_empty_orders() -> None:
    assert format_sequence(["a", ["b", "c"], "d"]) == "a → {b | c} → d"
    assert format_sequence([]) == "(no tool calls)"
