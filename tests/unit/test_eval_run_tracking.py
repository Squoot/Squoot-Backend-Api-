"""Run tracking (#54) — TC-015, TC-028, TC-029.

No network, ever (INV-001): every test drives ``concierge.evals`` with a deterministic scripted
``model_factory``, and Langfuse is exercised only via the keys-unset (untraced) path — never a live
call. ``main()`` calls the real ``configure_tracing()``, which reads real settings; in this repo's
test/CI environment no ``LANGFUSE_*`` keys are set, so it deterministically returns ``False`` and
every downstream observability call it gates is a documented no-op (``observability/__init__.py``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from concierge.evals.assertions import ConciseReplyAssertion, is_subjective
from concierge.evals.records import (
    RunRecord,
    ScenarioOutcome,
    build_run_record,
    compare,
    format_comparison,
    list_run_records,
    read_run_record,
    write_run_record,
)
from concierge.evals.run import main, run_scenarios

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
    """Replays a fixed list of AI messages for one graph invocation lifetime, then a filler reply.

    Matches the convention in ``test_eval_run_command.py``.
    """

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else I can help with?")


def _scripted_factory(responses: list[AIMessage]) -> Any:
    return lambda tier, tools: ScriptedModel(list(responses))


def _books_with_reply_factory(reply: str) -> Any:
    return _scripted_factory(
        [
            AIMessage(content="", tool_calls=[HOLD_CALL]),
            AIMessage(content=reply),
        ]
    )


_always_books_factory = _books_with_reply_factory("You're booked. Anything else?")
_never_books_factory = _scripted_factory([AIMessage(content="Sure, let me think about that.")])


# ---------------------------------------------------------------------------------------------
# TC-015 — subjective-only failure leaves the run passing (exit code 0), but visible in output.
# ---------------------------------------------------------------------------------------------


def _happy_booking_scenario_with_subjective_assertion(tmp_path: Path, *, max_words: int) -> Path:
    """A copy of the happy_booking scenario with one extra subjective (concise_reply) assertion
    appended, written to an isolated scenario directory so the committed golden set (#52) is never
    touched by this test (the issue explicitly forbids changing the eight committed scenarios'
    structural verdicts).
    """
    original = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "concierge"
        / "evals"
        / "scenarios"
        / "happy_booking.json"
    )
    data = json.loads(original.read_text(encoding="utf-8"))
    data["assertions"].append({"kind": "concise_reply", "turn": 2, "max_words": max_words})
    scenario_dir = tmp_path / "scenarios"
    scenario_dir.mkdir()
    (scenario_dir / "happy_booking.json").write_text(json.dumps(data), encoding="utf-8")
    return scenario_dir


async def test_subjective_only_failure_does_not_fail_the_scenario_or_run() -> None:
    """A ConciseReplyAssertion that fails, with every structural assertion passing, must not flip
    ``passed`` anywhere in the result tree (FR-015/SC-007).
    """
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        scenario_dir = _happy_booking_scenario_with_subjective_assertion(tmp_path, max_words=1)
        result = await run_scenarios(
            repetitions=1,
            scenario_name="happy_booking",
            scenario_dir=scenario_dir,
            model_factory=_always_books_factory,
        )

    scenario = result.scenario_results[0]
    rep = scenario.repetition_results[0]

    # The subjective assertion failed (reply is well over 1 word)...
    assert rep.subjective_assertion_results, "expected a subjective-tier result to be recorded"
    assert any(not a.passed for a in rep.subjective_assertion_results)
    assert all(is_subjective(a.assertion) for a in rep.subjective_assertion_results)

    # ...but every structural assertion result is untouched by it, and every passed flag is True.
    assert all(a.passed for a in rep.assertion_results), (
        "a subjective failure leaked into the structural assertion_results list"
    )
    assert rep.passed is True
    assert scenario.passed is True
    assert scenario.subjective_failed is True
    assert result.passed is True


def test_subjective_only_failure_exits_zero_and_is_visible_in_report(tmp_path: Path) -> None:
    """TC-015 exactly: actual process exit code is 0, and the subjective failure text is in the
    printed report — not just in the in-memory result.
    """
    scenario_dir = _happy_booking_scenario_with_subjective_assertion(tmp_path, max_words=1)

    exit_code = main(
        ["--repetitions", "1", "--scenario", "happy_booking"],
        model_factory=_always_books_factory,
        scenario_dir=scenario_dir,
        record_dir=tmp_path / "records",
    )

    assert exit_code == 0, "a subjective-only failure must not fail the run (FR-015/SC-007)"


def test_subjective_only_failure_is_visible_in_report_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scenario_dir = _happy_booking_scenario_with_subjective_assertion(tmp_path, max_words=1)

    exit_code = main(
        ["--repetitions", "1", "--scenario", "happy_booking"],
        model_factory=_always_books_factory,
        scenario_dir=scenario_dir,
        record_dir=tmp_path / "records",
    )
    assert exit_code == 0

    captured = capsys.readouterr()
    assert "PASSED" in captured.out
    assert "SUBJECTIVE" in captured.out
    assert "ConciseReplyAssertion" in captured.out


def test_a_passing_concise_reply_assertion_reports_no_subjective_failure() -> None:
    """Sanity: the concise_reply predicate itself is a real threshold check, not a stub that
    always fails — a short reply passes it.
    """
    from concierge.evals.assertions import evaluate
    from concierge.evals.trace import RunTrace, TurnKind, TurnTrace

    trace = RunTrace(scenario_name="s")
    trace.turns.append(
        TurnTrace(turn_index=1, kind=TurnKind.MESSAGE, caller_input="hi", assistant_reply="Booked.")
    )
    result = evaluate(ConciseReplyAssertion(turn=1, max_words=5), trace)
    assert result.passed is True


# ---------------------------------------------------------------------------------------------
# TC-028 — a completed run's record identifies what ran, k, and per-scenario outcome.
# ---------------------------------------------------------------------------------------------


async def test_run_record_identifies_what_ran_k_and_per_scenario_outcome(tmp_path: Path) -> None:
    result = await run_scenarios(
        repetitions=3,
        scenario_name="happy_booking",
        model_factory=_always_books_factory,
        run_id="test-run-a",
    )
    record = build_run_record(result, run_id="test-run-a", git_commit=None)
    path = write_run_record(record, directory=tmp_path)

    assert path.is_file()
    read_back = read_run_record(path)

    assert read_back.run_id == "test-run-a"
    assert read_back.repetitions == 3
    assert read_back.scenario_names == ["happy_booking"]
    assert len(read_back.scenario_outcomes) == 1
    outcome = read_back.scenario_outcomes[0]
    assert outcome.scenario_name == "happy_booking"
    assert outcome.passed is True
    assert outcome.passing_count == 3
    assert outcome.repetitions == 3
    assert read_back.passed is True
    # started_at / git_commit are present fields, even when the commit lookup was bypassed.
    assert read_back.started_at
    assert read_back.git_commit is None


async def test_run_record_shows_failed_outcome_with_m_of_k(tmp_path: Path) -> None:
    result = await run_scenarios(
        repetitions=2, scenario_name="happy_booking", model_factory=_never_books_factory
    )
    record = build_run_record(result, git_commit=None)
    path = write_run_record(record, directory=tmp_path)
    read_back = read_run_record(path)

    outcome = read_back.scenario_outcomes[0]
    assert outcome.passed is False
    assert outcome.passing_count == 0
    assert outcome.repetitions == 2
    assert read_back.passed is False


def test_run_record_is_readable_json_on_disk(tmp_path: Path) -> None:
    record = RunRecord(
        run_id="abc123",
        started_at="2026-08-24T10:00:00+00:00",
        repetitions=2,
        scenario_names=["happy_booking"],
        scenario_outcomes=[
            ScenarioOutcome(
                scenario_name="happy_booking", passed=True, passing_count=2, repetitions=2
            )
        ],
        passed=True,
        git_commit="deadbeef",
        traced=False,
        tags=["eval-harness"],
    )
    path = write_run_record(record, directory=tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["run_id"] == "abc123"
    assert raw["repetitions"] == 2
    assert raw["scenario_outcomes"][0]["scenario_name"] == "happy_booking"
    assert raw["traced"] is False


def test_list_run_records_returns_empty_for_a_directory_that_does_not_exist_yet(
    tmp_path: Path,
) -> None:
    assert list_run_records(tmp_path / "does-not-exist") == []


def test_list_run_records_sorts_chronologically(tmp_path: Path) -> None:
    early = RunRecord(
        run_id="r1",
        started_at="2026-08-01T00:00:00+00:00",
        repetitions=1,
        scenario_names=["happy_booking"],
        scenario_outcomes=[],
        passed=True,
    )
    late = RunRecord(
        run_id="r2",
        started_at="2026-08-02T00:00:00+00:00",
        repetitions=1,
        scenario_names=["happy_booking"],
        scenario_outcomes=[],
        passed=True,
    )
    write_run_record(late, directory=tmp_path)
    write_run_record(early, directory=tmp_path)

    records = [read_run_record(p) for p in list_run_records(tmp_path)]
    assert [r.run_id for r in records] == ["r1", "r2"]


# ---------------------------------------------------------------------------------------------
# TC-029 — two runs compared from their records alone, no re-run of either.
# ---------------------------------------------------------------------------------------------


async def test_two_runs_across_a_prompt_change_are_comparable_from_records_alone(
    tmp_path: Path,
) -> None:
    """Simulates "before" (never books — as if a confirm-before-acting instruction regressed) and
    "after" (books successfully) runs of the SAME scenario, writes both records, then reads the
    difference back purely from the two files — never touching ``run_scenarios`` again once the
    records exist.
    """
    before_result = await run_scenarios(
        repetitions=2, scenario_name="happy_booking", model_factory=_never_books_factory
    )
    after_result = await run_scenarios(
        repetitions=2, scenario_name="happy_booking", model_factory=_always_books_factory
    )
    before_record = build_run_record(
        before_result, run_id="before", started_at=None, git_commit="commit-a"
    )
    after_record = build_run_record(
        after_result, run_id="after", started_at=None, git_commit="commit-b"
    )
    before_path = write_run_record(before_record, directory=tmp_path)
    after_path = write_run_record(after_record, directory=tmp_path)

    # From here on, ONLY the two files on disk are read — no run_scenarios call.
    read_before = read_run_record(before_path)
    read_after = read_run_record(after_path)

    comparison = compare(read_before, read_after)

    assert len(comparison.changed_scenarios) == 1
    delta = comparison.changed_scenarios[0]
    assert delta.scenario_name == "happy_booking"
    assert delta.verdict_changed is True
    assert delta.before is not None and delta.before.passed is False
    assert delta.after is not None and delta.after.passed is True
    assert delta.before.passing_count == 0
    assert delta.after.passing_count == 2

    report = format_comparison(comparison)
    assert "happy_booking" in report
    assert "CHANGED" in report
    assert "before" in read_before.run_id or read_before.run_id == "before"


def test_compare_reports_no_change_when_records_are_identical(tmp_path: Path) -> None:
    outcome = ScenarioOutcome(
        scenario_name="happy_booking", passed=True, passing_count=2, repetitions=2
    )
    a = RunRecord(
        run_id="a",
        started_at="2026-08-01T00:00:00+00:00",
        repetitions=2,
        scenario_names=["happy_booking"],
        scenario_outcomes=[outcome],
        passed=True,
    )
    b = RunRecord(
        run_id="b",
        started_at="2026-08-02T00:00:00+00:00",
        repetitions=2,
        scenario_names=["happy_booking"],
        scenario_outcomes=[outcome],
        passed=True,
    )
    comparison = compare(a, b)
    assert comparison.changed_scenarios == []
    report = format_comparison(comparison)
    assert "No scenario changed" in report


def test_compare_detects_a_scenario_present_in_only_one_run(tmp_path: Path) -> None:
    a = RunRecord(
        run_id="a",
        started_at="2026-08-01T00:00:00+00:00",
        repetitions=1,
        scenario_names=["happy_booking"],
        scenario_outcomes=[
            ScenarioOutcome(
                scenario_name="happy_booking", passed=True, passing_count=1, repetitions=1
            )
        ],
        passed=True,
    )
    b = RunRecord(
        run_id="b",
        started_at="2026-08-02T00:00:00+00:00",
        repetitions=1,
        scenario_names=["happy_booking", "cancel_with_confirm_gate"],
        scenario_outcomes=[
            ScenarioOutcome(
                scenario_name="happy_booking", passed=True, passing_count=1, repetitions=1
            ),
            ScenarioOutcome(
                scenario_name="cancel_with_confirm_gate",
                passed=True,
                passing_count=1,
                repetitions=1,
            ),
        ],
        passed=True,
    )
    comparison = compare(a, b)
    changed_names = {d.scenario_name for d in comparison.changed_scenarios}
    assert "cancel_with_confirm_gate" in changed_names
    new_delta = next(
        d for d in comparison.changed_scenarios if d.scenario_name == "cancel_with_confirm_gate"
    )
    assert new_delta.before is None
    assert new_delta.after is not None


# ---------------------------------------------------------------------------------------------
# Langfuse grouping seam — untraced-by-default path (keys unset in test/CI), still locally
# recorded (untraced, not untracked).
# ---------------------------------------------------------------------------------------------


def test_main_writes_a_run_record_even_when_langfuse_keys_are_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default dev/CI path: no LANGFUSE_* keys set anywhere. The run must still be written to
    disk — untraced, not untracked.
    """
    for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "CONCIERGE_LANGFUSE_PUBLIC_KEY"):
        monkeypatch.delenv(key, raising=False)
    from concierge.config import get_settings

    get_settings.cache_clear()

    record_dir = tmp_path / "records"
    exit_code = main(
        ["--repetitions", "1", "--scenario", "happy_booking"],
        model_factory=_always_books_factory,
        record_dir=record_dir,
    )
    assert exit_code == 0

    records = list_run_records(record_dir)
    assert len(records) == 1
    record = read_run_record(records[0])
    assert record.traced is False, "no Langfuse keys set — the run must be recorded as untraced"
    assert record.passed is True
    assert record.scenario_names == ["happy_booking"]

    get_settings.cache_clear()


def test_run_scenarios_never_touches_the_network_when_run_id_is_set() -> None:
    """Passing a run_id (which flows into trace_metadata/callbacks) must not require Langfuse
    credentials or perform any network call — configure_tracing() is never invoked by
    run_scenarios itself, only by main(); callbacks()/trace_metadata() are no-ops when tracing was
    never configured on (module-level client defaults to None), which is exactly this test's
    situation (it drives run_scenarios directly, bypassing main()/configure_tracing() entirely).
    """
    import asyncio

    result = asyncio.run(
        run_scenarios(
            repetitions=1,
            scenario_name="happy_booking",
            model_factory=_always_books_factory,
            run_id="some-run-id",
        )
    )
    assert result.passed is True
