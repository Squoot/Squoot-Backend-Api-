"""Saved eval runs can be diffed offline (eval-harness FR-023/FR-024, TC-030/TC-031)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from concierge.evals.run import main


def _case(
    case_id: str, *attempts: tuple[bool | None, tuple[str, ...], tuple[str, ...]]
) -> dict[str, Any]:
    """Build recorded attempts as (passed, failing code IDs, failing judge IDs)."""
    grades, traces, errors = [], [], []
    for index, (passed, code_fails, judge_fails) in enumerate(attempts):
        judged = [{"id": "Q09", "pass": "Q09" not in judge_fails}]
        grades.append(
            {
                "case_id": case_id,
                "run_id": f"rep-{index}",
                "checks": [
                    {"id": "B03.hold", "pass": "B03" not in code_fails},
                    {"id": "B03.none", "pass": "B03" not in code_fails},
                    *judged,
                ],
                "judge": {"judge_model": "grader", "prompt_sha": "original-sha", "checks": judged},
            }
        )
        traces.append(
            {
                "repetition": index,
                "passed": passed is True,
                "turns": [{"seconds": float(index + 1), "prompt_tokens": 100 * (index + 1)}],
            }
        )
        if passed is None:
            errors.append({"repetition": index, "error": "model timeout"})
    return {
        "scenario_name": case_id,
        "passing_count": sum(passed is True for passed, _, _ in attempts),
        "passed": all(passed is True for passed, _, _ in attempts),
        "repetitions": len(attempts),
        "golden": grades,
        "errors": errors,
        "traces": {"repetitions": traces},
    }


def _record(path: Path, *outcomes: dict[str, Any]) -> Path:
    path.write_text(
        json.dumps(
            {
                "run_id": path.stem,
                "git_commit": f"{path.stem}-commit",
                "model_ids": {"fast": f"{path.stem}-model"},
                "flags": {"memory": path.stem == "candidate"},
                "started_at": "2026-12-14T00:00:00+00:00",
                "repetitions": outcomes[0]["repetitions"],
                "scenario_names": [outcome["scenario_name"] for outcome in outcomes],
                "scenario_outcomes": outcomes,
                "passed": all(outcome["passed"] for outcome in outcomes),
            }
        ),
        encoding="utf-8",
    )
    return path


_PASS = (True, (), ())
_CODE_FAIL = (False, ("B03",), ())
_JUDGE_FAIL = (False, (), ("Q09",))


def test_diff_reports_regressions_before_fixes_with_metadata_and_metrics(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = _record(
        tmp_path / "baseline.json",
        _case("BK-01", _CODE_FAIL, _PASS),
        _case("BK-02", _PASS, _PASS),
        _case("BK-03", _PASS, _CODE_FAIL),
        _case("BK-04", _JUDGE_FAIL, _CODE_FAIL),
    )
    candidate_cases = [
        _case("BK-01", _PASS, _PASS),
        _case("BK-02", _JUDGE_FAIL, _PASS),
        _case("BK-03", _PASS, (None, (), ("Q09",))),
        _case("BK-04", _PASS, _CODE_FAIL),
    ]
    for case in candidate_cases:
        for grade in case["golden"]:
            grade["judge"]["prompt_sha"] = "changed-sha"
        for trace in case["traces"]["repetitions"]:
            trace["turns"][0]["seconds"] += 1
            trace["turns"][0]["prompt_tokens"] += 50
    candidate = _record(tmp_path / "candidate.json", *candidate_cases)
    md, export = tmp_path / "diff.md", tmp_path / "diff.json"
    assert (
        main(["diff", str(baseline), str(candidate), "--md", str(md), "--json", str(export)]) == 0
    )

    rendered = capsys.readouterr().out
    assert md.read_text(encoding="utf-8") == rendered
    assert "| BK-02 | regressed | 2/2 → 1/2 | 0 → 0 | judge Q09 |" in rendered
    assert "| BK-01 | fixed | 1/2 → 2/2 |" in rendered
    assert rendered.index("| BK-02 |") < rendered.index("| BK-01 |")
    assert "| BK-03 | unchanged | 1/1 → 1/1 | 0 → 1 |" in rendered
    assert "| BK-04 | flaky-change | 0/2 → 1/2 |" in rendered
    assert "WARNING" in rendered and "not comparable" in rendered
    assert all(stamp in rendered for stamp in ("original-sha", "changed-sha", "grader"))
    diff = json.loads(export.read_text(encoding="utf-8"))
    assert diff["errors"] == {"before": 0, "after": 1}
    assert diff["baseline"]["git_commit"] == "baseline-commit"
    assert diff["candidate"]["model_ids"] == {"fast": "candidate-model"}
    assert diff["candidate"]["flags"] == {"memory": True}
    assert diff["checks"] == [
        {"grader": "code", "check_id": "B03", "before": 2, "after": 1},
        {"grader": "judge", "check_id": "Q09", "before": 1, "after": 1},
    ]
    assert diff["metrics"]["turn_seconds_p50"] == {"before": 1.5, "after": 2.5, "delta": 1.0}
    assert diff["metrics"]["turn_seconds_p90"] == {"before": 2.0, "after": 3.0, "delta": 1.0}
    assert diff["metrics"]["prompt_tokens_per_turn_median"] == {
        "before": 150.0,
        "after": 200.0,
        "delta": 50.0,
    }


@pytest.mark.parametrize(
    ("candidate_reps", "extra_case", "expected_error"),
    [(2, True, "case sets differ"), (1, False, "repetition counts differ")],
)
def test_diff_requires_matching_coverage_unless_subset_allowed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    candidate_reps: int,
    extra_case: bool,
    expected_error: str,
) -> None:
    baseline = _record(tmp_path / "baseline.json", _case("BK-01", _JUDGE_FAIL, _PASS))
    outcomes = [_case("BK-01", *([_PASS] * candidate_reps))]
    if extra_case:
        outcomes.append(_case("BK-02", *([_PASS] * candidate_reps)))
    candidate = _record(tmp_path / "candidate.json", *outcomes)
    args = ["diff", str(baseline), str(candidate)]
    assert main(args) == 2
    captured = capsys.readouterr()
    assert expected_error in captured.err and "--allow-subset" in captured.err
    assert captured.out == ""
    assert main([*args, "--allow-subset"]) == 0
    rendered = capsys.readouterr().out
    assert f"Subset comparison: shared cases and first {candidate_reps} repetition(s)." in rendered
    assert "| BK-02 |" not in rendered
    assert (
        f"| BK-01 | fixed | {candidate_reps - 1}/{candidate_reps} → {candidate_reps}/{candidate_reps} |"
        in rendered
    )


def test_diff_marks_unavailable_evidence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    untraced = _case("BK-01", _PASS, _JUDGE_FAIL)
    del untraced["traces"], untraced["golden"]
    baseline = _record(tmp_path / "baseline.json", untraced)
    candidate = _record(tmp_path / "candidate.json", _case("BK-01", _PASS))
    assert main(["diff", str(baseline), str(candidate), "--allow-subset"]) == 0
    rendered = capsys.readouterr().out
    assert "| BK-01 | unavailable | n/a → 1/1 | 0 → 0 |" in rendered
    assert "Median prompt tokens per turn — n/a" in rendered


def test_diff_refuses_disjoint_sets_even_with_subset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = _record(tmp_path / "baseline.json", _case("BK-01", _PASS))
    candidate = _record(tmp_path / "candidate.json", _case("BK-02", _PASS))
    assert main(["diff", str(baseline), str(candidate), "--allow-subset"]) == 2
    assert "no shared cases" in capsys.readouterr().err
