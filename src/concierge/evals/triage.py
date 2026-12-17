"""Audit saved attempts without re-running the concierge or either grader (eval-harness FR-021)."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

type Category = Literal[
    "model_error", "code_and_judge", "code_only", "judge_only", "other_failure", "passed"
]
_CATEGORIES: tuple[Category, ...] = (
    "model_error",
    "code_and_judge",
    "code_only",
    "judge_only",
    "other_failure",
    "passed",
)


@dataclass(frozen=True)
class JudgeFailure:
    """The original judge flag and its quoted evidence."""

    check_id: str
    evidence: str


@dataclass(frozen=True)
class AttemptRow:
    """One saved repetition. Repetitions are zero-based and trace turns are one-based."""

    case_id: str
    repetition: int
    outcome: Literal["PASS", "FAIL", "UNKNOWN"]
    category: Category | None
    failed_code_checks: tuple[str, ...]
    failed_judge_checks: tuple[JudgeFailure, ...]
    first_failing_turn: int | None
    turn_seconds: tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class RecordedAttempt:
    """Join keys and evidence shared by record consumers."""

    case_id: str
    repetition: int
    trace: dict[str, Any]
    grade: dict[str, Any]
    error: dict[str, Any] | None


def _scenario_attempts(outcome: dict[str, Any], repetitions: int) -> Iterator[RecordedAttempt]:
    traces = {
        rep["repetition"]: rep for rep in (outcome.get("traces") or {}).get("repetitions", [])
    }
    errors = {error["repetition"]: error for error in outcome.get("errors") or []}
    grades = {}
    for grade in outcome.get("golden") or []:
        run_id = grade.get("run_id") or ""
        prefix, _, index = run_id.partition("-")
        if prefix == "rep" and index.isdecimal():
            grades[int(index)] = grade
    for index in range(outcome.get("repetitions", repetitions)):
        grade = grades.get(index, {})
        yield RecordedAttempt(
            grade.get("case_id") or outcome["scenario_name"],
            index,
            traces.get(index, {}),
            grade,
            errors.get(index),
        )


def recorded_attempts(record: dict[str, Any]) -> Iterator[RecordedAttempt]:
    """Read traces, grades and errors by stored index, including attempts lacking a trace."""
    for outcome in record.get("scenario_outcomes", []):
        yield from _scenario_attempts(outcome, record.get("repetitions", 0))


def judge_checks(grade: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the separately recorded judge checks, including undecided ones."""
    checks: list[dict[str, Any]] = (grade.get("judge") or {}).get("checks") or []
    return checks


def _failure_category(
    model_error: bool, code: list[dict[str, Any]], judged: list[dict[str, Any]]
) -> Category:
    if model_error:
        return "model_error"
    if code and judged:
        return "code_and_judge"
    if code:
        return "code_only"
    if judged:
        return "judge_only"
    return "other_failure"


def _attempt_row(attempt: RecordedAttempt) -> AttemptRow:
    trace, grade = attempt.trace, attempt.grade
    judged = judge_checks(grade)
    code = grade.get("checks") or []
    # judge.merge appends exactly the nested judge checks, including repeated check IDs.
    if judged and code[-len(judged) :] == judged:
        code = code[: -len(judged)]
    code_fails = [check for check in code if check.get("pass") is False]
    judge_fails = [check for check in judged if check.get("pass") is False]
    assertions = [f for f in trace.get("failures", []) if not f.get("subjective")]
    model_error = attempt.error is not None or any(
        f["assertion"] == "ModelErrorAssertion" for f in assertions
    )
    first = min(
        (
            turn
            for turn in (
                trace.get("diverged_at_turn"),
                (attempt.error or {}).get("turn"),
                *(f.get("turn") for f in [*assertions, *code_fails, *judge_fails]),
            )
            if isinstance(turn, int)
        ),
        default=None,
    )
    outcome: Literal["PASS", "FAIL", "UNKNOWN"] = "UNKNOWN"
    category: Category | None = None
    if (
        model_error
        or trace.get("passed") is False
        or assertions
        or first is not None
        or code_fails
        or judge_fails
    ):
        outcome = "FAIL"
        category = _failure_category(model_error, code_fails, judge_fails)
    elif trace.get("passed") is True:
        outcome, category = "PASS", "passed"
    return AttemptRow(
        attempt.case_id,
        attempt.repetition,
        outcome,
        category,
        tuple(dict.fromkeys(check["id"] for check in code_fails)),
        tuple(JudgeFailure(c["id"], c.get("evidence") or "") for c in judge_fails),
        first,
        tuple(
            (t["turn"], t["seconds"])
            for t in trace.get("turns", [])
            if t.get("seconds") is not None
        ),
    )


def triage(record: dict[str, Any]) -> list[AttemptRow]:
    """Classify saved attempts without guessing identities from a mixed pass count."""
    rows: list[AttemptRow] = []
    for outcome in record.get("scenario_outcomes", []):
        case_rows = [
            _attempt_row(attempt)
            for attempt in _scenario_attempts(outcome, record.get("repetitions", 0))
        ]
        unresolved = sum(row.outcome == "UNKNOWN" for row in case_rows)
        count = outcome.get("passing_count")
        if count is None and outcome.get("passed") is True:
            count = len(case_rows)
        if count is not None and unresolved:
            remaining_passes = count - sum(row.outcome == "PASS" for row in case_rows)
            if remaining_passes == unresolved:
                case_rows = [
                    replace(row, outcome="PASS", category="passed")
                    if row.outcome == "UNKNOWN"
                    else row
                    for row in case_rows
                ]
            elif remaining_passes == 0:
                case_rows = [
                    replace(row, outcome="FAIL", category="other_failure")
                    if row.outcome == "UNKNOWN"
                    else row
                    for row in case_rows
                ]
        if len(case_rows) == 1 and not case_rows[0].turn_seconds:
            seconds = (outcome.get("samples") or {}).get("turn_seconds") or []
            case_rows[0] = replace(case_rows[0], turn_seconds=tuple(enumerate(seconds, start=1)))
        rows.extend(case_rows)
    return rows


AUDIT_COLUMNS = (
    "Case",
    "Rep",
    "Outcome",
    "Category",
    "Failed Code Checks",
    "Failed Judge Checks",
    "Judge Evidence",
    "First Failing Turn",
    "Turn Seconds",
)


def audit_values(row: AttemptRow) -> tuple[str | int | None, ...]:
    """Render the same audit fields for CSV and the labeling workbook."""
    return (
        row.case_id,
        row.repetition,
        row.outcome,
        row.category,
        ", ".join(row.failed_code_checks),
        ", ".join(dict.fromkeys(c.check_id for c in row.failed_judge_checks)),
        "\n".join(f"{c.check_id}: {c.evidence}" for c in row.failed_judge_checks),
        row.first_failing_turn,
        json.dumps(dict(row.turn_seconds)) if row.turn_seconds else "",
    )


def format_summary(rows: list[AttemptRow]) -> str:
    """Count attempts per category and per failing check, by grader."""
    categories = Counter(row.category for row in rows)
    code = Counter(c for row in rows for c in row.failed_code_checks)
    judge = Counter(c for row in rows for c in {f.check_id for f in row.failed_judge_checks})
    lines = [
        f"{'Category':<22} {'Attempts':>8}",
        *(f"{name:<22} {categories[name]:>8}" for name in _CATEGORIES),
    ]
    if categories[None]:
        lines.append(f"{'Unclassified':<22} {categories[None]:>8}")
    lines += [
        f"{'Total':<22} {len(rows):>8}",
        "",
        f"{'Failing check':<22} {'Code':>8} {'Judge':>8}",
        *(f"{c:<22} {code[c]:>8} {judge[c]:>8}" for c in sorted(code.keys() | judge.keys())),
    ]
    return "\n".join(lines)


def triage_main(argv: list[str]) -> int:
    """Print the summary and optionally write the audit rows."""
    parser = argparse.ArgumentParser(prog="python -m concierge.evals triage")
    parser.add_argument("record", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args(argv)
    try:
        rows = triage(json.loads(args.record.read_text(encoding="utf-8")))
        if args.csv:
            with args.csv.open("w", newline="", encoding="utf-8") as output:
                writer = csv.writer(output)
                writer.writerow(AUDIT_COLUMNS)
                writer.writerows(audit_values(row) for row in rows)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(format_summary(rows))
    return 0
