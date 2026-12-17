"""Grading a golden-case repetition inside the ordinary eval run (``--golden v3``).

``run.py`` calls :func:`snapshot` on the fresh stub before the first turn and
:func:`grade_repetition` after the last one; nothing here touches the graph or a model. The grade
is the code grader's result for that run (``code.grade``), with the case's rubric attached, and is
stored on the repetition and in the run record. :func:`summarise_grades` is the reference's
aggregation (pass^k per case, rubric pass rates, hard-fail cases).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from concierge.evals.grading import adapter, code, golden
from concierge.evals.trace import RunTrace


def snapshot(backend: Any, caller_id: str) -> dict[str, Any] | None:
    """The stub's state as comparable records, or ``None`` for a backend that keeps none."""
    end_state = getattr(backend, "end_state", None)
    if end_state is None:
        return None
    return adapter.state_snapshot(end_state(), caller_id)


def grade_repetition(
    *,
    golden_ref: tuple[str, str],
    trace: RunTrace,
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    caller_id: str,
    run_id: str,
    history_consent: bool,
    keep_run: bool = False,
) -> dict[str, Any]:
    """The code grade of one repetition of the golden case ``golden_ref`` (set, case id)."""
    golden_set, case_id = golden_ref
    expect = golden.load_expect(golden_set, case_id)
    run = adapter.run_json(
        trace,
        case_id=case_id,
        run_id=run_id,
        caller_id=caller_id,
        before=before,
        after=after,
        history_consent=history_consent,
        fixture_text=golden.load_fixture_text(golden_set),
    )
    result = code.grade(run, expect)
    result["rubric"] = code.RUBRIC_BY_PREFIX.get(case_id.split("-")[0], "Other")
    result["golden_set"] = golden_set
    result["untranslated"] = list(expect.get("_untranslated", []))
    if keep_run:
        result["run"] = run
    return result


def all_passed(grade: Mapping[str, Any]) -> bool:
    """Every decided check passed (a not-measured or UNKNOWN check decides nothing)."""
    return all(c["pass"] for c in grade["checks"] if c["pass"] is not None)


def summarise_grades(grades: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    return code.aggregate(grades)


def format_grades(grades: Sequence[Mapping[str, Any]]) -> list[str]:
    """Plain-text lines for the run report: per case, per rubric, and overall."""
    if not grades:
        return []
    summary = summarise_grades(grades)
    lines = ["", "GOLDEN (code grader; timing checks not measured in text runs):"]
    failing: dict[str, set[str]] = {}
    for g in grades:
        for c in g["checks"]:
            if c["pass"] is False:
                failing.setdefault(g["case_id"], set()).add(f"{c['id']}{'!' if c['hard'] else ''}")
    for case_id, row in sorted(summary["cases"].items()):
        verdict = "PASS" if row["pass_k"] else "FAIL"
        fails = ", ".join(sorted(failing.get(case_id, set())))
        lines.append(
            f"  [{verdict}] {case_id} score {row['score']} over {row['runs']} run(s)"
            + (" HARD FAIL" if row["hard_fail_any"] else "")
            + (f" — failed: {fails}" if fails else "")
        )
    lines.extend(format_judge(grades))
    lines.append("  rubric                         cases  score  pass^k")
    for rubric, row in sorted(summary["rubrics"].items()):
        lines.append(
            f"  {rubric:<30} {row['cases']:>5}  {row['score']:>5}  {row['pass_k_rate']:.3f}"
        )
    overall = summary["overall"]
    lines.append(
        f"  overall: {overall['cases']} case(s), score {overall['score']}, pass^k rate "
        f"{overall['pass_k_rate']:.3f}; hard-fail cases: "
        + (", ".join(overall["hard_fail_cases"]) or "none")
    )
    lines.append("  (! = hard check)")
    return lines


def format_judge(grades: Sequence[Mapping[str, Any]]) -> list[str]:
    """The judge's lines: which model judged (and whether it is the model under test), whether
    its verdicts count, and per case the judged checks that failed or need a person."""
    judged = [g for g in grades if "judge" in g]
    if not judged:
        return []
    from concierge.evals.grading.judge import describe_calibration

    first = judged[0]["judge"]
    lines = [
        f"  judge {first['judge_model']} ({first['judge_provider']}, prompt "
        f"{first['prompt_sha']}); its FAILs count"
        + (" — WARNING: same model as the one under test" if first["same_as_under_test"] else ""),
        f"  judge calibration: {describe_calibration(first['calibration'])}",
    ]
    failed: dict[str, set[str]] = {}
    unknown: dict[str, set[str]] = {}
    for g in judged:
        for c in g["judge"]["checks"]:
            if c["pass"] is False:
                failed.setdefault(g["case_id"], set()).add(f"{c['id']}{'!' if c['hard'] else ''}")
            elif c["pass"] is None and c.get("value") != "NA":
                unknown.setdefault(g["case_id"], set()).add(c["id"])
    for case_id in sorted({g["case_id"] for g in judged}):
        parts = []
        if failed.get(case_id):
            parts.append("judge failed: " + ", ".join(sorted(failed[case_id])))
        if unknown.get(case_id):
            parts.append("needs a person: " + ", ".join(sorted(unknown[case_id])))
        lines.append(f"    {case_id} " + ("; ".join(parts) if parts else "judge: all PASS"))
    return lines
