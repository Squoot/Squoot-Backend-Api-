"""Re-grade a golden run record with today's code grader and answer keys, without a model.

    uv run python -m concierge.evals golden regrade <record.json> [--set v3]

A ``--golden`` record keeps every repetition's adapted run (``golden[i].run``, the input the code
grader reads). This re-runs ``code.grade`` over each stored run with the answer key committed now,
so a grader or answer-key change can be measured on real runs that already happened, with no
model call and no network. A judged check stored on a run is carried over unchanged, unless
today's rules no longer ask it of that run (``judge.applies_to_run``: G02 on a run that held no
booking change, G-D27; a Must-never item the code grader now owns, G-D36): the judge is not asked
again.

Two pass counts are reported, before and after:

- **golden pass^k**: the case passed every decided code (and stored judge) check on every run, as
  ``code.aggregate`` scores it;
- **scenarios passed**: what the record itself counts. A repetition passes only if its scenario
  assertions passed (``traces.repetitions[i].failures``, non-subjective, unchanged by a regrade)
  and its golden grade passed.

Pure apart from :func:`regrade_main`, which reads the record and prints.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from concierge.evals.grading import code, golden, judge

ExpectFor = Callable[[str], Mapping[str, Any]]


class RegradeError(ValueError):
    """The record holds nothing a regrade can read."""


def _passed(grade: Mapping[str, Any]) -> bool:
    return all(c["pass"] for c in grade["checks"] if c["pass"] is not None)


def _failed(grade: Mapping[str, Any]) -> list[str]:
    return sorted(
        {f"{c['id']}{'!' if c.get('hard') else ''}" for c in grade["checks"] if c["pass"] is False}
    )


def _with_judge(new: dict[str, Any], stored: Mapping[str, Any]) -> dict[str, Any]:
    """The stored judge verdicts folded into a fresh code grade, scored as ``judge.merge`` does."""
    judged = stored.get("judge")
    if not judged:
        return new
    run = stored.get("run") or {}
    kept = [
        c
        for c in judged["checks"]
        if judge.applies_to_run(
            str(c["id"]), str(c.get("source", "")), run, str(c.get("question", ""))
        )
    ]
    judged = {**judged, "checks": kept}
    new["judge"] = judged
    new["checks"] = [*new["checks"], *kept]
    decided = [c for c in new["checks"] if c["pass"] is not None]
    new["hard_fail"] = any(not c["pass"] and c["hard"] for c in decided)
    new["score"] = (
        0
        if new["hard_fail"]
        else round(100 * sum(1 for c in decided if c["pass"]) / max(len(decided), 1))
    )
    return new


def _asserted(outcome: Mapping[str, Any], index: int) -> bool:
    """Whether repetition ``index`` passed its scenario assertions (the subjective tier never
    counts). A record with no traces counts them as passed."""
    reps = (outcome.get("traces") or {}).get("repetitions") or []
    rep = next((r for r in reps if r.get("repetition") == index), None)
    if rep is None and index < len(reps):
        rep = reps[index]
    if rep is None:
        return True
    return not [f for f in rep.get("failures", []) if not f.get("subjective")]


def _summary(grades: list[dict[str, Any]], scenario_passes: dict[str, bool]) -> dict[str, Any]:
    overall = code.aggregate(grades)["overall"] if grades else {"score": 0}
    cases = code.aggregate(grades)["cases"] if grades else {}
    return {
        "pass_k_cases": sum(1 for row in cases.values() if row["pass_k"]),
        "score": overall["score"],
        "scenarios_passed": sum(scenario_passes.values()),
    }


def regrade_record(
    record: Mapping[str, Any], *, expect_for: ExpectFor | None = None, golden_set: str = "v3"
) -> dict[str, Any]:
    """Before and after for every golden case in ``record``. ``expect_for`` maps a case id to its
    answer key (the committed ``expect/<CASE-ID>.json`` of each run's golden set by default)."""
    before: list[dict[str, Any]] = []
    after: list[dict[str, Any]] = []
    scenario_before: dict[str, bool] = {}
    scenario_after: dict[str, bool] = {}
    per_case: dict[str, dict[str, Any]] = {}
    for outcome in record.get("scenario_outcomes", []):
        grades = outcome.get("golden") or []
        if not grades:
            continue
        case_id = grades[0]["case_id"]
        old_reps: list[bool] = []
        new_reps: list[bool] = []
        old_fails: set[str] = set()
        new_fails: set[str] = set()
        for index, stored in enumerate(grades):
            run = stored.get("run")
            if run is None:
                raise RegradeError(
                    f"{case_id}: the record keeps no run to re-grade (record it with --golden)"
                )
            if expect_for is not None:
                expect = expect_for(stored["case_id"])
            else:
                expect = golden.load_expect(stored.get("golden_set", golden_set), stored["case_id"])
            fresh = _with_judge(code.grade(run, expect), stored)
            fresh["rubric"] = stored.get("rubric")
            before.append(dict(stored))
            after.append(fresh)
            asserted = _asserted(outcome, index)
            old_reps.append(asserted and _passed(stored))
            new_reps.append(asserted and _passed(fresh))
            old_fails |= set(_failed(stored))
            new_fails |= set(_failed(fresh))
        scenario_before[case_id] = all(old_reps)
        scenario_after[case_id] = all(new_reps)
        per_case[case_id] = {
            "failed_before": sorted(old_fails),
            "failed_after": sorted(new_fails),
        }
    if not before:
        raise RegradeError("the record has no golden grades (run it with --golden)")
    cases_before = code.aggregate(before)["cases"]
    cases_after = code.aggregate(after)["cases"]
    for case_id, row in per_case.items():
        row["score_before"] = cases_before[case_id]["score"]
        row["score_after"] = cases_after[case_id]["score"]
        row["pass_k_before"] = cases_before[case_id]["pass_k"]
        row["pass_k_after"] = cases_after[case_id]["pass_k"]

    def verdict(ok: bool) -> str:
        return "PASS" if ok else "FAIL"

    flips = [
        {"case_id": c, "before": verdict(r["pass_k_before"]), "after": verdict(r["pass_k_after"])}
        for c, r in sorted(per_case.items())
        if r["pass_k_before"] != r["pass_k_after"]
    ]
    scenario_flips = [
        {"case_id": c, "before": verdict(scenario_before[c]), "after": verdict(scenario_after[c])}
        for c in sorted(per_case)
        if scenario_before[c] != scenario_after[c]
    ]
    return {
        "run_id": record.get("run_id"),
        "repetitions": record.get("repetitions"),
        "cases": len(per_case),
        "before": _summary(before, scenario_before),
        "after": _summary(after, scenario_after),
        "flips": flips,
        "scenario_flips": scenario_flips,
        "per_case": per_case,
    }


def format_regrade(result: Mapping[str, Any]) -> list[str]:
    b, a = result["before"], result["after"]
    k = result.get("repetitions")
    lines = [
        f"regrade of run {result.get('run_id')}: {result['cases']} golden case(s), k={k}",
        f"  golden pass^k: {b['pass_k_cases']} -> {a['pass_k_cases']}; "
        f"score {b['score']} -> {a['score']}",
        f"  scenarios passed (assertions and golden): {b['scenarios_passed']} -> "
        f"{a['scenarios_passed']}",
    ]
    for flip in result["flips"]:
        lines.append(f"  {flip['case_id']}: golden {flip['before']} -> {flip['after']}")
    for flip in result["scenario_flips"]:
        lines.append(f"  {flip['case_id']}: scenario {flip['before']} -> {flip['after']}")
    lines.append("  failed checks that changed (! = hard):")
    for case_id, row in sorted(result["per_case"].items()):
        if row["failed_before"] == row["failed_after"]:
            continue
        lines.append(
            f"    {case_id} score {row['score_before']} -> {row['score_after']}: "
            f"{', '.join(row['failed_before']) or '-'}  ->  "
            f"{', '.join(row['failed_after']) or '-'}"
        )
    return lines


def regrade_main(path: Path, golden_set: str, *, out: Path | None = None) -> int:
    """Print the regrade of the record at ``path``; ``out`` also writes it as JSON."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        result = regrade_record(record, golden_set=golden_set)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}")
        return 2
    print("\n".join(format_regrade(result)))
    if out is not None:
        out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0
