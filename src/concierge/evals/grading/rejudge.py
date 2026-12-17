"""Re-judge a stored golden run record with another judge, without re-running the agent (FX-02).

    uv run python -m concierge.evals judge rejudge <record.json> [--model opus] [--out FILE]
        [--allow-same-judge]

A ``--golden --trace`` record keeps every repetition's adapted run (``golden[i].run``). This asks
the judge every judged check of each stored run again (``judge.judge_run``: today's check list,
today's user prompt, the case's own reference), keeps the code checks as stored, and writes a
NEW run record: a new run id, the original's scenarios, agent models and commit, the new judge on
every grade, and a ``rejudged`` stamp naming the record it came from and the judge (model,
provider, prompt sha). The original record is never changed. The before/after is printed the
way ``golden regrade`` prints its own.

The judge must not be the model under test (G-D39): the agent's models are the record's
``model_ids``, or, in a record written before those were real ids (R4, R5), the ``under_test``
its judged grades stamped. ``--allow-same-judge`` overrides, and the record says so.
"""

from __future__ import annotations

import asyncio
import copy
import json
import uuid
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from concierge.evals.grading import judge as judging
from concierge.evals.grading import regrade


class RejudgeError(ValueError):
    """The record holds nothing to re-judge, or the judge may not judge it."""


def agent_models(record: Mapping[str, Any]) -> dict[str, str]:
    """The models under test in ``record``, per tier: its ``model_ids`` where they name one,
    else what its judged grades stamped as under test."""
    ids = {k: v for k, v in (record.get("model_ids") or {}).items() if v}
    if ids:
        return ids
    for outcome in record.get("scenario_outcomes") or []:
        for grade in outcome.get("golden") or []:
            stamped = (grade.get("judge") or {}).get("under_test") or {}
            found = {k: v for k, v in stamped.items() if v}
            if found:
                return found
    return {}


def _code_checks(grade: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The grade's code checks: every check but the judged ones ``merge`` appended last."""
    checks = list(grade["checks"])
    judged = (grade.get("judge") or {}).get("checks") or []
    if not judged:
        return checks
    code_part = checks[: len(checks) - len(judged)]
    if checks[len(code_part) :] != judged:
        raise RejudgeError(f"{grade.get('case_id')}: judged checks are not the grade's last ones")
    return code_part


def _judged_failures(grades: list[dict[str, Any]]) -> Counter[str]:
    out: Counter[str] = Counter()
    for grade in grades:
        for check in (grade.get("judge") or {}).get("checks") or []:
            if check.get("pass") is False:
                out[str(check["id"])] += 1
    return out


async def rejudge_record(
    record: Mapping[str, Any], judge: judging.Judge
) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(the re-judged record, the before/after)``. ``record`` is left as it was."""
    new = copy.deepcopy(dict(record))
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for outcome in new.get("scenario_outcomes") or []:
        for grade in outcome.get("golden") or []:
            if not isinstance(grade.get("run"), dict):
                raise RejudgeError(
                    f"{grade.get('case_id')}: the record keeps no run to judge "
                    "(record it with --golden --trace)"
                )
            pairs.append((grade, copy.deepcopy(grade)))
    if not pairs:
        raise RejudgeError("the record has no golden grades (run it with --golden --trace)")

    async def one(grade: dict[str, Any]) -> None:
        golden_set = str(grade.get("golden_set") or "v3")
        judged = await judging.judge_run(judge, golden_set, str(grade["case_id"]), grade["run"])
        grade["checks"] = _code_checks(grade)
        grade.pop("judge", None)
        judging.merge(grade, judged, judging.calibration_status(golden_set, judge))

    await asyncio.gather(*(one(grade) for grade, _ in pairs))

    # A repetition passes when its scenario assertions did (unchanged) and its grade does now.
    for outcome in new.get("scenario_outcomes") or []:
        grades = outcome.get("golden") or []
        if not grades:
            continue
        reps = [regrade._asserted(outcome, i) and regrade._passed(g) for i, g in enumerate(grades)]
        for rep in (outcome.get("traces") or {}).get("repetitions") or []:
            index = rep.get("repetition")
            if isinstance(index, int) and 0 <= index < len(reps):
                rep["passed"] = reps[index]
        outcome["passing_count"] = sum(reps)
        outcome["passed"] = len(reps) == outcome.get("repetitions", len(reps)) and all(reps)
    new["passed"] = bool(new.get("scenario_outcomes")) and all(
        o.get("passed") for o in new["scenario_outcomes"]
    )
    new["run_id"] = uuid.uuid4().hex[:12]
    now = datetime.now(UTC)
    new["started_at"] = now.isoformat()
    tags = [t for t in new.get("tags") or [] if t != "rejudged"]
    new["tags"] = [*tags, "rejudged"]
    from concierge.evals.records import _current_git_commit

    new["rejudged"] = {
        "from_run_id": record.get("run_id"),
        "from_started_at": record.get("started_at"),
        "judge_model": judge.model_id,
        "judge_provider": judge.provider,
        "prompt_sha": judging.PROMPT_SHA,
        "under_test": dict(judge.under_test),
        "same_as_under_test": judge.same_as_under_test,
        "git_commit": _current_git_commit(),
        "rejudged_at": now.isoformat(),
    }

    before = [old for _, old in pairs]
    after = [grade for grade, _ in pairs]
    diff = _diff(record, new, before, after)
    return new, diff


def _diff(
    old_record: Mapping[str, Any],
    new_record: Mapping[str, Any],
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
) -> dict[str, Any]:
    """The before/after in ``golden regrade``'s shape, plus judged FAILs by check."""
    from concierge.evals.grading import code

    def verdict(ok: bool) -> str:
        return "PASS" if ok else "FAIL"

    cases_before = code.aggregate(before)["cases"]
    cases_after = code.aggregate(after)["cases"]
    per_case: dict[str, dict[str, Any]] = {}
    for old, new in zip(before, after, strict=True):
        row = per_case.setdefault(
            str(old["case_id"]), {"failed_before": set(), "failed_after": set()}
        )
        row["failed_before"] |= set(regrade._failed(old))
        row["failed_after"] |= set(regrade._failed(new))
    for case_id, row in per_case.items():
        row["failed_before"] = sorted(row["failed_before"])
        row["failed_after"] = sorted(row["failed_after"])
        row["score_before"] = cases_before[case_id]["score"]
        row["score_after"] = cases_after[case_id]["score"]
        row["pass_k_before"] = cases_before[case_id]["pass_k"]
        row["pass_k_after"] = cases_after[case_id]["pass_k"]

    def scenarios(record: Mapping[str, Any]) -> dict[str, bool]:
        return {
            str(o["scenario_name"]): bool(o.get("passed"))
            for o in record.get("scenario_outcomes") or []
            if o.get("golden")
        }

    old_s, new_s = scenarios(old_record), scenarios(new_record)

    def summary(grades: list[dict[str, Any]], passes: dict[str, bool]) -> dict[str, Any]:
        aggregate = code.aggregate(grades)
        return {
            "pass_k_cases": sum(1 for r in aggregate["cases"].values() if r["pass_k"]),
            "score": aggregate["overall"]["score"],
            "scenarios_passed": sum(passes.values()),
        }

    first_before = next((g.get("judge") for g in before if g.get("judge")), None) or {}
    return {
        "run_id": old_record.get("run_id"),
        "new_run_id": new_record.get("run_id"),
        "repetitions": old_record.get("repetitions"),
        "cases": len(per_case),
        "judge_before": first_before.get("judge_model"),
        "judge_after": (new_record.get("rejudged") or {}).get("judge_model"),
        "before": summary(before, old_s),
        "after": summary(after, new_s),
        "flips": [
            {
                "case_id": c,
                "before": verdict(r["pass_k_before"]),
                "after": verdict(r["pass_k_after"]),
            }
            for c, r in sorted(per_case.items())
            if r["pass_k_before"] != r["pass_k_after"]
        ],
        "scenario_flips": [
            {"case_id": c, "before": verdict(old_s[c]), "after": verdict(new_s[c])}
            for c in sorted(old_s)
            if c in new_s and old_s[c] != new_s[c]
        ],
        "per_case": per_case,
        "judge_fails_before": dict(sorted(_judged_failures(before).items())),
        "judge_fails_after": dict(sorted(_judged_failures(after).items())),
    }


def format_rejudge(diff: Mapping[str, Any]) -> list[str]:
    lines = regrade.format_regrade(diff)
    lines[0] = (
        f"rejudge of run {diff.get('run_id')} -> {diff.get('new_run_id')}: {diff['cases']} "
        f"golden case(s), k={diff.get('repetitions')}, judge {diff.get('judge_before') or '-'} "
        f"-> {diff.get('judge_after')}"
    )
    before, after = diff["judge_fails_before"], diff["judge_fails_after"]
    checks = sorted(set(before) | set(after))
    lines.append(
        "  judged FAILs by check: "
        + (", ".join(f"{c} {before.get(c, 0)} -> {after.get(c, 0)}" for c in checks) or "none")
    )
    return lines


def rejudge_main(
    record_path: Path,
    *,
    judge: judging.Judge,
    out: Path | None,
    allow_same_judge: bool,
    record_dir: Path | None = None,
) -> int:
    """Re-judge the record at ``record_path`` with ``judge``, print the before/after and write
    the new record to ``out`` (or the run-record directory). Exit 2 on a refusal."""
    import sys

    from concierge.evals.records import RUN_RECORDS_DIR

    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise RejudgeError(f"{record_path} is not a run record")
        judge.under_test = agent_models(record)
        if judge.same_as_under_test and not allow_same_judge:
            raise RejudgeError(
                f"the judge ({judge.model_id}) is the model under test in this record "
                f"({', '.join(sorted(set(judge.under_test.values())))}); pick another with "
                "--model, or pass --allow-same-judge"
            )
        if not judge.under_test:
            print(
                "warning: the record names no model under test; cannot check the judge is "
                "another model",
                file=sys.stderr,
            )
        new, diff = asyncio.run(rejudge_record(record, judge))
    except (ValueError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if judge.same_as_under_test:
        print(
            f"warning: the judge ({judge.model_id}) is the model under test "
            "(--allow-same-judge); the new record says so",
            file=sys.stderr,
        )
    print("\n".join(format_rejudge(diff)))
    if out is None:
        directory = record_dir or RUN_RECORDS_DIR
        directory.mkdir(parents=True, exist_ok=True)
        stamp = str(new["started_at"]).replace(":", "").replace("+00:00", "Z")
        out = directory / f"{stamp}-{new['run_id']}.json"
    out.write_text(json.dumps(new, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0
