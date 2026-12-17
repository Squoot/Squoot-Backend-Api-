"""Offline per-case comparison of saved eval runs (eval-harness FR-023/FR-024)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

from concierge.evals.metrics import MetricSamples, MetricSummary, summarise
from concierge.evals.records import RunRecord, ScenarioOutcome, read_run_record
from concierge.evals.significance import (
    ALPHA,
    RESAMPLES,
    SEED,
    CasePair,
    compare_pairs,
    format_significance,
)

type Status = Literal["regressed", "fixed", "flaky-change", "unchanged", "unavailable"]
type CheckCounts = Counter[tuple[str, str]]

_METRICS = {
    "turn_seconds_p50": "Latency P50 (s)",
    "turn_seconds_p90": "Latency P90 (s)",
    "prompt_tokens_per_turn_median": "Median prompt tokens per turn",
}
_STATUS_ORDER: tuple[Status, ...] = (
    "regressed",
    "fixed",
    "flaky-change",
    "unchanged",
    "unavailable",
)


@dataclass(frozen=True)
class MetricChange:
    """One recorded metric, with a delta only when measured on both sides."""

    before: float | None
    after: float | None
    delta: float | None


@dataclass(frozen=True)
class CaseChange:
    """Behaviour over shared valid repetitions, with error and metric counts in scope."""

    case_id: str
    status: Status
    repetitions: int
    passing_before: int | None
    passing_after: int | None
    errors_before: int
    errors_after: int
    newly_failing: dict[str, list[str]]
    metrics: dict[str, MetricChange]


def _run_identity(record: RunRecord) -> dict[str, Any]:
    """Collect every stamped judge identity, including a rejudge's provenance."""
    stamps = [
        grade["judge"]
        for outcome in record.scenario_outcomes
        for grade in outcome.golden or []
        if grade.get("judge")
    ]
    if record.rejudged:
        stamps.append(record.rejudged)
    keys = ("judge_model", "judge_provider", "prompt_sha")
    judges = {tuple(stamp.get(key) for key in keys) for stamp in stamps}
    return {
        "run_id": record.run_id,
        "git_commit": record.git_commit,
        "model_ids": record.model_ids,
        "model_providers": record.model_providers,
        "flags": record.flags,
        "backend": record.backend,
        "repetitions": record.repetitions,
        "judges": [dict(zip(keys, judge, strict=True)) for judge in sorted(judges, key=repr)],
    }


def _outcomes(record: RunRecord) -> dict[str, ScenarioOutcome]:
    outcomes = {outcome.scenario_name: outcome for outcome in record.scenario_outcomes}
    if len(outcomes) != len(record.scenario_outcomes) or outcomes.keys() != set(
        record.scenario_names
    ):
        raise ValueError(f"{record.run_id}: case names and outcomes do not match")
    if record.repetitions < 1 or any(
        o.repetitions != record.repetitions for o in outcomes.values()
    ):
        raise ValueError(f"{record.run_id}: invalid or inconsistent repetition counts")
    return outcomes


def _traces(outcome: ScenarioOutcome) -> dict[int, dict[str, Any]]:
    return {rep["repetition"]: rep for rep in (outcome.traces or {}).get("repetitions", [])}


def _errors(outcome: ScenarioOutcome, traces: dict[int, dict[str, Any]]) -> set[int]:
    """Pick up explicit errors and the equivalent trace marker in older records."""
    return {error["repetition"] for error in outcome.errors or []} | {
        index
        for index, trace in traces.items()
        if trace.get("error")
        or any(f.get("assertion") == "ModelErrorAssertion" for f in trace.get("failures", []))
    }


def _passing_count(
    outcome: ScenarioOutcome,
    kept: set[int],
    errors: set[int],
    traces: dict[int, dict[str, Any]],
) -> int | None:
    """Use the aggregate when it determines the count, otherwise read stored verdicts."""
    if not kept or outcome.passing_count == 0:
        return 0
    valid = set(range(outcome.repetitions)) - errors
    if kept == valid:
        return outcome.passing_count
    if outcome.passing_count == len(valid):
        return len(kept)
    verdicts = [traces.get(index, {}).get("passed") for index in kept]
    if all(isinstance(verdict, bool) for verdict in verdicts):
        return sum(verdict is True for verdict in verdicts)
    return None


def _attempt_verdicts(
    passing: int | None, kept: set[int], traces: dict[int, dict[str, Any]]
) -> list[bool] | None:
    """Each kept attempt's verdict, in repetition order, when the record says it."""
    order = sorted(kept)
    if passing == 0:
        return [False] * len(order)
    if passing == len(order):
        return [True] * len(order)
    verdicts = [traces.get(index, {}).get("passed") for index in order]
    if all(isinstance(verdict, bool) for verdict in verdicts):
        return [verdict is True for verdict in verdicts]
    return None


def _significance(
    pairs: list[CasePair],
    excluded: list[str],
    split_of: Mapping[str, str] | None,
    *,
    alpha: float,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """The overall test and, given a case split, one per split."""
    block: dict[str, Any] = {
        "overall": compare_pairs(
            pairs, excluded=len(excluded), alpha=alpha, resamples=resamples, seed=seed
        ),
        "by_split": {},
    }
    if split_of:
        names = sorted({split_of[p.case_id] for p in pairs if p.case_id in split_of})
        from concierge.evals.splits import SPLITS

        for name in sorted(names, key=lambda n: SPLITS.index(n) if n in SPLITS else len(SPLITS)):
            block["by_split"][name] = compare_pairs(
                [p for p in pairs if split_of.get(p.case_id) == name],
                excluded=sum(1 for case_id in excluded if split_of.get(case_id) == name),
                alpha=alpha,
                resamples=resamples,
                seed=seed,
            )
        unsplit = sum(1 for p in pairs if p.case_id not in split_of)
        if unsplit:
            block["unsplit_cases"] = unsplit
    return block


def _status(before: int | None, after: int | None, repetitions: int) -> Status:
    if before is None or after is None or repetitions == 0:
        return "unavailable"
    if before == after:
        return "unchanged"
    if after == repetitions:
        return "fixed"
    if before == repetitions:
        return "regressed"
    return "flaky-change"


def _check_failures(outcome: ScenarioOutcome, kept: set[int]) -> CheckCounts:
    """Count attempts with a failure, once per ID and grader within each attempt."""
    counts: CheckCounts = Counter()
    for grade in outcome.golden or []:
        run_id = grade.get("run_id", "")
        if not run_id.startswith("rep-") or int(run_id[4:]) not in kept:
            continue
        checks = grade["checks"]
        judged = (grade.get("judge") or {}).get("checks", [])
        # judge.merge appends these same rows to the combined check list.
        if judged and checks[-len(judged) :] == judged:
            checks = checks[: -len(judged)]
        for grader, rows in (("code", checks), ("judge", judged)):
            failed = set()
            for row in rows:
                # The code grader adds suffixes for individual predicates, such as B03.hold.
                key = (grader, row["id"].partition(".")[0])
                counts.setdefault(key, 0)
                if row["pass"] is False:
                    failed.add(key)
            counts.update(failed)
    return counts


def _samples(outcome: ScenarioOutcome, repetitions: int) -> MetricSamples | None:
    """Read recorded turn samples, using traced turns when trimming repetitions."""
    if repetitions == outcome.repetitions and outcome.samples is not None:
        return outcome.samples
    traces = _traces(outcome)
    if any("turns" not in traces.get(index, {}) for index in range(repetitions)):
        return None
    turns = [turn for index in range(repetitions) for turn in traces[index]["turns"]]
    return MetricSamples(
        turn_seconds=[turn["seconds"] for turn in turns if turn.get("seconds") is not None],
        turn_prompt_tokens=[turn.get("prompt_tokens") for turn in turns],
    )


def _summarise_turns(samples: list[MetricSamples]) -> MetricSummary:
    """Avoid deltas over partially measured turns when records lack a metric."""
    summary = summarise(MetricSamples.pool(samples))
    if any(len(sample.turn_seconds) < len(sample.turn_prompt_tokens) for sample in samples):
        summary = replace(summary, turn_seconds_p50=None, turn_seconds_p90=None)
    if any(len(sample.turn_prompt_tokens) < len(sample.turn_seconds) for sample in samples):
        summary = replace(summary, prompt_tokens_per_turn_median=None)
    return summary


def _case_summary(outcome: ScenarioOutcome, repetitions: int) -> MetricSummary | None:
    if repetitions == outcome.repetitions and outcome.summary is not None:
        return outcome.summary
    samples = _samples(outcome, repetitions)
    return _summarise_turns([samples]) if samples is not None else None


def _cohort_summary(
    record: RunRecord, outcomes: list[ScenarioOutcome], repetitions: int
) -> MetricSummary | None:
    if len(outcomes) == len(record.scenario_outcomes) and repetitions == record.repetitions:
        if record.summary is not None:
            return record.summary
    if len(outcomes) == 1:
        return _case_summary(outcomes[0], repetitions)
    samples = [_samples(outcome, repetitions) for outcome in outcomes]
    if any(sample is None for sample in samples):
        return None
    return _summarise_turns([sample for sample in samples if sample is not None])


def _metric_changes(
    before: MetricSummary | None, after: MetricSummary | None
) -> dict[str, MetricChange]:
    changes = {}
    for key in _METRICS:
        old: float | None = getattr(before, key, None)
        new: float | None = getattr(after, key, None)
        changes[key] = MetricChange(
            old, new, new - old if old is not None and new is not None else None
        )
    return changes


def diff_records(
    before: RunRecord,
    after: RunRecord,
    *,
    allow_subset: bool = False,
    split_of: Mapping[str, str] | None = None,
    alpha: float = ALPHA,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compare case and repetition evidence without re-running the harness. ``split_of``
    (``case_id -> split``, ``splits.py``) adds a significance test per split."""
    old, new = _outcomes(before), _outcomes(after)
    shared = sorted(old.keys() & new.keys())
    baseline_only, candidate_only = sorted(old.keys() - new.keys()), sorted(new.keys() - old.keys())
    differences = []
    if baseline_only or candidate_only:
        differences.append(
            f"case sets differ ({len(old)} baseline, {len(new)} candidate, {len(shared)} shared)"
        )
    if before.repetitions != after.repetitions:
        differences.append(
            f"repetition counts differ (k={before.repetitions} vs k={after.repetitions})"
        )
    if differences and not allow_subset:
        raise ValueError(
            " and ".join(differences) + ". Use --allow-subset to compare shared attempts."
        )
    if not shared:
        raise ValueError("no shared cases to compare")

    repetitions = min(before.repetitions, after.repetitions)
    scope = set(range(repetitions))
    baseline, candidate = _run_identity(before), _run_identity(after)
    warnings = []
    if baseline["judges"] != candidate["judges"] or len(baseline["judges"]) > 1:
        warnings.append(
            "Judge model, provider, or prompt SHA differs or includes multiple recorded values. "
            "Judge verdicts and judge-dependent pass counts are not comparable."
        )

    cases: list[CaseChange] = []
    pairs: list[CasePair] = []
    excluded: list[str] = []
    old_checks: CheckCounts = Counter()
    new_checks: CheckCounts = Counter()
    for name in shared:
        a, b = old[name], new[name]
        old_traces, new_traces = _traces(a), _traces(b)
        old_errors, new_errors = _errors(a, old_traces), _errors(b, new_traces)
        kept = scope - old_errors - new_errors
        old_passes = _passing_count(a, kept, old_errors, old_traces)
        new_passes = _passing_count(b, kept, new_errors, new_traces)
        old_fails, new_fails = _check_failures(a, kept), _check_failures(b, kept)
        if old_passes is None or new_passes is None or not kept:
            excluded.append(name)
        else:
            old_verdicts = _attempt_verdicts(old_passes, kept, old_traces)
            new_verdicts = _attempt_verdicts(new_passes, kept, new_traces)
            pairs.append(
                CasePair(
                    case_id=name,
                    repetitions=len(kept),
                    passing_before=old_passes,
                    passing_after=new_passes,
                    attempts=tuple(zip(old_verdicts, new_verdicts, strict=True))
                    if old_verdicts is not None and new_verdicts is not None
                    else None,
                )
            )
        old_checks.update(old_fails)
        new_checks.update(new_fails)
        newly_failing = {
            grader: sorted(
                check_id
                for (source, check_id), count in new_fails.items()
                if source == grader and count > 0 and old_fails[(source, check_id)] == 0
            )
            for grader in ("code", "judge")
        }
        cases.append(
            CaseChange(
                case_id=name,
                status=_status(old_passes, new_passes, len(kept)),
                repetitions=len(kept),
                passing_before=old_passes,
                passing_after=new_passes,
                errors_before=len(scope & old_errors),
                errors_after=len(scope & new_errors),
                newly_failing=newly_failing,
                metrics=_metric_changes(
                    _case_summary(a, repetitions), _case_summary(b, repetitions)
                ),
            )
        )

    cases.sort(key=lambda case: (_STATUS_ORDER.index(case.status), case.case_id))
    return {
        "baseline": baseline,
        "candidate": candidate,
        "scope": {
            "cases": len(shared),
            "repetitions": repetitions,
            "subset": bool(differences),
            "baseline_only": baseline_only,
            "candidate_only": candidate_only,
        },
        "warnings": warnings,
        "errors": {
            "before": sum(case.errors_before for case in cases),
            "after": sum(case.errors_after for case in cases),
        },
        "cases": [asdict(case) for case in cases],
        "checks": [
            {
                "grader": grader,
                "check_id": check_id,
                "before": old_checks[grader, check_id],
                "after": new_checks[grader, check_id],
            }
            for grader, check_id in sorted(old_checks.keys() | new_checks.keys())
        ],
        "significance": _significance(
            pairs, excluded, split_of, alpha=alpha, resamples=resamples, seed=seed
        ),
        "metrics": {
            key: asdict(change)
            for key, change in _metric_changes(
                _cohort_summary(before, [old[name] for name in shared], repetitions),
                _cohort_summary(after, [new[name] for name in shared], repetitions),
            ).items()
        },
    }


def _format_pass(count: int | None, repetitions: int) -> str:
    return "n/a" if count is None or repetitions == 0 else f"{count}/{repetitions}"


def _format_metric(change: dict[str, float | None]) -> str:
    before, after, delta = change["before"], change["after"], change["delta"]
    if before is None or after is None or delta is None:
        return "n/a"
    return f"{before:.3f} → {after:.3f} ({delta:+.3f})"


def format_diff(diff: dict[str, Any]) -> str:
    """Render the same diff for the terminal and Markdown export."""
    scope = diff["scope"]
    lines = ["# Eval case diff", ""]
    if diff["scope"].get("split"):
        lines += [f"Restricted to split **{diff['scope']['split']}**.", ""]
    if scope["subset"]:
        lines.append(
            f"Subset comparison: shared cases and first {scope['repetitions']} repetition(s). "
            f"Excluded cases: {len(scope['baseline_only'])} baseline-only, "
            f"{len(scope['candidate_only'])} candidate-only."
        )
    lines += [
        f"**Scope:** {scope['cases']} case(s), k={scope['repetitions']}.",
        "",
    ]
    for label in ("baseline", "candidate"):
        run = diff[label]
        fields = ", ".join(
            f"{key}={json.dumps(value, sort_keys=True) if value is not None else 'n/a'}"
            for key, value in run.items()
            if key != "judges"
        )
        judges = json.dumps(run["judges"], sort_keys=True) if run["judges"] else "n/a"
        lines.append(f"- **{label.title()}** {fields}, judge={judges}")
    lines.extend(f"\n**WARNING: {warning}**" for warning in diff["warnings"])
    lines += [
        "",
        f"Model/runtime errors: {diff['errors']['before']} → {diff['errors']['after']}. "
        "Pass and check counts use shared repetitions with two valid attempts.",
        "",
        "## Is the difference real?",
        "",
        *format_significance(
            diff["significance"]["overall"],
            label=f"Split {scope['split']}" if scope.get("split") else "Overall",
        ),
        *[
            line
            for name, block in diff["significance"]["by_split"].items()
            for line in ("", *format_significance(block, label=f"Split {name}"))
        ],
        *(
            [
                "",
                f"{diff['significance']['unsplit_cases']} case(s) in no split are in the "
                "overall test only.",
            ]
            if diff["significance"].get("unsplit_cases")
            else []
        ),
        "",
        "## Turn metrics across cases in scope",
        "",
        *[f"- {label} — {_format_metric(diff['metrics'][key])}" for key, label in _METRICS.items()],
        "",
        "## Cases",
        "",
        "| Case | Change | Passes | Model/runtime errors | Newly failing check IDs | "
        + " | ".join(_METRICS.values())
        + " |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for case in diff["cases"]:
        passes = " → ".join(
            _format_pass(case[f"passing_{side}"], case["repetitions"])
            for side in ("before", "after")
        )
        errors = f"{case['errors_before']} → {case['errors_after']}"
        failing = ", ".join(
            f"{grader} {', '.join(ids)}" for grader, ids in case["newly_failing"].items() if ids
        )
        metrics = " | ".join(_format_metric(case["metrics"][key]) for key in _METRICS)
        lines.append(
            f"| {case['case_id']} | {case['status']} | {passes} | {errors} | {failing or '—'} | {metrics} |"
        )
    for grader in ("code", "judge"):
        lines += ["", f"## {grader.title()} check failures", ""]
        checks = [check for check in diff["checks"] if check["grader"] == grader]
        if checks:
            lines += ["| Check ID | Before | After |", "| --- | ---: | ---: |"]
            lines.extend(f"| {c['check_id']} | {c['before']} | {c['after']} |" for c in checks)
        else:
            lines.append("n/a")
    return "\n".join(lines) + "\n"


def _apply_split(
    before: RunRecord, after: RunRecord, golden_set: str | None, split: str | None
) -> tuple[dict[str, str] | None, RunRecord, RunRecord]:
    """The case split (when the golden set has one) and, with ``split``, both records restricted
    to that split's cases."""
    from concierge.evals.splits import load_splits, record_golden_set, restrict_record, split_of

    golden_set = golden_set or record_golden_set(before, after)
    if golden_set is None:
        if split is not None:
            raise ValueError("--split needs --golden SET (the records carry no golden_vN tag)")
        return None, before, after
    try:
        mapping = split_of(load_splits(golden_set))
    except ValueError:
        if split is not None:
            raise
        return None, before, after
    if split is None:
        return mapping, before, after
    from concierge.evals.splits import load_split

    # Restricted, the overall test is the split's own: no per-split blocks repeat it.
    names = load_split(golden_set, split)
    return None, restrict_record(before, names), restrict_record(after, names)


def diff_main(argv: list[str]) -> int:
    """CLI entry point for reading two records and optionally exporting the diff."""
    parser = argparse.ArgumentParser(
        prog="python -m concierge.evals diff",
        description="Compare saved eval runs per case.",
    )
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument(
        "--aa",
        action="store_true",
        help=(
            "Identity smoke check: compare the baseline with itself (give no candidate). It must "
            "read 'no detectable difference', p=1 and a CI around 0. For a real noise check, diff "
            "two same-commit records instead."
        ),
    )
    parser.add_argument(
        "--allow-subset", action="store_true", help="Compare shared cases and repetitions."
    )
    parser.add_argument("--md", type=Path, metavar="OUT", help="Write a Markdown report.")
    parser.add_argument("--json", type=Path, metavar="OUT", help="Write a JSON report.")
    parser.add_argument(
        "--split",
        metavar="NAME",
        help="Compare only the cases of this split (tune, select or test) of the golden set.",
    )
    parser.add_argument(
        "--golden",
        metavar="SET",
        help="The golden set whose splits.json to read. Default: the records' golden_vN tag.",
    )
    parser.add_argument("--alpha", type=float, default=ALPHA, help=f"Default {ALPHA}.")
    parser.add_argument("--resamples", type=int, default=RESAMPLES, help=f"Default {RESAMPLES}.")
    parser.add_argument("--seed", type=int, default=SEED, help=f"Bootstrap seed. Default {SEED}.")
    args = parser.parse_args(argv)
    if args.aa == (args.candidate is not None):
        parser.error("give a candidate record, or --aa without one")
    candidate_path = args.baseline if args.aa else args.candidate
    try:
        inputs = {args.baseline.resolve(), candidate_path.resolve()}
        outputs = [path.resolve() for path in (args.md, args.json) if path is not None]
        if inputs.intersection(outputs) or len(outputs) != len(set(outputs)):
            raise ValueError(
                "output paths must be distinct from each other and from the input records"
            )
        before, after = read_run_record(args.baseline), read_run_record(candidate_path)
        split_of, before, after = _apply_split(before, after, args.golden, args.split)
        result = diff_records(
            before,
            after,
            allow_subset=args.allow_subset,
            split_of=split_of,
            alpha=args.alpha,
            resamples=args.resamples,
            seed=args.seed,
        )
        result["scope"]["split"] = args.split
        markdown = format_diff(result)
        if args.md is not None:
            args.md.write_text(markdown, encoding="utf-8")
        if args.json is not None:
            args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(markdown, end="")
    return 0
