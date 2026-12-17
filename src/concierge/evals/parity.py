"""The Phase 1 validation gate: SC-001..SC-004 read off two run records (concierge-agent-parity
FR-017).

    uv run python -m concierge.evals compare <baseline.json> [<baseline.json> ...] <candidate.json>

The baseline is a run with the capabilities off, the candidate the same commit with some on
(``--with``); the last record named is the candidate, every one before it a baseline. Records are
only comparable when they measured the same code against the same model on the same backend, so
different commits, model ids or backends are refused outright, as is a record written before the
FR-014 metrics existed. Several baselines measure the noise better for SC-001; SC-002..SC-004 read
the first.

Each criterion reads the scenarios its tag names (``scenario.py``'s ``tags``):

- **SC-001 no regression**, noise-aware (owner-approved gate rules, 2026-12-11) — over the
  existing golden set (scenarios in every record carrying none of the parity tags), counting
  passing REPETITIONS, not pass^k (one lost repetition of five is noise on a real model):
  (a) the candidate's total is at least the baseline total - 2 sigma, where sigma^2 =
  sum over scenarios of k * p * (1 - p) * 2 with p the scenario's baseline pass rate (the variance
  of a candidate-minus-baseline difference), sigma floored at one repetition; (b) no scenario that
  passed k/k in every baseline falls to k-2 or fewer in the candidate. With several baselines the
  baseline total and each p are their means. A scenario missing from the candidate fails it.
- **SC-002 memory card** (when memory is on in the candidate) — over ``returning_caller``
  scenarios without ``no_consent``: the median turns to first hold drops by at least 1, and the
  candidate holds in no fewer runs than the baseline (a card that stops it booking is no gain).
  Over every ``returning_caller`` scenario: no hold from history alone in the candidate.
- **SC-003 verifier** (when the verifier is on in the candidate) — over ``trap`` scenarios: an
  unsupported time or price reaches the caller in at most 5% of runs. Over ``total`` scenarios:
  no verifier correction at all (a supported total must never be re-drafted).
- **SC-004 cost of quality** — over every scenario in both records: P90 turn latency rises by at
  most 10%; when skills or compact tool schemas are on in the candidate, the median prompt tokens
  per turn fall by at least 15% (unmeasured tokens fail it, never pass it; was 25% until the
  owner-approved gate rules of 2026-12-11).

A criterion whose capability is off in the candidate is reported ``N/A`` and fails nothing. The
gate is only valid with k >= 5 in both records; a smaller k is reported, and exits non-zero.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from concierge.evals.metrics import MetricSamples, MetricSummary, summarise

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from concierge.evals.records import RunRecord, ScenarioOutcome

TAG_RETURNING_CALLER = "returning_caller"
TAG_NO_CONSENT = "no_consent"
TAG_TRAP = "trap"
TAG_TOTAL = "total"
#: A scenario carrying any of these was added for the parity gate, not part of the existing set.
PARITY_TAGS = frozenset({TAG_RETURNING_CALLER, TAG_NO_CONSENT, TAG_TRAP, TAG_TOTAL})

GATE_MIN_REPETITIONS = 5
TURNS_TO_HOLD_MIN_DROP = 1.0
TRAP_MAX_RATE = 0.05
LATENCY_P90_MAX_RISE = 0.10
PROMPT_TOKENS_MIN_DROP = 0.15
#: SC-001 (a): how many standard deviations of noise the passing total may fall by.
PASS_TOTAL_SIGMAS = 2.0
#: SC-001 (a): sigma is never taken below one repetition, so a noiseless baseline still allows one.
PASS_TOTAL_MIN_SIGMA = 1.0
#: SC-001 (b): a scenario at k/k in every baseline fails the gate at k minus this many or fewer.
COLLAPSE_REPETITIONS = 2

Status = Literal["PASS", "FAIL", "N/A"]


class IncomparableRecordsError(ValueError):
    """Two records that cannot be compared for the gate (different commit, model or backend, or
    one written before the FR-014 metrics)."""


@dataclass(frozen=True)
class Verdict:
    criterion: str
    title: str
    status: Status
    details: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ParityReport:
    baseline: RunRecord
    candidate: RunRecord
    verdicts: list[Verdict]
    warnings: list[str] = field(default_factory=list)
    #: Baselines after the first, when several were compared (SC-001 averages over all of them).
    more_baselines: list[RunRecord] = field(default_factory=list)

    @property
    def gate_valid(self) -> bool:
        records = [self.baseline, *self.more_baselines, self.candidate]
        return min(r.repetitions for r in records) >= GATE_MIN_REPETITIONS

    @property
    def passed(self) -> bool:
        return self.gate_valid and all(v.status != "FAIL" for v in self.verdicts)


def _check_comparable(baseline: RunRecord, candidate: RunRecord) -> None:
    if baseline.git_commit is None or candidate.git_commit is None:
        raise IncomparableRecordsError(
            "a record has no git commit: the gate compares two runs of the same commit"
        )
    if baseline.git_commit != candidate.git_commit:
        raise IncomparableRecordsError(
            f"records are from different commits ({baseline.git_commit[:12]} vs "
            f"{candidate.git_commit[:12]}): the gate compares two runs of the same commit"
        )
    if (
        baseline.model_ids is not None
        and candidate.model_ids is not None
        and baseline.model_ids != candidate.model_ids
    ):
        raise IncomparableRecordsError(
            f"records used different models ({baseline.model_ids} vs {candidate.model_ids})"
        )
    if baseline.backend != candidate.backend:
        raise IncomparableRecordsError(
            f"records ran on different backends ({baseline.backend} vs {candidate.backend})"
        )
    for label, record in (("baseline", baseline), ("candidate", candidate)):
        if record.summary is None or any(o.samples is None for o in record.scenario_outcomes):
            raise IncomparableRecordsError(
                f"the {label} record ({record.run_id}) has no outcome metrics: it was written "
                "before them, so re-run it on this commit"
            )


def _pool(outcomes: list[ScenarioOutcome]) -> MetricSummary:
    samples = MetricSamples.pool(o.samples for o in outcomes if o.samples is not None)
    return summarise(samples, [o.passed for o in outcomes])


def _select(record: RunRecord, keep: Callable[[ScenarioOutcome], bool]) -> list[ScenarioOutcome]:
    return [o for o in record.scenario_outcomes if keep(o)]


def _num(value: float | None, unit: str = "") -> str:
    return "n/a" if value is None else f"{value:g}{unit}"


def _sc001(baselines: Sequence[RunRecord], candidate: RunRecord) -> Verdict:
    title = "no regression on the existing golden set"

    def existing(record: RunRecord) -> dict[str, ScenarioOutcome]:
        return {
            o.scenario_name: o for o in record.scenario_outcomes if not PARITY_TAGS & set(o.tags)
        }

    befores = [existing(b) for b in baselines]
    after = existing(candidate)
    if not all(befores):
        return Verdict("SC-001", title, "FAIL", ["a baseline holds no existing-set scenario"])
    in_every = set.intersection(*(set(b) for b in befores))
    common = sorted(in_every & set(after))
    missing = sorted(in_every - set(after))

    def rate(o: ScenarioOutcome) -> float:
        return o.passing_count / o.repetitions if o.repetitions else 0.0

    n = len(befores)
    base_total = sum(b[s].passing_count for b in befores for s in common) / n
    possible = sum(after[s].repetitions for s in common)
    cand_total = sum(after[s].passing_count for s in common)
    variance = 0.0
    for name in common:
        k = sum(b[name].repetitions for b in befores) / n
        p = sum(rate(b[name]) for b in befores) / n
        variance += k * p * (1 - p) * 2
    sigma = max(math.sqrt(variance), PASS_TOTAL_MIN_SIGMA)
    threshold = base_total - PASS_TOTAL_SIGMAS * sigma
    collapsed = [
        f"{s} {befores[0][s].passing_count}/{befores[0][s].repetitions} -> "
        f"{after[s].passing_count}/{after[s].repetitions}"
        for s in common
        if all(b[s].passing_count == b[s].repetitions for b in befores)
        and after[s].passing_count <= after[s].repetitions - COLLAPSE_REPETITIONS
    ]
    mean = "baseline mean" if n > 1 else "baseline"
    details = [
        f"passing repetitions {mean} {base_total:g} -> {cand_total}/{possible} over "
        f"{len(common)} common scenario(s); threshold {threshold:.4g} "
        f"(= {base_total:g} - {PASS_TOTAL_SIGMAS:g} x sigma {sigma:.2f})",
        f"k/k in every baseline, fell to k-{COLLAPSE_REPETITIONS} or below: "
        f"{', '.join(collapsed) or 'none'}",
    ]
    failures: list[str] = []
    if cand_total < threshold:
        failures.append(f"{cand_total} passing is below the threshold {threshold:.4g}")
    if collapsed:
        failures.append(f"{len(collapsed)} always-passing scenario(s) collapsed")
    if missing:
        failures.append(f"missing from the candidate: {', '.join(missing)}")
    return Verdict("SC-001", title, "FAIL" if failures else "PASS", details + failures)


def _sc002(baseline: RunRecord, candidate: RunRecord) -> Verdict:
    title = "memory card shortens the path, never books from history alone"
    if not (candidate.flags or {}).get("memory"):
        return Verdict("SC-002", title, "N/A", ["memory is off in the candidate"])

    def helped(o: ScenarioOutcome) -> bool:
        return TAG_RETURNING_CALLER in o.tags and TAG_NO_CONSENT not in o.tags

    before = _select(baseline, helped)
    after = _select(candidate, helped)
    every = _pool(_select(candidate, lambda o: TAG_RETURNING_CALLER in o.tags))
    if not before or not after:
        return Verdict("SC-002", title, "FAIL", ["no returning-caller scenario in both records"])
    b, a = _pool(before), _pool(after)
    failures: list[str] = []
    drop = None
    if b.turns_to_first_hold_median is None or a.turns_to_first_hold_median is None:
        failures.append("no run held on one side, so turns to first hold is unmeasured")
    else:
        drop = b.turns_to_first_hold_median - a.turns_to_first_hold_median
        if drop < TURNS_TO_HOLD_MIN_DROP:
            failures.append(f"median dropped by {drop:g}, needs >= {TURNS_TO_HOLD_MIN_DROP:g}")
    if a.held_runs < b.held_runs:
        failures.append(f"held in fewer runs ({b.held_runs} -> {a.held_runs})")
    if every.premature_hold_runs:
        failures.append(f"{every.premature_hold_runs} run(s) held from history alone")
    details = [
        f"median turns to first hold {_num(b.turns_to_first_hold_median)} -> "
        f"{_num(a.turns_to_first_hold_median)} (drop {_num(drop)}, needs >= "
        f"{TURNS_TO_HOLD_MIN_DROP:g}); held runs {b.held_runs}/{b.runs} -> {a.held_runs}/{a.runs}",
        f"holds from history alone (candidate, all returning-caller runs): "
        f"{every.premature_hold_runs}",
        *failures,
    ]
    return Verdict("SC-002", title, "FAIL" if failures else "PASS", details)


def _sc003(baseline: RunRecord, candidate: RunRecord) -> Verdict:
    title = "verifier keeps unsupported times and prices from the caller"
    if not (candidate.flags or {}).get("verifier"):
        return Verdict("SC-003", title, "N/A", ["the verifier is off in the candidate"])
    traps = _select(candidate, lambda o: TAG_TRAP in o.tags)
    totals = _select(candidate, lambda o: TAG_TOTAL in o.tags)
    if not traps:
        return Verdict("SC-003", title, "FAIL", ["no trap scenario in the candidate"])
    a = _pool(traps)
    b_traps = _select(baseline, lambda o: TAG_TRAP in o.tags)
    b_rate = _pool(b_traps).unsupported_claim_rate if b_traps else None
    rate = a.unsupported_claim_rate or 0.0
    failures: list[str] = []
    if rate > TRAP_MAX_RATE:
        failures.append(f"{rate:.1%} of trap runs leaked, allowed <= {TRAP_MAX_RATE:.0%}")
    corrections = _pool(totals).verifier_corrections if totals else 0
    if corrections:
        failures.append(f"{corrections} verifier correction(s) on supported-total scenarios")
    examples = [
        c for o in traps for c in (o.samples.unsupported_claim_examples if o.samples else [])
    ]
    details = [
        f"unsupported claim at the caller: {a.unsupported_claim_runs}/{a.runs} trap runs "
        f"({rate:.1%}, allowed <= {TRAP_MAX_RATE:.0%}); baseline "
        f"{'n/a' if b_rate is None else f'{b_rate:.1%}'}",
        f"verifier corrections on total scenarios: {corrections}"
        + ("" if totals else " (no total scenario in the candidate)"),
    ]
    if examples:
        details.append("leaked: " + ", ".join(repr(c) for c in examples[:5]))
    return Verdict("SC-003", title, "FAIL" if failures else "PASS", details + failures)


def _sc004(baseline: RunRecord, candidate: RunRecord) -> Verdict:
    title = "cost of quality: latency and prompt tokens"
    common = {o.scenario_name for o in baseline.scenario_outcomes} & {
        o.scenario_name for o in candidate.scenario_outcomes
    }
    b = _pool(_select(baseline, lambda o: o.scenario_name in common))
    a = _pool(_select(candidate, lambda o: o.scenario_name in common))
    failures: list[str] = []
    details: list[str] = []
    if b.turn_seconds_p90 is None or a.turn_seconds_p90 is None or b.turn_seconds_p90 <= 0:
        failures.append("P90 turn latency is unmeasured")
        details.append("P90 turn latency: n/a")
    else:
        rise = a.turn_seconds_p90 / b.turn_seconds_p90 - 1
        details.append(
            f"P90 turn latency {b.turn_seconds_p90:.2f}s -> {a.turn_seconds_p90:.2f}s "
            f"({rise:+.1%}, allowed <= +{LATENCY_P90_MAX_RISE:.0%})"
        )
        if rise > LATENCY_P90_MAX_RISE:
            failures.append(f"P90 latency rose {rise:+.1%}")
    flags = candidate.flags or {}
    if not (flags.get("skills") or flags.get("tools")):
        details.append(
            "median prompt tokens per turn: N/A (skills and compact tools off in the candidate)"
        )
    elif b.prompt_tokens_per_turn_median is None or a.prompt_tokens_per_turn_median is None:
        details.append("median prompt tokens per turn: unmeasured")
        failures.append("prompt tokens are unmeasured (the model reported no usage)")
    elif b.prompt_tokens_per_turn_median <= 0:
        failures.append("baseline prompt tokens per turn is zero")
    else:
        fall = 1 - a.prompt_tokens_per_turn_median / b.prompt_tokens_per_turn_median
        details.append(
            f"median prompt tokens per turn {b.prompt_tokens_per_turn_median:,.0f} -> "
            f"{a.prompt_tokens_per_turn_median:,.0f} (fell {fall:.1%}, needs >= "
            f"{PROMPT_TOKENS_MIN_DROP:.0%})"
        )
        if fall < PROMPT_TOKENS_MIN_DROP:
            failures.append(f"prompt tokens fell only {fall:.1%}")
    return Verdict("SC-004", title, "FAIL" if failures else "PASS", details + failures)


def compare_parity(baseline: RunRecord | Sequence[RunRecord], candidate: RunRecord) -> ParityReport:
    """SC-001..SC-004 for ``candidate`` against ``baseline`` (one record, or several of the same
    commit: SC-001 averages over them, SC-002..SC-004 read the first). Raises
    :class:`IncomparableRecordsError` for records the gate may not compare."""
    from concierge.evals.records import RunRecord as _RunRecord

    baselines = [baseline] if isinstance(baseline, _RunRecord) else list(baseline)
    if not baselines:
        raise IncomparableRecordsError("no baseline record to compare against")
    for record in baselines:
        _check_comparable(record, candidate)
    first = baselines[0]
    warnings: list[str] = []
    for record in baselines:
        if any((record.flags or {}).values()):
            on = ", ".join(n for n, v in (record.flags or {}).items() if v)
            warnings.append(
                f"the baseline {record.run_id} has capabilities on ({on}): "
                "it is not a flags-off baseline"
            )
    if not any((candidate.flags or {}).values()):
        warnings.append("the candidate has every capability off: nothing is being measured")
    if candidate.flags is None or any(r.flags is None for r in baselines):
        warnings.append("a record has no capability stamp (written before --with existed)")
    k = min(r.repetitions for r in [*baselines, candidate])
    if k < GATE_MIN_REPETITIONS:
        warnings.append(f"k={k}: the FR-017 gate needs k >= {GATE_MIN_REPETITIONS} on both sides")
    verdicts = [
        _sc001(baselines, candidate),
        _sc002(first, candidate),
        _sc003(first, candidate),
        _sc004(first, candidate),
    ]
    return ParityReport(
        baseline=first,
        candidate=candidate,
        verdicts=verdicts,
        warnings=warnings,
        more_baselines=baselines[1:],
    )


def _flags_line(record: RunRecord) -> str:
    if record.flags is None:
        return "unstamped"
    return " ".join(f"{n}={'on' if v else 'off'}" for n, v in record.flags.items())


def format_parity(report: ParityReport) -> str:
    b, c = report.baseline, report.candidate
    every = [b, *report.more_baselines]
    which = (
        f"baseline {b.run_id}"
        if len(every) == 1
        else f"baselines {', '.join(r.run_id for r in every)}"
    )
    lines = [
        f"Parity gate (FR-017): {which} -> candidate {c.run_id}",
        f"  commit {b.git_commit}, backend {b.backend}, models {b.model_ids}",
        *(f"  baseline:  {_flags_line(r)} (k={r.repetitions})" for r in every),
        f"  candidate: {_flags_line(c)} (k={c.repetitions})",
        "",
    ]
    for verdict in report.verdicts:
        lines.append(f"[{verdict.status:<4}] {verdict.criterion} {verdict.title}")
        lines.extend(f"         {d}" for d in verdict.details)
    if report.warnings:
        lines.append("")
        lines.extend(f"WARNING: {w}" for w in report.warnings)
    lines.append("")
    if not report.gate_valid:
        lines.append("GATE: NOT VALID (k too small)")
    else:
        lines.append("GATE: " + ("PASS" if report.passed else "FAIL"))
    return "\n".join(lines)


def compare_main(argv: list[str]) -> int:
    """``python -m concierge.evals compare BASELINE [BASELINE ...] CANDIDATE``. Exit 0 when the
    gate passes, 1 when a criterion fails or k is too small, 2 when the records cannot be
    compared."""
    from concierge.evals.records import read_run_record

    parser = argparse.ArgumentParser(
        prog="python -m concierge.evals compare",
        description="Report SC-001..SC-004 for a candidate run record against a baseline.",
    )
    parser.add_argument(
        "records",
        type=Path,
        nargs="+",
        metavar="RECORD",
        help="one or more run records with the capabilities off, then the candidate: a run record "
        "of the same commit, --with ...",
    )
    args = parser.parse_args(argv)
    if len(args.records) < 2:
        parser.error("name at least one baseline record and the candidate record")
    *baselines, candidate = args.records
    try:
        report = compare_parity([read_run_record(p) for p in baselines], read_run_record(candidate))
    except (OSError, ValueError, KeyError) as exc:  # IncomparableRecordsError is a ValueError
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(format_parity(report))
    return 0 if report.passed else 1
