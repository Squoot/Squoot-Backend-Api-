"""A fixed case split of a golden set: ``tune`` / ``select`` / ``test``.

Why: two same-commit runs of golden v3 differ by several cases (run-to-run noise). Before a change
is tuned against the cases or claimed as an improvement, the cases it was tuned on must be kept
apart from the ones that decide (``select``) and from the ones that give the final number
(``test``). The split lives next to the set (``golden/<set>/splits.json``), is committed, and is
never derived from a run.

How the split is made (:func:`make_split`), all deterministic:

- Only runnable cases (``runnability.status == "stub_now"`` in ``cases.json``) are split. Every
  other case is listed under ``not_runnable`` with its status, never dropped silently.
- Cases are stratified by group, the case id prefix (``BK``, ``CQ``, ``RE``...). Each group's
  share of each split is fixed first (:func:`_quotas`): floor of size x fraction, then the leftover
  units go one per split to the split furthest below its overall target, so the totals land on
  round(N x fraction) and every group of three or more cases is in every split. A group smaller
  than three cannot be (``notes`` names it).
- Within a group, cases are shuffled with ``random.Random(f"{seed}:{group}")`` (a string seed is
  stable across interpreters and ``PYTHONHASHSEED``) and dealt to the split furthest below its
  quota.
- Sticky: a case already in the committed file keeps its split. A re-import that adds cases places
  only the new ones, so nothing ever moves from ``test`` into ``tune``. ``--fresh`` ignores the
  committed file and deals every case again.

``python -m concierge.evals split --golden v3`` prints the split and exits 1 when the committed
file is missing or stale; ``--write`` writes it. ``--split <name>`` on a run, ``diff`` and
``report`` reads it back (:func:`load_split`, :func:`restrict_record`).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from concierge.evals.records import RunRecord

#: The split names, in order. ``tune`` is what a change may be tuned against, ``select`` decides
#: between candidates, ``test`` is scored once for the final number.
SPLITS: tuple[str, ...] = ("tune", "select", "test")
FRACTIONS: dict[str, float] = {"tune": 0.4, "select": 0.3, "test": 0.3}
SEED = 20261215
RUNNABLE = "stub_now"
FILENAME = "splits.json"


def case_group(case_id: str) -> str:
    """The stratum of a case: its id prefix (``BK-01`` -> ``BK``)."""
    return case_id.split("-", 1)[0]


def _targets(total: int, fractions: Mapping[str, float]) -> dict[str, int]:
    """Overall split sizes summing to ``total`` (largest remainder, ties in split order)."""
    exact = {s: total * fractions[s] for s in SPLITS}
    sizes = {s: int(exact[s]) for s in SPLITS}
    for s in sorted(SPLITS, key=lambda s: (-(exact[s] - sizes[s]), SPLITS.index(s))):
        if sum(sizes.values()) >= total:
            break
        sizes[s] += 1
    return sizes


def _quotas(groups: Mapping[str, int], fractions: Mapping[str, float]) -> dict[str, dict[str, int]]:
    """Per group, how many of its cases each split gets (see the module docstring)."""
    target = _targets(sum(groups.values()), fractions)
    quotas = {g: {s: int(n * fractions[s]) for s in SPLITS} for g, n in groups.items()}
    placed = Counter({s: sum(q[s] for q in quotas.values()) for s in SPLITS})
    for group in sorted(groups):
        bumped: set[str] = set()
        while sum(quotas[group].values()) < groups[group]:
            n = groups[group]
            choice = max(
                (s for s in SPLITS if s not in bumped),
                key=lambda s: (
                    target[s] - placed[s],
                    n * fractions[s] - quotas[group][s],
                    -SPLITS.index(s),
                ),
            )
            quotas[group][choice] += 1
            placed[choice] += 1
            bumped.add(choice)
    return quotas


def make_split(
    cases: Sequence[Mapping[str, Any]],
    *,
    golden_set: str,
    seed: int = SEED,
    fractions: Mapping[str, float] = FRACTIONS,
    previous: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The split document for ``cases`` (``cases.json``'s ``cases``). ``previous`` (a committed
    split document) keeps every still-runnable case where it already is."""
    runnable = sorted(c["case_id"] for c in cases if c["runnability"]["status"] == RUNNABLE)
    not_runnable = {
        c["case_id"]: c["runnability"]["status"]
        for c in sorted(cases, key=lambda c: c["case_id"])
        if c["runnability"]["status"] != RUNNABLE
    }
    by_group: dict[str, list[str]] = {}
    for case_id in runnable:
        by_group.setdefault(case_group(case_id), []).append(case_id)
    quotas = _quotas({g: len(ids) for g, ids in by_group.items()}, fractions)
    runnable_ids = set(runnable)
    kept = {
        case_id: name
        for name, ids in ((previous or {}).get("splits") or {}).items()
        for case_id in ids
        if case_id in runnable_ids and name in SPLITS
    }
    assigned: dict[str, str] = {}
    for group in sorted(by_group):
        counts = Counter(kept[c] for c in by_group[group] if c in kept)
        fresh = [c for c in by_group[group] if c not in kept]
        random.Random(f"{seed}:{group}").shuffle(fresh)
        for case_id in fresh:
            name = max(SPLITS, key=lambda s: (quotas[group][s] - counts[s], -SPLITS.index(s)))
            counts[name] += 1
            assigned[case_id] = name
        assigned.update({c: kept[c] for c in by_group[group] if c in kept})
    splits = {s: sorted(c for c, name in assigned.items() if name == s) for s in SPLITS}
    groups = {
        g: {s: sum(1 for c in ids if assigned[c] == s) for s in SPLITS}
        for g, ids in sorted(by_group.items())
    }
    notes = [
        f"group {g} has {len(ids)} runnable case(s): it cannot be in every split"
        for g, ids in sorted(by_group.items())
        if any(groups[g][s] == 0 for s in SPLITS)
    ]
    return {
        "golden_set": golden_set,
        "generator": f"python -m concierge.evals split --golden {golden_set} --write",
        "seed": seed,
        "fractions": {s: fractions[s] for s in SPLITS},
        "stratified_by": "case id prefix",
        "runnable_status": RUNNABLE,
        "sizes": {s: len(splits[s]) for s in SPLITS},
        "splits": splits,
        "groups": groups,
        "not_runnable": not_runnable,
        "notes": notes,
    }


# --------------------------------------------------------------------------------- reading


def split_path(golden_set: str) -> Path:
    from concierge.evals.grading.golden import golden_dir

    return golden_dir(golden_set) / FILENAME


def load_splits(golden_set: str) -> dict[str, Any]:
    """The committed split document of a golden set (``ValueError`` when there is none)."""
    path = split_path(golden_set)
    if not path.is_file():
        raise ValueError(
            f"golden set {golden_set!r} has no {FILENAME}; run "
            f"'python -m concierge.evals split --golden {golden_set} --write'"
        )
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def split_of(document: Mapping[str, Any]) -> dict[str, str]:
    """``case_id -> split name`` for every split case."""
    return {case_id: name for name, ids in document["splits"].items() for case_id in ids}


def load_split(golden_set: str, name: str) -> set[str]:
    """The case ids of one split (``ValueError`` on an unknown name)."""
    if name not in SPLITS:
        raise ValueError(f"unknown split {name!r}; expected one of {', '.join(SPLITS)}")
    return set(load_splits(golden_set)["splits"][name])


def record_golden_set(*records: RunRecord) -> str | None:
    """The golden set every record was run on (its ``golden_vN`` tag), or ``None``."""
    found = set()
    for record in records:
        sets = {t.removeprefix("golden_") for t in record.tags if re.fullmatch(r"golden_v\d+", t)}
        if len(sets) != 1:
            return None
        found |= sets
    return found.pop() if len(found) == 1 else None


def restrict_record(record: RunRecord, names: Collection[str]) -> RunRecord:
    """The record with only the scenarios named in ``names``. A record-level pooled summary no
    longer describes the kept scenarios, so it is dropped (readers fall back to per-scenario
    samples); ``passed`` is recomputed over the kept ones."""
    wanted = set(names)
    outcomes = [o for o in record.scenario_outcomes if o.scenario_name in wanted]
    if len(outcomes) == len(record.scenario_outcomes):
        return record
    return replace(
        record,
        scenario_names=[n for n in record.scenario_names if n in wanted],
        scenario_outcomes=outcomes,
        passed=all(o.passed for o in outcomes),
        summary=None,
    )


# --------------------------------------------------------------------------------- CLI


def format_split(document: Mapping[str, Any]) -> str:
    sizes = document["sizes"]
    lines = [
        f"golden set {document['golden_set']}: seed {document['seed']}, "
        + ", ".join(f"{s} {sizes[s]}" for s in SPLITS)
        + f" ({sum(sizes.values())} runnable, {len(document['not_runnable'])} not runnable)",
        "",
        "| Group | " + " | ".join(SPLITS) + " | Total |",
        "| --- | " + " | ".join("---:" for _ in SPLITS) + " | ---: |",
    ]
    for group, counts in document["groups"].items():
        cells = " | ".join(str(counts[s]) for s in SPLITS)
        lines.append(f"| {group} | {cells} | {sum(counts.values())} |")
    lines.extend(f"note: {note}" for note in document["notes"])
    return "\n".join(lines)


def split_main(argv: list[str]) -> int:
    """``python -m concierge.evals split --golden v3 [--write] [--fresh] [--seed N]``. Exit 0 when
    the committed split is current (or was just written), 1 when it is missing or stale, 2 on bad
    input."""
    from concierge.evals.grading.golden import golden_dir

    parser = argparse.ArgumentParser(
        prog="python -m concierge.evals split",
        description="Make or check the committed tune/select/test case split of a golden set.",
    )
    parser.add_argument("--golden", required=True, metavar="SET", help="The golden set, e.g. v3.")
    parser.add_argument("--write", action="store_true", help=f"Write golden/<set>/{FILENAME}.")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Deal every case again, ignoring the committed split (moves cases between splits).",
    )
    parser.add_argument("--seed", type=int, default=None, help=f"Default: committed, else {SEED}.")
    args = parser.parse_args(argv)
    try:
        directory = golden_dir(args.golden)
        cases = json.loads((directory / "cases.json").read_text(encoding="utf-8"))["cases"]
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    path = directory / FILENAME
    committed = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    seed = args.seed if args.seed is not None else (committed or {}).get("seed", SEED)
    document = make_split(
        cases,
        golden_set=args.golden,
        seed=seed,
        previous=None if args.fresh else committed,
    )
    print(format_split(document))
    if args.write:
        path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {path}")
        return 0
    if committed != document:
        print(
            f"\n{path} is {'stale' if committed else 'missing'}: rerun with --write",
            file=sys.stderr,
        )
        return 1
    print(f"\n{path} is current")
    return 0
