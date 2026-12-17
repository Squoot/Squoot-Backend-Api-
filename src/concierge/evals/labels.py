"""Create blind review queues and turn finalized labels into calibration input (FR-058)."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from typing import Any
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from concierge.evals.grading import golden
from concierge.evals.grading.judge import reference_for, transcript
from concierge.evals.grading.xlsx import read_workbook
from concierge.evals.triage import (
    AUDIT_COLUMNS,
    RecordedAttempt,
    audit_values,
    judge_checks,
    recorded_attempts,
    triage,
)

_SPLITS = ("pilot", "holdout")
_DECIDED = ("PASS", "FAIL")
_VERDICTS = (*_DECIDED, "NA", "UNRESOLVED")
_QUEUE = "Label Queue"
_QUEUE_COLUMNS = (
    "Review ID",
    "Split",
    "Check",
    "Case",
    "Rep",
    "Evidence",
    "Reviewer A Verdict",
    "Reviewer B Verdict",
    "Turn",
    "Reason",
    "Final Verdict",
    "Rubric Version",
)
_REVIEW_FIELDS = _QUEUE_COLUMNS[:5] + _QUEUE_COLUMNS[6:]


@dataclass(frozen=True)
class _Item:
    attempt: RecordedAttempt
    check: dict[str, Any]

    @property
    def case_id(self) -> str:
        return self.attempt.case_id

    @property
    def check_id(self) -> str:
        return str(self.check["id"])

    @property
    def verdict(self) -> str:
        return str(self.check["value"])

    @property
    def key(self) -> tuple[str, int, str]:
        return self.case_id, self.attempt.repetition, self.check_id


def _items(record: dict[str, Any], checks: Sequence[str]) -> list[_Item]:
    items: list[_Item] = []
    for attempt in recorded_attempts(record):
        if attempt.error is not None or not (attempt.grade.get("run") or {}).get("events"):
            continue
        by_check: dict[str, dict[str, Any]] = {}
        for check in judge_checks(attempt.grade):
            check_id = check["id"]
            if check_id in checks and (
                check_id not in by_check or check.get("source") == "catalog"
            ):
                # The workbook unit is one check ID per attempt. Prefer the shared rubric
                # wording when a case-specific criterion has the same ID.
                by_check[check_id] = check
        items.extend(_Item(attempt, c) for c in by_check.values() if c.get("value") in _DECIDED)
    return sorted(items, key=lambda item: item.key)


def _can_fill(
    needs: Sequence[int], sizes: Counter[str], owners: dict[str, int], case_id: str, split: int
) -> bool:
    """Can the remaining items meet both quotas if this case goes to this split?"""
    unassigned = []
    fixed = [0, 0]
    for case, size in sizes.items():
        owner = split if case == case_id else owners.get(case)
        if owner is None:
            unassigned.append(size)
        else:
            fixed[owner] += size
    # The candidate fills one slot and uses one item in the assigned case.
    fixed[split] -= 1
    lower = max(0, needs[0] - fixed[0])
    upper = sum(unassigned) - max(0, needs[1] - fixed[1])
    if upper < lower:
        return False
    if lower == 0:
        return True
    # Bit i is set when some subset of the free cases has capacity i for pilot.
    capacities = 1
    for size in unassigned:
        capacities |= capacities << size
    return bool((capacities >> lower) & ((1 << (upper - lower + 1)) - 1))


def _sample(items: list[_Item], pilot: int, holdout: int, seed: int) -> list[tuple[str, _Item]]:
    """Fill exact split sizes, preferring equal verdict and then equal check counts."""
    if min(pilot, holdout) < 0 or pilot + holdout == 0:
        raise ValueError("provide nonnegative split sizes and request at least one item")
    if pilot + holdout > len(items):
        raise ValueError(
            f"requested {pilot + holdout} items, found {len(items)} decided checks with saved runs "
            "(use a --golden --judge --trace record)"
        )
    rng = random.Random(seed)
    remaining = items.copy()
    rng.shuffle(remaining)
    queues: list[list[_Item]] = [[], []]
    slots = [pilot, holdout]
    owners: dict[str, int] = {}
    sizes = Counter(item.case_id for item in items)
    while any(slots):
        for split in range(len(slots)):
            if slots[split] == 0:
                continue
            slots[split] -= 1
            queue = queues[split]
            verdicts = Counter(item.verdict for item in queue)
            checks = Counter(item.check_id for item in queue)
            strata = Counter((item.check_id, item.verdict) for item in queue)
            eligible = [item for item in remaining if owners.get(item.case_id, split) == split]
            available = Counter((item.check_id, item.verdict) for item in eligible)
            eligible.sort(
                key=lambda item: (
                    verdicts[item.verdict],
                    checks[item.check_id],
                    strata[item.check_id, item.verdict],
                    available[item.check_id, item.verdict],
                    item.case_id in owners,
                )
            )
            item = next(
                (i for i in eligible if _can_fill(slots, sizes, owners, i.case_id, split)), None
            )
            if item is None:
                raise ValueError("cannot fill the requested split sizes with case-disjoint items")
            queue.append(item)
            owners[item.case_id] = split
            remaining.remove(item)
            sizes[item.case_id] -= 1
    for queue in queues:
        rng.shuffle(queue)
    return [(split, item) for split, queue in zip(_SPLITS, queues, strict=True) for item in queue]


def _write_sheet(
    workbook: Any,
    name: str,
    headings: Sequence[str],
    widths: Sequence[int],
    rows: Iterable[Sequence[str | int | None]],
    *,
    height: int = 30,
) -> Any:
    sheet = workbook.add_worksheet(name)
    sheet.hide_gridlines(2)
    sheet.freeze_panes(1, 1)
    header = workbook.add_format({"bold": True, "font_color": "white", "bg_color": "#174661"})
    body = workbook.add_format({"text_wrap": True, "valign": "top"})
    for col, width in enumerate(widths):
        sheet.set_column(col, col, width, body)
    sheet.set_default_row(height)
    sheet.set_row(0, 24)
    sheet.write_row(0, 0, headings, header)
    last = 0
    for last, values in enumerate(rows, start=1):
        sheet.write_row(last, 0, values)
    sheet.autofilter(0, 0, last, len(headings) - 1)
    return sheet


def _record(path: Path) -> tuple[dict[str, Any], str]:
    data = path.read_bytes()
    record = json.loads(data)
    if not isinstance(record, dict) or not isinstance(record.get("scenario_outcomes"), list):
        raise ValueError(f"{path} must be an eval run record")
    return record, sha256(data).hexdigest()


def _sample_rows(
    sample: list[tuple[str, _Item]],
) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    queue, evidence, results = [], [], []
    cases: dict[str, dict[str, Any]] = {}
    for number, (split, item) in enumerate(sample, start=1):
        grade = item.attempt.grade
        golden_set = grade.get("golden_set") or "v3"
        if golden_set not in cases:
            cases[golden_set] = golden.load_cases(golden_set)
        case = cases[golden_set][item.case_id]
        reference_label, reference = reference_for(golden_set, case, item.check_id)
        review_id = f"L{number:03d}"
        actual = transcript(grade["run"])
        if not actual:
            raise ValueError(f"{item.key}: saved run renders an empty transcript")
        queue.append((review_id, split, item.check_id, item.case_id, item.attempt.repetition))
        evidence.append(
            (
                review_id,
                case.get("scenario", ""),
                item.check.get("question") or "",
                case.get("fixture", ""),
                actual,
                reference_label + "\n" + reference if reference else "",
            )
        )
        results.append(
            (
                *queue[-1],
                item.verdict,
                item.check.get("evidence") or "",
                item.check.get("detail") or "",
            )
        )
    return queue, evidence, results


def export_labels(
    record_path: Path, out: Path, *, checks: Sequence[str], pilot: int, holdout: int, seed: int
) -> None:
    """Write the blind queue and its audit from a judged record with saved transcripts."""
    if not checks:
        raise ValueError("supply at least one check ID")
    if out.suffix.lower() != ".xlsx" or out.resolve() == record_path.resolve():
        raise ValueError("--out must be an .xlsx file separate from the source record")
    try:
        xlsxwriter = import_module("xlsxwriter")
    except ModuleNotFoundError as exc:
        if exc.name != "xlsxwriter":
            raise
        raise ValueError("label export needs XlsxWriter. Run with uv run --extra labels.") from exc

    record, digest = _record(record_path)
    sample = _sample(_items(record, checks), pilot, holdout, seed)
    queue, evidence, results = _sample_rows(sample)
    audit = [audit_values(row) for row in triage(record)]
    judge_stamps = {
        (str(j.get("judge_model") or ""), str(j.get("prompt_sha") or ""))
        for _, item in sample
        for j in (item.attempt.grade["judge"],)
    }
    if len(judge_stamps) != 1:
        raise ValueError("selected checks have multiple judge models or prompt SHAs")
    model, prompt_sha = next(iter(judge_stamps))
    meta = [
        ("record_path", str(record_path.resolve())),
        ("record_sha256", digest),
        ("run_id", record["run_id"]),
        ("git_commit", record.get("git_commit")),
        ("judge_model", model),
        ("judge_prompt_sha", prompt_sha),
        ("seed", seed),
        ("checks", ", ".join(checks)),
        ("pilot", pilot),
        ("holdout", holdout),
    ]
    for heading, rows in (("Evidence", evidence), ("Baseline Audit", audit)):
        for number, values in enumerate(rows, start=2):
            if any(isinstance(value, str) and len(value) > 32767 for value in values):
                raise ValueError(f"{heading} row {number} exceeds Excel's cell text limit")
    options = {"strings_to_formulas": False, "strings_to_urls": False}
    try:
        with xlsxwriter.Workbook(out, options) as workbook:
            labels = _write_sheet(
                workbook,
                _QUEUE,
                _QUEUE_COLUMNS,
                (13, 12, 10, 12, 7, 15, 21, 21, 8, 55, 16, 19),
                queue,
            )
            readings = _write_sheet(
                workbook,
                "Evidence",
                (
                    "Review ID",
                    "Scenario",
                    "Check Wording",
                    "Fixture Facts",
                    "Recorded Dialogue",
                    "Reference",
                ),
                (13, 45, 55, 65, 100, 72),
                evidence,
                height=240,
            )
            for row, values in enumerate(queue, start=1):
                labels.write_url(row, 5, f"internal:Evidence!A{row + 1}", string="Read evidence")
                readings.write_url(row, 0, f"internal:'{_QUEUE}'!A{row + 1}", string=values[0])
            for heading in ("Reviewer A Verdict", "Reviewer B Verdict", "Final Verdict"):
                col = _QUEUE_COLUMNS.index(heading)
                labels.data_validation(
                    1, col, len(queue), col, {"validate": "list", "source": list(_VERDICTS)}
                )
            _write_sheet(
                workbook,
                "Baseline Audit",
                AUDIT_COLUMNS,
                (12, 7, 11, 21, 23, 23, 62, 20, 45),
                audit,
            ).hide()
            _write_sheet(
                workbook,
                "Judge Results",
                (*_QUEUE_COLUMNS[:5], "Judge Verdict", "Judge Evidence", "Judge Reason"),
                (13, 12, 10, 12, 7, 15, 70, 60),
                results,
                height=60,
            ).hide()
            _write_sheet(workbook, "Meta", ("Field", "Value"), (24, 110), meta)
    except xlsxwriter.exceptions.XlsxWriterException as exc:
        raise ValueError(str(exc)) from exc


def _decisions(queue: list[list[str]]) -> list[tuple[str, dict[str, str]]]:
    if not queue or any(field not in queue[0] for field in _REVIEW_FIELDS):
        raise ValueError(f"{_QUEUE} is missing required columns")
    columns = {field: queue[0].index(field) for field in _REVIEW_FIELDS}
    seen = set()
    decisions = []
    for number, cells in enumerate(queue[1:], start=2):
        row = {
            field: cells[col].strip() if col < len(cells) else "" for field, col in columns.items()
        }
        final = row["Final Verdict"].upper()
        if not final:
            continue
        location = f"{_QUEUE} row {number} ({row['Review ID']})"
        for field in ("Reason", "Rubric Version"):
            if not row[field]:
                raise ValueError(f"{location}: final verdict requires {field}")
        if final not in _VERDICTS:
            raise ValueError(f"{location}: invalid final verdict {final!r}")
        if final in _DECIDED:
            review_id = row["Review ID"]
            if not review_id or review_id in seen or row["Split"] not in _SPLITS:
                raise ValueError(f"{location}: need a unique Review ID and a valid Split")
            seen.add(review_id)
            row["Final Verdict"] = final
            decisions.append((location, row))
    return decisions


def import_labels(path: Path, out: Path) -> int:
    """Read final decisions and render transcripts from the source record pinned in Meta."""
    sheets = read_workbook(path)
    meta = dict(row[:2] for row in sheets.get("Meta", [])[1:] if len(row) >= 2)
    if not meta.get("record_path") or not meta.get("record_sha256"):
        raise ValueError("Meta is missing the source record path or SHA-256")
    source = path.parent / meta["record_path"]
    if out.resolve() in (path.resolve(), source.resolve()):
        raise ValueError("--out must be separate from the workbook and source record")
    record, digest = _record(source)
    if digest != meta["record_sha256"] or record.get("run_id") != meta.get("run_id"):
        raise ValueError(f"{source} does not match the source run pinned in Meta")
    items = {item.key: item for item in _items(record, meta.get("checks", "").split(", "))}
    identities = {
        cells[0]: cells[1:5] for cells in sheets.get("Judge Results", [])[1:] if len(cells) >= 5
    }
    verdicts = []
    for location, row in _decisions(sheets.get(_QUEUE, [])):
        if identities.get(row["Review ID"]) != [row[k] for k in _QUEUE_COLUMNS[1:5]]:
            raise ValueError(
                f"{location}: split, check, case and rep must match the exported queue"
            )
        try:
            key = row["Case"], int(row["Rep"]), row["Check"]
            item = items[key]
        except (KeyError, ValueError) as exc:
            raise ValueError(
                f"{location}: case, rep and check do not identify a judged item"
            ) from exc
        reviewer_a = row["Reviewer A Verdict"].upper()
        reviewer_b = row["Reviewer B Verdict"].upper()
        verdicts.append(
            {
                "case_id": item.case_id,
                "check_id": item.check_id,
                "verdict": row["Final Verdict"],
                "transcript": transcript(item.attempt.grade["run"]),
                "split": row["Split"],
                "review_id": row["Review ID"],
                "rubric_version": row["Rubric Version"],
                "reviewer_agreement": reviewer_a in _VERDICTS and reviewer_a == reviewer_b,
            }
        )
    out.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in verdicts), encoding="utf-8"
    )
    return len(verdicts)


def label_main(argv: list[str]) -> int:
    """Route workbook export and owner verdict import."""
    parser = argparse.ArgumentParser(prog="python -m concierge.evals label")
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export", help="sample judged checks into a blind workbook")
    export.add_argument("record", type=Path)
    export.add_argument("--checks", required=True)
    export.add_argument("--pilot", required=True, type=int)
    export.add_argument("--holdout", required=True, type=int)
    export.add_argument("--seed", required=True, type=int)
    export.add_argument("--out", required=True, type=Path)
    load = sub.add_parser("import", help="write finalized labels to JSONL")
    load.add_argument("workbook", type=Path)
    load.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            checks = tuple(dict.fromkeys(c.strip() for c in args.checks.split(",") if c.strip()))
            export_labels(
                args.record,
                args.out,
                checks=checks,
                pilot=args.pilot,
                holdout=args.holdout,
                seed=args.seed,
            )
            print(f"Wrote {args.pilot + args.holdout} review items to {args.out}")
        else:
            count = import_labels(args.workbook, args.out)
            print(f"Wrote {count} finalized verdicts to {args.out}")
    except (OSError, ValueError, KeyError, BadZipFile, ParseError) as exc:
        parser.error(str(exc))
    return 0
