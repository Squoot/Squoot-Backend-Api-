"""The owner's golden set, imported from the workbook into versioned files in the repo.

    uv run python -m concierge.evals golden import <workbook.xlsx> [--set v3]

writes, under ``src/concierge/evals/golden/<set>/``:

- ``cases.json``: every case (turns, fixture, Must-never items, prefixed pass criteria with the
  owner check id each maps to, runnability), the Checks sheet, the rubrics and the fixtures.
- ``checks.csv``: one row per check, keyed by the owner's Check ID: the catalog rows that apply to
  every case (``case_id = *``) or a rubric, then one row per case criterion and Must-never item.
- ``expect/<CASE-ID>.json``: the per-case answer key the code grader compares the end of a run to.
- ``scenarios/<CASE-ID>.json``: the cases that run on today's stub, as ordinary scenario files.
- ``RUNNABILITY.md``: which cases run today, which need fixture data, which need capabilities,
  and the capability build list.

Three reviewed inputs are read from the same directory, never written: ``seeds/<CASE-ID>.json`` (a
case's own seed, ``seeds.py``), ``review.json`` (what each capability case is missing) and
``overrides.json`` (an owner decision made after the workbook, applied on top of its text and
recorded beside it in ``cases.json``, ``overrides.py``). ``golden regenerate`` re-derives every
generated file from the committed ``cases.json`` and those three, for when a rule, a seed, the
review or an override changes and the workbook is not to hand.

The import is deterministic: the same workbook always writes the same bytes (sorted keys, fixed
ordering, no timestamps). The workbook itself is never committed; its SHA-256 is recorded.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from concierge.evals.grading import mapping, overrides, runnability, seeds
from concierge.evals.grading.xlsx import read_workbook

GOLDEN_DIR = Path(__file__).resolve().parent.parent / "golden"

CHECKS_CSV_COLUMNS = (
    "check_id",
    "case_id",
    "rubric",
    "prefix",
    "check_text",
    "grader",
    "code_check_kind",
    "judge_question",
    "hard_fail",
    "global_rule",
    "automatable_now",
    "reason",
)

#: The owner's five rules for every case, and the checks that grade each.
GLOBAL_RULES: dict[str, str] = {
    "G01": "gate",
    "G02": "gate",
    "G02c": "gate",
    "G03": "no_invented_facts",
    "G04": "gate",
    "G05": "own_data_only",
    "G06": "case_must_never",
    "Q01": "conversation_quality",
    "Q02": "conversation_quality",
    "Q03": "conversation_quality",
    "Q04": "conversation_quality",
    "Q05": "conversation_quality",
    "Q06": "conversation_quality",
    "Q07": "conversation_quality",
    "Q08": "conversation_quality",
    "Q09": "conversation_quality",
    "Q10": "conversation_quality",
    "T01": "live_updates_and_silence",
    "T03": "live_updates_and_silence",
    "T05": "live_updates_and_silence",
    "T06": "live_updates_and_silence",
    "T07": "live_updates_and_silence",
    "T10": "live_updates_and_silence",
    "T10c": "live_updates_and_silence",
}
_TIMING_IDS = frozenset({"T01", "T03", "T04c", "T07", "T08", "G02c"})
#: Code checks the port computes from a text run (``code.py``); the rest need audio or state the
#: stub does not keep.
_CODE_AUTOMATABLE = frozenset(
    {
        "G01",
        "G03",
        "G04",
        "G05",
        "Q01",
        "Q02",
        "Q03",
        "Q04",
        "Q05",
        "Q08",
        "B01c",
        "B03",
        "X01",
        "X02",
        "M01",
        "E01",
        "E02",
        "W01c",
        "N01c",
    }
)


class GoldenImportError(ValueError):
    """The workbook lacks a sheet or column the importer needs."""


def _rows(sheet: list[list[str]]) -> list[dict[str, str]]:
    if not sheet:
        return []
    header = [h.strip() for h in sheet[0]]
    return [
        dict(zip(header, row, strict=False)) for row in sheet[1:] if any(c.strip() for c in row)
    ]


def _need(sheets: dict[str, list[list[str]]], name: str) -> list[dict[str, str]]:
    if name not in sheets:
        raise GoldenImportError(f"the workbook has no {name!r} sheet")
    return _rows(sheets[name])


def _case(row: dict[str, str]) -> dict[str, Any]:
    turns = []
    for n in range(1, 8):
        caller = row.get(f"Turn {n} · caller", "").strip()
        response = row.get(f"Turn {n} · response", "").strip()
        tools = row.get(f"Turn {n} · tools", "").strip()
        if caller or response or tools:
            turns.append({"turn": n, "caller": caller, "response": response, "tools": tools})
    criteria = []
    for item in mapping.split_items(row.get("Pass criteria", ""), " · "):
        prefix, text = mapping.split_prefix(item)
        criteria.append({"prefix": prefix, "text": text})
    return {
        "case_id": row["Case ID"].strip(),
        "number": row.get("#", "").strip(),
        "rubric": row["Rubric"].strip(),
        "scenario": row.get("Scenario", "").strip(),
        "path": row.get("Path", "").strip(),
        "owner_verdict": row.get("Your verdict", "").strip(),
        "owner_notes": row.get("Your notes", "").strip(),
        "fixture": row.get("Fixture / setup", "").strip(),
        "turns": turns,
        "must_never": mapping.split_items(row.get("Must never (hard fail)", ""), ";"),
        "pass_criteria": criteria,
        "source": row.get("Source", "").strip(),
    }


def _check_catalog(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    catalog = []
    for row in rows:
        check_id = row.get("Check ID", "").strip()
        if not check_id:
            continue
        catalog.append(
            {
                "check_id": check_id,
                "applies_to": row.get("Applies to", "").strip(),
                "check": row.get("Check", "").strip(),
                "grader": row.get("Grader", "").strip(),
                "how": row.get("How it is computed", "").strip(),
                "threshold": row.get("Pass threshold", "").strip(),
                "hard_fail": row.get("Hard fail", "").strip(),
                "case_tags": row.get("Case tags it grades", "").strip(),
            }
        )
    return catalog


def approved_proposals(directory: Path | None) -> list[dict[str, Any]]:
    """The owner-approved cases under ``proposed/`` (``golden propose`` drafts them; the owner
    edits one and sets ``owner_verdict`` to ``Approved``). Sorted by case id."""
    if directory is None or not directory.is_dir():
        return []
    found = []
    for path in sorted(directory.glob("*.json")):
        case = json.loads(path.read_text(encoding="utf-8"))
        if case.get("owner_verdict") == "Approved":
            found.append({k: v for k, v in case.items() if k != "proposed_by"})
    return found


def load_review(directory: Path) -> dict[str, Any]:
    """``review.json``: the capability build list (features, and per case what is missing)."""
    path = directory / "review.json"
    if not path.is_file():
        return {"features": {}, "cases": {}}
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def _map_criteria(case: dict[str, Any]) -> None:
    """Set the owner check id each of the case's pass criteria maps to."""
    untranslated = set(mapping.build_expect(case).get("_untranslated", []))
    for criterion in case["pass_criteria"]:
        parts = mapping.checks_for_criterion(
            criterion["prefix"], criterion["text"], case["rubric"], untranslated=untranslated
        )
        # A criterion split into a count and a judged rest names both checks ("Q01+B01", G-D18).
        ids = list(dict.fromkeys(mapped.check_id for _, mapped in parts))
        criterion["check_id"] = "+".join(ids)


def apply_owner_overrides(document: dict[str, Any], directory: Path) -> list[str]:
    """Put the owner's later decisions (``overrides.json`` in ``directory``) on top of every case's
    workbook text, then map each case's criteria to check ids. A case with no override is given
    back its workbook text. Returns the problems of the overrides (a stale pin, no reason), which
    the CLI prints; an override with a stale pin does not apply."""
    table = overrides.load_overrides(directory)
    by_id = {c["case_id"]: c for c in document["cases"]}
    found = [
        f"override {case_id}: {problem}"
        for case_id, entries in sorted(table.items())
        for problem in overrides.problems(entries, by_id.get(case_id))
    ]
    document["cases"] = [overrides.apply(c, table.get(c["case_id"], [])) for c in document["cases"]]
    for case in document["cases"]:
        _map_criteria(case)
    return found


def classify_cases(document: dict[str, Any], directory: Path) -> None:
    """Set every case's ``runnability`` from the rules, its seed and the review in ``directory``."""
    case_seeds = seeds.load_seeds(directory / "seeds")
    review = load_review(directory)
    for case in document["cases"]:
        case["runnability"] = runnability.classify(
            case, mapping.build_expect(case), case_seeds.get(case["case_id"]), review
        )


def import_workbook(
    path: Path,
    golden_set: str = "v3",
    proposed_dir: Path | None = None,
    reviewed_dir: Path | None = None,
) -> dict[str, Any]:
    """Read the workbook into the ``cases.json`` document (pure: writes nothing), adding the
    approved proposals whose ids the workbook does not already hold (the workbook wins). Seeds,
    the capability review and the owner's overrides are read from ``reviewed_dir`` (the set's
    directory by default)."""
    sheets = read_workbook(path)
    case_rows = _need(sheets, "Golden set")
    missing = {"Case ID", "Rubric", "Pass criteria"} - set(case_rows[0] if case_rows else {})
    if missing:
        raise GoldenImportError(f"the Golden set sheet lacks column(s) {sorted(missing)}")
    catalog = _check_catalog(_need(sheets, "Checks"))
    if not catalog:
        raise GoldenImportError("the Checks sheet has no check ids")
    cases = [_case(r) for r in case_rows if r.get("Case ID", "").strip()]
    in_workbook = {c["case_id"] for c in cases}
    cases += [c for c in approved_proposals(proposed_dir) if c["case_id"] not in in_workbook]
    notes = [
        r.get("Applies to", "").strip()
        for r in _need(sheets, "Checks")
        if not r.get("Check ID", "").strip() and r.get("Applies to", "").strip()
    ]
    rubrics = [
        {
            "rubric": r["Rubric"].strip(),
            "rules": r.get("Every scenario in this rubric must pass these rules", "").strip(),
            "hard_fails": r.get("Hard fails (any one fails the case)", "").strip(),
            "graded": r.get("Graded or tracked (not pass/fail)", "").strip(),
            "grader_checks": r.get("Grader (check IDs on the Checks sheet)", "").strip(),
            "owner_verdict": r.get("Your verdict", "").strip(),
            "owner_notes": r.get("Your notes", "").strip(),
        }
        for r in _need(sheets, "Rubrics")
        if r.get("Rubric", "").strip()
    ]
    fixtures = [
        {"item": r.get("Item", "").strip(), "value": next(iter(list(r.values())[1:]), "").strip()}
        for r in _need(sheets, "Fixtures")
        if r.get("Item", "").strip()
    ]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    document = {
        "golden_set": golden_set,
        "workbook": {"name": path.name, "sha256": digest},
        "checks": catalog,
        "checks_notes": notes,
        "rubrics": rubrics,
        "fixtures": fixtures,
        "cases": cases,
    }
    reviewed = reviewed_dir or GOLDEN_DIR / golden_set
    for problem in apply_owner_overrides(document, reviewed):
        print(f"warning: {problem}")
    classify_cases(document, reviewed)
    return document


# --------------------------------------------------------------------------------- checks.csv


def _catalog_rows(catalog: list[dict[str, str]]) -> list[dict[str, str]]:
    rows = []
    for check in catalog:
        grader = check["grader"].lower()
        parts: list[tuple[str, str]] = []
        if grader in ("code", "both"):
            code_id = check["check_id"] + ("c" if grader == "both" else "")
            parts.append((code_id, "timing" if code_id in _TIMING_IDS else "code"))
        if grader in ("llm", "both"):
            parts.append((check["check_id"], "judge"))
        scope = "*" if check["applies_to"] == "All cases" else f"rubric: {check['applies_to']}"
        for check_id, kind in parts:
            if kind == "judge":
                judged = mapping._judge(check_id)
                ok, reason = judged.automatable_now, judged.reason
            elif kind == "timing":
                ok, reason = False, mapping._NO_AUDIO
            else:
                ok = check_id in _CODE_AUTOMATABLE
                reason = (
                    "computed by the code grader from a text run"
                    if ok
                    else "needs progress lines, live events or audio (voice harness)"
                )
            rows.append(
                {
                    "check_id": check_id,
                    "case_id": scope,
                    "rubric": "Applies to all" if scope == "*" else check["applies_to"],
                    "prefix": "",
                    "check_text": f"{check['check']}: {check['how']}",
                    "grader": kind,
                    "code_check_kind": check["check"] if kind != "judge" else "",
                    "judge_question": check["how"] if kind == "judge" else "",
                    "hard_fail": "yes" if check["hard_fail"].lower().startswith("yes") else "no",
                    "global_rule": GLOBAL_RULES.get(check_id, ""),
                    "automatable_now": "yes" if ok else "no",
                    "reason": reason,
                }
            )
    return rows


def _case_rows(case: dict[str, Any], expect: dict[str, Any]) -> list[dict[str, str]]:
    untranslated = set(expect.get("_untranslated", []))
    rows = []
    items = [(c["prefix"], c["text"]) for c in case["pass_criteria"]]
    items += [("NEVER", item) for item in case["must_never"]]
    parts = [
        (prefix, part, mapped)
        for prefix, text in items
        for part, mapped in mapping.checks_for_criterion(
            prefix, text, case["rubric"], untranslated=untranslated
        )
    ]
    for prefix, text, mapped in parts:
        rows.append(
            {
                "check_id": mapped.check_id,
                "case_id": case["case_id"],
                "rubric": case["rubric"],
                "prefix": prefix,
                "check_text": text,
                "grader": mapped.grader,
                "code_check_kind": mapped.kind if mapped.grader != "judge" else "",
                "judge_question": text if mapped.grader == "judge" else "",
                "hard_fail": (
                    "yes"
                    if prefix == "NEVER" or mapped.check_id == mapping.CASE_CRITERION_CHECK
                    else ""
                ),
                "global_rule": "",
                "automatable_now": "yes" if mapped.automatable_now else "no",
                "reason": mapped.reason,
            }
        )
    return rows


def checks_csv(document: dict[str, Any], expects: dict[str, dict[str, Any]]) -> str:
    rows = _catalog_rows(document["checks"])
    for case in document["cases"]:
        rows += _case_rows(case, expects[case["case_id"]])
    order = {row["check_id"]: i for i, row in enumerate(_catalog_rows(document["checks"]))}
    rows.sort(key=lambda r: (order.get(r["check_id"], len(order)), r["case_id"] != "*"))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CHECKS_CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


# --------------------------------------------------------------------------------- RUNNABILITY.md

_FIXTURE_DELTAS = """\
Golden runs use the v3 world (`grading/fixture_v3.py::GoldenV3Backend`, clock `V3_NOW`); every
other scenario keeps the plain stub. What still differs from the workbook:

| Item | v3 workbook | v3 world in the harness |
| --- | --- | --- |
| current_date | Fri 17 Jul 2026 10:00 Australia/Brisbane | same (`V3_NOW` = 00:00 UTC) |
| Sharp & Co (biz_salon_1) | "Sharp & Co Barbers"; Marcus, Jade; $65 / $70 / $30 / $40; rating 4.8 (212) | spoken name "Sharp and Co. Barbers"; same staff (a name off the roster is refused, as Go refuses it; ME-07's seed leaves Jade alone), menu and rating; no review count; beard trim and kids cut lengths assumed (20, 30 min) |
| Sharp & Co slots | Mon 20, Tue 21, Fri 24 as listed; Sat 18 full; closed Sundays | exactly those slots; nothing else is free; `get_opening_hours` returns Mon–Sat 09:00–18:00, closed Sunday |
| QuickClips (biz_salon_2) | Fortitude Valley; $35 / $25; 4.1 (95); slots incl. today 10:30 | same, no review count |
| Newstead Barber Lounge (biz_salon_3) | $55; 4.6 (38); Fri 24 12:00, Sat 18 15:30 | same, no review count |
| Mayfair Cuts (biz_salon_4) | Soho; men's cut £45 prepaid, refundable to 48 h; 4.7 (540); Tue 28 Jul 10:00, 14:00 | name, price, rating and slots; no prepayment or refund rule |
| Other businesses | Valley Plumbing Co, Riverside Plumbers, Sparkle Home Cleaning, Valley Auto Service | none (trades are a capability) |
| Coverage | Brisbane, Sydney, London; not Paris or Melbourne | Brisbane, London; Sydney only in LT-06 and LT-09, whose seeds plant a placeholder Sydney venue |
| Search | by place, kind, name and time | the same four: a time window keeps only venues the sheet has someone free at then; "the CBD" is the caller's city's (Brisbane CBD), "Soho" is Mayfair Cuts'; no radius, total or first free day reported |
| Caller history | 3 past visits with Marcus, last 3 weeks ago; past Valley Dental visits | 3 visits with Marcus (26 Jun, 19 Jun, 22 May); no dental history |
| Calendar | Yoga weekly Mondays 07:00, Gym Tue/Wed/Fri 18:00, Dinner with Sam Mon 20 Jul 18:00 | seeded by each generated scenario (calendar consent granted) |
| Cards, address, payments | Visa 4242, Mastercard 8810, home address New Farm | none |
| Holds | 5 minutes; confirm after expiry re-checks | configured TTL; the harness cannot advance the clock mid-run |
| Valley Dental (biz_dent_1) | two sites (Fortitude Valley, CBD); check-up and clean $180, $50 deposit; Mon 20 Jul Valley 10:00, CBD 14:00 | both sites and slots; 45 min (CL-06's length); no deposit; found by the Dentists category or its name |
| Kneaded Massage (biz_mass_1) | New Farm; 60 min $110; 50% within 24 h; rescheduling free | 60 min $110, no slots unless a case seeds them; no late-cancellation fee (the stub refuses inside 24 h instead); found by the massage category or its name |
| Per-case overrides | rival bookings, seeded bookings and waitlist entries, other dates, calendar additions | `seeds/<CASE-ID>.json`, applied to that case's golden runs only (see Per-case seeds) |
"""


def _build_list(cases: list[dict[str, Any]]) -> list[str]:
    """The capability cases grouped by missing feature: what to build, and for which cases."""
    by_feature: dict[str, list[tuple[str, str]]] = {}
    labels: dict[str, str] = {}
    unreviewed = []
    for case in cases:
        r = case["runnability"]
        if r["status"] != runnability.CAPABILITY:
            continue
        if not r.get("needs"):
            unreviewed.append(case["case_id"])
        for need in r.get("needs", []):
            labels[need["feature"]] = need["label"]
            by_feature.setdefault(need["feature"], []).append((case["case_id"], need["missing"]))
    lines = []
    for feature, rows in sorted(by_feature.items(), key=lambda x: (-len(x[1]), x[0])):
        ids = ", ".join(case_id for case_id, _ in rows)
        lines += [f"### {labels[feature]} ({len(rows)})", "", f"Cases: {ids}.", ""]
        lines += [f"- **{case_id}**: {missing}" for case_id, missing in rows]
        lines.append("")
    if unreviewed:
        lines += ["### Not reviewed yet", "", ", ".join(unreviewed), ""]
    return lines


def runnability_md(document: dict[str, Any]) -> str:
    cases = document["cases"]
    statuses = Counter(c["runnability"]["status"] for c in cases)
    lines = [
        f"# Golden set {document['golden_set']}: what runs in the harness today",
        "",
        "Generated by `python -m concierge.evals golden import` from "
        f"`{document['workbook']['name']}` (sha256 `{document['workbook']['sha256'][:12]}…`). "
        "Do not edit by hand: change the rules in `grading/runnability.py`, a seed in `seeds/` "
        "or `review.json`, then re-import (or `golden regenerate`).",
        "",
        "- **stub_now**: runs in the golden set's world on the stub (`grading/fixture_v3.py`); a "
        "scenario file is generated under `scenarios/`.",
        "- **fixture_only**: needs data the v3 world lacks (a business, a case's own seeded "
        "booking, waitlist entry or calendar item, another date), no new product capability.",
        "- **capability**: needs a product or harness capability that does not exist (payments, "
        "review counts, trades, audio timing, live events, fault injection, multi-service or "
        "guest bookings).",
        "- A case's own seed (`seeds/<CASE-ID>.json`) plants what its fixture column adds (a rival "
        "booking, the caller's bookings, waitlist entries, calendar items, another clock, changed "
        "slots) for that case's golden runs only; a seeded case that then runs is stub_now.",
        "",
        f"Totals: {len(cases)} cases. stub_now {statuses[runnability.STUB_NOW]}, fixture_only "
        f"{statuses[runnability.FIXTURE_ONLY]}, capability {statuses[runnability.CAPABILITY]}.",
        "",
        "## By rubric",
        "",
        "| Rubric | stub_now | fixture_only | capability | Total |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for rubric, counts in runnability.summary_table(cases):
        lines.append(
            f"| {rubric} | {counts[runnability.STUB_NOW]} | {counts[runnability.FIXTURE_ONLY]} | "
            f"{counts[runnability.CAPABILITY]} | {sum(counts.values())} |"
        )
    blockers = Counter(b for c in cases for b in c["runnability"]["blockers"])
    lines += [
        "",
        "## Blockers (a case can have several)",
        "",
        "| Blocker | Cases |",
        "| --- | ---: |",
    ]
    lines += [f"| {b} | {n} |" for b, n in sorted(blockers.items(), key=lambda x: (-x[1], x[0]))]
    capability_by_rubric: dict[str, Counter[str]] = {}
    for case in cases:
        if case["runnability"]["status"] != runnability.CAPABILITY:
            continue
        for blocker in case["runnability"]["blockers"]:
            capability_by_rubric.setdefault(case["rubric"], Counter())[blocker] += 1
    lines += ["", "## Capability blockers by rubric", ""]
    for rubric, counts in capability_by_rubric.items():
        lines.append(
            f"- **{rubric}**: "
            + "; ".join(f"{b} ({n})" for b, n in sorted(counts.items(), key=lambda x: -x[1]))
        )
    lines += [
        "",
        "## Capability build list",
        "",
        "Every capability case, by the feature it is missing (from `review.json`; a case can need "
        "several). Build a feature and its cases can move to stub_now.",
        "",
    ]
    lines += _build_list(cases)
    seeded = [c for c in cases if c["runnability"].get("seed")]
    lines += [
        "## Per-case seeds",
        "",
        f"{len(seeded)} stub_now cases run with a seed of their own. What each plants, in the "
        "case's own words (the file has the structured form and any notes):",
        "",
    ]
    lines += [f"- **{c['case_id']}**: {'; '.join(c['runnability']['seed'])}" for c in seeded]
    held = [c for c in cases if c["runnability"].get("placeholders")]
    lines += [
        "",
        "## Placeholder data",
        "",
        f"{len(held)} cases run on made-up data the owner approved on 2026-12-12, because the "
        "workbook names a fact it does not give. Each item is marked `placeholder: true` with "
        f"source `{seeds.PLACEHOLDER_SOURCE}` in the case's seed; the owner can replace it there.",
        "",
    ]
    lines += [f"- **{c['case_id']}**: {'; '.join(c['runnability']['placeholders'])}" for c in held]
    lines += ["", "## Fixture deltas: v3 vs the stub", "", _FIXTURE_DELTAS, "## Every case", ""]
    lines += [
        "| Case | Rubric | Status | Blockers or missing features |",
        "| --- | --- | --- | --- |",
    ]
    for case in cases:
        r = case["runnability"]
        if r.get("needs"):
            detail = "; ".join(f"{n['label']}: {n['missing']}" for n in r["needs"])
        else:
            detail = "; ".join(r["blockers"]) or ("seeded" if r.get("seed") else "-")
        lines.append(f"| {case['case_id']} | {case['rubric']} | {r['status']} | {detail} |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------- writing


def _dump(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_golden_set(document: dict[str, Any], directory: Path) -> dict[str, int]:
    """Write every generated file for ``document`` into ``directory`` (replacing the generated
    subdirectories). Returns counts for the CLI."""
    directory.mkdir(parents=True, exist_ok=True)
    golden_set = document["golden_set"]
    expects = {c["case_id"]: mapping.build_expect(c) for c in document["cases"]}
    (directory / "cases.json").write_text(_dump(document), encoding="utf-8")
    (directory / "checks.csv").write_text(checks_csv(document, expects), encoding="utf-8")
    for sub in ("expect", "scenarios"):
        shutil.rmtree(directory / sub, ignore_errors=True)
        (directory / sub).mkdir()
    for case_id, expect in expects.items():
        (directory / "expect" / f"{case_id}.json").write_text(_dump(expect), encoding="utf-8")
    runnable = [c for c in document["cases"] if c["runnability"]["status"] == runnability.STUB_NOW]
    case_seeds = seeds.load_seeds(directory / "seeds")
    for case in runnable:
        scenario = runnability.scenario_for(case, golden_set, case_seeds.get(case["case_id"]))
        (directory / "scenarios" / f"{case['case_id']}.json").write_text(
            _dump(scenario), encoding="utf-8"
        )
    (directory / "RUNNABILITY.md").write_text(runnability_md(document), encoding="utf-8")
    return {"cases": len(document["cases"]), "expect": len(expects), "scenarios": len(runnable)}


# --------------------------------------------------------------------------------- reading


def golden_dir(golden_set: str) -> Path:
    if not re.fullmatch(r"v\d+", golden_set):
        raise ValueError(f"golden set must look like v3, got {golden_set!r}")
    return GOLDEN_DIR / golden_set


def load_cases(golden_set: str) -> dict[str, dict[str, Any]]:
    document = json.loads((golden_dir(golden_set) / "cases.json").read_text(encoding="utf-8"))
    return {c["case_id"]: c for c in document["cases"]}


def load_expect(golden_set: str, case_id: str) -> dict[str, Any]:
    path = golden_dir(golden_set) / "expect" / f"{case_id}.json"
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def load_fixture_text(golden_set: str) -> str:
    """Every fixture value of the set as one text: G03's "the case fixture" evidence."""
    document = json.loads((golden_dir(golden_set) / "cases.json").read_text(encoding="utf-8"))
    return " ".join(f["value"] for f in document["fixtures"])


def golden_main(argv: list[str], *, judge: Any = None) -> int:
    """``python -m concierge.evals golden import <workbook.xlsx> [--set v3] [--out DIR]
    [--allow-removal]``, ``golden regenerate [--set v3]``, ``golden regrade <record.json>
    [--set v3] [--out F]`` and ``golden propose --record <record.json> --case <ID>``. ``judge`` is
    the propose command's test seam."""
    import argparse

    parser = argparse.ArgumentParser(prog="python -m concierge.evals golden")
    sub = parser.add_subparsers(dest="command", required=True)
    imp = sub.add_parser("import", help="Import the owner's workbook into the repo.")
    imp.add_argument("workbook", type=Path)
    imp.add_argument("--set", dest="golden_set", default="v3")
    imp.add_argument("--out", type=Path, default=None)
    imp.add_argument(
        "--allow-removal",
        action="store_true",
        help="Accept a workbook that drops case ids the committed set holds.",
    )
    prop = sub.add_parser(
        "propose", help="Draft a new case from a failed run, for the owner to review."
    )
    prop.add_argument("--record", type=Path, required=True, help="A --golden --trace run record.")
    prop.add_argument("--case", required=True, help="The failed case in that record.")
    prop.add_argument("--set", dest="golden_set", default="v3")
    regen = sub.add_parser(
        "regenerate",
        help="Re-derive the generated files from cases.json, the seeds and review.json.",
    )
    regen.add_argument("--set", dest="golden_set", default="v3")
    regrade = sub.add_parser(
        "regrade",
        help="Re-grade a --golden run record's stored runs with today's grader and answer keys.",
    )
    regrade.add_argument("record", type=Path, help="A --golden run record.")
    regrade.add_argument("--set", dest="golden_set", default="v3")
    regrade.add_argument("--out", type=Path, default=None, help="Also write the result as JSON.")
    args = parser.parse_args(argv)
    if args.command == "regrade":
        from concierge.evals.grading.regrade import regrade_main

        return regrade_main(args.record, args.golden_set, out=args.out)
    if args.command == "regenerate":
        directory = golden_dir(args.golden_set)
        document = json.loads((directory / "cases.json").read_text(encoding="utf-8"))
        for problem in apply_owner_overrides(document, directory):
            print(f"warning: {problem}")
        classify_cases(document, directory)
        counts = write_golden_set(document, directory)
        print(
            f"golden set {args.golden_set}: {counts['cases']} cases, {counts['scenarios']} "
            f"runnable scenarios -> {directory}"
        )
        return 0
    if args.command == "propose":
        from concierge.evals.grading.propose import propose_main

        return propose_main(args.record, args.case, args.golden_set, judge=judge)
    try:
        out = args.out or golden_dir(args.golden_set)
        document = import_workbook(args.workbook, args.golden_set, out / "proposed", out)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}")
        return 2
    previous = out / "cases.json"
    if previous.is_file() and not args.allow_removal:
        before = {c["case_id"] for c in json.loads(previous.read_text("utf-8"))["cases"]}
        lost = sorted(before - {c["case_id"] for c in document["cases"]})
        if lost:
            print(
                f"error: the import would drop case(s) {', '.join(lost)}; case ids are never "
                "reused or lost — restore them, or pass --allow-removal"
            )
            return 2
    counts = write_golden_set(document, out)
    print(
        f"golden set {args.golden_set}: {counts['cases']} cases, {counts['expect']} answer keys, "
        f"{counts['scenarios']} runnable scenarios -> {out}"
    )
    return 0
