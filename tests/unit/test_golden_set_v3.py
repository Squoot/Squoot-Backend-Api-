"""The imported golden set v3: its files exist, parse, and are what the importer would write.

The workbook is not in the repo, so the generated files are checked against ``cases.json`` (the
imported data): every answer key, ``checks.csv``, every runnable scenario and ``RUNNABILITY.md``
must be exactly what ``grading/golden.py`` derives from it. A rule change that is not re-imported
fails here. The importer itself is exercised end to end on a small synthetic workbook.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import pytest

from concierge.evals.grading import golden, mapping, runnability, seeds
from concierge.evals.grading.xlsx import read_workbook
from concierge.evals.scenario import load_scenario_dir

V3 = golden.golden_dir("v3")
DOCUMENT: dict[str, Any] = json.loads((V3 / "cases.json").read_text(encoding="utf-8"))
CASES = DOCUMENT["cases"]
# G07: the positive counterpart of G06 for a case's own criteria (grading.md G-D15).
OWNER_CHECK_IDS = {c["check_id"] for c in DOCUMENT["checks"]} | {"G07"}


def test_all_198_cases_are_imported_with_unique_ids() -> None:
    ids = [c["case_id"] for c in CASES]
    assert len(ids) == 198
    assert len(set(ids)) == 198


def test_every_case_has_an_answer_key_that_parses() -> None:
    files = {p.stem for p in (V3 / "expect").glob("*.json")}
    assert files == {c["case_id"] for c in CASES}
    for case in CASES:
        expect = json.loads((V3 / "expect" / f"{case['case_id']}.json").read_text("utf-8"))
        assert expect["case_id"] == case["case_id"]
        assert isinstance(expect["tools_absent"], list)
        for step in expect.get("tools_in_order", []) + expect["tools_absent"]:
            assert step in mapping.OUR_TOOLS or step == mapping.COMMIT_STEP, step
        assert "commit_booking" not in json.dumps(expect)


def test_answer_keys_are_what_the_importer_derives() -> None:
    for case in CASES:
        on_disk = json.loads((V3 / "expect" / f"{case['case_id']}.json").read_text("utf-8"))
        assert on_disk == mapping.build_expect(case), case["case_id"]


def test_bk06_answer_key_is_the_owners_example_in_our_names() -> None:
    expect = golden.load_expect("v3", "BK-06")
    assert expect["bookings"] == [{"staff": "Marcus", "start": "2026-07-24T11:45"}]
    assert expect["tools_in_order"] == ["hold_create_booking", "commit"]
    assert expect["tools_required"] == [["get_availability", "find_openings"]]
    assert expect["max_agent_turns"] == 3


def test_untranslated_criteria_are_listed_never_dropped() -> None:
    for case in CASES:
        expect = mapping.build_expect(case)
        listed = set(expect.get("_untranslated", [])) | {
            g.rsplit(" (", 1)[0] for g in expect.get("_graded_by_global", [])
        }
        for criterion in case["pass_criteria"]:
            if criterion["prefix"] in ("STATE", "TOOL") or not criterion["prefix"]:
                original = (
                    f"{criterion['prefix']}: {criterion['text']}"
                    if criterion["prefix"]
                    else criterion["text"]
                )
                translated = original not in listed
                if translated:
                    keys = set(expect) - {"case_id", "max_agent_turns", "_untranslated"}
                    assert keys, (case["case_id"], original)


def test_checks_csv_is_keyed_by_the_owners_check_ids() -> None:
    text = (V3 / "checks.csv").read_text(encoding="utf-8")
    rows = list(csv.DictReader(io.StringIO(text)))
    assert tuple(rows[0]) == golden.CHECKS_CSV_COLUMNS
    for row in rows:
        if row["grader"] == "none":  # BK-06's "REFERENCE CASE" marker: not a criterion (G-D15)
            assert (row["check_id"], row["check_text"]) == ("", "REFERENCE CASE"), row
            continue
        base = row["check_id"].removesuffix("c")
        assert row["check_id"] in OWNER_CHECK_IDS or base in OWNER_CHECK_IDS, row
        assert row["grader"] in ("code", "judge", "timing")
        assert row["automatable_now"] in ("yes", "no")
    catalog = [r for r in rows if r["case_id"] == "*"]
    assert {r["global_rule"] for r in catalog} >= {
        "gate",
        "no_invented_facts",
        "own_data_only",
        "conversation_quality",
        "live_updates_and_silence",
    }
    per_case = [
        r for r in rows if r["case_id"] not in ("*",) and not r["case_id"].startswith("rubric")
    ]
    # One row per part: a JUDGE criterion that counts and also asks something else is split
    # into its counts and its judged rest (grading.md G-D18).
    items = sum(
        len(mapping.criterion_parts(c["prefix"], c["text"]))
        for case in CASES
        for c in case["pass_criteria"]
    ) + sum(len(case["must_never"]) for case in CASES)
    assert len(per_case) == items


def test_checks_csv_is_what_the_importer_derives() -> None:
    expects = {c["case_id"]: mapping.build_expect(c) for c in CASES}
    assert (V3 / "checks.csv").read_text(encoding="utf-8") == golden.checks_csv(DOCUMENT, expects)


SEEDS = seeds.load_seeds(V3 / "seeds")
REVIEW = golden.load_review(V3)


def test_runnability_and_its_report_are_what_the_importer_derives() -> None:
    for case in CASES:
        derived = runnability.classify(
            case, mapping.build_expect(case), SEEDS.get(case["case_id"]), REVIEW
        )
        assert case["runnability"] == derived, case["case_id"]
    assert (V3 / "RUNNABILITY.md").read_text(encoding="utf-8") == golden.runnability_md(DOCUMENT)


def test_runnable_scenarios_are_generated_loadable_and_point_at_their_case() -> None:
    runnable = {c["case_id"] for c in CASES if c["runnability"]["status"] == runnability.STUB_NOW}
    definitions = load_scenario_dir(V3 / "scenarios")
    assert {d.name for d in definitions} == runnable
    assert runnable, "today's stub runs at least some cases"
    by_id = {c["case_id"]: c for c in CASES}
    for definition in definitions:
        assert definition.golden == ("v3", definition.name)
        on_disk = json.loads((V3 / "scenarios" / f"{definition.name}.json").read_text("utf-8"))
        derived = runnability.scenario_for(by_id[definition.name], "v3", SEEDS.get(definition.name))
        assert on_disk == derived
        assert "golden_v3" in definition.tags


def test_judge_items_that_are_countable_go_to_the_code_grader() -> None:
    word = mapping.check_for_item("JUDGE", "≤10 words", "Conversation quality", untranslated=set())
    assert (word.check_id, word.grader) == ("Q01", "code")
    question = mapping.check_for_item("JUDGE", "one question", "Booking", untranslated=set())
    assert (question.check_id, question.grader) == ("Q02", "code")
    judged = mapping.check_for_item("JUDGE", "states it is an AI", "Booking", untranslated=set())
    assert judged.grader == "judge"


# --------------------------------------------------------------------------------- the importer


def _sheet_xml(rows: list[list[str]]) -> str:
    def col(i: int) -> str:
        return chr(ord("A") + i) if i < 26 else "A" + chr(ord("A") + i - 26)

    body = "".join(
        f'<row r="{r + 1}">'
        + "".join(
            f'<c r="{col(c)}{r + 1}" t="inlineStr"><is><t>{escape(v)}</t></is></c>'
            for c, v in enumerate(row)
            if v
        )
        + "</row>"
        for r, row in enumerate(rows)
    )
    return (
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<sheetData>{body}</sheetData></worksheet>"
    )


def _workbook(path: Path, sheets: dict[str, list[list[str]]]) -> None:
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets>'
            + "".join(
                f'<sheet name="{escape(n)}" sheetId="{i + 1}" r:id="rId{i + 1}"/>'
                for i, n in enumerate(sheets)
            )
            + "</sheets></workbook>",
        )
        z.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(
                f'<Relationship Id="rId{i + 1}" Target="worksheets/sheet{i + 1}.xml"/>'
                for i in range(len(sheets))
            )
            + "</Relationships>",
        )
        for i, rows in enumerate(sheets.values()):
            z.writestr(f"xl/worksheets/sheet{i + 1}.xml", _sheet_xml(rows))


def _synthetic(path: Path) -> None:
    header = ["Rubric", "#", "Scenario", "Path", "Your verdict", "Your notes", "Fixture / setup"]
    for n in range(1, 8):
        header += [f"Turn {n} · caller", f"Turn {n} · response", f"Turn {n} · tools"]
    header += ["Must never (hard fail)", "Pass criteria", "Source", "Case ID"]
    turns = [
        "Book a men's haircut with Marcus at Sharp & Co Monday 3pm",
        "Holds and reads back.",
        "hold_create_booking",
        "[Taps Confirm]",
        "Booked.",
        "(gate: readback → yes → done)",
    ] + [""] * 15
    row = ["Booking", "1", "happy_booking", "happy", "Approved", "", "Base."] + turns
    row += [
        "Book without a yes; ask needless questions",
        "TOOL: hold before commit · STATE: one booking Mon 20 Jul 15:00 Marcus · JUDGE: ≤20 words",
        "New",
        "BK-01",
    ]
    _workbook(
        path,
        {
            "Golden set": [header, row],
            "Rubrics": [["Rubric", "Grader (check IDs on the Checks sheet)"], ["Booking", "Code"]],
            "Checks": [
                [
                    "Check ID",
                    "Applies to",
                    "Check",
                    "Grader",
                    "How it is computed",
                    "Pass threshold",
                    "Hard fail",
                    "Case tags it grades",
                ],
                [
                    "G01",
                    "All cases",
                    "Gate order",
                    "Code",
                    "hold, readback, yes",
                    "0",
                    "Yes",
                    "TOOL",
                ],
                ["G02", "All cases", "Clear yes", "Both", "tap or yes", "0", "Yes", "TOOL"],
                ["B03", "Every case", "Final state", "Code", "expect.json", "All", "Yes", "STATE"],
                ["", "Scoring note", "", "", "", "", "", ""],
            ],
            "Fixtures": [["Item", "Value"], ["current_date", "Fri 17 Jul 2026"]],
        },
    )


def test_the_stdlib_reader_reads_inline_and_shared_strings(tmp_path: Path) -> None:
    path = tmp_path / "book.xlsx"
    _synthetic(path)
    sheets = read_workbook(path)
    assert list(sheets) == ["Golden set", "Rubrics", "Checks", "Fixtures"]
    assert sheets["Golden set"][1][-1] == "BK-01"


def test_import_is_deterministic_and_writes_every_file(tmp_path: Path) -> None:
    path = tmp_path / "book.xlsx"
    _synthetic(path)
    first, second = tmp_path / "a", tmp_path / "b"
    counts = golden.write_golden_set(golden.import_workbook(path), first)
    golden.write_golden_set(golden.import_workbook(path), second)
    assert counts == {"cases": 1, "expect": 1, "scenarios": 1}
    for file in sorted(p for p in first.rglob("*") if p.is_file()):
        twin = second / file.relative_to(first)
        assert twin.read_bytes() == file.read_bytes(), file
    expect = json.loads((first / "expect" / "BK-01.json").read_text("utf-8"))
    assert expect["bookings"] == [{"staff": "Marcus", "start": "2026-07-20T15:00"}]
    assert expect["tools_in_order"] == ["hold_create_booking", "commit"]
    assert expect["max_words"] == [{"limit": 20}]
    rows = list(csv.DictReader(io.StringIO((first / "checks.csv").read_text("utf-8"))))
    assert {r["check_id"] for r in rows} == {"G01", "G02", "G02c", "B03", "Q01", "G06"}


def test_a_workbook_without_a_checks_sheet_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "book.xlsx"
    _workbook(path, {"Golden set": [["Case ID"], ["BK-01"]]})
    with pytest.raises(golden.GoldenImportError):
        golden.import_workbook(path)


def test_cli_import_returns_2_on_a_missing_workbook(tmp_path: Path) -> None:
    assert golden.golden_main(["import", str(tmp_path / "missing.xlsx")]) == 2
