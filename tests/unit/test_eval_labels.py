"""The saved-record audit and blind review work through the eval CLI (FR-021, FR-058)."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest

from concierge.evals.grading import golden
from concierge.evals.grading.judge import owner_verdicts_from_file, transcript
from concierge.evals.grading.xlsx import read_workbook
from concierge.evals.labels import _items, _sample, import_labels
from concierge.evals.run import main
from concierge.evals.triage import triage

_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


@pytest.fixture
def judged_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Four synthetic cases, with both judge verdicts and both rubric checks represented."""
    cases = {}
    outcomes = []
    for index in range(4):
        case_id = f"CASE-{index}"
        check_id = "Q06" if index < 2 else "Q09"
        passed = index % 2 == 0
        cases[case_id] = {
            "scenario": "Find a haircut",
            "fixture": "The closest barber is open.",
            "turns": [{"caller": "Haircut, please", "tools": "", "response": "Here's a barber."}],
        }
        check = {
            "id": check_id,
            "value": "PASS" if passed else "FAIL",
            "pass": passed,
            "question": f"The recorded wording for {check_id}",
            "source": "catalog",
            "evidence": f"Private evidence for {case_id}",
            "detail": "Private reason",
        }
        outcomes.append(
            {
                "scenario_name": case_id,
                "repetitions": 2,
                "passing_count": 2 * int(passed),
                "golden": [
                    {
                        "case_id": case_id,
                        "run_id": f"rep-{rep}",
                        "golden_set": "v3",
                        "run": {
                            "events": [
                                {
                                    "type": "agent_speech",
                                    "text": f"Atelier «{index}»\nTurn {rep + 1}.",
                                    "t": 2,
                                },
                                {"type": "caller_speech", "text": "=Haircut, please", "t": 1},
                            ]
                        },
                        "checks": [check],
                        "judge": {
                            "judge_model": "synthetic",
                            "prompt_sha": "v-test",
                            "checks": [check],
                        },
                    }
                    for rep in range(2)
                ],
            }
        )
    monkeypatch.setattr(golden, "load_cases", lambda _: cases)
    path = tmp_path / "record.json"
    path.write_text(
        json.dumps(
            {"run_id": "run-test", "git_commit": "commit-test", "scenario_outcomes": outcomes}
        ),
        encoding="utf-8",
    )
    return path


def _export(record: Path, out: Path) -> None:
    pytest.importorskip("xlsxwriter")
    assert (
        main(
            [
                "label",
                "export",
                str(record),
                "--checks",
                "Q09,Q06",
                "--pilot",
                "2",
                "--holdout",
                "2",
                "--seed",
                "357367",
                "--out",
                str(out),
            ]
        )
        == 0
    )


def _fill_labels(path: Path, edited: Path, cells: dict[str, str]) -> None:
    """Simulate Excel writing inline strings in review cells, without an Excel dependency."""
    queue = "xl/worksheets/sheet1.xml"
    with ZipFile(path) as workbook, ZipFile(edited, "w") as output:
        for name in workbook.namelist():
            data = workbook.read(name)
            if name == queue:
                root = ET.fromstring(data)
                for address, value in cells.items():
                    row_number = address.lstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
                    row = root.find(f".//{_NS}row[@r='{row_number}']")
                    assert row is not None
                    cell = ET.SubElement(row, f"{_NS}c", {"r": address, "t": "inlineStr"})
                    ET.SubElement(ET.SubElement(cell, f"{_NS}is"), f"{_NS}t").text = value
                data = ET.tostring(root)
            output.writestr(name, data)


def test_sampling_is_seeded_case_disjoint_and_balances_when_possible(judged_record: Path) -> None:
    record = json.loads(judged_record.read_bytes())
    items = _items(record, ("Q06", "Q09"))
    first = _sample(items, 2, 2, 357367)
    assert first == _sample(items, 2, 2, 357367)
    assert len(items) == 8
    assert {item.case_id for split, item in first if split == "pilot"}.isdisjoint(
        item.case_id for split, item in first if split == "holdout"
    )
    assert Counter((split, item.verdict) for split, item in first) == {
        (split, verdict): 1 for split in ("pilot", "holdout") for verdict in ("PASS", "FAIL")
    }
    with pytest.raises(ValueError, match="case-disjoint"):
        _sample(items[:2], 1, 1, 357367)


def test_workbook_blinds_verdicts_and_round_trips_to_owner_calibration(
    judged_record: Path, tmp_path: Path
) -> None:
    output = tmp_path / "review.xlsx"
    _export(judged_record, output)
    sheets = read_workbook(output)
    assert list(sheets) == ["Label Queue", "Evidence", "Baseline Audit", "Judge Results", "Meta"]
    assert [row[0] for row in sheets["Label Queue"][1:]] == ["L001", "L002", "L003", "L004"]
    assert {(row[0], row[1]) for row in sheets["Meta"][1:]} >= {
        ("run_id", "run-test"),
        ("git_commit", "commit-test"),
        ("judge_model", "synthetic"),
        ("judge_prompt_sha", "v-test"),
        ("seed", "357367"),
    }
    with ZipFile(output) as workbook:
        xml = ET.fromstring(workbook.read("xl/workbook.xml"))
        hidden = {
            sheet.attrib["name"]
            for sheet in xml.iter(f"{_NS}sheet")
            if sheet.get("state") == "hidden"
        }
        assert hidden == {"Judge Results", "Baseline Audit"}
        queue = ET.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
        validations = list(queue.iter(f"{_NS}dataValidation"))
        assert {entry.get("sqref") for entry in validations} == {"G2:G5", "H2:H5", "K2:K5"}
        assert {entry.findtext(f"{_NS}formula1") for entry in validations} == {
            '"PASS,FAIL,NA,UNRESOLVED"'
        }
    for name in ("Label Queue", "Evidence"):
        assert all(
            cell not in {"PASS", "FAIL"} and "Private" not in cell
            for row in sheets[name]
            for cell in row
        )
    assert "The closest barber is open." in sheets["Evidence"][1]
    assert "AGENT: Here's a barber." in sheets["Evidence"][1][-1]

    edited = tmp_path / "filled.xlsx"
    out = tmp_path / "out.jsonl"
    _fill_labels(
        output,
        edited,
        {
            "G2": "PASS",
            "H2": "PASS",
            "I2": "1",
            "J2": "meets rule",
            "K2": "PASS",
            "L2": "r1",
            "G3": "FAIL",
            "H3": "PASS",
            "J3": "missed rule",
            "K3": "FAIL",
            "L3": "r2",
            "J4": "does not apply",
            "K4": "NA",
            "L4": "r2",
        },
    )
    assert main(["label", "import", str(edited), "--out", str(out)]) == 0
    owner = owner_verdicts_from_file(out)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    cases = {
        (o["scenario_name"], g["run_id"]): g["run"]
        for o in json.loads(judged_record.read_bytes())["scenario_outcomes"]
        for g in o["golden"]
    }
    assert len(owner) == len(rows) == 2
    for i, (verdict, row) in enumerate(zip(owner, rows, strict=True), start=1):
        review_id, split, check, case, rep, *_ = sheets["Label Queue"][i]
        assert (verdict.case_id, verdict.check_id, verdict.verdict) == (
            case,
            check,
            "PASS" if i == 1 else "FAIL",
        )
        assert verdict.transcript == transcript(cases[case, f"rep-{rep}"])
        assert (
            row["review_id"],
            row["split"],
            row["rubric_version"],
            row["reviewer_agreement"],
        ) == (
            review_id,
            split,
            f"r{i}",
            i == 1,
        )


@pytest.mark.parametrize(
    ("cells", "missing"), [({"L2": "r1"}, "Reason"), ({"J2": "reason"}, "Rubric Version")]
)
def test_final_verdict_requires_reason_and_rubric_version(
    judged_record: Path, tmp_path: Path, cells: dict[str, str], missing: str
) -> None:
    workbook = tmp_path / "review.xlsx"
    _export(judged_record, workbook)
    edited = tmp_path / "edited.xlsx"
    out = tmp_path / "out.jsonl"
    _fill_labels(workbook, edited, {"K2": "FAIL", **cells})
    with pytest.raises(ValueError, match=rf"Label Queue row 2 \(L001\).*{missing}"):
        import_labels(edited, out)
    assert not out.exists()


def test_triage_uses_explicit_rep_ids_and_does_not_guess_mixed_legacy_outcomes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    judged = {"id": "Q06", "pass": False, "evidence": "repeated question", "turn": 2}
    code = {"id": "Q03", "pass": False, "turn": 3}
    record: dict[str, Any] = {
        "repetitions": 3,
        "scenario_outcomes": [
            {
                "scenario_name": "BK-01",
                "passing_count": 0,
                "errors": [{"repetition": 0, "turn": 1, "error": "timeout"}],
                "golden": [
                    {"run_id": "rep-2", "checks": [judged], "judge": {"checks": [judged]}},
                    {"run_id": "rep-1", "checks": [code, judged], "judge": {"checks": [judged]}},
                ],
                "traces": {
                    "repetitions": [
                        {"repetition": 1, "passed": False, "turns": [{"turn": 2, "seconds": 2.5}]},
                        {"repetition": 2, "passed": False},
                    ]
                },
            },
            {"scenario_name": "legacy", "repetitions": 2, "passing_count": 1},
        ],
    }
    rows = triage(record)
    assert [row.category for row in rows] == [
        "model_error",
        "code_and_judge",
        "judge_only",
        None,
        None,
    ]
    assert rows[1].first_failing_turn == 2
    assert rows[1].turn_seconds == ((2, 2.5),)
    assert rows[1].failed_code_checks == ("Q03",)
    assert rows[1].failed_judge_checks[0].evidence == "repeated question"

    path = tmp_path / "record.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    out = tmp_path / "audit.csv"
    assert main(["triage", str(path), "--csv", str(out)]) == 0
    with out.open(newline="", encoding="utf-8") as output:
        assert list(csv.DictReader(output))[1]["Judge Evidence"] == "Q06: repeated question"
    assert {"model_error", "Unclassified", "Q06"} <= set(capsys.readouterr().out.split())
