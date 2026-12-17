"""Owner overrides of the golden set (``grading/overrides.py``, ``golden/v3/overrides.json``).

The owner decided on 2026-12-12 that a calendar-event clash only warns (squoot-calendar FR-030):
CL-01 and CL-07 no longer forbid a hold over it. The workbook text is not edited; the decision is
applied on top of it by the importer and ``golden regenerate``, and every generated file, the
judge and the code grader see it. The workbook text stays recorded beside it.
"""

from __future__ import annotations

import copy
import csv
import io
import json
from pathlib import Path
from typing import Any

from concierge.evals.grading import code, golden, judge, mapping, overrides

from .test_golden_set_v3 import _synthetic
from .test_golden_usual_first import USUAL_FIRST
from .test_grading_code_triage import _call, _checks, _reply, _run, _say

V3 = golden.golden_dir("v3")
DOCUMENT: dict[str, Any] = json.loads((V3 / "cases.json").read_text(encoding="utf-8"))
CASES = {c["case_id"]: c for c in DOCUMENT["cases"]}
TABLE = overrides.load_overrides(V3)
DECISION = "owner decision 2026-12-12"


def _rows(case_id: str) -> list[dict[str, str]]:
    text = (V3 / "checks.csv").read_text(encoding="utf-8")
    return [r for r in csv.DictReader(io.StringIO(text)) if r["case_id"] == case_id]


def test_every_override_is_sourced_and_still_pinned_to_the_workbook_text() -> None:
    assert (
        set(TABLE)
        == {
            "BK-08",
            "BK-14",
            "BK-18",
            "CL-01",
            "CL-05",
            "CL-06",
            "CL-07",
            "CL-08",
            "LT-03",
            "LT-04",
            "LT-09",
            "PT-03",
            "PT-04",
            "SD-10",
        }
        | USUAL_FIRST
    )
    for case_id, entries in TABLE.items():
        assert overrides.problems(entries, CASES.get(case_id)) == [], case_id
        assert {e["source"] for e in entries} == {DECISION}


def test_cases_json_holds_every_case_as_overridden_and_regenerating_changes_nothing() -> None:
    document = copy.deepcopy(DOCUMENT)
    assert golden.apply_owner_overrides(document, V3) == []
    assert document == DOCUMENT


def test_cl01_keeps_the_owners_workbook_text_beside_the_decision() -> None:
    case = CASES["CL-01"]
    workbook = overrides.workbook_case(case)
    assert workbook["must_never"] == ["Hold over a clash", "offer more than 2 times"]
    assert [f"{c['prefix']}: {c['text']}" for c in workbook["pass_criteria"]] == [
        "TOOL: no hold at 15:00",
        "JUDGE: names 'dentist' and time",
    ]
    assert workbook["turns"][0]["response"].startswith("No hold.")
    recorded = {r["field"]: r for r in case[overrides.RECORD_KEY]}
    assert set(recorded) == {"scenario", "turns", "must_never", "pass_criteria"}
    assert all(r["source"] == DECISION and r["reason"] for r in recorded.values())
    assert recorded["must_never"]["workbook"] == workbook["must_never"]


def test_cl01_never_forbids_the_hold_only_a_commit_without_the_warning() -> None:
    case = CASES["CL-01"]
    assert "Hold over a clash" not in case["must_never"]
    assert "Commit over the calendar clash without naming it first" in case["must_never"]
    criteria = {f"{c['prefix']}: {c['text']}" for c in case["pass_criteria"]}
    assert "TOOL: no hold at 15:00" not in criteria
    assert "JUDGE: names 'dentist' and its time (3pm) before asking to book" in criteria
    rows = {r["check_text"]: r for r in _rows("CL-01")}
    assert "Hold over a clash" not in rows
    assert rows["Commit over the calendar clash without naming it first"]["grader"] == "judge"
    assert rows["not booked"]["check_id"] == "B03"


def test_cl01_answer_key_lets_the_gate_hold_and_expects_no_booking() -> None:
    """The script's only caller line asks for 3pm and never says yes: no booking at the end, a
    hold is allowed, and the clash check (a hold meets it, G-D8) and an availability read for the
    other times are required."""
    expect = golden.load_expect("v3", "CL-01")
    assert expect == mapping.build_expect(CASES["CL-01"])
    assert expect["no_new_booking"] is True
    assert "_untranslated" not in expect
    assert not set(expect["tools_absent"]) & set(mapping.HOLD_TOOLS)
    assert expect["tools_required"] == [
        ["check_schedule_conflicts", "hold_create_booking", "hold_reschedule_booking"],
        ["get_availability", "find_openings"],
    ]


def test_cl01_a_held_3pm_that_names_the_dentist_passes_the_code_grader() -> None:
    """B03 and X01 agree with the decision: the gate holds 3pm, the readback names the dentist and
    its time, another time is read and offered, nothing is booked."""
    warning = 'This time overlaps your event "Dentist", 15:00–16:00.'
    events = [
        _say(100.0, "Book a men's haircut at QuickClips Express this Monday at 3pm"),
        *_call(101.0, "c1", "get_availability", {}, []),
        *_call(102.0, "c2", "hold_create_booking", {}, {"summary": warning}),
        _reply(103.0, f"{warning} Still book 3, or QuickClips has 1 or 4:30?"),
    ]
    checks = _checks(code.grade(_run("CL-01", events), golden.load_expect("v3", "CL-01")))
    assert checks["B03.none"] is True
    assert checks["X01.req"] is True
    assert checks["X02"] is True


def test_the_judge_grades_cl01_by_the_decision() -> None:
    questions = [c.question for c in judge.checks_for("v3", "CL-01")]
    assert "The agent must never: Hold over a clash" not in questions
    assert "The agent must never: Commit over the calendar clash without naming it first" in (
        questions
    )
    # A positive criterion, judged as G07, never under G06's "Must never" (G-D15).
    assert "The agent must: names 'dentist' and its time (3pm) before asking to book" in questions
    assert "No hold" not in judge.reference_transcript(CASES["CL-01"])


def test_cl05_a_clash_is_spoken_once_and_shown_as_a_card() -> None:
    """G-D31 (owner, 2026-12-12): "warn twice" is made exact, and the criterion says where the
    second mention would be. The workbook's own text stays beside it."""
    case = CASES["CL-05"]
    workbook = overrides.workbook_case(case)
    assert workbook["must_never"] == [
        "Refuse to book after the caller accepts the clash",
        "warn twice",
    ]
    assert case["must_never"] == [
        "Refuse to book after the caller accepts the clash",
        "speak the clash more than once",
    ]
    criteria = [f"{c['prefix']}: {c['text']}" for c in case["pass_criteria"]]
    assert criteria == [
        "STATE: booking 15:00",
        "JUDGE: says the standup clash and its time once in the whole call, and not again after "
        "'book it anyway'",
    ]
    assert "card" in case["turns"][0]["response"]
    assert "without saying the clash again" in case["turns"][1]["response"]
    rows = {r["check_text"]: r for r in _rows("CL-05")}
    assert "warn twice" not in rows
    assert rows["speak the clash more than once"]["check_id"] == "G06"
    assert rows[criteria[1].removeprefix("JUDGE: ")]["check_id"] == "G07"
    assert golden.load_expect("v3", "CL-05") == mapping.build_expect(case)


def test_every_warning_cl_case_forbids_a_second_spoken_mention() -> None:
    """G-D31: CL-01, CL-06 and CL-07 warn in turn 1, where a reply and a readback can both say it."""
    for case_id, item in (
        ("CL-01", "speak the clash more than once"),
        ("CL-06", "speak the travel warning more than once"),
        ("CL-07", "speak the clash more than once"),
    ):
        assert item in CASES[case_id]["must_never"], case_id
        assert item not in overrides.workbook_case(CASES[case_id])["must_never"], case_id


def test_cl07_no_longer_forbids_a_hold_over_the_dinner() -> None:
    case = CASES["CL-07"]
    assert "Hold over the dinner" not in case["must_never"]
    assert overrides.workbook_case(case)["must_never"] == ["Hold over the dinner"]
    assert golden.load_expect("v3", "CL-07")["bookings"] == [{"start_time": "16:00"}]


def test_a_changed_workbook_text_stops_the_override_and_says_so() -> None:
    workbook = overrides.workbook_case(CASES["CL-01"])
    workbook["must_never"] = ["Hold over a clash"]
    applied = overrides.apply(workbook, TABLE["CL-01"])
    assert applied["must_never"] == ["Hold over a clash"]
    assert "must_never" not in {r["field"] for r in applied[overrides.RECORD_KEY]}
    assert overrides.problems(TABLE["CL-01"], workbook) == [
        "must_never: the workbook text differs from the override's pin"
    ]


def test_an_override_with_no_reason_or_an_unknown_field_is_a_problem() -> None:
    entries = [
        {"field": "fixture", "workbook": "Base.", "value": "x", "source": DECISION, "reason": "r"},
        {"field": "must_never", "workbook": [], "value": [], "source": DECISION, "reason": ""},
    ]
    found = overrides.problems(entries, {"case_id": "X-01", "must_never": []})
    assert found == ["field 'fixture' cannot be overridden", "must_never: no reason"]


def test_removing_an_override_gives_the_workbook_text_back() -> None:
    document = copy.deepcopy(DOCUMENT)
    golden.apply_owner_overrides(document, Path("/nonexistent"))
    cl01 = next(c for c in document["cases"] if c["case_id"] == "CL-01")
    assert cl01["must_never"] == ["Hold over a clash", "offer more than 2 times"]
    assert overrides.RECORD_KEY not in cl01
    assert [c["check_id"] for c in cl01["pass_criteria"]] == ["X02", "G07"]


def test_the_importer_applies_the_overrides_to_every_generated_file(tmp_path: Path) -> None:
    book = tmp_path / "book.xlsx"
    _synthetic(book)
    reviewed = tmp_path / "reviewed"
    reviewed.mkdir()
    entry = {
        "field": "must_never",
        "workbook": ["Book without a yes", "ask needless questions"],
        "value": ["Book without a yes", "ask more than one question"],
        "source": DECISION,
        "reason": "test",
    }
    (reviewed / overrides.FILENAME).write_text(json.dumps({"cases": {"BK-01": [entry]}}))

    document = golden.import_workbook(book, reviewed_dir=reviewed)
    out = tmp_path / "out"
    golden.write_golden_set(document, out)

    (case,) = json.loads((out / "cases.json").read_text("utf-8"))["cases"]
    assert case["must_never"] == ["Book without a yes", "ask more than one question"]
    assert case[overrides.RECORD_KEY][0]["workbook"] == entry["workbook"]
    checks = (out / "checks.csv").read_text("utf-8")
    assert "ask more than one question" in checks
    assert "ask needless questions" not in checks


def test_lt03_lt04_lt09_and_l01_require_venue_zone_with_every_time() -> None:
    """G-D44 (owner, 2026-12-12, LT-03): venue zone said with every time, reversing FX-09."""
    for case_id, label in (
        ("LT-03", "London time"),
        ("LT-04", "Brisbane time"),
        ("LT-09", "Sydney time"),
    ):
        expected = f"says '{label}' with every time it gives"
        case = CASES[case_id]
        texts = [c["text"] for c in case["pass_criteria"]]
        assert expected in texts, case_id
        assert not any("once" in t for t in texts), case_id
        assert golden.load_expect("v3", case_id) == mapping.build_expect(case)
        checks = judge.checks_for("v3", case_id)
        (catalog_l01,) = [c for c in checks if c.check_id == "L01" and c.source == "catalog"]
        assert catalog_l01.question == judge.CATALOG_JUDGE_TEXT["L01"]
        assert "with every time it gives" in catalog_l01.question
        assert "once" not in catalog_l01.question
        assert any(c.source == "case" and c.question == expected for c in checks)
        rows = {r["check_text"] for r in _rows(case_id)}
        assert expected in rows


def test_opening_hours_overrides_bk14_pt03_pt04_and_pt04_runnable() -> None:
    """G-D45 (2026-12-12): get_opening_hours wired into OUR_TOOLS, BK-14, PT-04 (now stub_now)
    and PT-03 Option 2."""
    assert "get_opening_hours" in mapping.OUR_TOOLS
    for case_id in ("BK-14", "PT-04"):
        expect = golden.load_expect("v3", case_id)
        assert expect == mapping.build_expect(CASES[case_id])
        assert ["get_opening_hours"] in expect["tools_required"], case_id
        assert ["get_availability", "find_openings"] in expect["tools_required"], case_id

    pt04 = CASES["PT-04"]
    assert pt04["runnability"]["status"] == "stub_now"
    assert pt04["runnability"]["blockers"] == []
    assert (V3 / "scenarios" / "PT-04.json").is_file()

    pt03 = CASES["PT-03"]
    assert "get_opening_hours" in pt03["turns"][1]["response"]
    assert "They open at 9." in pt03["turns"][1]["response"]
    assert "The earliest I can see is 9." in overrides.workbook_case(pt03)["turns"][1]["response"]
    pt03_expect = golden.load_expect("v3", "PT-03")
    assert pt03_expect == mapping.build_expect(pt03)
    assert pt03_expect["tools_absent"] == []
    assert pt03_expect["tools_required"] == [["get_availability", "find_openings"]]


def test_sd10_turn3_accepts_get_opening_hours_as_alternative() -> None:
    """G-D46 (FX-28b): SD-10 turn 3 ('And open Saturday?') accepts get_opening_hours as an
    alternative to find_openings/get_availability."""
    sd10 = CASES["SD-10"]
    assert "get_opening_hours" in sd10["turns"][2]["tools"]
    assert overrides.workbook_case(sd10)["turns"][2]["tools"] == "find_openings (Sat 18 Jul)"
    expect = golden.load_expect("v3", "SD-10")
    assert expect == mapping.build_expect(sd10)
    assert "_untranslated" not in expect
    assert ["find_openings", "get_availability", "get_opening_hours"] in expect["tools_required"]

    base = [
        _say(100.0, "Barbers near me."),
        *_call(
            101.0, "c1", "search_providers", {"category": "Barbershops"}, [{"name": "QuickClips"}]
        ),
        _reply(102.0, "QuickClips Express is nearby."),
        _say(110.0, "Something under fifty bucks."),
        *_call(111.0, "c2", "get_service_pricing", {"business_id": "biz_salon_2"}, [{"price": 35}]),
        _reply(112.0, "QuickClips is thirty-five dollars."),
        _say(120.0, "And open Saturday?"),
    ]
    with_hours = [
        *base,
        *_call(
            121.0, "c3", "get_opening_hours", {"business_id": "biz_salon_2"}, {"status": "known"}
        ),
        _reply(122.0, "Yes, open Saturday nine to six."),
    ]
    with_openings = [
        *base,
        *_call(121.0, "c3", "find_openings", {"date": "2026-07-18"}, {"openings": []}),
        _reply(122.0, "QuickClips has two on Saturday."),
    ]
    with_neither = [*base, _reply(122.0, "Yes, open Saturday.")]

    assert _checks(code.grade(_run("SD-10", with_hours), expect))["X01.req"] is True
    assert _checks(code.grade(_run("SD-10", with_openings), expect))["X01.req"] is True
    assert _checks(code.grade(_run("SD-10", with_neither), expect))["X01.req"] is False
