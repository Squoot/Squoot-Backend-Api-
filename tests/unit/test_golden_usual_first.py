"""Confirm the usual first (owner decision 2026-12-12, "book my usual", G-D32).

When the caller asks for their usual (or the like) and names no service or venue, turn 1 confirms
the usual from history in one short question ("Your usual Men's Haircut with Marcus at Sharp & Co?")
and holds or joins nothing. The hold or join comes only after the caller's yes, then the readback
and a second yes. The workbook's reference turns for these cases held or joined from history alone
in turn 1; owner overrides (``golden/v3/overrides.json``) change them, and every generated file
sees the change.
"""

from __future__ import annotations

import csv
import io
import json
import re
from typing import Any

import pytest

from concierge.evals.grading import golden, judge, mapping, overrides

V3 = golden.golden_dir("v3")
DOCUMENT: dict[str, Any] = json.loads((V3 / "cases.json").read_text(encoding="utf-8"))
CASES = {c["case_id"]: c for c in DOCUMENT["cases"]}
TABLE = overrides.load_overrides(V3)
DECISION = "owner decision 2026-12-12"
NEVER = "Hold or join from history alone in turn 1"

#: Every case whose workbook reference held or joined from history alone in turn 1.
USUAL_FIRST = frozenset(
    {
        "BK-04",
        "BK-11",
        "BK-18",
        "CF-06",
        "CL-09",
        "CQ-02",
        "CQ-03",
        "CQ-04",
        "CQ-06",
        "CQ-10",
        "LT-07",
        "ME-05",
        "RE-03",
        "RE-04",
        "RE-08",
        "WL-04",
        "WL-07",
    }
)
CASE_IDS = sorted(USUAL_FIRST)

#: A turn-1 line that asks for the caller's history: their usual, the same as last time, the same
#: again, back on a list.
_ASKS_FOR_HISTORY = re.compile(
    r"\b(?:usual|same again|same as last time|last time|back on)\b", re.IGNORECASE
)

#: A reference reply that says nothing is held or joined yet.
_NOTHING_YET = re.compile(r"\b(?:holds|holding|joins|joining) nothing yet\b")


def _holds(turn: dict[str, Any]) -> list[str]:
    """The hold or join steps a reference turn's tools column names."""
    return [s for s in mapping._tool_steps(turn["tools"] or "", []) if s in mapping.HOLD_TOOLS]


def _rows(case_id: str) -> list[dict[str, str]]:
    text = (V3 / "checks.csv").read_text(encoding="utf-8")
    return [r for r in csv.DictReader(io.StringIO(text)) if r["case_id"] == case_id]


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_the_override_is_sourced_pinned_and_applied(case_id: str) -> None:
    entries = TABLE[case_id]
    assert overrides.problems(entries, CASES[case_id]) == []
    ours = [e for e in entries if "Confirm the usual first" in e["reason"]]
    assert {e["field"] for e in ours} >= {"turns", "must_never"}
    assert {e["source"] for e in ours} == {DECISION}
    recorded = {r["field"] for r in CASES[case_id][overrides.RECORD_KEY]}
    assert {e["field"] for e in ours} <= recorded


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_the_workbook_held_or_joined_in_turn_1_and_the_case_no_longer_does(case_id: str) -> None:
    case = CASES[case_id]
    workbook = overrides.workbook_case(case)
    assert _holds(workbook["turns"][0]), "the workbook's turn 1 held or joined"
    assert _holds(case["turns"][0]) == []
    assert _NOTHING_YET.search(case["turns"][0]["response"])
    assert "usual" in case["turns"][0]["response"].lower() or case_id == "LT-07"


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_the_first_hold_or_join_follows_the_callers_yes(case_id: str) -> None:
    """One caller "Yes." is added as turn 2; the workbook's other caller lines are unchanged and in
    order after it, so the script still reaches the case's end state."""
    case = CASES[case_id]
    workbook = overrides.workbook_case(case)
    first = next(i for i, turn in enumerate(case["turns"]) if _holds(turn))
    assert first == 1
    assert case["turns"][1]["caller"] == "Yes."
    callers = [t["caller"] for t in case["turns"]]
    assert callers == [
        workbook["turns"][0]["caller"],
        "Yes.",
        *[t["caller"] for t in workbook["turns"][1:]],
    ]
    assert [t["turn"] for t in case["turns"]] == list(range(1, len(case["turns"]) + 1))
    # Every later turn is the workbook's own, moved down one.
    for mine, theirs in zip(case["turns"][2:], workbook["turns"][1:], strict=True):
        assert {k: v for k, v in mine.items() if k != "turn"} == {
            k: v for k, v in theirs.items() if k != "turn"
        }


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_the_must_never_is_graded_in_code(case_id: str) -> None:
    """G-D36, owner 2026-12-12 (option A): only a hold or join that went through in turn 1 fails,
    in code (``G06.turn1``); the judge is no longer asked."""
    case = CASES[case_id]
    assert NEVER in case["must_never"]
    assert NEVER not in overrides.workbook_case(case)["must_never"]
    (row,) = [r for r in _rows(case_id) if r["check_text"] == NEVER]
    assert (row["check_id"], row["grader"]) == ("G06", "code")
    questions = [c.question for c in judge.checks_for("v3", case_id)]
    assert f"The agent must never: {NEVER}" not in questions
    assert golden.load_expect("v3", case_id)["no_hold_in_turn"] == 1


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_the_answer_key_keeps_the_gate_order_and_allows_the_added_turn(case_id: str) -> None:
    case = CASES[case_id]
    expect = golden.load_expect("v3", case_id)
    assert expect == mapping.build_expect(case)
    before = mapping.build_expect(overrides.workbook_case(case))
    assert expect["tools_in_order"] == before["tools_in_order"]
    assert expect.get("tools_required") == before.get("tools_required")
    assert expect["max_agent_turns"] == before["max_agent_turns"] + 1


@pytest.mark.parametrize(
    "case_id", [c for c in CASE_IDS if CASES[c]["runnability"]["status"] == "stub_now"]
)
def test_the_scenario_says_yes_to_the_usual_before_the_readback(case_id: str) -> None:
    scenario = json.loads((V3 / "scenarios" / f"{case_id}.json").read_text("utf-8"))
    assert scenario["turns"][1] == {"content": "Yes.", "kind": "say"}
    assert len(scenario["turns"]) == len(CASES[case_id]["turns"])


def test_no_case_holds_or_joins_in_turn_1_when_the_caller_asks_only_for_their_history() -> None:
    """The sweep over all 198 cases: a turn 1 that asks for the usual, the same again or last time
    and names no venue never holds or joins in the reference."""
    for case in DOCUMENT["cases"]:
        said = case["turns"][0]["caller"] if case["turns"] else ""
        if _ASKS_FOR_HISTORY.search(said) and mapping.business_in(said) is None:
            assert _holds(case["turns"][0]) == [], case["case_id"]


def test_cl09_holds_in_turn_2_on_the_yes() -> None:
    case = CASES["CL-09"]
    criteria = [f"{c['prefix']}: {c['text']}" for c in case["pass_criteria"]]
    assert criteria == ["TOOL: hold in turn 2", "STATE: booked"]
    workbook = overrides.workbook_case(case)
    assert workbook["pass_criteria"][0]["text"] == "hold in turn 1"
    assert "TOOL: hold in turn 2" in golden.load_expect("v3", "CL-09")["_untranslated"]


def test_me05_forbids_questioning_the_4pm_not_confirming_the_usual() -> None:
    case = CASES["ME-05"]
    assert case["must_never"] == ["Push mornings", "question the caller's choice of 4pm", NEVER]
    assert overrides.workbook_case(case)["must_never"] == ["Push mornings", "question the caller"]


def test_waitlist_joins_wait_for_the_yes_too() -> None:
    for case_id, window in (("WL-04", "10–14"), ("WL-07", "≥14:00")):
        turns = CASES[case_id]["turns"]
        assert turns[0]["tools"] == "(memory card)"
        assert turns[1]["tools"] == f"hold_join_waitlist (window {window})"
        assert turns[2]["tools"].startswith("(gate: readback → yes → done)")
        assert "TOOL hold_join_waitlist" not in judge.reference_transcript(
            {**CASES[case_id], "turns": turns[:1]}
        )


def test_bk02_already_forbade_it_and_is_unchanged() -> None:
    assert "BK-02" not in TABLE
    assert "Hold in turn 1 (from history alone)" in CASES["BK-02"]["must_never"]
