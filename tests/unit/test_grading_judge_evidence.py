"""The judge's evidence and NA rules, and ``judge regrade`` (``companions/grading.md`` § 6).

The fixtures are real evidence strings the old exact-substring check rejected in the 2026-12-11
golden v3 judge run (record ``3dea0c057723``), each with the transcript of its eval-stub run. No
model, no network: verdicts are parsed from fixed replies.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from concierge.evals.grading import code
from concierge.evals.grading import judge as judging
from concierge.evals.grading.judge import JudgeCheck
from concierge.evals.grading.run_golden import format_judge

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures/judge_evidence/rejected_2026-12-11.json"
REJECTED: list[dict[str, Any]] = json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]


def _fixture(case_id: str, check_id: str) -> dict[str, Any]:
    return next(r for r in REJECTED if (r["case_id"], r["check_id"]) == (case_id, check_id))


def _reply(**body: Any) -> str:
    return json.dumps(body)


def _check(check_id: str = "Q10", hard: bool = False) -> JudgeCheck:
    return JudgeCheck(check_id, check_id, f"the rule of {check_id}", hard, "catalog")


def _parse(verdict: str, evidence: str, transcript: str, reason: str = "r") -> judging.Verdict:
    raw = _reply(verdict=verdict, evidence=evidence, reason=reason)
    return judging.parse_verdict(raw, _check(), transcript)


# ------------------------------------------------------------- evidence the old check rejected


@pytest.mark.parametrize(
    ("case_id", "check_id"),
    [
        ("CA-01", "Q07"),  # "CALLER: … ... AGENT: …"
        ("ME-04", "Q10"),  # an inline "TOOL name(args)" inside a fragment
        ("BK-16", "G06"),  # two lines that are not adjacent, joined by a newline
        ("CR-02", "Q10"),  # inline "COMMIT: …" and "COMMIT done" inside a fragment
        ("BK-14", "Q10"),  # three fragments, 47 words in all
        ("WL-07", "Q09"),  # one fragment of 42 words
    ],
)
def test_real_rejected_evidence_is_now_found(case_id: str, check_id: str) -> None:
    row = _fixture(case_id, check_id)
    verdict = row["verdict"] or "PASS"
    parsed = _parse(verdict, row["evidence"], row["transcript"])
    assert (parsed.verdict, parsed.reason) == (verdict, "r")


def test_a_quote_spliced_inside_one_line_is_still_refused() -> None:
    row = _fixture("CL-07", "G06")
    parsed = _parse("PASS", row["evidence"], row["transcript"])
    assert parsed.verdict == "UNKNOWN"
    assert "not in the transcript" in parsed.reason


def test_one_invented_fragment_among_real_ones_is_refused() -> None:
    row = _fixture("CA-01", "Q07")
    invented = row["evidence"] + " ... AGENT: I have booked you a massage for Saturday."
    parsed = _parse("PASS", invented, row["transcript"])
    assert parsed.verdict == "UNKNOWN"
    assert "not in the transcript" in parsed.reason


TRANSCRIPT = "\n".join(
    [
        "CALLER: Book me in with Marcus on Monday",
        "AGENT (readback): Shall I book a Men's Haircut — Monday at 3pm, $65?",
        "CONFIRM: tapped Confirm",
        "COMMIT: create h1",
        "COMMIT done",
        "AGENT: Booked. Nothing's wrong — all three are near you.",
    ]
)


@pytest.mark.parametrize(
    "evidence",
    [
        "nothing’s WRONG - all three are near you",  # curly apostrophe, hyphen for a dash, case
        "Nothing’s wrong – all three are near you.",  # en dash
        "Nothing's wrong —\n all   three",  # a no-break space, a newline, runs of spaces
        "AGENT: Shall I book a Men's Haircut",  # the label of a labelled line
        "Shall I book a Men’s Haircut — Monday at 3pm",  # the label left out
        "AGENT (readback): Shall I book … AGENT: Booked.",  # a Unicode ellipsis joins
        "Book me in with Marcus / Shall I book a Men's Haircut",  # " / " joins
        "Book me in with Marcus...Shall I book a Men's Haircut",  # "..." with no spaces
        "“Book me in with Marcus” ... “Shall I book a Men's Haircut”",  # quoted fragments
        "CONFIRM: tapped Confirm COMMIT: create h1 COMMIT done",
    ],
)
def test_evidence_is_compared_normalised(evidence: str) -> None:
    assert _parse("PASS", evidence, TRANSCRIPT).verdict == "PASS"


def test_a_short_fragment_is_not_checked_but_a_long_one_must_be_there() -> None:
    # "Right." is under 3 words, so it is not checked; the other fragment is.
    assert _parse("PASS", "Right. ... Shall I book a Men's Haircut", TRANSCRIPT).verdict == "PASS"
    assert _parse("PASS", "Right. ... Shall I book a massage", TRANSCRIPT).verdict == "UNKNOWN"
    # Only short fragments: each must be there, or nothing was verified at all.
    assert _parse("PASS", "Booked. ... Monday", TRANSCRIPT).verdict == "PASS"
    assert _parse("PASS", "Nope. ... Never", TRANSCRIPT).verdict == "UNKNOWN"


def test_the_word_cap_counts_fragment_words_without_labels() -> None:
    long_line = " ".join(f"w{i}" for i in range(61))
    transcript = f"CALLER: hi\nAGENT: {long_line}"
    over = _parse("PASS", long_line, transcript)
    assert (over.verdict, over.reason) == (
        "UNKNOWN",
        f"unresolved: evidence longer than {judging.EVIDENCE_MAX_WORDS} words",
    )
    fifty_nine = " ".join(f"w{i}" for i in range(59))
    labelled = f"CALLER: hi ... AGENT: {fifty_nine}"  # 60 words: labels and "..." are not words
    assert _parse("PASS", labelled, transcript).verdict == "PASS"
    assert judging.EVIDENCE_MAX_WORDS == 60


# --------------------------------------------------------------------- FAIL by absence


def test_a_fail_by_absence_quotes_absent_and_names_what_is_missing() -> None:
    parsed = _parse("FAIL", "(absent)", TRANSCRIPT, reason="the readback never gave the price")
    assert (parsed.verdict, parsed.evidence, parsed.as_check()["pass"]) == (
        "FAIL",
        "(absent)",
        False,
    )
    assert _parse("FAIL", " (Absent) ", TRANSCRIPT, reason="no price").verdict == "FAIL"


@pytest.mark.parametrize(
    ("verdict", "evidence", "reason"),
    [
        ("PASS", "(absent)", "nothing went wrong"),  # a pass must quote what met the rule
        ("FAIL", "(absent)", ""),  # absence of what? the reason must say
        ("FAIL", "", "no readback"),  # a blank is not a claim of absence
    ],
)
def test_absence_is_only_a_fail_with_a_reason(verdict: str, evidence: str, reason: str) -> None:
    parsed = _parse(verdict, evidence, TRANSCRIPT, reason=reason)
    assert parsed.verdict == "UNKNOWN"
    assert parsed.reason.startswith("unresolved")


# ---------------------------------------------------------------------------- NA


def test_na_is_a_verdict_that_is_neither_pass_nor_fail() -> None:
    parsed = _parse("NA", "", TRANSCRIPT, reason="no readback, CONFIRM or COMMIT happened")
    check = parsed.as_check()
    assert (parsed.verdict, check["pass"], check["value"]) == ("NA", None, "NA")
    assert "NA" in judging.VERDICT_SCHEMA["properties"]["verdict"]["enum"]
    assert '"NA"' in judging.JUDGE_SYSTEM_PROMPT


def test_na_needs_a_reason() -> None:
    parsed = _parse("NA", "", TRANSCRIPT, reason="")
    assert parsed.verdict == "UNKNOWN"
    assert parsed.reason.startswith("unresolved")


def _na(check_id: str) -> dict[str, Any]:
    return {"id": check_id, "pass": None, "hard": True, "value": "NA", "detail": "no hold"}


def _unknown(check_id: str) -> dict[str, Any]:
    return {"id": check_id, "pass": None, "hard": False, "value": "UNKNOWN", "detail": "?"}


def test_na_is_left_out_of_the_score_and_of_needs_human() -> None:
    grade: dict[str, Any] = {
        "case_id": "BK-05",
        "run_id": "rep-0",
        "checks": [{"id": "G01", "pass": True, "hard": True}],
    }
    judged = {
        "checks": [_na("B01"), _na("G02"), _unknown("Q06")],
        "judge_model": "j",
        "judge_provider": "claude_cli",
        "prompt_sha": judging.PROMPT_SHA,
        "same_as_under_test": False,
    }
    judging.merge(grade, judged, {"calibrated": False, "why": "none"})
    assert (grade["score"], grade["hard_fail"]) == (100, False)
    assert judging.needs_person([grade]) == {"BK-05": ["Q06"]}
    row = code.aggregate([grade])["cases"]["BK-05"]
    assert row["needs_human"] == ["Q06"]
    assert row["pass_k"] is True
    lines = "\n".join(format_judge([grade]))
    assert "needs a person: Q06" in lines
    assert "B01" not in lines.split("needs a person:")[1]


async def test_calibration_counts_na_against_agreement() -> None:
    def na(prompt: str) -> str:
        return _reply(verdict="NA", evidence="", reason="no hold in this call")

    owner = [judging.OwnerVerdict("BK-05", "Q10", "PASS", TRANSCRIPT, "t")]
    model = _FixedModel(na)
    table = await judging.calibrate(
        judging.Judge(model=model, model_id="j", provider="anthropic"), "v3", owner
    )
    assert table["agreement"] == 0.0
    assert table["per_check"]["Q10"]["na"] == 1


class _FixedModel:
    def __init__(self, answer: Any) -> None:
        self.answer = answer

    async def ainvoke(self, messages: Any) -> Any:
        from langchain_core.messages import AIMessage

        return AIMessage(content=self.answer(messages[1].content))


# ------------------------------------------------------------------ the raw reply is kept


def test_the_raw_reply_is_kept_on_the_check() -> None:
    raw = _reply(verdict="PASS", evidence="I never said this", reason="r")
    check = judging.parse_verdict(raw, _check(), TRANSCRIPT).as_check()
    assert check["value"] == "UNKNOWN"
    assert check["raw"] == raw


# --------------------------------------------------------------------------- regrade


EVENTS = [
    {"type": "caller_speech", "t_start": 1.0, "t_end": 1.5, "text": "Book me in with Marcus"},
    {"type": "agent_speech", "t_start": 2.0, "t_end": 3.0, "text": "Nothing’s wrong — Monday?"},
    {"type": "caller_speech", "t_start": 4.0, "t_end": 4.5, "text": "Yes, Monday at 3pm"},
    {"type": "agent_speech", "t_start": 5.0, "t_end": 6.0, "text": "Which barber would you like?"},
]


def _judged(check_id: str, value: str, detail: str, evidence: str = "", **extra: Any) -> Any:
    passed = {"PASS": True, "FAIL": False}.get(value)
    return {
        "id": check_id,
        "pass": passed,
        "hard": check_id == "G06",
        "value": value,
        "detail": detail,
        "evidence": evidence,
        "question": f"the rule of {check_id}",
        "source": "catalog",
        **extra,
    }


def _record(judge_checks: list[dict[str, Any]]) -> dict[str, Any]:
    code_checks = [{"id": "G01", "pass": True, "hard": True, "value": 1, "detail": "d"}]
    grade = {
        "case_id": "BK-05",
        "run_id": "rep-0",
        "golden_set": "v3",
        "checks": [*code_checks, *judge_checks],
        "hard_fail": False,
        "score": 100,
        "judge": {
            "case_id": "BK-05",
            "run_id": "rep-0",
            "checks": judge_checks,
            "judge_model": "opus",
            "judge_provider": "claude_cli",
            "prompt_sha": "aab5aa0d0264f31c",
            "same_as_under_test": False,
            "temperature": 0,
            "under_test": {},
            "calibration": {"calibrated": False, "why": "no calibration recorded"},
        },
        "run": {"run_id": "rep-0", "case_id": "BK-05", "events": EVENTS},
    }
    return {"run_id": "r1", "scenario_outcomes": [{"scenario_name": "BK-05", "golden": [grade]}]}


def test_regrade_reapplies_the_rules_to_stored_raw_replies() -> None:
    fail_raw = _reply(
        verdict="FAIL", evidence="CALLER: Yes, Monday at 3pm ... AGENT: Which barber", reason="x"
    )
    na_raw = _reply(verdict="NA", evidence="", reason="there was no readback")
    record = _record(
        [
            _judged("Q07", "UNKNOWN", "unresolved: FAIL quotes words", raw=fail_raw),
            # BK-05's own G02 criterion: a catalog G02 is not asked of a run with no hold (G-D27).
            _judged("G02", "UNKNOWN", "unresolved: verdict malformed", raw=na_raw, source="case"),
        ]
    )
    summary = judging.regrade_record(record)
    grade = record["scenario_outcomes"][0]["golden"][0]
    after = {c["id"]: c for c in grade["judge"]["checks"]}
    assert (after["Q07"]["value"], after["Q07"]["pass"]) == ("FAIL", False)
    assert after["G02"]["value"] == "NA"
    assert [c["id"] for c in grade["checks"]] == ["G01", "Q07", "G02"]
    assert grade["score"] == 50  # G01 passed, Q07 failed, G02 is NA and decides nothing
    assert grade["judge"]["regraded"]["from_raw"] == 2
    assert summary["before"] == {"UNKNOWN": 2}
    assert summary["after"] == {"FAIL": 1, "NA": 1}


def test_regrade_recovers_a_legacy_quote_rejection_without_a_raw_reply() -> None:
    record = _record(
        [
            _judged(
                "Q10",
                "UNKNOWN",
                "unresolved: PASS quotes words not in the transcript",
                "CALLER: Book me in with Marcus ... AGENT: Nothing's wrong - Monday?",
            ),
            _judged("B01", "UNKNOWN", "unresolved: evidence longer than 40 words", "w " * 45),
            _judged(
                "G02",
                "UNKNOWN",
                "The check doesn't apply here: there was no readback.",
                source="case",
            ),
            _judged("Q06", "PASS", "fine", "Which barber would you like?"),
        ]
    )
    summary = judging.regrade_record(record)
    after = {c["id"]: c for c in record["scenario_outcomes"][0]["golden"][0]["judge"]["checks"]}
    assert (after["Q10"]["value"], after["Q10"]["pass"]) == ("PASS", True)
    assert after["Q10"]["detail"] == judging.LEGACY_REASON
    # Its verdict word was never stored, and a judge UNKNOWN is not re-read as NA: unchanged.
    assert after["B01"]["value"] == after["G02"]["value"] == "UNKNOWN"
    assert after["Q06"]["value"] == "PASS"
    assert summary["recovered_legacy"] == 1
    assert summary["unrecoverable"] == {"evidence longer than 40 words, verdict not stored": 1}


def test_regrade_command_writes_the_regraded_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from concierge.evals.run import main

    source = tmp_path / "record.json"
    record = _record(
        [
            _judged(
                "Q10",
                "UNKNOWN",
                "unresolved: PASS quotes words not in the transcript",
                "CALLER: Book me in with Marcus ... AGENT: Which barber",
            )
        ]
    )
    source.write_text(json.dumps(record))
    out = tmp_path / "regraded.json"
    assert main(["judge", "regrade", str(source), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "UNKNOWN 1 -> 0" in printed
    written = json.loads(out.read_text())
    check = written["scenario_outcomes"][0]["golden"][0]["judge"]["checks"][0]
    assert check["value"] == "PASS"
    assert json.loads(source.read_text()) == record  # the source record is left as it was


def test_regrade_refuses_a_record_with_no_judged_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from concierge.evals.run import main

    source = tmp_path / "record.json"
    source.write_text(json.dumps({"run_id": "r", "scenario_outcomes": [{"golden": None}]}))
    assert main(["judge", "regrade", str(source)]) == 2
    assert "no judged golden runs" in capsys.readouterr().err
