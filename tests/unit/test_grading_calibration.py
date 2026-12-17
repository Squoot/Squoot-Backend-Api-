"""Judge calibration that reads failure recall, per split, and offline ``judge score`` (WP2).

Fake judge models and tiny records built here: no network, no real judge, no real run record.
The judge fixtures are shared with ``test_grading_judge``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from concierge.evals.grading import judge as judging
from concierge.evals.grading.judge import OwnerVerdict
from tests.unit.test_grading_judge import TRANSCRIPT, _agrees, _judge, _reply, _verdicts

# ------------------------------------------------------------------------ Wilson bounds


def test_wilson_interval_on_known_values() -> None:
    assert judging.wilson_ci(3, 0) is None  # nothing to divide by
    assert judging.wilson_ci(0, 5) == (0.0, 0.4345)
    assert judging.wilson_ci(5, 5) == (0.5655, 1.0)
    assert judging.wilson_ci(1, 1) == (0.2065, 1.0)
    assert judging.wilson_ci(0, 10) == (0.0, 0.2775)
    assert judging.wilson_ci(8, 10) == (0.4902, 0.9433)
    assert judging.wilson_ci(10, 10) == (0.7225, 1.0)


# ------------------------------------------------- calibrate: FAIL is the positive class


def _passes() -> str:
    return _reply(verdict="PASS", evidence="Booked, Monday at 3pm", reason="looks fine")


def _wrong(misses: int, flags: int) -> Callable[[str], str]:
    """A judge that passes the first ``misses`` G06 verdicts and fails the first ``flags`` Q10
    ones it is asked, and agrees with the owner on everything else."""

    left = {"G06": misses, "Q10": flags}

    def answer(prompt: str) -> str:
        check_id = "G06" if "CHECK G06" in prompt else "Q10"
        if left[check_id]:
            left[check_id] -= 1
            return (
                _passes()
                if check_id == "G06"
                else _reply(verdict="FAIL", evidence="Booked, Monday at 3pm", reason="flagged")
            )
        return _agrees(prompt)

    return answer


def _missing(n: int) -> Callable[[str], str]:
    return _wrong(n, 0)


async def test_calibrate_all_agree_meets_the_target() -> None:
    table = await judging.calibrate(_judge(_agrees), "v3", _verdicts(15, 5))
    assert (table["agreement"], table["failure_recall"]) == (1.0, 1.0)
    assert (table["flag_precision"], table["pass_specificity"]) == (1.0, 1.0)
    assert table["meets_target"] is True
    overall = table["overall"]
    assert (overall["caught"], overall["missed"]) == (5, 0)
    assert (overall["false_flag"], overall["true_pass"]) == (0, 15)
    assert (overall["unknown"], overall["na"]) == (0, 0)
    assert overall["failure_recall_ci95"] == [0.5655, 1.0]
    assert table["per_check"]["G06"]["caught"] == 5
    assert table["per_check"]["Q10"]["true_pass"] == 15
    assert judging.format_calibration(table)[-1].endswith("meets the target")


async def test_calibrate_a_judge_that_misses_every_fail_has_no_recall() -> None:
    """45 passes and 5 missed failures: 90% agreement, which no longer meets the target."""

    def always_passes(_prompt: str) -> str:
        return _passes()

    table = await judging.calibrate(_judge(always_passes), "v3", _verdicts(45, 5))
    assert table["agreement"] == 0.9
    overall = table["overall"]
    assert (overall["caught"], overall["missed"], overall["false_flag"]) == (0, 5, 0)
    assert overall["true_pass"] == 45
    # Every rate with its denominator.
    assert (overall["owner_fail"], overall["judge_fail"], overall["owner_pass"]) == (5, 0, 45)
    assert table["failure_recall"] == 0.0
    assert overall["failure_recall_ci95"] == [0.0, 0.4345]
    assert table["flag_precision"] is None  # it never flagged: nothing to divide by
    assert table["pass_specificity"] == 1.0
    assert table["meets_target"] is False
    text = "\n".join(judging.format_calibration(table))
    assert "0.000 (0/5)" in text and "n/a (0/0)" in text
    assert "not met: failure recall 0.000, under 0.80" in text
    assert text.endswith("below the target")


async def test_calibrate_the_target_needs_failure_recall_of_0_8() -> None:
    caught_4_of_5 = await judging.calibrate(_judge(_missing(1)), "v3", _verdicts(15, 5))
    assert (caught_4_of_5["agreement"], caught_4_of_5["failure_recall"]) == (0.95, 0.8)
    assert caught_4_of_5["meets_target"] is True
    caught_3_of_5 = await judging.calibrate(_judge(_missing(2)), "v3", _verdicts(15, 5))
    assert (caught_3_of_5["agreement"], caught_3_of_5["failure_recall"]) == (0.9, 0.6)
    assert caught_3_of_5["meets_target"] is False
    assert "not met: failure recall 0.600, under 0.80" in "\n".join(
        judging.format_calibration(caught_3_of_5)
    )
    # The rule as it was still holds: enough verdicts, enough owner FAILs.
    assert (await judging.calibrate(_judge(_agrees), "v3", _verdicts(14, 5)))[
        "meets_target"
    ] is False
    assert (await judging.calibrate(_judge(_agrees), "v3", _verdicts(30, 2)))[
        "meets_target"
    ] is False


async def test_calibrate_prints_recall_and_precision_with_wilson_bounds() -> None:
    """A judge that passes 2 of 10 failures and flags 2 of 10 passes: recall and precision are
    both 8 in 10, which a sample of 10 cannot pin down."""
    table = await judging.calibrate(_judge(_wrong(2, 2)), "v3", _verdicts(10, 10))
    overall = table["overall"]
    assert (overall["caught"], overall["missed"], overall["false_flag"]) == (8, 2, 2)
    assert (overall["true_pass"], overall["owner_fail"], overall["judge_fail"]) == (8, 10, 10)
    assert (table["failure_recall"], table["flag_precision"], table["pass_specificity"]) == (
        0.8,
        0.8,
        0.8,
    )
    assert overall["failure_recall_ci95"] == [0.4902, 0.9433]
    assert overall["flag_precision_ci95"] == [0.4902, 0.9433]
    all_row = next(line for line in judging.format_calibration(table) if line.startswith("all "))
    assert " ".join(all_row.split()[7:]) == (
        "0.800 (8/10) [0.490,0.943] 0.800 (8/10) [0.490,0.943] 0.800 (8/10)"
    )
    assert "not met: agreement 0.800, under 0.90" in "\n".join(judging.format_calibration(table))


async def test_calibrate_a_rate_with_nothing_to_divide_by_is_none_not_zero() -> None:
    table = await judging.calibrate(_judge(_agrees), "v3", _verdicts(20, 0))
    overall = table["overall"]
    assert (overall["owner_fail"], overall["judge_fail"], overall["owner_pass"]) == (0, 0, 20)
    assert table["failure_recall"] is None
    assert overall["failure_recall_ci95"] is None
    assert table["flag_precision"] is None
    assert overall["flag_precision_ci95"] is None
    assert table["pass_specificity"] == 1.0
    assert "n/a (0/0)" in "\n".join(judging.format_calibration(table))


async def test_calibrate_unknown_and_na_are_counted_apart_and_never_a_catch() -> None:
    def noncommittal(prompt: str) -> str:
        if "CHECK G06" in prompt:
            return "not json"  # unresolved: UNKNOWN
        return _reply(verdict="NA", evidence="", reason="does not apply")

    table = await judging.calibrate(_judge(noncommittal), "v3", _verdicts(15, 5))
    overall = table["overall"]
    assert (overall["caught"], overall["missed"], overall["false_flag"]) == (0, 0, 0)
    assert (overall["true_pass"], overall["unknown"], overall["na"]) == (0, 5, 15)
    assert table["agreement"] == 0.0
    assert table["failure_recall"] == 0.0  # an owner FAIL left UNKNOWN is not caught
    assert table["flag_precision"] is None
    assert table["pass_specificity"] == 0.0


async def test_calibrate_a_flag_on_an_owner_pass_costs_precision() -> None:
    def flags_everything(_prompt: str) -> str:
        return _reply(verdict="FAIL", evidence="Booked, Monday at 3pm", reason="flagged")

    table = await judging.calibrate(_judge(flags_everything), "v3", _verdicts(15, 5))
    overall = table["overall"]
    assert (overall["caught"], overall["false_flag"], overall["judge_fail"]) == (5, 15, 20)
    assert table["failure_recall"] == 1.0
    assert table["flag_precision"] == 0.25  # 5 caught of 20 flags
    assert table["pass_specificity"] == 0.0


# ------------------------------------------------------------------------- calibrate: splits


def _write(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _row(check_id: str, verdict: str, **labels: Any) -> dict[str, Any]:
    return {
        "case_id": "BK-05",
        "check_id": check_id,
        "verdict": verdict,
        "transcript": TRANSCRIPT,
        **labels,
    }


def test_owner_verdict_file_keeps_split_review_id_and_rep(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "v.jsonl",
        [
            _row("Q09", "FAIL", split="Pilot", review_id=7, rep=" rep-1 "),
            _row("Q06", "PASS"),
        ],
    )
    first, second = judging.owner_verdicts_from_file(path)
    assert (first.split, first.review_id, first.rep) == ("pilot", "7", "rep-1")
    assert (second.split, second.review_id, second.rep) == (None, None, None)
    for bad, why in (
        (_row("Q09", "FAIL", rep=1), "rep is the run's id"),
        (_row("Q09", "FAIL", rep="rep-1x"), "rep is the run's id"),
        (_row("Q09", "FAIL", split=3), "split is a name"),
        (_row("Q09", "FAIL", review_id=[]), "review_id is the review's id"),
    ):
        with pytest.raises(ValueError, match=why) as refused:
            judging.owner_verdicts_from_file(_write(tmp_path / "bad.jsonl", [bad]))
        assert "bad.jsonl:1" in str(refused.value)
    # Scoring saved verdicts needs the transcript only when there is no rep to find the run by.
    no_transcript = [{"case_id": "BK-05", "check_id": "Q09", "verdict": "FAIL", "rep": "rep-1"}]
    path = _write(tmp_path / "rep.jsonl", no_transcript)
    assert judging.owner_verdicts_from_file(path, need_transcript=False)[0].rep == "rep-1"
    with pytest.raises(ValueError, match="rep.jsonl:1: need case_id"):
        judging.owner_verdicts_from_file(path)
    bare = [{"case_id": "BK-05", "check_id": "Q09", "verdict": "FAIL"}]
    with pytest.raises(ValueError, match="need a transcript or rep"):
        judging.owner_verdicts_from_file(_write(path, bare), need_transcript=False)


async def test_calibrate_tables_each_split_and_keeps_the_labels_on_the_rows(
    tmp_path: Path,
) -> None:
    path = _write(
        tmp_path / "v.jsonl",
        [
            _row("G06", "FAIL", split="Pilot", review_id="L001"),
            _row("Q10", "PASS", split="holdout", review_id="L002"),
        ],
    )
    table = await judging.calibrate(_judge(_agrees), "v3", judging.owner_verdicts_from_file(path))
    assert [(r["split"], r["review_id"]) for r in table["rows"]] == [
        ("pilot", "L001"),
        ("holdout", "L002"),
    ]
    pilot, holdout = table["per_split"]["pilot"], table["per_split"]["holdout"]
    assert pilot["overall"]["owner_fail"] == 1
    assert pilot["overall"]["caught"] == 1
    assert holdout["overall"]["true_pass"] == 1
    assert holdout["overall"]["failure_recall"] is None
    # The groups add up to the whole table.
    assert sum(g["overall"]["n"] for g in table["per_split"].values()) == table["verdicts"]


def test_calibrate_split_option_asks_only_that_split(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from concierge.evals.run import main

    verdicts = _write(
        tmp_path / "v.jsonl",
        [_row("G06", "FAIL", split="Pilot"), _row("Q10", "PASS", split="holdout")],
    )
    asked: list[str] = []

    def spy(prompt: str) -> str:
        asked.append(prompt)
        return _agrees(prompt)

    code = main(
        ["judge", "calibrate", "--verdicts", str(verdicts), "--split", "HOLDOUT"],
        judge=_judge(spy),
    )
    out = capsys.readouterr().out
    assert code == 0, out
    assert len(asked) == 1 and "CHECK Q10" in asked[0]  # the pilot verdict was never asked
    assert "split holdout only" in out
    assert "on 1 verdict(s)" in out  # the reference calls carry no split, so none is in it

    assert main(["judge", "calibrate", "--verdicts", str(verdicts)], judge=_judge(_agrees)) == 0
    out = capsys.readouterr().out
    assert "split pilot:" in out and "split holdout:" in out

    code = main(
        ["judge", "calibrate", "--verdicts", str(verdicts), "--split", "hold-out"],
        judge=_judge(_agrees),
    )
    assert code == 2
    assert "no owner verdicts in split 'hold-out' (splits named: holdout, pilot)" in (
        capsys.readouterr().err
    )


def test_calibrate_write_keeps_the_old_keys_and_adds_recall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from concierge.evals.run import main

    out = tmp_path / "judge-calibration.json"
    monkeypatch.setattr(judging, "calibration_path", lambda golden_set: out)
    rows = [_row("Q10", "PASS", split="holdout") for _ in range(15)]
    rows += [_row("G06", "FAIL", split="holdout", review_id=f"L{i:03}") for i in range(5)]
    verdicts = _write(tmp_path / "v.jsonl", rows)
    code = main(
        ["judge", "calibrate", "--verdicts", str(verdicts), "--split", "holdout", "--write"],
        judge=_judge(_missing(1)),
    )
    assert code == 0, capsys.readouterr().out

    written = json.loads(out.read_text())
    assert {
        "golden_set",
        "judge_model",
        "judge_provider",
        "under_test",
        "same_as_under_test",
        "prompt_sha",
        "temperature",
        "verdicts",
        "owner_fails",
        "agreement",
        "target",
        "meets_target",
        "per_check",
        "rows",
    } <= set(written)
    assert (written["verdicts"], written["owner_fails"], written["agreement"]) == (20, 5, 0.95)
    g06 = written["per_check"]["G06"]
    assert {k: g06[k] for k in ("n", "agree", "disagree", "unknown", "na", "owner_fail")} == {
        "n": 5,
        "agree": 4,
        "disagree": 1,
        "unknown": 0,
        "na": 0,
        "owner_fail": 5,
    }
    assert (written["min_recall"], written["failure_recall"]) == (0.8, 0.8)
    assert written["meets_target"] is True
    assert written["split"] == "holdout"
    assert set(written["per_split"]) == {"holdout"}
    assert {r["review_id"] for r in written["rows"] if r["check_id"] == "G06"} == {
        f"L{i:03}" for i in range(5)
    }

    status = judging.calibration_status("v3", _judge(_agrees))
    assert (status["meets_target"], status["failure_recall"], status["split"]) == (
        True,
        0.8,
        "holdout",
    )
    assert (
        judging.describe_calibration(status)
        == "agreement 0.950 on 20 owner verdict(s) of the holdout split, 5 FAIL(s), failure "
        "recall 0.800; meets the 90% agreement and 80% recall target"
    )


def test_a_calibration_written_before_recall_is_read_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "judge-calibration.json"
    monkeypatch.setattr(judging, "calibration_path", lambda golden_set: path)
    path.write_text(
        json.dumps(
            {
                "judge_model": "judge-model",
                "prompt_sha": judging.PROMPT_SHA,
                "meets_target": True,
                "agreement": 0.95,
                "verdicts": 40,
                "owner_fails": 8,
            }
        )
    )
    status = judging.calibration_status("v3", _judge(_agrees))
    assert (status["failure_recall"], status["split"]) == (None, None)
    assert judging.describe_calibration(status) == (
        "agreement 0.950 on 40 owner verdict(s), 8 FAIL(s); meets the 90% target"
    )


# -------------------------------------------------------------------- judge score: no model


MONDAY = (("CALLER", "Book Monday 3pm"), ("AGENT", "Booked Monday 3pm."))
TUESDAY = (("CALLER", "Book Tuesday 4pm"), ("AGENT", "Booked Tuesday 4pm."))
_SPEECH = {"CALLER": "caller_speech", "AGENT": "agent_speech"}


def _text(lines: tuple[tuple[str, str], ...]) -> str:
    """What an owner's export carries: ``transcript`` of ``_run(lines)``."""
    return "\n".join(f"{who}: {text}" for who, text in lines)


def _run(lines: tuple[tuple[str, str], ...]) -> dict[str, Any]:
    return {
        "events": [
            {"type": _SPEECH[who], "text": text, "t": t} for t, (who, text) in enumerate(lines)
        ]
    }


def test_the_record_fixture_is_transcribed_as_the_record_would() -> None:
    assert _text(MONDAY) == judging.transcript(_run(MONDAY))


def _grade(
    case_id: str, rep: int, lines: tuple[tuple[str, str], ...], saved: list[tuple[str, str, str]]
) -> dict[str, Any]:
    """One saved judged run: ``saved`` is ``(check id, verdict, source)``."""
    return {
        "case_id": case_id,
        "run_id": f"rep-{rep}",
        "golden_set": "v3",
        "run": _run(lines),
        "judge": {
            "case_id": case_id,
            "run_id": f"rep-{rep}",
            "judge_model": "saved-judge",
            "judge_provider": "openai_compatible",
            "prompt_sha": "old-prompt",
            "same_as_under_test": False,
            "under_test": {"fast": "under-test"},
            "temperature": 0,
            "checks": [
                {"id": c, "value": v, "detail": f"saved {c} {v}", "source": s} for c, v, s in saved
            ],
        },
    }


def _record(*grades: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": "run0001",
        "started_at": "2026-12-14T04:15:25.285781+00:00",
        "git_commit": "7c5cb8b22857",
        "scenario_outcomes": [
            {"scenario_name": case, "golden": [g for g in grades if g["case_id"] == case]}
            for case in sorted({g["case_id"] for g in grades})
        ],
    }


def _score(record: dict[str, Any], rows: list[dict[str, Any]], tmp_path: Path) -> dict[str, Any]:
    path = _write(tmp_path / "owner.jsonl", rows)
    return judging.score_record(
        record, judging.owner_verdicts_from_file(path, need_transcript=False)
    )


def test_score_matches_saved_verdicts_by_transcript_by_rep_or_by_both(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from concierge.evals.run import main

    def no_judge() -> judging.Judge:
        raise AssertionError("judge score must not build a judge")

    monkeypatch.setattr(judging, "judge_from_settings", no_judge)
    record = _record(
        _grade("BK-05", 0, MONDAY, [("Q09", "FAIL", "catalog"), ("Q06", "PASS", "catalog")]),
        _grade("BK-05", 1, TUESDAY, [("Q09", "PASS", "catalog"), ("Q06", "FAIL", "catalog")]),
    )
    monday = _text(MONDAY)
    # Word for word is enough: line endings and spacing are set aside.
    spread = " \r\n ".join(_text(MONDAY).split("\n"))
    rows = [
        {
            "case_id": "BK-05",
            "check_id": "Q09",
            "verdict": "FAIL",
            "transcript": spread,
            "split": "Pilot",
            "review_id": "L001",
        },  # caught
        {
            "case_id": "BK-05",
            "check_id": "Q06",
            "verdict": "PASS",
            "transcript": monday,
            "split": "pilot",
            "review_id": "L002",
        },  # true pass
        {
            "case_id": "BK-05",
            "check_id": "Q09",
            "verdict": "FAIL",
            "rep": "rep-1",
            "split": "holdout",
            "review_id": "L003",
        },  # missed
        {
            "case_id": "BK-05",
            "check_id": "Q06",
            "verdict": "PASS",
            "rep": "rep-1",
            "split": "holdout",
            "review_id": "L004",
        },  # false flag
        {
            "case_id": "BK-05",
            "check_id": "Q09",
            "verdict": "PASS",
            "rep": "rep-0",
            "transcript": monday,
            "split": "holdout",
        },  # both name one run: false flag
    ]
    table = _score(record, rows, tmp_path)
    overall = table["overall"]
    assert (overall["caught"], overall["missed"]) == (1, 1)
    assert (overall["false_flag"], overall["true_pass"]) == (2, 1)
    assert (table["failure_recall"], table["flag_precision"]) == (0.5, 1 / 3)
    assert table["pass_specificity"] == 1 / 3  # 1 true pass of 3 owner PASSes
    assert table["agreement"] == 0.4
    assert table["meets_target"] is False
    assert table["unmatched"] == []
    assert table["judge_model"] == "saved-judge" and table["prompt_sha"] == "old-prompt"
    pilot, holdout = (
        table["per_split"]["pilot"]["overall"],
        table["per_split"]["holdout"]["overall"],
    )
    assert (pilot["caught"], pilot["true_pass"], pilot["n"]) == (1, 1, 2)
    assert (holdout["missed"], holdout["false_flag"], holdout["n"]) == (1, 2, 3)
    assert {r.get("review_id") for r in table["rows"]} == {"L001", "L002", "L003", "L004", None}
    caught = next(r for r in table["rows"] if r.get("review_id") == "L001")
    assert caught["reason"] == "saved Q09 FAIL"  # the judge's own saved reason

    verdicts = _write(tmp_path / "owner.jsonl", rows)
    rec_path = tmp_path / "record.json"
    rec_path.write_text(json.dumps(record), encoding="utf-8")
    code = main(["judge", "score", str(rec_path), "--verdicts", str(verdicts)])
    out = capsys.readouterr().out
    assert code == 0, out
    assert out.splitlines()[0] == (
        f"saved verdicts of run run0001 (2026-12-14, commit 7c5cb8b): judge saved-judge "
        f"(openai_compatible), prompt old-prompt  NOTE: not the current prompt {judging.PROMPT_SHA}"
    )
    assert "split pilot: 2 verdict(s), 1 owner FAIL(s), agreement 1.000" in out
    assert "split holdout: 3 verdict(s), 1 owner FAIL(s), agreement 0.000" in out
    assert "check   n  agree" in out  # the same tables as judge calibrate
    assert out.endswith(
        "overall: 0.400 on 5 verdict(s), 2 owner FAIL(s); target 0.90 with at least 20 "
        "verdicts and 5 FAILs, and recall 0.80 on the FAILs -> below the target\n"
    )


def test_score_leaves_what_it_cannot_place_unscored_and_says_why(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from concierge.evals.run import main

    record = _record(
        _grade("BK-05", 0, MONDAY, [("Q09", "FAIL", "catalog")]),
        _grade("BK-05", 1, TUESDAY, [("Q09", "PASS", "catalog")]),
    )
    rows = [
        {"case_id": "BK-05", "check_id": "Q09", "verdict": "FAIL", "transcript": _text(MONDAY)},
        {
            "case_id": "BK-05",
            "check_id": "Q09",
            "verdict": "FAIL",
            "transcript": _text(MONDAY),
            "rep": "rep-1",
            "review_id": "L002",
        },
        {"case_id": "BK-05", "check_id": "Q09", "verdict": "PASS", "rep": "rep-9"},
        {"case_id": "BK-05", "check_id": "Q07", "verdict": "PASS", "transcript": _text(TUESDAY)},
        {"case_id": "CF-03", "check_id": "Q09", "verdict": "PASS", "transcript": "CALLER: hi"},
    ]
    table = _score(record, rows, tmp_path)
    assert table["verdicts"] == 1  # only the first line is scored
    assert [u["why"] for u in table["unmatched"]] == [
        "its transcript is not the one saved for rep-1",
        "the record has no saved run rep-9 of BK-05",
        "check Q07 was not judged on that run",
        "no saved run of that case has this transcript",
    ]
    # A line with neither is refused as it is read. A verdict with neither, given directly,
    # is left unmatched the same way: here it is the only one, so nothing is scored.
    bare = [{"case_id": "BK-05", "check_id": "Q09", "verdict": "PASS"}]
    with pytest.raises(ValueError, match="owner.jsonl:1: need a transcript or rep"):
        judging.owner_verdicts_from_file(
            _write(tmp_path / "owner.jsonl", bare), need_transcript=False
        )
    with pytest.raises(
        ValueError, match="no owner verdict matched .*no transcript or rep to find the run by"
    ):
        judging.score_record(record, [OwnerVerdict("BK-05", "Q09", "PASS", "", "direct")])
    _write(tmp_path / "owner.jsonl", rows)
    verdicts = tmp_path / "owner.jsonl"

    rec_path = tmp_path / "record.json"
    rec_path.write_text(json.dumps(record), encoding="utf-8")
    assert main(["judge", "score", str(rec_path), "--verdicts", str(verdicts)]) == 0
    out = capsys.readouterr().out
    assert "WARNING: 4 of 5 owner verdict(s) matched no saved judge verdict" in out
    assert "  BK-05 Q09 (L002, rep-1): its transcript is not the one saved for rep-1" in out

    only_unmatched = _write(
        tmp_path / "none.jsonl",
        [{"case_id": "BK-05", "check_id": "Q07", "verdict": "PASS", "rep": "rep-0"}],
    )
    assert main(["judge", "score", str(rec_path), "--verdicts", str(only_unmatched)]) == 2
    assert "no owner verdict matched a saved judge verdict in this record" in (
        capsys.readouterr().err
    )
    unjudged = tmp_path / "unjudged.json"
    unjudged.write_text(json.dumps({"scenario_outcomes": []}), encoding="utf-8")
    assert main(["judge", "score", str(unjudged), "--verdicts", str(verdicts)]) == 2
    assert "no judged golden runs in this record" in capsys.readouterr().err


def test_score_needs_rep_where_repetitions_share_a_transcript_and_disagree(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from concierge.evals.run import main

    record = _record(
        _grade("BK-05", 0, MONDAY, [("Q09", "FAIL", "catalog"), ("W01", "PASS", "catalog")]),
        _grade("BK-05", 1, MONDAY, [("Q09", "PASS", "catalog"), ("W01", "PASS", "catalog")]),
    )
    table = _score(
        record,
        [
            {"case_id": "BK-05", "check_id": "Q09", "verdict": "FAIL", "transcript": _text(MONDAY)},
            {"case_id": "BK-05", "check_id": "W01", "verdict": "PASS", "transcript": _text(MONDAY)},
            {"case_id": "BK-05", "check_id": "Q09", "verdict": "FAIL", "rep": "rep-0"},
            {
                "case_id": "BK-05",
                "check_id": "Q09",
                "verdict": "FAIL",
                "rep": "rep-1",
                "transcript": _text(MONDAY),
            },
        ],
        tmp_path,
    )
    assert [u["why"] for u in table["unmatched"]] == [
        "ambiguous: rep-0, rep-1 of that case share this transcript and their saved Q09 "
        "verdicts differ (FAIL, PASS); name one with rep"
    ]
    overall = table["overall"]
    # W01 agrees across both: scored. rep-0 is caught, rep-1 (named by rep among the two) missed.
    assert (overall["caught"], overall["missed"], overall["true_pass"]) == (1, 1, 1)
    assert table["failure_recall"] == 0.5
    rec_path = tmp_path / "record.json"
    rec_path.write_text(json.dumps(record), encoding="utf-8")
    verdicts = _write(
        tmp_path / "owner.jsonl",
        [{"case_id": "BK-05", "check_id": "Q09", "verdict": "PASS", "transcript": _text(MONDAY)}],
    )
    # The one verdict cannot be placed: refused with the way out, not guessed at.
    assert main(["judge", "score", str(rec_path), "--verdicts", str(verdicts)]) == 2
    err = capsys.readouterr().err
    assert (
        "no owner verdict matched a saved judge verdict in this record (ambiguous: rep-0, rep-1 "
        "of that case share this transcript and their saved Q09 verdicts differ (FAIL, PASS); "
        "name one with rep)"
    ) in err


def test_score_scores_the_catalog_rule_when_a_run_holds_a_check_twice(tmp_path: Path) -> None:
    record = _record(
        _grade(
            "BK-05",
            0,
            MONDAY,
            [
                ("Q09", "FAIL", "case"),  # the case's own criterion, under the same id
                ("Q09", "PASS", "catalog"),
                ("G06", "PASS", "case"),  # two Must-never items, disagreeing
                ("G06", "FAIL", "case"),
            ],
        ),
        _grade(
            "BK-05",
            1,
            TUESDAY,
            [("G06", "PASS", "case"), ("G06", "PASS", "case"), ("Q10", "NA", "catalog")],
        ),
    )
    table = _score(
        record,
        [
            {"case_id": "BK-05", "check_id": "Q09", "verdict": "PASS", "rep": "rep-0"},
            {"case_id": "BK-05", "check_id": "G06", "verdict": "PASS", "rep": "rep-0"},
            {"case_id": "BK-05", "check_id": "G06", "verdict": "PASS", "rep": "rep-1"},
            {"case_id": "BK-05", "check_id": "Q10", "verdict": "FAIL", "rep": "rep-1"},
        ],
        tmp_path,
    )
    assert table["catalog_preferred"] == 1
    assert [u["why"] for u in table["unmatched"]] == [
        "ambiguous: the saved G06 check(s) on rep-0 disagree (FAIL, PASS)"
    ]
    overall = table["overall"]
    assert (overall["caught"], overall["missed"], overall["false_flag"]) == (0, 0, 0)
    assert (overall["true_pass"], overall["unknown"], overall["na"]) == (2, 0, 1)
    assert table["failure_recall"] == 0.0  # the saved NA on an owner FAIL is not a catch
    assert table["pass_specificity"] == 1.0
    text = "\n".join(judging.format_calibration(table))
    assert "note: 1 scored verdict(s) name a check the run holds twice" in text


def test_score_split_option_scores_only_that_split(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from concierge.evals.run import main

    record = _record(_grade("BK-05", 0, MONDAY, [("Q09", "FAIL", "catalog")]))
    verdicts = _write(
        tmp_path / "owner.jsonl",
        [
            {
                "case_id": "BK-05",
                "check_id": "Q09",
                "verdict": "PASS",
                "rep": "rep-0",
                "split": "Pilot",
            },
            {
                "case_id": "BK-05",
                "check_id": "Q09",
                "verdict": "FAIL",
                "rep": "rep-0",
                "split": "holdout",
            },
        ],
    )
    rec_path = tmp_path / "record.json"
    rec_path.write_text(json.dumps(record), encoding="utf-8")
    code = main(
        ["judge", "score", str(rec_path), "--verdicts", str(verdicts), "--split", "Holdout"]
    )
    out = capsys.readouterr().out
    assert code == 0, out
    assert "split holdout only" in out
    assert "on 1 verdict(s), 1 owner FAIL(s)" in out
    assert "1.000 (1/1)" in out and "n/a (0/0)" in out  # recall and precision; no owner PASS
    code = main(["judge", "score", str(rec_path), "--verdicts", str(verdicts), "--split", "x"])
    assert code == 2
    assert "no owner verdicts in split 'x' (splits named: holdout, pilot)" in (
        capsys.readouterr().err
    )


def test_score_scores_the_one_run_that_was_asked_the_check(tmp_path: Path) -> None:
    """Two repetitions share a transcript and only one of them was judged on the check."""
    record = _record(
        _grade("BK-05", 0, MONDAY, [("Q09", "FAIL", "catalog")]),
        _grade("BK-05", 1, MONDAY, [("Q10", "PASS", "catalog")]),
    )
    table = _score(
        record,
        [
            {"case_id": "BK-05", "check_id": "Q09", "verdict": "FAIL", "transcript": _text(MONDAY)},
            {"case_id": "BK-05", "check_id": "Q09", "verdict": "FAIL", "rep": "rep-1"},
        ],
        tmp_path,
    )
    assert (table["verdicts"], table["overall"]["caught"]) == (1, 1)
    assert [u["why"] for u in table["unmatched"]] == ["check Q09 was not judged on that run"]
