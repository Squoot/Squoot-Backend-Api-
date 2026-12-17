"""FX-02: ``judge rejudge`` asks another judge over a stored record's runs without re-running the
agent, writes a NEW record stamped as re-judged, and refuses a judge that is the model under test
(G-D39). The record under test is made by ``run.main`` itself on the real graph and stub."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from concierge.evals.grading import judge as judging
from concierge.evals.grading.judge import Judge, judge_main, same_model
from concierge.evals.grading.rejudge import agent_models
from concierge.evals.run import main

HOLD_MONDAY_3PM = {
    "name": "hold_create_booking",
    "args": {
        "business_id": "biz_salon_1",
        "service": "Men's Haircut",
        "staff_name": "Marcus",
        "start_at": "2026-07-20T15:00:00",
        "location_id": "loc_bne_valley",
    },
    "id": "call_hold_1",
    "type": "tool_call",
}


class ScriptedModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else?")


def _books(tier: Any, tools: Any) -> ScriptedModel:
    return ScriptedModel(
        [
            AIMessage(content="", tool_calls=[HOLD_MONDAY_3PM]),
            AIMessage(content="Booked, Monday at 3pm with Marcus."),
        ]
    )


class VerdictModel:
    """A judge answering every check with one verdict, quoting the reply."""

    def __init__(self, verdict: str) -> None:
        self.verdict = verdict
        self.calls = 0

    async def ainvoke(self, messages: Any) -> AIMessage:
        self.calls += 1
        body = {"verdict": self.verdict, "evidence": "Booked, Monday at 3pm", "reason": "r"}
        return AIMessage(content=json.dumps(body))


def _judge(verdict: str, model_id: str, under_test: dict[str, str] | None = None) -> Judge:
    return Judge(
        model=VerdictModel(verdict),
        model_id=model_id,
        provider="claude_cli",
        under_test=dict(under_test or {}),
    )


@pytest.fixture
def judged_record(tmp_path: Path) -> Path:
    """A two-case record (k=1) judged FAIL by 'sonnet', the model under test."""
    records = tmp_path / "records"
    for case in ("BK-05", "BK-01"):
        code = main(
            [
                "-k",
                "1",
                "--golden",
                "v3",
                "--scenario",
                case,
                "--judge",
                "--trace",
                "--allow-same-judge",
            ],
            model_factory=_books,
            record_dir=records,
            judge=_judge("FAIL", "sonnet", {"fast": "sonnet", "deep": "sonnet"}),
        )
        assert code in (0, 1)
    # One record of both cases, as a full run writes it.
    first, second = (json.loads(p.read_text()) for p in sorted(records.glob("*.json")))
    first["scenario_outcomes"] += second["scenario_outcomes"]
    first["scenario_names"] += second["scenario_names"]
    first["model_ids"] = {"fast": "", "deep": ""}  # as R5 recorded them
    path = tmp_path / "r5.json"
    path.write_text(json.dumps(first, indent=2, sort_keys=True))
    return path


def test_a_rejudge_replaces_the_judges_verdicts_and_keeps_the_code_checks(
    judged_record: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    original = judged_record.read_text()
    before = json.loads(original)
    opus = _judge("PASS", "opus")
    out = tmp_path / "rejudged.json"

    code = judge_main(["rejudge", str(judged_record), "--out", str(out)], judge=opus)

    printed = capsys.readouterr().out
    assert code == 0, printed
    assert judged_record.read_text() == original, "the stored record is never changed"
    after = json.loads(out.read_text())
    assert after["run_id"] != before["run_id"]
    assert "rejudged" in after["tags"]
    stamp = after["rejudged"]
    assert stamp["from_run_id"] == before["run_id"]
    assert (stamp["judge_model"], stamp["judge_provider"]) == ("opus", "claude_cli")
    assert stamp["prompt_sha"] == judging.PROMPT_SHA
    assert stamp["under_test"] == {"fast": "sonnet", "deep": "sonnet"}
    assert stamp["same_as_under_test"] is False
    assert opus.model.calls > 0
    for old_o, new_o in zip(before["scenario_outcomes"], after["scenario_outcomes"], strict=True):
        old_g, new_g = old_o["golden"][0], new_o["golden"][0]
        n_old = len(old_g["judge"]["checks"])
        n_new = len(new_g["judge"]["checks"])
        assert (
            new_g["checks"][: len(new_g["checks"]) - n_new]
            == old_g["checks"][: len(old_g["checks"]) - n_old]
        ), "code checks unchanged"
        assert new_g["judge"]["judge_model"] == "opus"
        assert {c["value"] for c in new_g["judge"]["checks"]} <= {"PASS", "NA", "UNKNOWN"}
        assert {c["value"] for c in old_g["judge"]["checks"]} >= {"FAIL"}
    assert "rejudge of run" in printed and "judge sonnet -> opus" in printed
    assert "judged FAILs by check:" in printed


def test_a_rejudge_by_the_model_under_test_is_refused(
    judged_record: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "same.json"
    code = judge_main(
        ["rejudge", str(judged_record), "--out", str(out)],
        judge=_judge("PASS", "claude-sonnet-4-5"),
    )
    assert code == 2
    assert "is the model under test" in capsys.readouterr().err
    assert not out.exists()

    code = judge_main(
        ["rejudge", str(judged_record), "--out", str(out), "--allow-same-judge"],
        judge=_judge("PASS", "sonnet"),
    )
    assert code == 0
    assert json.loads(out.read_text())["rejudged"]["same_as_under_test"] is True


def test_a_record_without_runs_cannot_be_rejudged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    records = tmp_path / "records"
    main(
        ["-k", "1", "--golden", "v3", "--scenario", "BK-05"],
        model_factory=_books,
        record_dir=records,
    )
    (path,) = records.glob("*.json")
    assert judge_main(["rejudge", str(path)], judge=_judge("PASS", "opus")) == 2
    assert "keeps no run" in capsys.readouterr().err


def test_an_eval_judged_by_the_model_under_test_is_refused_without_the_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        ["-k", "1", "--golden", "v3", "--scenario", "BK-05", "--judge"],
        model_factory=_books,
        record_dir=tmp_path,
        judge=_judge("PASS", "sonnet", {"fast": "sonnet", "deep": "sonnet"}),
    )
    assert code == 2
    assert "is the model under test" in capsys.readouterr().err
    assert not list(tmp_path.glob("*.json"))


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        ("sonnet", "sonnet", True),
        ("sonnet", "claude-sonnet-4-5", True),
        ("opus", "claude-sonnet-4-5", False),
        ("deepseek-v4-pro", "deepseek-v4-pro", True),
        ("", "", False),
    ],
)
def test_same_model_reads_an_alias_against_a_full_id(a: str, b: str, same: bool) -> None:
    assert same_model(a, b) is same


def test_agent_models_fall_back_to_what_the_judge_stamped() -> None:
    record = {
        "model_ids": {"fast": "", "deep": ""},
        "scenario_outcomes": [{"golden": [{"judge": {"under_test": {"fast": "sonnet"}}}]}],
    }
    assert agent_models(record) == {"fast": "sonnet"}
    assert agent_models({"model_ids": {"fast": "ds"}}) == {"fast": "ds"}
