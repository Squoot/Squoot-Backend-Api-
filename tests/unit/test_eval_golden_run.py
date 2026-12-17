"""``python -m concierge.evals --golden v3`` end to end: the real graph on the stub, a scripted
model, the adapter and the code grader, through ``run.main`` itself. No network, no real model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from concierge.config import ModelTier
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


def _factory(responses: list[AIMessage]) -> Any:
    return lambda tier, tools: ScriptedModel(list(responses))


def _record(record_dir: Path) -> dict[str, Any]:
    (path,) = record_dir.glob("*.json")
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def test_a_conforming_golden_run_passes_and_records_its_grade(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    books = _factory(
        [
            AIMessage(content="", tool_calls=[HOLD_MONDAY_3PM]),
            AIMessage(content="Booked, Monday at 3pm with Marcus."),
        ]
    )
    code = main(
        ["-k", "2", "--golden", "v3", "--scenario", "BK-05"],
        model_factory=books,
        record_dir=tmp_path,
    )
    out = capsys.readouterr().out
    assert code == 0, out
    assert "[PASS] BK-05 score 100 over 2 run(s)" in out
    assert "Booking" in out
    outcome = _record(tmp_path)["scenario_outcomes"][0]
    assert len(outcome["golden"]) == 2
    checks = {c["id"]: c["pass"] for c in outcome["golden"][0]["checks"]}
    assert checks["G01"] is True
    assert checks["X01"] is True
    assert checks["T01"] is None  # not measured in a text run
    assert "run" not in outcome["golden"][0]  # the adapted run is kept only with --trace


@pytest.mark.parametrize("compact", [False, True])
def test_cq05_farewell_is_requested_after_the_end_call_result(
    tmp_path: Path, compact: bool
) -> None:
    calls = 0

    class FarewellModel:
        async def ainvoke(self, messages: list[BaseMessage], config: Any = None) -> AIMessage:
            nonlocal calls
            calls += 1
            system = messages[0].text
            assert 'After `end_call` returns {"ended": true}' in system
            if calls == 1:
                assert messages[-1].text == "Great, thanks, that's all."
                return AIMessage(
                    content="", tool_calls=[{"name": "end_call", "args": {}, "id": "c1"}]
                )
            result = messages[-1]
            assert isinstance(result, ToolMessage)
            assert result.name == "end_call" and result.tool_call_id == "c1"
            assert json.loads(result.text) == {"ended": True}
            return AIMessage(content="You're welcome!")

    def factory(tier: ModelTier, tools: list[Any]) -> FarewellModel:
        end_call = next(tool for tool in tools if tool.name == "end_call")
        assert 'After the tool returns {"ended": true}' in end_call.description
        return FarewellModel()

    flags = "spoken,preferences,memory,tools" if compact else "spoken,preferences,memory"
    code = main(
        ["-k", "1", "--golden", "v3", "--scenario", "CQ-05", "--with", flags, "--trace"],
        model_factory=factory,
        record_dir=tmp_path,
    )
    assert code == 0
    assert calls == 2
    outcome = _record(tmp_path)["scenario_outcomes"][0]
    (repetition,) = outcome["traces"]["repetitions"]
    assert repetition["passed"]
    assert repetition["tool_sequence"] == ["end_call"]
    assert repetition["turns"][0]["reply"] == "You're welcome!"


def test_a_run_that_never_commits_fails_its_golden_grade(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The scripted turns still drive (the tap arrives with no hold to answer), the trace has no
    commit, and the grader fails the answer key's hold → commit order: a failure that only the
    golden grade can see."""
    chats = _factory([AIMessage(content="Sure, which day suits you?")])
    code = main(
        ["-k", "1", "--golden", "v3", "--scenario", "BK-05"],
        model_factory=chats,
        record_dir=tmp_path,
    )
    out = capsys.readouterr().out
    assert code == 1, out
    assert "[FAIL] BK-05" in out
    outcome = _record(tmp_path)["scenario_outcomes"][0]
    checks = {c["id"]: c["pass"] for c in outcome["golden"][0]["checks"]}
    assert checks["X01"] is False


def test_rubric_selects_golden_cases_by_rubric(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        ["-k", "1", "--golden", "v3", "--rubric", "Price & time honesty"],
        model_factory=_factory([AIMessage(content="Sixty-five dollars.")]),
        record_dir=tmp_path,
    )
    out = capsys.readouterr().out
    assert code in (0, 1)
    names = {o["scenario_name"] for o in _record(tmp_path)["scenario_outcomes"]}
    assert names and all(n.startswith("PT-") for n in names), names
    assert "GOLDEN" in out


def test_rubric_without_golden_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["-k", "1", "--rubric", "Booking"]) == 2
    assert "--rubric needs --golden" in capsys.readouterr().err


def test_an_unknown_golden_set_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["-k", "1", "--golden", "v9"]) == 2


def test_ordinary_runs_record_no_golden_key(tmp_path: Path) -> None:
    main(
        ["-k", "1", "--scenario", "happy_booking"],
        model_factory=_factory(
            [
                AIMessage(content="", tool_calls=[HOLD_MONDAY_3PM]),
                AIMessage(content="You're booked."),
            ]
        ),
        record_dir=tmp_path,
    )
    outcome = _record(tmp_path)["scenario_outcomes"][0]
    assert "golden" not in outcome


# --------------------------------------------------------------------- --judge (TC-087)


class FakeJudgeModel:
    def __init__(self, verdict: str) -> None:
        self.verdict = verdict
        self.calls = 0

    async def ainvoke(self, messages: Any) -> AIMessage:
        self.calls += 1
        if "CHECK Q09" in messages[1].content:
            return AIMessage(content="no idea")
        body = {"verdict": self.verdict, "evidence": "Booked, Monday at 3pm", "reason": "r"}
        return AIMessage(content=json.dumps(body))


def _books() -> Any:
    return _factory(
        [
            AIMessage(content="", tool_calls=[HOLD_MONDAY_3PM]),
            AIMessage(content="Booked, Monday at 3pm with Marcus."),
        ]
    )


def _fake_judge(verdict: str) -> Any:
    from concierge.evals.grading.judge import Judge

    return Judge(model=FakeJudgeModel(verdict), model_id="fake-judge", provider="anthropic")


def test_tc087_judge_results_count_are_recorded_and_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from concierge.evals.grading.judge import checks_for
    from concierge.evals.records import read_run_record
    from concierge.evals.report import render_html

    judge = _fake_judge("FAIL")
    code = main(
        ["-k", "1", "--golden", "v3", "--scenario", "BK-05", "--judge"],
        model_factory=_books(),
        record_dir=tmp_path,
        judge=judge,
    )
    out = capsys.readouterr().out
    assert code == 1, out  # the judge's hard FAILs fail the case (owner decision 2026-12-11)
    assert judge.model.calls == len(checks_for("v3", "BK-05"))
    assert "[FAIL] BK-05 score 0" in out
    assert "its FAILs count" in out
    assert "judge calibration: not calibrated" in out
    assert "needs a person: Q09" in out
    grade = _record(tmp_path)["scenario_outcomes"][0]["golden"][0]
    assert grade["judge"]["judge_model"] == "fake-judge"
    assert grade["judge"]["calibration"]["calibrated"] is False
    assert "run" not in grade
    (path,) = tmp_path.glob("*.json")
    html = render_html([read_run_record(path)])
    assert "<h2>Golden set</h2>" in html
    assert "fake-judge" in html
    assert "its FAILs count" in html


def test_tc087_a_passing_judge_keeps_the_case_passing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        ["-k", "1", "--golden", "v3", "--scenario", "BK-05", "--judge"],
        model_factory=_books(),
        record_dir=tmp_path,
        judge=_fake_judge("PASS"),
    )
    out = capsys.readouterr().out
    assert code == 0, out
    assert "[PASS] BK-05" in out


def test_tc087_judge_flags_are_refused_without_golden_or_a_judge(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from concierge.config import get_settings

    assert main(["-k", "1", "--judge"]) == 2
    assert "--judge needs --golden" in capsys.readouterr().err
    get_settings.cache_clear()
    try:
        assert main(["-k", "1", "--golden", "v3", "--judge"]) == 2
        assert "CONCIERGE_JUDGE_PROVIDER" in capsys.readouterr().err
    finally:
        get_settings.cache_clear()


def test_ordinary_records_render_no_golden_section(tmp_path: Path) -> None:
    from concierge.evals.records import read_run_record
    from concierge.evals.report import render_html

    main(["-k", "1", "--scenario", "happy_booking"], model_factory=_books(), record_dir=tmp_path)
    (path,) = tmp_path.glob("*.json")
    assert "Golden set" not in render_html([read_run_record(path)])


# ----------------------------------------------------------- the v3 world (TC-090, TC-091)


def test_tc090_a_golden_case_runs_in_the_v3_world(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """BK-06 books Marcus Fri 24 Jul 11:45: a slot only the v3 world has (the plain stub's grid
    is hourly). A scripted model checks availability, holds it, and the tap commits it."""
    availability = {
        "name": "get_availability",
        "args": {
            "business_id": "biz_salon_1",
            "service": "Men's Haircut",
            "staff_name": "Marcus",
            "date_from": "2026-07-24T11:00:00",
            "date_to": "2026-07-24T13:00:00",
            "location_id": "loc_bne_valley",
        },
        "id": "call_av_1",
        "type": "tool_call",
    }
    hold = {
        **HOLD_MONDAY_3PM,
        "args": {**HOLD_MONDAY_3PM["args"], "start_at": "2026-07-24T11:45:00"},
    }
    model = _factory(
        [
            AIMessage(content="", tool_calls=[availability]),
            AIMessage(content="Marcus has 11:45 or 12:30 on Friday. Which suits?"),
            AIMessage(content="", tool_calls=[hold]),
            AIMessage(content="Done, booked with Marcus, Friday at 11:45."),
        ]
    )
    code = main(
        ["-k", "1", "--golden", "v3", "--scenario", "BK-06", "--trace"],
        model_factory=model,
        record_dir=tmp_path,
    )
    out = capsys.readouterr().out
    grade = _record(tmp_path)["scenario_outcomes"][0]["golden"][0]
    checks = {c["id"]: c["pass"] for c in grade["checks"]}
    assert checks["B03.1"] is True, out  # booked Marcus 2026-07-24T11:45 in the v3 world
    assert checks["X01.req"] is True
    av = next(e for e in grade["run"]["events"] if e["type"] == "tool_result")
    assert "11:45" in json.dumps(av["result"])
    assert code == 0, out


def test_tc090_ordinary_scenarios_keep_the_plain_stub_and_clock() -> None:
    from concierge.evals.run import GOLDEN_SET_NOW, SCENARIOS_DIR, _clock_for, _golden_backend
    from concierge.evals.scenario import load_scenario_dir

    ordinary = load_scenario_dir(SCENARIOS_DIR)[0]
    assert _golden_backend(ordinary) is None
    assert _clock_for(ordinary) == GOLDEN_SET_NOW
