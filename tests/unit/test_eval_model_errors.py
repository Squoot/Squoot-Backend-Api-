"""FX-01 in the eval: a model call that raises ends its repetition as INVALID (an error to re-run),
never as a crash of the whole run and never as a graded reply; the ``claude_cli`` connector's CLI
turns and retries reach the turn trace. Driven through ``run.main`` on the real graph and stub."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from concierge.claude_cli import CliCallError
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
    """Answers each call with the next scripted item; an exception is raised, not returned."""

    def __init__(self, responses: list[AIMessage | Exception]) -> None:
        self._responses = list(responses)

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        if self._responses:
            item = self._responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return AIMessage(content="Anything else?")


def _record(record_dir: Path) -> dict[str, Any]:
    (path,) = record_dir.glob("*.json")
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def test_a_model_error_is_an_invalid_repetition_not_a_crash_or_a_grade(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    failing = CliCallError(
        "claude gave no usable answer after 3 attempt(s): error_max_turns", kind="is_error"
    )
    code = main(
        ["-k", "1", "--golden", "v3", "--scenario", "BK-05", "--trace"],
        model_factory=lambda tier, tools: ScriptedModel([failing]),
        record_dir=tmp_path,
    )
    out = capsys.readouterr().out

    assert code == 1
    assert "INVALID: 1 repetition(s) ended by a model error" in out
    assert "BK-05 repetition 0 turn 1: " in out and "error_max_turns" in out
    outcome = _record(tmp_path)["scenario_outcomes"][0]
    assert outcome["passed"] is False
    assert outcome["errors"] == [
        {"repetition": 0, "turn": 1, "error": str(failing)},
    ]
    assert "golden" not in outcome, "an errored repetition is never graded"
    rep = outcome["traces"]["repetitions"][0]
    assert rep["error"] == str(failing)
    assert rep["turns"][0]["error"].startswith("CliCallError: ")
    assert rep["turns"][0]["reply"] == "", "no words reached the caller"
    assert rep["turns"][0]["connector"][0]["error"].startswith("CliCallError")


def test_a_model_error_the_graph_answered_around_is_invalid_too(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The spoken rewrite catches its model's failure and keeps the draft: the run goes on, but
    the eval does not grade a reply the model under test never got to shape."""
    from concierge.config import get_settings

    long_reply = " ".join(["Sharp and Co. has Monday at three with Marcus for sixty-five."] * 4)
    calls: list[int] = []

    class Model:
        async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
            calls.append(1)
            if len(calls) == 1:
                return AIMessage(content=long_reply)
            raise CliCallError("claude gave no usable answer after 3 attempt(s)", kind="exit")

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
        get_settings.cache_clear()
        try:
            code = main(
                ["-k", "1", "--golden", "v3", "--scenario", "BK-05", "--with", "spoken"],
                model_factory=lambda tier, tools: Model(),
                record_dir=tmp_path,
            )
        finally:
            get_settings.cache_clear()
    out = capsys.readouterr().out
    assert len(calls) >= 2, "the spoken rewrite was asked, and its model call raised"
    assert code == 1
    assert "answered around it" in out
    assert "golden" not in _record(tmp_path)["scenario_outcomes"][0]


def test_a_clean_run_records_no_errors_key(tmp_path: Path) -> None:
    books = [
        AIMessage(content="", tool_calls=[HOLD_MONDAY_3PM]),
        AIMessage(content="Booked, Monday at 3pm with Marcus."),
    ]
    main(
        ["-k", "1", "--golden", "v3", "--scenario", "BK-05", "--trace"],
        model_factory=lambda tier, tools: ScriptedModel(list(books)),
        record_dir=tmp_path,
    )
    outcome = _record(tmp_path)["scenario_outcomes"][0]
    assert "errors" not in outcome
    turn = outcome["traces"]["repetitions"][0]["turns"][0]
    assert "connector" not in turn and "cli_num_turns" not in turn and "error" not in turn


def test_the_connectors_turns_and_retries_reach_the_turn_trace(tmp_path: Path) -> None:
    retried = {
        "claude_cli_attempts": 2,
        "claude_cli_malformed": 0,
        "claude_cli_num_turns": 2,
        "claude_cli_stop_reason": "tool_use",
        "claude_cli_subtype": "success",
        "claude_cli_failures": [{"kind": "turns", "error": "claude took 4 turns"}],
    }
    clean = {**retried, "claude_cli_attempts": 1, "claude_cli_failures": []}
    books = [
        AIMessage(content="", tool_calls=[HOLD_MONDAY_3PM], response_metadata=retried),
        AIMessage(content="Booked, Monday at 3pm with Marcus.", response_metadata=clean),
    ]
    main(
        ["-k", "1", "--golden", "v3", "--scenario", "BK-05", "--trace"],
        model_factory=lambda tier, tools: ScriptedModel(list(books)),
        record_dir=tmp_path,
    )
    turns = _record(tmp_path)["scenario_outcomes"][0]["traces"]["repetitions"][0]["turns"]
    first = turns[0]
    assert first["cli_num_turns"] == [2]
    assert first["connector"] == [{"call": 1, **retried}]
    assert all("connector" not in t for t in turns[1:]), "a clean call adds no note"
