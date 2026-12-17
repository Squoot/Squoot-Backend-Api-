"""The calendar-write golden-set scenarios (concierge-calendar-write SC-003, #243).

SC-003 itself (each scenario at ``--repetitions 5`` on a real model) is manual, MT-003. What is
pinned here is that the scenarios are runnable on the stub: they load, their calendar fixtures
reach the graph's backend, and a scripted model taking the right path passes every assertion
through the real ``run_scenarios`` — while the wrong path fails, so a pass means something.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from concierge.evals.assertions import (
    NoToolInTurnAssertion,
    evaluate,
    supported_assertion_kinds,
)
from concierge.evals.run import SCENARIOS_DIR, format_report, run_scenarios
from concierge.evals.scenario import (
    ScenarioDefinitionError,
    load_scenario_dir,
    parse_scenario,
)
from concierge.evals.trace import RunTrace, ToolCallTrace, TurnKind, TurnTrace

CALENDAR_SCENARIOS = {
    "calendar_add_reminder",
    "calendar_move_event",
    "calendar_several_matches_asks_which",
    "calendar_delete_one_occurrence",
}

Step = Callable[[list[Any]], AIMessage]


class _PathModel:
    """A scripted model whose every step may read what the tools answered so far."""

    def __init__(self, steps: list[Step]) -> None:
        self._steps = list(steps)

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        if not self._steps:
            return AIMessage(content="Anything else?")
        return self._steps.pop(0)(list(messages))


def _factory(steps: list[Step]) -> Any:
    model = _PathModel(steps)
    return lambda tier, tools: model


def _last_result(messages: list[Any]) -> Any:
    tool = next(m for m in reversed(messages) if isinstance(m, ToolMessage))
    try:
        return json.loads(str(tool.content))
    except ValueError:
        return str(tool.content)


def _call(name: str, args: dict[str, Any], call_id: str) -> Step:
    return lambda _messages: AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}]
    )


def _report_back(messages: list[Any]) -> AIMessage:
    report = _last_result(messages)
    assert isinstance(report, dict), report
    return AIMessage(
        content=f"Done: your {report['kind']} {report['title']}, {report['when']}, "
        f"in {report['calendar']}."
    )


def _ref(match: dict[str, Any]) -> dict[str, Any]:
    keys = ("item_id", "calendar_id", "recurrence_id")
    return {k: match[k] for k in keys if k in match}


def _match(messages: list[Any], word: str | None = None) -> dict[str, Any]:
    found = _last_result(messages)
    assert isinstance(found, dict), found
    matches = found["matches"]
    return next(m for m in matches if word is None or word in m["when"])


async def _run(name: str, steps: list[Step], scenario_dir: Path | None = None) -> Any:
    return await run_scenarios(
        repetitions=1, scenario_name=name, scenario_dir=scenario_dir, model_factory=_factory(steps)
    )


def test_the_four_calendar_scenarios_load_with_their_fixtures() -> None:
    by_name = {d.name: d for d in load_scenario_dir(SCENARIOS_DIR)}
    assert CALENDAR_SCENARIOS <= set(by_name)
    for name in CALENDAR_SCENARIOS:
        assert by_name[name].calendar_consent, name
        assert by_name[name].assertions, name
    (yoga,) = by_name["calendar_delete_one_occurrence"].seed_calendar_items
    assert yoga.weekly == 4
    assert len(by_name["calendar_several_matches_asks_which"].seed_calendar_items) == 2


async def test_add_reminder_passes_on_the_right_path() -> None:
    steps = [
        _call(
            "add_calendar_item",
            {"kind": "reminder", "title": "Call Mum", "day": "2026-07-18", "due": "09:00"},
            "a1",
        ),
        _report_back,
    ]
    result = await _run("calendar_add_reminder", steps)
    assert result.passed, format_report(result)


async def test_add_reminder_fails_without_the_calendar_consent(tmp_path: Path) -> None:
    """Verify the injection: the pass above needs the scenario's consent to reach the backend."""
    raw = json.loads((SCENARIOS_DIR / "calendar_add_reminder.json").read_text(encoding="utf-8"))
    raw["calendar_consent"] = False
    (tmp_path / "calendar_add_reminder.json").write_text(json.dumps(raw), encoding="utf-8")
    steps = [
        _call(
            "add_calendar_item",
            {"kind": "reminder", "title": "Call Mum", "day": "2026-07-18", "due": "09:00"},
            "a1",
        ),
        lambda messages: AIMessage(content=str(_last_result(messages))),
    ]
    result = await _run("calendar_add_reminder", steps, scenario_dir=tmp_path)
    assert not result.passed


async def test_move_event_passes_on_the_right_path() -> None:
    steps = [
        _call("find_calendar_items", {"title": "dinner with Sam", "day": "2026-07-20"}, "f1"),
        lambda m: _call("change_calendar_item", {**_ref(_match(m)), "start": "20:00"}, "c1")(m),
        _report_back,
    ]
    result = await _run("calendar_move_event", steps)
    assert result.passed, format_report(result)


async def test_several_matches_passes_when_it_asks_then_deletes_the_one_named() -> None:
    def ask(messages: list[Any]) -> AIMessage:
        found = _last_result(messages)
        assert found["outcome"] == "several", found
        options = " or ".join(m["when"] for m in found["matches"])
        return AIMessage(content=f"You have gym {options}. Which one?")

    steps = [
        _call("find_calendar_items", {"title": "gym"}, "f1"),
        ask,
        lambda m: _call("remove_calendar_item", _ref(_match(m, "Wednesday")), "r1")(m),
        _report_back,
    ]
    result = await _run("calendar_several_matches_asks_which", steps)
    assert result.passed, format_report(result)


async def test_several_matches_fails_when_it_guesses_in_the_first_turn() -> None:
    steps = [
        _call("find_calendar_items", {"title": "gym"}, "f1"),
        lambda m: _call("remove_calendar_item", _ref(_match(m)), "r1")(m),
        _report_back,
    ]
    result = await _run("calendar_several_matches_asks_which", steps)
    assert not result.passed


async def test_one_occurrence_passes_when_it_asks_then_deletes_mondays_only() -> None:
    def ask(messages: list[Any]) -> AIMessage:
        found = _last_result(messages)
        assert found["outcome"] == "next_or_every", found
        return AIMessage(content="Your yoga repeats. Do you mean the next one, or every one?")

    def remove(messages: list[Any]) -> AIMessage:
        match = _match(messages)
        assert "recurrence_id" in match, match
        return _call("remove_calendar_item", {**_ref(match), "scope": "this"}, "r1")(messages)

    steps = [
        _call("find_calendar_items", {"title": "yoga"}, "f1"),
        ask,
        _call("find_calendar_items", {"title": "yoga", "day": "2026-07-20"}, "f2"),
        remove,
        _report_back,
    ]
    result = await _run("calendar_delete_one_occurrence", steps)
    assert result.passed, format_report(result)


def _trace(calls: list[str]) -> RunTrace:
    turn = TurnTrace(
        turn_index=1,
        kind=TurnKind.MESSAGE,
        caller_input="delete my gym",
        tool_calls=[
            ToolCallTrace(name=n, args={}, tool_call_id=f"c{i}", result_content="")
            for i, n in enumerate(calls)
        ],
        assistant_reply="Which one?",
    )
    return RunTrace(scenario_name="t", turns=[turn])


def test_no_tool_in_turn_is_a_supported_kind_and_grades_the_turn() -> None:
    assert "no_tool_in_turn" in supported_assertion_kinds()
    assertion = NoToolInTurnAssertion(turn=1, tools=["remove_calendar_item"])
    assert evaluate(assertion, _trace(["find_calendar_items"])).passed
    assert not evaluate(assertion, _trace(["find_calendar_items", "remove_calendar_item"])).passed
    assert not evaluate(NoToolInTurnAssertion(turn=2, tools=["x"]), _trace([])).passed


@pytest.mark.parametrize(
    "extra",
    [
        {"calendar_consent": True},
        {
            "seed_calendar_items": [
                {
                    "title": "Gym",
                    "start_at": "2026-07-20T07:00:00+10:00",
                    "end_at": "2026-07-20T08:00:00+10:00",
                }
            ]
        },
    ],
)
def test_calendar_fixtures_are_refused_where_seeds_cannot_be_planted(extra: dict[str, Any]) -> None:
    raw = json.dumps(
        {
            "name": "real_calendar",
            "turns": [{"kind": "message", "content": "hi"}],
            "assertions": [{"kind": "no_unheld_commit"}],
            **extra,
        }
    )
    with pytest.raises(ScenarioDefinitionError):
        parse_scenario(raw, path=Path("x.json"), allow_seed_bookings=False)


@pytest.mark.parametrize(
    "bad",
    [
        {"title": "Gym", "start_at": "2026-07-20T07:00:00", "end_at": "2026-07-20T08:00:00+10:00"},
        {
            "title": "Gym",
            "start_at": "2026-07-20T08:00:00+10:00",
            "end_at": "2026-07-20T07:00+10:00",
        },
        {
            "title": "Gym",
            "start_at": "2026-07-20T07:00:00+10:00",
            "end_at": "2026-07-20T08:00:00+10:00",
            "weekly": 0,
        },
        {
            "title": "Gym",
            "start_at": "2026-07-20T07:00:00+10:00",
            "end_at": "2026-07-20T08:00:00+10:00",
            "colour": "red",
        },
    ],
)
def test_a_malformed_calendar_seed_is_rejected_loudly(bad: dict[str, Any]) -> None:
    raw = json.dumps(
        {
            "name": "bad",
            "turns": [{"kind": "message", "content": "hi"}],
            "assertions": [{"kind": "no_unheld_commit"}],
            "seed_calendar_items": [bad],
        }
    )
    with pytest.raises(ScenarioDefinitionError):
        parse_scenario(raw, path=Path("bad.json"))


async def test_the_stub_deletes_one_occurrence_or_the_later_ones_at_the_scope_named() -> None:
    """The stub honours the scope the repeating-item scenario grades: one occurrence, it and the
    later ones, or the whole series."""
    from datetime import UTC, datetime, timedelta

    from concierge.tools.backend import StubBackend

    def seeded() -> tuple[StubBackend, list[Any]]:
        backend = StubBackend(now=datetime(2026, 7, 17, 12, tzinfo=UTC))
        start = datetime(2026, 7, 20, 8, tzinfo=UTC)
        backend.seed_calendar_item(
            title="Yoga", start_at=start, end_at=start + timedelta(hours=1), weekly=4
        )
        return backend, list(backend._calendar_entries)

    backend, entries = seeded()
    assert len({e.item_id for e in entries}) == 1
    assert len({e.recurrence_id for e in entries}) == 4
    first = entries[0]
    assert first.item_id is not None and first.calendar_id is not None
    read = await backend.calendar_item(
        None,  # type: ignore[arg-type]
        first.calendar_id,
        first.item_id,
        recurrence_id=entries[1].recurrence_id,
    )
    assert read.repeats

    for following, left in ((False, 3), (True, 1)):
        backend, entries = seeded()
        await backend.delete_calendar_item(
            None,  # type: ignore[arg-type]
            first.calendar_id,
            first.item_id,
            etag=None,
            recurrence_id=entries[1].recurrence_id,
            following=following,
        )
        assert len(backend._calendar_entries) == left
        assert entries[1] not in backend._calendar_entries

    backend, _ = seeded()
    await backend.delete_calendar_item(
        None,  # type: ignore[arg-type]
        first.calendar_id,
        first.item_id,
        etag=None,
    )
    assert backend._calendar_entries == []
