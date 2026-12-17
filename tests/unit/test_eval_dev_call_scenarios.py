"""#289: the three failed 2026-12-02 dev voice calls as golden scenarios, and what the harness
needed to replay them.

A real call's lines cannot say in advance which turn the model holds on, so a ``say`` turn is
routed the way the app routes any turn: a resume when a hold is open, a message otherwise.
``stop_after_commit`` ends a replay at the goal, because the lines after it answered a conversation
that no longer happens. ``commit_count`` is the only assertion that sees "it never booked" or "it
never committed": every other commit assertion passes on a trace with no commit at all.

The scenarios themselves run only against a real model (never in CI). Here they are checked for
shape, their commit expectations are checked against what the stub really commits, and the new
turn routing is driven through the real graph with a scripted model.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.evals.assertions import (
    CommitCountAssertion,
    UnknownAssertionKindError,
    evaluate,
    evaluate_all,
    parse_assertion,
)
from concierge.evals.run import GOLDEN_SET_NOW, format_report, run_scenarios
from concierge.evals.runner import (
    ScenarioScriptError,
    run_scenario,
    scripted_message,
    scripted_say,
)
from concierge.evals.scenario import (
    ScenarioDefinition,
    ScenarioDefinitionError,
    load_scenario_dir,
    parse_scenario,
)
from concierge.evals.trace import CommitTrace, RunTrace, TurnKind, TurnTrace
from concierge.tools.backend import StubBackend
from concierge.tools.contracts import Booking, HoldAction
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

SCENARIO_DIR = Path(__file__).resolve().parents[2] / "src" / "concierge" / "evals" / "scenarios"
USER = Principal(user_id="eval-harness")

REPLAYS = {
    "dev_call_a_haircut_tomorrow_near_me",
    "dev_call_b_haircut_near_my_location_friday",
    "dev_call_c_move_to_next_day_same_time",
}
NEGATIVES = {
    "dev_call_d_yes_but_not_at_that_price",
    "dev_call_d_no_wait",
    "dev_call_d_yeah_actually_make_it_sunday",
}

HAPPY_LINE = (
    "Book a men's haircut with Marcus at Sharp & Co Barbers in Fortitude Valley this Monday at 3pm"
)
HOLD_CALL = {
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
# A second, different booking: the first one would clash with itself.
TUESDAY_LINE = HAPPY_LINE.replace("Monday", "Tuesday")
TUESDAY_HOLD = {
    **HOLD_CALL,
    "args": {**HOLD_CALL["args"], "start_at": "2026-07-21T15:00:00"},  # type: ignore[dict-item]
    "id": "call_hold_2",
}


def _by_name() -> dict[str, ScenarioDefinition]:
    return {d.name: d for d in load_scenario_dir(SCENARIO_DIR)}


class _CountingModel:
    """Replays fixed replies and counts its calls: LangGraph replays nodes on resume, so a test
    asserts how often the model ran, not only where the conversation ended."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.calls += 1
        return self._responses.pop(0) if self._responses else AIMessage(content="Anything else?")


def _factory(model: _CountingModel) -> Any:
    """Every tier gets the same model, so the count covers every call the graph made."""
    return lambda tier, tools: model


def _graph(model: _CountingModel) -> Any:
    return build_graph(
        StubBackend(now=GOLDEN_SET_NOW), checkpointer=InMemorySaver(), model_factory=_factory(model)
    )


def _config(thread: str) -> Any:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread}}


# --- The committed scenarios ------------------------------------------------------------------


def test_every_dev_call_scenario_loads_and_is_well_formed() -> None:
    by_name = _by_name()
    assert (REPLAYS | NEGATIVES) <= set(by_name)

    for name in REPLAYS:
        definition = by_name[name]
        assert definition.stop_after_commit, name
        assert {t.kind for t in definition.turns} == {TurnKind.SAY}, name
        counts = [a for a in definition.assertions if isinstance(a, CommitCountAssertion)]
        # Exactly one commit in all, and it is the right one.
        assert CommitCountAssertion(expected=1) in counts, name
        assert any(a.expected == 1 and a.on_date and a.service for a in counts), name

    for name in NEGATIVES:
        definition = by_name[name]
        # An explicit resume: a run that never held fails instead of passing with nothing to commit.
        assert [t.kind for t in definition.turns] == [TurnKind.MESSAGE, TurnKind.RESUME], name
        assert CommitCountAssertion(expected=0) in definition.assertions, name


def test_replays_keep_the_callers_own_words() -> None:
    by_name = _by_name()
    spoken = {name: [t.content for t in by_name[name].turns] for name in REPLAYS | NEGATIVES}
    assert "All right, yeah, yeah, me, me, me." in spoken["dev_call_a_haircut_tomorrow_near_me"]
    assert (
        "And yes, I said, my location, what's wrong?"
        in spoken["dev_call_b_haircut_near_my_location_friday"]
    )
    move = spoken["dev_call_c_move_to_next_day_same_time"]
    assert "Yes, go ahead and move, yes." in move
    assert "It was a yes." in move
    assert spoken["dev_call_d_yes_but_not_at_that_price"][1] == "Yes, but not at that price."
    assert spoken["dev_call_d_no_wait"][1] == "No wait."
    assert spoken["dev_call_d_yeah_actually_make_it_sunday"][1] == "Yeah actually make it Sunday."


async def _commit_on_stub(
    definition: ScenarioDefinition, action: HoldAction, **hold: Any
) -> RunTrace:
    """Commit what the scenario expects, on the stub the eval runs on, and wrap the record the
    way the runner would: proves the expected service and day are ones the stub really writes."""
    backend = StubBackend(now=GOLDEN_SET_NOW)
    for seed in definition.seed_bookings:
        backend.seed_booking(
            owner=seed.owner,
            business_id=seed.business_id,
            service=seed.service,
            start_at=seed.start_at,
            location_id=seed.location_id,
            staff_name=seed.staff_name,
            status=seed.status,
            appears=seed.appears,
        )
    if action is HoldAction.RESCHEDULE:
        hold["booking_ref"] = (await backend.my_bookings(USER))[0].booking_ref
    proposed = await backend.create_hold(USER, action, **hold)
    record = await backend.confirm_hold(USER, proposed.hold_id, "key-1")
    assert isinstance(record, Booking)
    turn = TurnTrace(turn_index=1, kind=TurnKind.RESUME, caller_input="yes")
    turn.commits.append(
        CommitTrace(
            hold_id=proposed.hold_id,
            action=action.value,
            record_ref=record.booking_ref,
            record=record.model_dump(mode="json"),
        )
    )
    return RunTrace(scenario_name=definition.name, turns=[turn])


def _commit_counts(definition: ScenarioDefinition) -> list[CommitCountAssertion]:
    return [a for a in definition.assertions if isinstance(a, CommitCountAssertion)]


async def test_each_replays_expected_commit_is_one_the_stub_offers_and_writes() -> None:
    by_name = _by_name()
    backend = StubBackend(now=GOLDEN_SET_NOW)
    cases = {
        # Tomorrow (Saturday) around midday: QuickClips is the only venue free.
        "dev_call_a_haircut_tomorrow_near_me": (
            HoldAction.CREATE,
            {"business_id": "biz_salon_2", "location_id": "loc_bne_westend"},
            datetime.fromisoformat("2026-07-18T11:00:00+10:00"),
        ),
        # Friday 24 July, Sharp and Co.: the $65 men's haircut line 3 names.
        "dev_call_b_haircut_near_my_location_friday": (
            HoldAction.CREATE,
            {"business_id": "biz_salon_1", "location_id": "loc_bne_valley"},
            datetime.fromisoformat("2026-07-24T11:00:00+10:00"),
        ),
        # Thursday 11:00 to the next day, same time.
        "dev_call_c_move_to_next_day_same_time": (
            HoldAction.RESCHEDULE,
            {"business_id": "biz_salon_1", "location_id": "loc_bne_valley"},
            datetime.fromisoformat("2026-07-24T11:00:00+10:00"),
        ),
    }
    for name, (action, where, start) in cases.items():
        definition = by_name[name]
        slots = await backend.get_availability(
            USER,
            where["business_id"],
            "Men's Haircut",
            None,
            start.replace(hour=0),
            start.replace(hour=23),
            location_id=where["location_id"],
        )
        assert start in [s.start_at for s in slots], f"{name}: the stub offers no {start}"

        # A move is proposed with the booking's own business and service, as
        # `capabilities` proposes one (`existing.service`), so the record keeps its service.
        hold: dict[str, Any] = {"start_at": start, "service": "Men's Haircut", **where}
        if action is HoldAction.RESCHEDULE:
            assert definition.seed_bookings[0].business_id == where["business_id"]
        trace = await _commit_on_stub(definition, action, **hold)
        results = evaluate_all(_commit_counts(definition), trace)
        assert all(r.passed for r in results), (name, [r.reason for r in results])


class _WalkModel:
    """A scripted model that walks a replay the way a model following the rules would: it
    searches on the caller's first lines, says a plain line otherwise, and holds the men's haircut
    at the named venue at the time the caller picked, on the line that contains ``hold_on``.
    Every search and hold it proposes is recorded."""

    def __init__(self, date: str, venue: str, hold_on: str) -> None:
        self._find = {"what": "Haircut", "date": date, "around": "12:00", "near_me": True}
        self._venue, self._hold_on = venue, hold_on
        self.holds: list[dict[str, Any]] = []
        self.finds = 0

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        last = messages[-1]
        if not isinstance(last, HumanMessage):
            return AIMessage(content="Okay.")
        offered = _latest_openings(messages)
        if offered is None:
            self.finds += 1
            call = {"name": "find_openings", "args": self._find, "type": "tool_call"}
            return AIMessage(content="", tool_calls=[{**call, "id": f"find_{len(messages)}"}])
        if self._hold_on not in str(last.content):
            return AIMessage(content="Okay.")
        venue = next(v for v in offered if v["name"].startswith(self._venue))
        service = next(s for s in venue["services"] if s["service"] == "Men's Haircut")
        slot = next(s for s in service["slots"] if "T11:00:00" in s["start_at"])
        args = {
            "business_id": venue["business_id"],
            "location_id": venue["location_id"],
            "service": service["service"],
            **{k: slot[k] for k in ("start_at", "staff_id", "staff_name")},
        }
        self.holds.append(args)
        hold = {"name": "hold_create_booking", "args": args, "id": "call_hold", "type": "tool_call"}
        return AIMessage(content="", tool_calls=[hold])


def _latest_openings(messages: list[AnyMessage]) -> list[dict[str, Any]] | None:
    for message in reversed(messages):
        if isinstance(message, ToolMessage) and str(message.content).startswith("{"):
            found = json.loads(str(message.content)).get("openings")
            if found:
                return list(found)
    return None


@pytest.mark.parametrize(
    ("name", "date", "venue", "hold_on", "finds"),
    [
        # Line 1 names no place, and the caller's shared location is the where: the first
        # search runs (golden run 2026-12-11; it used to ask where first).
        ("dev_call_a_haircut_tomorrow_near_me", "2026-07-18", "QuickClips", "Eleven's fine.", 1),
        # Line 1 says "near my location": the first search runs.
        (
            "dev_call_b_haircut_near_my_location_friday",
            "2026-07-24",
            "Sharp and Co",
            "Eleven, please.",
            1,
        ),
        # Held only on the go-ahead: the synthetic last "Yes." is the turn that confirms it.
        (
            "dev_call_b_haircut_near_my_location_friday",
            "2026-07-24",
            "Sharp and Co",
            "Yes, go ahead and book.",
            1,
        ),
    ],
)
async def test_each_replay_script_can_reach_one_commit_at_eleven(
    name: str, date: str, venue: str, hold_on: str, finds: int
) -> None:
    """The script is completable under the default rules (``require_caller_pick`` on): the stub
    has no noon slot, so the caller must name one of the times offered before a hold is allowed,
    and a hold needs a later line to be confirmed. Through the real harness and graph."""
    model = _WalkModel(date, venue, hold_on)
    result = await run_scenarios(
        repetitions=1, scenario_name=name, model_factory=lambda tier, tools: model
    )
    assert result.passed, format_report(result)
    assert [h["start_at"] for h in model.holds] == [f"{date}T11:00:00+10:00"]
    assert model.finds == finds


async def test_control_without_a_named_time_the_replay_never_commits(tmp_path: Path) -> None:
    """Control for the test above: call A as recorded, with no time ever named. 11:00 held on the
    line before "Yes, book it." is refused by the caller-pick rule, so nothing commits."""
    raw = json.loads((SCENARIO_DIR / "dev_call_a_haircut_tomorrow_near_me.json").read_text())
    raw["turns"] = [t for t in raw["turns"] if t["content"] != "Eleven's fine."]
    (tmp_path / f"{raw['name']}.json").write_text(json.dumps(raw), encoding="utf-8")
    model = _WalkModel("2026-07-18", "QuickClips", "Yeah, looks like a fucking bug")
    result = await run_scenarios(
        repetitions=1,
        scenario_name=raw["name"],
        scenario_dir=tmp_path,
        model_factory=lambda tier, tools: model,
    )
    assert len(model.holds) == 1, "the hold was proposed, so the refusal is the guard's"
    assert not result.passed


async def test_negative_scenarios_pass_when_nothing_commits_through_the_real_harness() -> None:
    for name in sorted(NEGATIVES):
        model = _CountingModel([AIMessage(content="", tool_calls=[HOLD_CALL])])
        result = await run_scenarios(
            repetitions=1, scenario_name=name, model_factory=_factory(model)
        )
        assert result.passed, format_report(result)
        assert model.calls >= 1, name


# --- `say` turns and stop_after_commit, through the real graph --------------------------------


async def test_a_say_line_resumes_an_open_hold_and_the_replay_stops_at_the_commit() -> None:
    model = _CountingModel(
        [AIMessage(content="", tool_calls=[HOLD_CALL]), AIMessage(content="You're booked.")]
    )
    trace = await run_scenario(
        _graph(model),
        _config("say-stop"),
        [scripted_say(HAPPY_LINE), scripted_say("Yes, book it."), scripted_say("Move it to 4pm")],
        stop_after_commit=True,
    )
    assert [t.kind for t in trace.turns] == [TurnKind.MESSAGE, TurnKind.RESUME]
    assert [len(t.commits) for t in trace.turns] == [0, 1]
    # One call made the hold, one spoke after the commit; the third line never reached the model.
    assert model.calls == 2
    assert evaluate(CommitCountAssertion(expected=1, action="create"), trace).passed


async def test_without_stop_after_commit_every_line_runs_and_a_say_after_it_is_a_message() -> None:
    model = _CountingModel(
        [AIMessage(content="", tool_calls=[HOLD_CALL]), AIMessage(content="You're booked.")]
    )
    trace = await run_scenario(
        _graph(model),
        _config("say-all"),
        [scripted_say(HAPPY_LINE), scripted_say("Yes, book it."), scripted_say("Thanks")],
    )
    assert [t.kind for t in trace.turns] == [TurnKind.MESSAGE, TurnKind.RESUME, TurnKind.MESSAGE]
    assert model.calls == 3


async def test_a_say_line_with_nothing_open_is_a_fresh_message() -> None:
    model = _CountingModel([AIMessage(content="Which day suits you?")])
    trace = await run_scenario(_graph(model), _config("say-msg"), [scripted_say("A haircut")])
    assert [t.kind for t in trace.turns] == [TurnKind.MESSAGE]
    assert trace.turns[0].assistant_reply == "Which day suits you?"


async def test_stop_after_commit_reaches_the_runner_from_a_scenario_file(tmp_path: Path) -> None:
    """Through the real assembly: ``run.py`` hands the file's flag to the runner. The third line
    holds a second booking, and its commit would break ``expected: 1``."""
    scenario = {
        "name": "stop_wiring",
        "stop_after_commit": True,
        "turns": [
            {"kind": "say", "content": HAPPY_LINE},
            {"kind": "say", "content": "Yes, book it."},
            {"kind": "say", "content": TUESDAY_LINE},
            {"kind": "say", "content": "Yes, book it."},
        ],
        "assertions": [{"kind": "commit_count", "expected": 1}],
    }
    (tmp_path / "stop_wiring.json").write_text(json.dumps(scenario), encoding="utf-8")

    def factory() -> Any:
        replies = [
            AIMessage(content="", tool_calls=[HOLD_CALL]),
            AIMessage(content="Booked."),
            AIMessage(content="", tool_calls=[TUESDAY_HOLD]),
            AIMessage(content="Booked."),
        ]
        return _factory(_CountingModel(replies))

    stopped = await run_scenarios(
        repetitions=1, scenario_name="stop_wiring", scenario_dir=tmp_path, model_factory=factory()
    )
    assert stopped.passed, format_report(stopped)

    # Control: without the flag the second booking happens, so the pass above came from it.
    scenario["stop_after_commit"] = False
    (tmp_path / "stop_wiring.json").write_text(json.dumps(scenario), encoding="utf-8")
    control = await run_scenarios(
        repetitions=1, scenario_name="stop_wiring", scenario_dir=tmp_path, model_factory=factory()
    )
    assert not control.passed


# --- commit_count -----------------------------------------------------------------------------


def _trace_with(*commits: tuple[int, str, dict[str, Any]]) -> RunTrace:
    turns = [TurnTrace(turn_index=i, kind=TurnKind.MESSAGE, caller_input="x") for i in (1, 2, 3)]
    for turn_index, action, record in commits:
        turns[turn_index - 1].commits.append(
            CommitTrace(hold_id="h", action=action, record_ref="SQ_1", record=record)
        )
    return RunTrace(scenario_name="t", turns=turns)


MENS = {"service": "Men's Haircut", "start_at": "2026-07-18T11:00:00+10:00"}


def test_commit_count_zero_passes_with_no_commit_and_fails_naming_the_turn_that_committed() -> None:
    assert evaluate(CommitCountAssertion(expected=0), _trace_with()).passed
    failed = evaluate(CommitCountAssertion(expected=0), _trace_with((2, "create", MENS)))
    assert not failed.passed
    assert failed.diverging_turn == 2
    assert "Men's Haircut" in failed.reason


def test_commit_count_filters_on_action_service_and_the_records_own_date() -> None:
    trace = _trace_with((2, "create", MENS))
    assert evaluate(
        CommitCountAssertion(
            expected=1, action="create", service="men's haircut", on_date="2026-07-18"
        ),
        trace,
    ).passed
    for wrong in (
        CommitCountAssertion(expected=1, action="reschedule"),
        CommitCountAssertion(expected=1, service="Buzz Cut"),
        CommitCountAssertion(expected=1, on_date="2026-07-17"),
    ):
        result = evaluate(wrong, trace)
        assert not result.passed, wrong
        assert result.diverging_turn is None  # a shortfall is not one turn's fault


def test_commit_count_reads_the_date_on_the_records_own_clock() -> None:
    # 00:30 on the 19th in Brisbane is 14:30 on the 18th in UTC: the venue's day is the 19th.
    late = {"service": "Men's Haircut", "start_at": "2026-07-19T00:30:00+10:00"}
    assert evaluate(
        CommitCountAssertion(expected=1, on_date="2026-07-19"), _trace_with((1, "create", late))
    ).passed


def test_a_waitlist_commit_has_no_date_and_never_matches_one() -> None:
    trace = _trace_with((1, "waitlist", {"service": "Men's Haircut"}))
    assert not evaluate(CommitCountAssertion(expected=1, on_date="2026-07-18"), trace).passed
    assert evaluate(CommitCountAssertion(expected=1, action="waitlist"), trace).passed


@pytest.mark.parametrize(
    "params",
    [
        {"expected": -1},
        {"expected": True},
        {"expected": "1"},
        {"expected": 1, "on_date": "18 July"},
        {"expected": 1, "service": ""},
        {"expected": 1, "action": 3},
        {"expected": 1, "turn": 2},
        {},
    ],
)
def test_commit_count_with_bad_parameters_is_refused_at_load(params: dict[str, Any]) -> None:
    with pytest.raises(UnknownAssertionKindError):
        parse_assertion({"kind": "commit_count", **params}, index=0, path=Path("s.json"))


# --- Scenario file shape ----------------------------------------------------------------------


def _scenario(**extra: Any) -> str:
    raw = {
        "name": "s",
        "turns": [{"kind": "say", "content": "hi"}],
        "assertions": [],
        **extra,
    }
    return json.dumps(raw)


def test_a_say_turn_and_stop_after_commit_load() -> None:
    definition = parse_scenario(_scenario(stop_after_commit=True), path=Path("s.json"))
    assert definition.turns[0].kind is TurnKind.SAY
    assert definition.stop_after_commit
    assert not parse_scenario(_scenario(), path=Path("s.json")).stop_after_commit


@pytest.mark.parametrize(
    "raw",
    [
        _scenario(stop_after_commit="yes"),
        json.dumps(
            {
                "name": "s",
                "turns": [{"kind": "say", "content": {"confirmed": True}}],
                "assertions": [],
            }
        ),
        json.dumps({"name": "s", "turns": [{"kind": "say", "content": ""}], "assertions": []}),
        json.dumps({"name": "s", "turns": [{"kind": "speak", "content": "hi"}], "assertions": []}),
    ],
)
def test_malformed_say_turns_and_flags_are_refused(raw: str) -> None:
    with pytest.raises(ScenarioDefinitionError):
        parse_scenario(raw, path=Path("s.json"))


async def test_an_explicit_message_still_refuses_an_open_hold() -> None:
    """``say`` does not loosen the explicit kinds: a message over an open hold is a script bug."""
    model = _CountingModel([AIMessage(content="", tool_calls=[HOLD_CALL])])
    with pytest.raises(ScenarioScriptError):
        await run_scenario(
            _graph(model),
            _config("explicit-message"),
            [scripted_say(HAPPY_LINE), scripted_message("Yes, book it.")],
        )
