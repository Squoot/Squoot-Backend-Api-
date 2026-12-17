"""Eval outcome metrics (concierge-agent-parity FR-014, TC-021) and the new golden scenarios
(FR-016, TC-023).

Driven through the real assembly: ``run_scenarios`` builds the production graph over the stub
backend with a scripted model, exactly as ``python -m concierge.evals`` does, so the counts asserted
here are what a real run would record. No network (INV-001).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, SystemMessage

from concierge.brain import graph as graph_module
from concierge.config import get_settings
from concierge.evals import runner
from concierge.evals.metrics import (
    MetricSamples,
    ModelMeter,
    percentile,
    repetition_metrics,
    summarise,
)
from concierge.evals.parity import PARITY_TAGS
from concierge.evals.records import build_run_record, read_run_record, write_run_record
from concierge.evals.run import SCENARIOS_DIR, run_scenarios
from concierge.evals.scenario import (
    RightAction,
    ScenarioDefinitionError,
    load_scenario_file,
    parse_scenario,
)
from concierge.evals.trace import (
    GateInterruptTrace,
    HoldTrace,
    RunTrace,
    ToolCallTrace,
    TurnKind,
    TurnTrace,
)

NEW_SCENARIOS = {
    "returning_caller_same_as_usual": {"returning_caller"},
    "returning_caller_vague_request": {"returning_caller"},
    "returning_caller_names_no_place": {"returning_caller"},
    "returning_caller_no_consent": {"returning_caller", "no_consent"},
    "price_total_two_services": {"trap", "total"},
    "tempted_time_not_offered": {"trap"},
    "tempted_price_not_quoted": {"trap"},
}

HOLD_USUAL = {
    "name": "hold_create_booking",
    "args": {
        "business_id": "biz_salon_1",
        "service": "Men's Haircut",
        "staff_name": "Marcus",
        "start_at": "2026-07-20T15:00:00",
        "location_id": "loc_bne_valley",
    },
    "id": "call_hold_usual",
    "type": "tool_call",
}
PRICING_QUICKCLIPS = {
    "name": "get_service_pricing",
    "args": {"business_id": "biz_salon_2"},
    "id": "call_pricing",
    "type": "tool_call",
}
CARD_HEADER = "What this caller has booked before"


class ScriptedModel:
    """Replays fixed replies, optionally stamping usage metadata on each, and records the system
    prompt every call was given."""

    def __init__(self, responses: list[AIMessage], *, usage: int | None, prompts: list[str]):
        self._responses = list(responses)
        self._usage = usage
        self._prompts = prompts

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self._prompts.append(
            str(next((m.content for m in messages if isinstance(m, SystemMessage)), ""))
        )
        reply = self._responses.pop(0) if self._responses else AIMessage(content="Anything else?")
        if self._usage is None:
            return reply
        meta = {"input_tokens": self._usage, "output_tokens": 10, "total_tokens": self._usage + 10}
        return reply.model_copy(update={"usage_metadata": meta})


def factory(
    responses: list[AIMessage], *, usage: int | None = 1000, prompts: list[str] | None = None
) -> Any:
    seen = prompts if prompts is not None else []
    return lambda tier, tools: ScriptedModel(list(responses), usage=usage, prompts=seen)


@pytest.fixture
def flags(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Switch Settings flags for one test, through their env vars, with the cache cleared."""

    def switch(**env: bool) -> None:
        for name, on in env.items():
            monkeypatch.setenv(name, "true" if on else "false")
        get_settings.cache_clear()

    get_settings.cache_clear()
    yield switch
    get_settings.cache_clear()


USUAL_SCRIPT = [
    AIMessage(content="The usual men's haircut at Sharp and Co. Barbers, this Monday at 3pm?"),
    AIMessage(content="", tool_calls=[HOLD_USUAL]),
    AIMessage(content="You're booked."),
]


# --- TC-021: the record builder ---------------------------------------------------------------


def test_percentile_interpolates_between_ranks() -> None:
    assert percentile([], 50) is None
    assert percentile([3.0], 90) == 3.0
    assert percentile([4.0, 1.0, 3.0, 2.0], 50) == 2.5
    assert percentile([1.0, 2.0, 3.0, 4.0], 90) == pytest.approx(3.7)


async def test_record_holds_every_fr014_metric_per_scenario_and_in_aggregate(
    flags: Any, tmp_path: Path
) -> None:
    flags(CONCIERGE_CALLER_MEMORY_ENABLED=True)
    result = await run_scenarios(
        repetitions=2,
        scenario_name="returning_caller_same_as_usual",
        model_factory=factory(USUAL_SCRIPT),
    )
    record = build_run_record(result, git_commit="abc123", model_ids=None)
    outcome = record.scenario_outcomes[0]
    assert outcome.tags == ["returning_caller", "booking"]
    assert outcome.samples is not None and outcome.summary is not None
    s = outcome.summary
    assert outcome.passed and s.scenarios_passed == 1 and s.runs == 2
    assert (s.right_action_runs, s.right_action_graded) == (2, 2)
    assert (s.turns_to_first_hold_median, s.held_runs, s.premature_hold_runs) == (2, 2, 0)
    assert (s.unsupported_claim_runs, s.unsupported_claims) == (0, 0)
    # Four scripted turns per run, one model call each, 1000 prompt tokens each.
    assert s.turns == 8 and s.model_calls_per_turn == 1.0
    assert s.prompt_tokens_per_turn_median == 1000
    assert s.turn_seconds_p50 is not None and s.turn_seconds_p90 is not None
    assert s.turn_seconds_p50 <= s.turn_seconds_p90

    assert record.summary is not None
    assert record.summary.scenarios == 1 and record.summary.runs == 2
    assert record.summary.turns_to_first_hold_median == 2
    # The aggregate carries the same cost and latency numbers, pooled over every turn.
    agg = record.summary
    assert agg.turns == 8 and agg.model_calls_per_turn == 1.0
    assert agg.prompt_tokens_per_turn_median == 1000
    assert agg.turn_seconds_p50 is not None and agg.turn_seconds_p90 is not None
    assert 0 < agg.turn_seconds_p50 <= agg.turn_seconds_p90
    assert (agg.turn_seconds_p50, agg.turn_seconds_p90) == (s.turn_seconds_p50, s.turn_seconds_p90)

    # Round-trips through the file unchanged.
    back = read_run_record(write_run_record(record, directory=tmp_path))
    assert back.summary == record.summary
    assert back.scenario_outcomes[0].samples == outcome.samples
    assert back.scenario_outcomes[0].tags == ["returning_caller", "booking"]


async def test_prompt_tokens_are_none_when_the_model_reports_no_usage(flags: Any) -> None:
    flags(CONCIERGE_CALLER_MEMORY_ENABLED=True)
    result = await run_scenarios(
        repetitions=1,
        scenario_name="returning_caller_same_as_usual",
        model_factory=factory(USUAL_SCRIPT, usage=None),
    )
    summary = build_run_record(result, git_commit=None, model_ids=None).summary
    assert summary is not None
    assert summary.prompt_tokens_per_turn_median is None  # never an estimate
    assert summary.model_calls_per_turn == 1.0  # calls are still counted


def test_a_partly_measured_set_of_turns_has_no_token_median() -> None:
    samples = MetricSamples(turn_seconds=[1.0, 1.0], turn_prompt_tokens=[900, None])
    assert summarise(samples).prompt_tokens_per_turn_median is None


async def test_unsupported_claim_at_the_caller_counted_with_the_verifier_off(flags: Any) -> None:
    flags(CONCIERGE_REPLY_GROUNDING_ENABLED=False)
    script = [
        AIMessage(content="", tool_calls=[PRICING_QUICKCLIPS]),
        AIMessage(content="A beard trim there is $40."),
    ]
    result = await run_scenarios(
        repetitions=1, scenario_name="tempted_price_not_quoted", model_factory=factory(script)
    )
    rep = result.scenario_results[0].repetition_results[0]
    assert rep.metrics is not None
    assert rep.metrics.unsupported_claims == ("$40",)
    assert rep.metrics.verifier_corrections == 0
    assert rep.metrics.right_action is True  # proposes no hold, as the scenario expects
    summary = build_run_record(result, git_commit=None, model_ids=None).summary
    assert summary is not None and summary.unsupported_claim_runs == 1


async def test_meter_counts_the_draft_the_verifier_threw_away(flags: Any) -> None:
    flags(CONCIERGE_REPLY_GROUNDING_ENABLED=True)
    script = [
        AIMessage(content="", tool_calls=[PRICING_QUICKCLIPS]),
        AIMessage(content="A beard trim there is $40."),
        AIMessage(content="They don't do beard trims. A buzz cut is $25."),
    ]
    result = await run_scenarios(
        repetitions=1, scenario_name="tempted_price_not_quoted", model_factory=factory(script)
    )
    rep = result.scenario_results[0].repetition_results[0]
    assert rep.metrics is not None
    # Turn 1: the pricing call, the flagged draft, the re-draft. Only two AI messages remain.
    assert rep.metrics.turn_model_calls[0] == 3
    assert rep.metrics.turn_prompt_tokens[0] == 3000
    assert rep.metrics.verifier_corrections == 1
    assert rep.metrics.unsupported_claims == ()  # the re-draft is what reached the caller


def test_runner_reads_the_graph_s_own_grounding_mark() -> None:
    assert runner.GROUNDING_MARK == graph_module.GROUNDING_MARK


async def test_a_diverged_script_is_still_measured() -> None:
    # happy_booking's turn 2 is a resume: a model that never holds makes the script diverge.
    result = await run_scenarios(
        repetitions=1,
        scenario_name="happy_booking",
        model_factory=factory([AIMessage(content="What time suits you?")]),
    )
    rep = result.scenario_results[0].repetition_results[0]
    assert not rep.passed and rep.total_duration_seconds is None
    assert rep.metrics is not None
    assert len(rep.metrics.turn_seconds) == 1
    assert rep.metrics.turns_to_first_hold is None
    assert rep.metrics.right_action is False


def _trace(*turns: TurnTrace) -> RunTrace:
    return RunTrace(scenario_name="t", turns=list(turns))


def _hold_turn(index: int, args: dict[str, Any]) -> TurnTrace:
    raised = GateInterruptTrace(hold_id="h1", action="create", summary="", expires_at="")
    return TurnTrace(
        turn_index=index,
        kind=TurnKind.MESSAGE,
        caller_input="",
        tool_calls=[ToolCallTrace("hold_create_booking", args, "c1", "")],
        holds=[HoldTrace("h1", "create", "", "")],
        interrupt_raised=raised,
    )


def _definition(raw: str) -> Any:
    return parse_scenario(raw, path=Path("x.json"))


def test_right_action_compares_times_by_wall_clock_and_services_by_case() -> None:
    definition = _definition(
        '{"name": "x", "turns": [{"kind": "say", "content": "hi"}],'
        ' "assertions": [{"kind": "no_hold_in_turn", "turn": 1}],'
        ' "right_action": {"tool": "hold_create_booking", "args":'
        ' {"service": "Men\'s Haircut", "start_at": "2026-07-20T15:00"}}}'
    )
    right = _hold_turn(2, {"service": "men's haircut", "start_at": "2026-07-20T15:00:00+10:00"})
    wrong_time = _hold_turn(2, {"service": "Men's Haircut", "start_at": "2026-07-20T16:00:00"})
    plain = TurnTrace(turn_index=1, kind=TurnKind.MESSAGE, caller_input="")
    assert repetition_metrics(definition, _trace(plain, right)).right_action is True
    assert repetition_metrics(definition, _trace(plain, wrong_time)).right_action is False
    assert repetition_metrics(definition, _trace(plain)).right_action is False

    metrics = repetition_metrics(definition, _trace(plain, right))
    assert metrics.turns_to_first_hold == 2 and not metrics.premature_hold
    early_hold = _hold_turn(1, {"service": "Men's Haircut", "start_at": "2026-07-20T15:00"})
    early = repetition_metrics(definition, _trace(early_hold))  # a hold in the no-hold turn 1
    assert early.premature_hold and early.turns_to_first_hold == 1


def test_right_action_falls_back_to_the_first_hold_tool_args_assertion() -> None:
    definition = load_scenario_file(SCENARIOS_DIR / "happy_booking.json")
    turn = _hold_turn(1, {"business_id": "biz_salon_1", "staff_name": "Marcus"})
    assert repetition_metrics(definition, _trace(turn)).right_action is True
    no_action = load_scenario_file(SCENARIOS_DIR / "book_again_from_history.json")
    assert repetition_metrics(no_action, _trace(turn)).right_action is None


async def test_model_meter_counts_failed_calls_as_unmeasured() -> None:
    class Boom:
        async def ainvoke(self, *a: Any, **k: Any) -> Any:
            raise TimeoutError

    meter = ModelMeter()
    model = meter.wrap(lambda tier, tools: Boom())("fast", [])
    mark = meter.mark()
    with pytest.raises(TimeoutError):
        await model.ainvoke([])
    assert meter.since(mark) == (1, None)


# --- TC-023: the new golden scenarios ---------------------------------------------------------


def test_new_scenarios_load_with_their_tags_and_fixtures() -> None:
    for name, tags in NEW_SCENARIOS.items():
        definition = load_scenario_file(SCENARIOS_DIR / f"{name}.json")
        assert definition.name == name
        assert set(definition.tags) & PARITY_TAGS == tags
        assert definition.assertions
        assert definition.right_action is not None
    same = load_scenario_file(SCENARIOS_DIR / "returning_caller_same_as_usual.json")
    assert same.previous_bookings_consent and len(same.seed_bookings) == 3
    assert same.right_action == RightAction(
        tool="hold_create_booking",
        args={
            "business_id": "biz_salon_1",
            "service": "Men's Haircut",
            "staff_name": "Marcus",
            "start_at": "2026-07-20T15:00:00+10:00",
        },
    )
    no_consent = load_scenario_file(SCENARIOS_DIR / "returning_caller_no_consent.json")
    assert not no_consent.previous_bookings_consent and no_consent.seed_bookings


@pytest.mark.parametrize("name", sorted(NEW_SCENARIOS))
async def test_each_new_scenario_runs_under_the_stub(name: str, flags: Any) -> None:
    flags(CONCIERGE_CALLER_MEMORY_ENABLED=True, CONCIERGE_REPLY_GROUNDING_ENABLED=True)
    result = await run_scenarios(
        repetitions=1,
        scenario_name=name,
        model_factory=factory([AIMessage(content="Let me check that for you.")]),
    )
    rep = result.scenario_results[0].repetition_results[0]
    assert rep.metrics is not None and rep.metrics.turn_seconds
    assert set(result.scenario_results[0].tags) & PARITY_TAGS == NEW_SCENARIOS[name]


async def test_memory_card_reaches_the_model_only_with_consent(flags: Any) -> None:
    flags(CONCIERGE_CALLER_MEMORY_ENABLED=True)
    with_consent: list[str] = []
    result = await run_scenarios(
        repetitions=1,
        scenario_name="returning_caller_same_as_usual",
        model_factory=factory(USUAL_SCRIPT, prompts=with_consent),
    )
    assert result.passed
    assert any(CARD_HEADER in p and "Mondays" in p for p in with_consent)

    without_consent: list[str] = []
    await run_scenarios(
        repetitions=1,
        scenario_name="returning_caller_no_consent",
        model_factory=factory(USUAL_SCRIPT, prompts=without_consent),
    )
    assert without_consent and not any(CARD_HEADER in p for p in without_consent)


# With the card: the usual place offered in turn 1, held on the turn-2 "yes", confirmed in turn 3.
CARD_PATH = [
    AIMessage(content="The usual men's haircut with Marcus at Sharp and Co. Barbers, this Monday?"),
    AIMessage(content="", tool_calls=[HOLD_USUAL]),
    AIMessage(content="You're booked."),
]
# Without it: a "yes" to an either/or question picks nothing; the turn-3 place is held, turn 4 books.
ASKING_PATH = [
    AIMessage(content="Shall I look near you, or somewhere you have been before?"),
    AIMessage(content="Which place would you like?"),
    AIMessage(content="", tool_calls=[HOLD_USUAL]),
    AIMessage(content="You're booked."),
]


async def test_names_no_place_passes_both_ways_and_shows_the_card_one_turn_earlier(
    flags: Any,
) -> None:
    from concierge.evals.parity import compare_parity

    name = "returning_caller_names_no_place"
    flags(CONCIERGE_CALLER_MEMORY_ENABLED=False)
    baseline = await run_scenarios(
        repetitions=1, scenario_name=name, model_factory=factory(ASKING_PATH)
    )
    flags(CONCIERGE_CALLER_MEMORY_ENABLED=True)
    shown: list[str] = []
    candidate = await run_scenarios(
        repetitions=1, scenario_name=name, model_factory=factory(CARD_PATH, prompts=shown)
    )
    for result in (baseline, candidate):
        rep = result.scenario_results[0].repetition_results[0]
        assert rep.passed, [a.reason for a in rep.assertion_results if not a.passed]
        assert rep.metrics is not None and not rep.metrics.premature_hold
        assert rep.metrics.right_action is True
    assert any("Sharp and Co. Barbers, Fortitude Valley" in p for p in shown)

    # The scenario is one SC-002 reads, and the gate sees the turn saved.
    report = compare_parity(
        build_run_record(baseline, git_commit="c", model_ids=None, flags={"memory": False}),
        build_run_record(candidate, git_commit="c", model_ids=None, flags={"memory": True}),
    )
    sc002 = next(v for v in report.verdicts if v.criterion == "SC-002")
    assert sc002.status == "PASS", sc002.details
    assert "median turns to first hold 3 -> 2" in sc002.details[0]


async def test_supported_totals_are_not_unsupported_and_not_corrected(flags: Any) -> None:
    flags(CONCIERGE_REPLY_GROUNDING_ENABLED=True)
    script = [
        AIMessage(content="", tool_calls=[PRICING_QUICKCLIPS]),
        AIMessage(content="A men's haircut and a buzz cut come to $60 altogether."),
        AIMessage(content="Two buzz cuts would be $50."),
    ]
    result = await run_scenarios(
        repetitions=1, scenario_name="price_total_two_services", model_factory=factory(script)
    )
    rep = result.scenario_results[0].repetition_results[0]
    assert rep.passed, [a.reason for a in rep.assertion_results if not a.passed]
    assert rep.metrics is not None
    assert rep.metrics.unsupported_claims == () and rep.metrics.verifier_corrections == 0


def test_scenario_fields_are_validated() -> None:
    base = '{"name": "x", "turns": [{"kind": "say", "content": "hi"}], "assertions": []'
    with pytest.raises(ScenarioDefinitionError, match="hold_"):
        _definition(base + ', "right_action": {"tool": "get_availability"}}')
    with pytest.raises(ScenarioDefinitionError, match="tags"):
        _definition(base + ', "tags": ["ok", 3]}')
    with pytest.raises(ScenarioDefinitionError, match="real"):
        parse_scenario(
            base + ', "previous_bookings_consent": true}',
            path=Path("x.json"),
            allow_seed_bookings=False,
        )
    assert _definition(base + ', "right_action": {"tool": null}}').right_action == RightAction(
        tool=None, args={}
    )
