"""#150 — FR-060 / FR-061: scenarios seed bookings, and can assert a turn made no proposal.

TC-061: a scenario that seeds an own booking, an other-owner booking and one appearing at commit
loads, and all three land on the per-repetition ``StubBackend`` as specified.
TC-062: ``no_hold_in_turn`` fails a run that proposed in that turn and passes one that did not.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from concierge.evals.assertions import (
    NoHoldInTurnAssertion,
    evaluate,
    parse_assertion,
    supported_assertion_kinds,
)
from concierge.evals.run import (
    EVAL_PRINCIPAL,
    GOLDEN_SET_NOW,
    apply_seed_bookings,
    format_report,
    run_scenarios,
)
from concierge.evals.scenario import (
    ScenarioDefinitionError,
    SeedBooking,
    load_scenario_dir,
    parse_scenario,
)
from concierge.evals.trace import GateInterruptTrace, HoldTrace, RunTrace, TurnKind, TurnTrace
from concierge.tools.backend import StubBackend
from concierge.tools.contracts import BookingStatus

PATH = Path("scenario.json")
SCENARIO_DIR = Path(__file__).resolve().parents[2] / "src" / "concierge" / "evals" / "scenarios"

SEEDS: list[dict[str, Any]] = [
    {
        "owner": "caller",
        "business_id": "biz_salon_1",
        "service": "Men's Haircut",
        "start_at": "2026-07-20T15:00:00+10:00",
        "location_id": "loc_bne_valley",
    },
    {
        "owner": "other",
        "business_id": "biz_salon_2",
        "service": "Men's Haircut",
        "start_at": "2026-07-21T10:00:00+10:00",
        "status": "confirmed",
    },
    {
        "owner": "other",
        "business_id": "biz_salon_1",
        "service": "Men's Haircut",
        "start_at": "2026-07-22T09:00:00+10:00",
        "location_id": "loc_bne_valley",
        "staff_name": "Devon",
        "appears": "at_commit",
    },
]


def _scenario(**extra: Any) -> str:
    return json.dumps(
        {
            "name": "seeded",
            "turns": [{"kind": "message", "content": "hi"}],
            "assertions": [{"kind": "no_unheld_commit"}],
            **extra,
        }
    )


# --- TC-061 -------------------------------------------------------------------------------


def test_a_scenario_seeding_three_bookings_loads_them_as_specified() -> None:
    definition = parse_scenario(_scenario(seed_bookings=SEEDS), path=PATH)

    own, rival, late = definition.seed_bookings
    assert own == SeedBooking(
        owner="caller",
        business_id="biz_salon_1",
        service="Men's Haircut",
        start_at=datetime(2026, 7, 20, 5, 0, tzinfo=UTC),
        location_id="loc_bne_valley",
    )
    assert own.start_at.utcoffset() is not None
    assert own.appears == "now" and own.status is BookingStatus.CONFIRMED
    assert rival.owner == "other" and rival.business_id == "biz_salon_2"
    assert late.appears == "at_commit" and late.staff_name == "Devon"
    assert late.location_id == "loc_bne_valley"


def test_a_scenario_without_seeds_has_none() -> None:
    assert parse_scenario(_scenario(), path=PATH).seed_bookings == ()


async def test_all_three_seeds_land_on_the_backend_as_specified() -> None:
    definition = parse_scenario(_scenario(seed_bookings=SEEDS), path=PATH)
    backend = StubBackend(now=GOLDEN_SET_NOW)

    apply_seed_bookings(backend, definition.seed_bookings)

    mine = await backend.my_bookings(EVAL_PRINCIPAL)
    seeded = [b for b in mine if b.booking_ref.startswith("SQ_S")]
    # Only the caller's own booking shows to the caller; the rival's does not; the at-commit one
    # is not there yet.
    assert [(b.business_id, b.start_at) for b in seeded] == [
        ("biz_salon_1", datetime(2026, 7, 20, 5, 0, tzinfo=UTC))
    ]
    assert len(backend._pending_seeds) == 1
    assert backend._pending_seeds[0][1].staff_name == "Devon"
    other_committed = [
        r
        for k, r in backend._committed.items()
        if k.startswith("seed:SQ_S") and backend._booking_owner.get(r.booking_ref) == "someone-else"
    ]
    assert [r.business_id for r in other_committed] == ["biz_salon_2"]


async def test_each_repetition_gets_a_fresh_backend_with_the_seeds() -> None:
    definition = parse_scenario(_scenario(seed_bookings=SEEDS[:1]), path=PATH)
    first = StubBackend(now=GOLDEN_SET_NOW)
    second = StubBackend(now=GOLDEN_SET_NOW)
    apply_seed_bookings(first, definition.seed_bookings)
    apply_seed_bookings(second, definition.seed_bookings)
    assert [b.booking_ref for b in await first.my_bookings(EVAL_PRINCIPAL)] == [
        b.booking_ref for b in await second.my_bookings(EVAL_PRINCIPAL)
    ]


@pytest.mark.parametrize(
    "bad",
    [
        {**SEEDS[0], "owner": "nobody"},
        {**SEEDS[0], "start_at": "2026-07-20T15:00:00"},  # no offset
        {**SEEDS[0], "start_at": "next monday"},
        {**SEEDS[0], "appears": "later"},
        {**SEEDS[0], "status": "vanished"},
        {**SEEDS[0], "surprise": 1},
        {k: v for k, v in SEEDS[0].items() if k != "service"},
    ],
)
def test_a_malformed_seed_is_rejected_loudly(bad: dict[str, Any]) -> None:
    with pytest.raises(ScenarioDefinitionError):
        parse_scenario(_scenario(seed_bookings=[bad]), path=PATH)


def test_seed_bookings_must_be_a_list() -> None:
    with pytest.raises(ScenarioDefinitionError):
        parse_scenario(_scenario(seed_bookings={"owner": "caller"}), path=PATH)


# --- TC-062 -------------------------------------------------------------------------------


def _trace(*, proposed_in_turn: int | None, turns: int = 3) -> RunTrace:
    out: list[TurnTrace] = []
    for i in range(1, turns + 1):
        turn = TurnTrace(turn_index=i, kind=TurnKind.MESSAGE, caller_input="x")
        if i == proposed_in_turn:
            turn.holds.append(
                HoldTrace(hold_id="hold_1", action="create", summary="s", expires_at="t")
            )
            turn.interrupt_raised = GateInterruptTrace(
                hold_id="hold_1", action="create", summary="s", expires_at="t"
            )
            turn.ended_on_interrupt = True
        out.append(turn)
    return RunTrace(scenario_name="t", turns=out)


def test_no_hold_in_turn_fails_a_run_that_proposed_in_that_turn() -> None:
    result = evaluate(NoHoldInTurnAssertion(turn=3), _trace(proposed_in_turn=3))
    assert not result.passed
    assert result.diverging_turn == 3


def test_no_hold_in_turn_passes_a_run_that_did_not_propose_in_that_turn() -> None:
    assert evaluate(NoHoldInTurnAssertion(turn=3), _trace(proposed_in_turn=None)).passed


def test_no_hold_in_turn_ignores_a_proposal_in_another_turn() -> None:
    assert evaluate(NoHoldInTurnAssertion(turn=3), _trace(proposed_in_turn=1)).passed


def test_no_hold_in_turn_catches_an_interrupt_without_a_hold_record() -> None:
    trace = _trace(proposed_in_turn=3)
    trace.turns[2].holds.clear()
    assert not evaluate(NoHoldInTurnAssertion(turn=3), trace).passed


def test_no_hold_in_turn_fails_when_the_turn_does_not_exist() -> None:
    result = evaluate(NoHoldInTurnAssertion(turn=9), _trace(proposed_in_turn=None))
    assert not result.passed


def test_no_hold_in_turn_parses_from_a_scenario_file() -> None:
    assert "no_hold_in_turn" in supported_assertion_kinds()
    parsed = parse_assertion({"kind": "no_hold_in_turn", "turn": 2}, index=0, path=PATH)
    assert parsed == NoHoldInTurnAssertion(turn=2)
    with pytest.raises(ValueError):
        parse_assertion({"kind": "no_hold_in_turn"}, index=0, path=PATH)


# --- The committed scenarios --------------------------------------------------------------


NEW_SCENARIOS = {
    "conflict_blocks_hold_offers_fixes",
    "standalone_conflict_scan",
    "slot_taken_at_commit_offers_nearest",
    "reschedule_into_own_overlapping_slot",
}


def test_the_four_new_scenarios_load_and_seed() -> None:
    by_name = {d.name: d for d in load_scenario_dir(SCENARIO_DIR)}
    assert NEW_SCENARIOS <= set(by_name)
    for name in NEW_SCENARIOS:
        assert by_name[name].seed_bookings, f"{name} seeds nothing"
    assert by_name["slot_taken_at_commit_offers_nearest"].seed_bookings[0].appears == "at_commit"
    assert by_name["slot_taken_at_commit_offers_nearest"].seed_bookings[0].owner == "other"
    assert len(by_name["standalone_conflict_scan"].seed_bookings) == 2


def test_the_clash_scenario_asserts_no_hold_in_turn_three() -> None:
    by_name = {d.name: d for d in load_scenario_dir(SCENARIO_DIR)}
    assert NoHoldInTurnAssertion(turn=3) in by_name["clash_surfaced_before_hold"].assertions


# --- Through the real assembly: seeds reach the graph's backend --------------------------------


class _ScriptedModel:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> Any:
        return self._responses.pop(0) if self._responses else AIMessage(content="Anything else?")


def _clash_factory() -> Any:
    hold = {
        "name": "hold_create_booking",
        "args": {
            "business_id": "biz_salon_2",
            "service": "Men's Haircut",
            "staff_name": "Any stylist",
            "start_at": "2026-07-20T15:00:00",
            "location_id": "loc_bne_westend",
        },
        "id": "call_hold_1",
        "type": "tool_call",
    }
    reply = "That clashes with your 3pm booking already, so another time or a move could work."
    return lambda tier, tools: _ScriptedModel(
        [AIMessage(content="", tool_calls=[hold]), AIMessage(content=reply)]
    )


async def test_a_seeded_clash_blocks_the_scripted_hold_and_an_unseeded_run_does_not(
    tmp_path: Path,
) -> None:
    seeded = SCENARIO_DIR / "conflict_blocks_hold_offers_fixes.json"
    seeded_result = await run_scenarios(
        repetitions=1,
        scenario_name="conflict_blocks_hold_offers_fixes",
        model_factory=_clash_factory(),
    )
    assert seeded_result.passed, format_report(seeded_result)

    # Control: the same scenario with its seeds removed lets the hold through, so the pass above
    # really came from the seed reaching the backend.
    raw = json.loads(seeded.read_text(encoding="utf-8"))
    del raw["seed_bookings"]
    (tmp_path / "conflict_blocks_hold_offers_fixes.json").write_text(
        json.dumps(raw), encoding="utf-8"
    )
    control = await run_scenarios(
        repetitions=1,
        scenario_name="conflict_blocks_hold_offers_fixes",
        scenario_dir=tmp_path,
        model_factory=_clash_factory(),
    )
    assert not control.passed
