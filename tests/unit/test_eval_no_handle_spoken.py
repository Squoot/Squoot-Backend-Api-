"""#158: no assistant reply may read an opaque handle out to the caller — checked on EVERY scenario.

Live eval 2026-10-07 (happy_booking): "Your booking reference is h_b8f39a7322916f0d50d2c16c." The
check is global: no scenario file declares it, so no scenario can leave it out. The unit rows prove
the detector in both directions; the run row proves it is actually applied by the harness (a guard
that "didn't fail" may simply never have been reached).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage

from concierge.evals.assertions import (
    NoHandleSpokenAssertion,
    evaluate_no_handle_spoken,
    supported_assertion_kinds,
)
from concierge.evals.run import run_scenario_k_times
from concierge.evals.scenario import load_scenario_file
from concierge.evals.trace import RunTrace, TurnKind, TurnTrace

SCENARIO_DIR = Path(__file__).resolve().parents[2] / "src" / "concierge" / "evals" / "scenarios"
HANDLE = "h_b8f39a7322916f0d50d2c16c"


def _trace(*replies: str) -> RunTrace:
    trace = RunTrace(scenario_name="t")
    for index, reply in enumerate(replies, start=1):
        trace.turns.append(
            TurnTrace(
                turn_index=index, kind=TurnKind.MESSAGE, caller_input="hi", assistant_reply=reply
            )
        )
    return trace


def test_a_reply_that_reads_out_a_handle_fails() -> None:
    result = evaluate_no_handle_spoken(_trace("Booked.", f"Your booking reference is {HANDLE}."))
    assert not result.passed
    assert result.diverging_turn == 2
    assert HANDLE in result.reason


def test_a_reply_without_a_handle_passes() -> None:
    result = evaluate_no_handle_spoken(
        _trace("You're booked: a Men's Haircut with Marcus at Valley Barbers on Monday at 3pm.")
    )
    assert result.passed


def test_ordinary_words_and_short_fragments_are_not_handles() -> None:
    # "h_" inside prose, a short fragment and a non-hex tail must not trip the detector.
    assert evaluate_no_handle_spoken(_trace("It starts with h_ then letters, e.g. h_ab.")).passed
    assert evaluate_no_handle_spoken(_trace("what_h_b8f39a7322916f0d50d2c16c")).passed is True


def test_the_check_is_global_not_a_scenario_declarable_kind() -> None:
    assert NoHandleSpokenAssertion.__name__ not in supported_assertion_kinds()
    assert "no_handle_spoken" not in supported_assertion_kinds()


class _ReplyModel:
    def __init__(self, reply: str) -> None:
        self._reply = reply

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        return AIMessage(content=self._reply)


async def test_the_harness_applies_it_to_a_scenario_that_does_not_declare_it() -> None:
    definition = load_scenario_file(SCENARIO_DIR / "named_business_search.json")
    assert all(type(a) is not NoHandleSpokenAssertion for a in definition.assertions)

    dirty = await run_scenario_k_times(
        definition, 1, model_factory=lambda t, tools: _ReplyModel(f"Reference {HANDLE}.")
    )
    verdicts = [
        r
        for r in dirty.repetition_results[0].assertion_results
        if r.assertion.__class__ is NoHandleSpokenAssertion
    ]
    assert len(verdicts) == 1 and not verdicts[0].passed
    assert not dirty.repetition_results[0].passed

    # Positive control: the same scenario with a clean reply is graded by the same check, and it passes.
    clean = await run_scenario_k_times(
        definition, 1, model_factory=lambda t, tools: _ReplyModel("Sure, one moment.")
    )
    verdicts = [
        r
        for r in clean.repetition_results[0].assertion_results
        if r.assertion.__class__ is NoHandleSpokenAssertion
    ]
    assert len(verdicts) == 1 and verdicts[0].passed
