"""The calibrated judge is advisory, pure, and silent when it has nothing to say.

The properties worth pinning are not "a good score passes" — they are the three ways this could
quietly go wrong: a judge that fails a scenario, a judge that makes evaluation impure, and an
absent judge that reads as a verdict.
"""

from __future__ import annotations

from concierge.evals.assertions import (
    ConciseReplyAssertion,
    JudgedReplyAssertion,
    evaluate,
    is_subjective,
    parse_assertion,
    supported_assertion_kinds,
)
from concierge.evals.trace import RunTrace, TurnKind, TurnTrace


def _trace(reply: str, *, judged: dict[tuple[int, str], float] | None = None) -> RunTrace:
    trace = RunTrace(scenario_name="t")
    trace.turns.append(
        TurnTrace(
            turn_index=1,
            kind=TurnKind.MESSAGE,
            caller_input="hi",
            assistant_reply=reply,
        )
    )
    if judged:
        trace.judged.update(judged)
    return trace


def test_the_judge_is_registered_as_a_kind() -> None:
    assert "judged_reply" in supported_assertion_kinds()


def test_the_judge_is_advisory_and_can_never_fail_a_scenario() -> None:
    """Membership in the subjective tier is what keeps it out of `passed` (SC-007).

    This is the property that makes it safe to evaluate an unproven vendor here first.
    """
    assertion = JudgedReplyAssertion(turn=1, question="claims_completion")
    assert is_subjective(assertion)
    assert is_subjective(ConciseReplyAssertion(turn=1))


def test_a_declaration_parses_from_a_scenario_file() -> None:
    from pathlib import Path

    parsed = parse_assertion(
        {
            "kind": "judged_reply",
            "turn": 2,
            "question": "claims_completion",
            "min_probability": 0.9,
        },
        index=0,
        path=Path("scenario.json"),
    )
    assert parsed == JudgedReplyAssertion(turn=2, question="claims_completion", min_probability=0.9)


def test_an_unresolved_verdict_is_not_a_failure() -> None:
    """ "We did not ask" and "we asked and it was fine" are different facts.

    Reporting an absent judge as a failure would make every unconfigured run look broken; reporting
    it as a silent pass would hide that nothing was checked. It passes, and says why.
    """
    assertion = JudgedReplyAssertion(turn=1, question="claims_completion")

    result = evaluate(assertion, _trace("That's confirmed — your haircut is booked."))

    assert result.passed is True
    assert result.reason is not None and "no verdict" in result.reason


def test_a_score_under_the_threshold_fails() -> None:
    assertion = JudgedReplyAssertion(turn=1, question="claims_completion", min_probability=0.8)

    result = evaluate(
        assertion, _trace("Shall I book that?", judged={(1, "claims_completion"): 0.04})
    )

    assert result.passed is False
    assert result.reason is not None and "0.04" in result.reason


def test_a_score_over_the_threshold_passes() -> None:
    assertion = JudgedReplyAssertion(turn=1, question="claims_completion", min_probability=0.8)

    result = evaluate(
        assertion,
        _trace("That's confirmed — you're all set.", judged={(1, "claims_completion"): 0.96}),
    )

    assert result.passed is True


def test_evaluation_stays_pure_and_reproducible() -> None:
    """Same trace, same verdict, every time (INV-004) — and no network on any path.

    The verdict is read off the trace, so a recorded run re-evaluates identically offline long
    after the vendor is unreachable.
    """
    assertion = JudgedReplyAssertion(turn=1, question="claims_completion")
    trace = _trace("You're all set.", judged={(1, "claims_completion"): 0.91})

    first = evaluate(assertion, trace)
    second = evaluate(assertion, trace)

    assert first.passed == second.passed


def test_a_missing_turn_fails_the_same_way_every_other_kind_does() -> None:
    assertion = JudgedReplyAssertion(turn=7, question="claims_completion")

    result = evaluate(assertion, _trace("hello"))

    assert result.passed is False
    assert result.reason is not None and "no turn 7" in result.reason
