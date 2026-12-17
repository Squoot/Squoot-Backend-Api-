"""Tolerance-aware per-scenario timing comparison (#72) — TC-008, TC-009, TC-010.

``compare``/``format_comparison`` already report verdict/score changes (#54); this feature adds a
timing dimension that is reported ALONGSIDE, never folded into, the pass/fail verdict (FR-006). No
graph/model involved — every test here builds :class:`RunRecord`/:class:`ScenarioOutcome` directly,
matching ``test_compare_reports_no_change_when_records_are_identical`` in
``test_eval_run_tracking.py``.
"""

from __future__ import annotations

from concierge.evals.records import (
    RunRecord,
    ScenarioDelta,
    ScenarioOutcome,
    TimingComparison,
    compare,
    format_comparison,
)


def _outcome(
    name: str = "happy_booking",
    *,
    passed: bool = True,
    passing_count: int = 2,
    repetitions: int = 2,
    total_duration_seconds: float | None = None,
) -> ScenarioOutcome:
    return ScenarioOutcome(
        scenario_name=name,
        passed=passed,
        passing_count=passing_count,
        repetitions=repetitions,
        total_duration_seconds=total_duration_seconds,
    )


def _record(run_id: str, started_at: str, outcomes: list[ScenarioOutcome]) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        started_at=started_at,
        repetitions=2,
        scenario_names=[o.scenario_name for o in outcomes],
        scenario_outcomes=outcomes,
        passed=all(o.passed for o in outcomes),
    )


# -------------------------------------------------------------------------------------------
# TC-008 (FR-006) — beyond tolerance -> direction + magnitude.
# -------------------------------------------------------------------------------------------


def test_timing_beyond_tolerance_reports_faster_with_magnitude() -> None:
    before = _record("before", "2026-08-01T00:00:00+00:00", [_outcome(total_duration_seconds=2.40)])
    after = _record("after", "2026-08-02T00:00:00+00:00", [_outcome(total_duration_seconds=1.90)])

    comparison = compare(before, after)
    delta = next(d for d in comparison.deltas if d.scenario_name == "happy_booking")

    assert delta.timing.available is True
    assert delta.timing.changed is True
    assert delta.timing.direction == "faster"
    assert delta.timing.delta_seconds is not None
    assert delta.timing.delta_seconds == 1.90 - 2.40

    # Never flips the pass/fail verdict, even though it's reported.
    assert delta.changed is False
    assert delta.verdict_changed is False
    assert delta.score_changed is False

    assert comparison.timing_changed_scenarios == [delta]
    assert comparison.changed_scenarios == []  # timing alone never lands here


def test_timing_beyond_tolerance_reports_slower_with_magnitude() -> None:
    before = _record("before", "2026-08-01T00:00:00+00:00", [_outcome(total_duration_seconds=1.00)])
    after = _record("after", "2026-08-02T00:00:00+00:00", [_outcome(total_duration_seconds=1.50)])

    comparison = compare(before, after)
    delta = next(d for d in comparison.deltas if d.scenario_name == "happy_booking")

    assert delta.timing.changed is True
    assert delta.timing.direction == "slower"
    assert delta.timing.delta_seconds == 0.50


def test_format_comparison_renders_direction_and_magnitude() -> None:
    before = _record("before", "2026-08-01T00:00:00+00:00", [_outcome(total_duration_seconds=2.40)])
    after = _record("after", "2026-08-02T00:00:00+00:00", [_outcome(total_duration_seconds=1.90)])

    report = format_comparison(compare(before, after))

    assert "happy_booking" in report
    assert "2.40s -> 1.90s" in report
    assert "0.50s faster" in report


def test_a_regression_scaled_to_prove_the_test_can_fail_the_other_way() -> None:
    """Sanity check that this test class can actually distinguish faster from slower — flips the
    before/after values from the previous test and expects the opposite direction string, so a
    formatter that always says "faster" (or always "slower") would fail exactly one of the two.
    """
    before = _record("before", "2026-08-01T00:00:00+00:00", [_outcome(total_duration_seconds=1.90)])
    after = _record("after", "2026-08-02T00:00:00+00:00", [_outcome(total_duration_seconds=2.40)])

    report = format_comparison(compare(before, after))

    assert "0.50s slower" in report
    assert "faster" not in report


# -------------------------------------------------------------------------------------------
# TC-009 (FR-006, A5) — within tolerance -> not flagged as changed on timing.
# -------------------------------------------------------------------------------------------


def test_timing_within_relative_tolerance_is_not_flagged() -> None:
    """10% of a 2.00s baseline is 0.20s; a 0.15s move is inside that and must not be flagged."""
    before = _record("before", "2026-08-01T00:00:00+00:00", [_outcome(total_duration_seconds=2.00)])
    after = _record("after", "2026-08-02T00:00:00+00:00", [_outcome(total_duration_seconds=2.15)])

    comparison = compare(before, after)
    delta = next(d for d in comparison.deltas if d.scenario_name == "happy_booking")

    assert delta.timing.available is True
    assert delta.timing.changed is False
    assert delta.timing.direction is None
    assert comparison.timing_changed_scenarios == []

    report = format_comparison(comparison)
    assert "No scenario timing changed beyond tolerance." in report


def test_timing_within_absolute_floor_tolerance_is_not_flagged_on_a_tiny_baseline() -> None:
    """A5's floor: on a 50ms baseline, 10% is only 5ms, but the 100ms absolute floor still protects
    a 60ms move from being flagged.
    """
    before = _record("before", "2026-08-01T00:00:00+00:00", [_outcome(total_duration_seconds=0.05)])
    after = _record("after", "2026-08-02T00:00:00+00:00", [_outcome(total_duration_seconds=0.11)])

    comparison = compare(before, after)
    delta = next(d for d in comparison.deltas if d.scenario_name == "happy_booking")

    assert delta.timing.changed is False


def test_timing_just_beyond_the_absolute_floor_is_flagged() -> None:
    """Proves the floor test above can actually fail: nudge the same tiny baseline just past the
    100ms floor and expect it now flags.
    """
    before = _record("before", "2026-08-01T00:00:00+00:00", [_outcome(total_duration_seconds=0.05)])
    after = _record("after", "2026-08-02T00:00:00+00:00", [_outcome(total_duration_seconds=0.20)])

    comparison = compare(before, after)
    delta = next(d for d in comparison.deltas if d.scenario_name == "happy_booking")

    assert delta.timing.changed is True
    assert delta.timing.direction == "slower"


def test_timing_just_beyond_relative_tolerance_on_a_large_baseline_is_flagged() -> None:
    """Proves the relative-tolerance test above can actually fail: on the same 2.00s baseline, a
    move just past the 0.20s (10%) boundary must flag, unlike the 0.15s move that stayed inside it.
    """
    before = _record("before", "2026-08-01T00:00:00+00:00", [_outcome(total_duration_seconds=2.00)])
    after = _record("after", "2026-08-02T00:00:00+00:00", [_outcome(total_duration_seconds=2.25)])

    comparison = compare(before, after)
    delta = next(d for d in comparison.deltas if d.scenario_name == "happy_booking")

    assert delta.timing.changed is True
    assert delta.timing.direction == "slower"


def test_identical_timing_is_not_flagged() -> None:
    outcome = _outcome(total_duration_seconds=3.33)
    before = _record("before", "2026-08-01T00:00:00+00:00", [outcome])
    after = _record("after", "2026-08-02T00:00:00+00:00", [outcome])

    comparison = compare(before, after)
    delta = next(d for d in comparison.deltas if d.scenario_name == "happy_booking")

    assert delta.timing.delta_seconds == 0.0
    assert delta.timing.changed is False


# -------------------------------------------------------------------------------------------
# TC-010 (FR-006) — one side missing timing -> graceful (unavailable, never an error, never zero).
# -------------------------------------------------------------------------------------------


def test_after_missing_timing_degrades_to_unavailable_not_an_error_or_zero() -> None:
    """Simulates a pre-timing-feature 'after' record (no total_duration_seconds field -> None on
    read, per #71's ``_read_scenario_outcome``)."""
    before = _record("before", "2026-08-01T00:00:00+00:00", [_outcome(total_duration_seconds=2.40)])
    after = _record("after", "2026-08-02T00:00:00+00:00", [_outcome(total_duration_seconds=None)])

    comparison = compare(before, after)
    delta = next(d for d in comparison.deltas if d.scenario_name == "happy_booking")

    assert delta.timing.available is False
    assert delta.timing.changed is False, "unavailable must never read as changed"
    assert delta.timing.delta_seconds is None
    assert delta.timing.direction is None
    assert comparison.timing_changed_scenarios == []


def test_before_missing_timing_also_degrades_to_unavailable() -> None:
    before = _record("before", "2026-08-01T00:00:00+00:00", [_outcome(total_duration_seconds=None)])
    after = _record("after", "2026-08-02T00:00:00+00:00", [_outcome(total_duration_seconds=1.90)])

    comparison = compare(before, after)
    delta = next(d for d in comparison.deltas if d.scenario_name == "happy_booking")

    assert delta.timing.available is False
    assert delta.timing.changed is False
    assert delta.timing.delta_seconds is None


def test_scenario_absent_on_one_side_also_degrades_to_unavailable_timing() -> None:
    """A scenario missing entirely from one run (ScenarioDelta.before/after is None, not just its
    timing field) must degrade the same way — no AttributeError from reaching into a None outcome.
    """
    before = _record("before", "2026-08-01T00:00:00+00:00", [])
    after = _record("after", "2026-08-02T00:00:00+00:00", [_outcome(total_duration_seconds=1.90)])

    comparison = compare(before, after)
    delta = next(d for d in comparison.deltas if d.scenario_name == "happy_booking")

    assert delta.before is None
    assert delta.timing.available is False
    assert delta.timing.changed is False
    assert delta.timing.delta_seconds is None
    # It still shows up under verdict-changed (a scenario appearing for the first time), separate
    # from timing — proving these two dimensions are genuinely independent.
    assert delta.changed is True


def test_format_comparison_never_raises_and_never_shows_a_zero_for_missing_timing() -> None:
    before = _record("before", "2026-08-01T00:00:00+00:00", [_outcome(total_duration_seconds=2.40)])
    after = _record("after", "2026-08-02T00:00:00+00:00", [_outcome(total_duration_seconds=None)])

    report = format_comparison(compare(before, after))

    assert "No scenario timing changed beyond tolerance." in report
    assert "0.00s" not in report
    assert "[TIMING]" not in report


# -------------------------------------------------------------------------------------------
# score_changed's bare `!=` must not have been extended to timing (issue #72's explicit warning).
# -------------------------------------------------------------------------------------------


def test_timing_comparison_is_not_a_bare_inequality_on_floats() -> None:
    """If ``TimingComparison.changed`` were a bare ``!=`` (the anti-pattern ``score_changed`` uses),
    ANY nonzero float difference would flag as changed — including the within-tolerance case below,
    which must NOT flag. This is what makes TC-009 a real test of the tolerance, not just of `!=`.
    """
    comparison = TimingComparison(before_seconds=2.00, after_seconds=2.0000001)
    assert comparison.before_seconds != comparison.after_seconds, "sanity: the floats do differ"
    assert comparison.changed is False, (
        "a bare != would flag this; the tolerance must suppress a difference this small"
    )


def test_scenario_delta_changed_still_uses_only_verdict_and_score_not_timing() -> None:
    """Direct regression test for the issue's core warning: extend nothing about timing into
    ``ScenarioDelta.changed``. A big timing swing with an identical verdict/score must leave
    ``changed`` False.
    """
    before_outcome = _outcome(total_duration_seconds=1.0)
    after_outcome = _outcome(total_duration_seconds=100.0)  # wildly different, same m/k
    delta = ScenarioDelta(scenario_name="happy_booking", before=before_outcome, after=after_outcome)

    assert delta.timing.changed is True
    assert delta.changed is False
