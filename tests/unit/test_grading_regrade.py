"""``golden regrade``: the code grader re-run over a record's stored runs, with no model."""

from __future__ import annotations

from concierge.evals.grading import code
from concierge.evals.grading.regrade import regrade_record

from .test_grading_code_triage import _bk06_hold, _run


def test_regrade_re_runs_the_code_grader_over_a_records_stored_runs() -> None:
    """A record whose BK-06 runs failed B01c on the masked name: re-graded with today's rules
    and keys, the case flips to pass, and the scenario assertions it passed still count."""
    stored = code.grade(_run("BK-06", _bk06_hold("a stylist")), {})
    stored["checks"] = [
        dict(c, **{"pass": False}) if c["id"] == "B01c" else c for c in stored["checks"]
    ]
    record = {
        "run_id": "r1",
        "repetitions": 1,
        "scenario_outcomes": [
            {
                "scenario_name": "BK-06",
                "passing_count": 0,
                "repetitions": 1,
                "golden": [
                    dict(stored, run=_run("BK-06", _bk06_hold("a stylist")), golden_set="v3")
                ],
                "traces": {"repetitions": [{"repetition": 0, "passed": False, "failures": []}]},
            }
        ],
    }
    result = regrade_record(record, expect_for=lambda case_id: {})
    assert result["before"]["pass_k_cases"] == 0
    assert result["after"]["pass_k_cases"] == 1
    assert result["after"]["scenarios_passed"] == 1
    assert result["flips"] == [{"case_id": "BK-06", "before": "FAIL", "after": "PASS"}]
