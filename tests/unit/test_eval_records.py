"""Run-record persistence — including the token-usage fields (cost accounting).

A record that holds only pass/fail cannot answer whether a paid-for repetition sweep was worth
running again, which is the first question a k=10 run provokes. These cover the write/read round
trip and backward compatibility with records written before usage existed.
"""

from __future__ import annotations

import json
from pathlib import Path

from concierge.evals.records import (
    RecordedUsage,
    RunRecord,
    ScenarioOutcome,
    read_run_record,
    write_run_record,
)


def test_usage_is_recorded_and_old_records_without_it_still_read(tmp_path: Path) -> None:
    """A record holding only pass/fail cannot answer whether a paid-for k=10 sweep was worth
    repeating — the question that provoked this field. Usage must survive the write/read round
    trip, AND a record written before the field existed must still load (defaulting to zero)
    rather than raising, since the directory holds real prior runs.
    """
    usage = RecordedUsage(
        input_tokens=48_000, output_tokens=1_200, cached_input_tokens=0, model_calls=11
    )
    record = RunRecord(
        run_id="usage01",
        started_at="2026-08-25T10:00:00+00:00",
        repetitions=3,
        scenario_names=["cancel_with_confirm_gate"],
        scenario_outcomes=[
            ScenarioOutcome(
                scenario_name="cancel_with_confirm_gate",
                passed=True,
                passing_count=3,
                repetitions=3,
                usage=usage,
            )
        ],
        passed=True,
        usage=usage,
    )
    path = write_run_record(record, directory=tmp_path)
    reloaded = read_run_record(path)
    assert reloaded.usage == usage
    assert reloaded.scenario_outcomes[0].usage == usage
    assert reloaded.usage.total_tokens == 49_200

    # A pre-existing record has no "usage" key at all — it must still read, not raise.
    legacy = json.loads(path.read_text(encoding="utf-8"))
    del legacy["usage"]
    del legacy["scenario_outcomes"][0]["usage"]
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
    old = read_run_record(legacy_path)
    assert old.usage == RecordedUsage()
    assert old.scenario_outcomes[0].usage.model_calls == 0
