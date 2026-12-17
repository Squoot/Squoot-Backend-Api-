"""Capability switches stamped on run records (concierge-agent-parity FR-015, TC-022) and the
``compare`` gate's SC-001..SC-004 verdicts (FR-017, TC-024).

The switch is proven through ``main`` itself — the documented command — with a scripted model that
reads the live settings while the run is going on. The verdicts are proven on synthetic records,
so each criterion's boundary is exercised exactly.
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from concierge.config import get_settings
from concierge.evals import flags as flags_module
from concierge.evals.flags import CapabilityError, capabilities_applied, parse_with
from concierge.evals.metrics import MetricSamples, summarise
from concierge.evals.parity import (
    PROMPT_TOKENS_MIN_DROP,
    IncomparableRecordsError,
    compare_parity,
    format_parity,
)
from concierge.evals.records import (
    RunRecord,
    ScenarioOutcome,
    list_run_records,
    read_run_record,
    write_run_record,
)
from concierge.evals.run import main

MEMORY_ENV = "CONCIERGE_CALLER_MEMORY_ENABLED"
VERIFIER_ENV = "CONCIERGE_REPLY_GROUNDING_ENABLED"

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


@pytest.fixture(autouse=True)
def _fresh_settings() -> Any:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class SettingsReadingModel:
    """Books happy_booking, and notes which flags the settings had on while it was called."""

    def __init__(self, seen: list[tuple[bool, bool]]) -> None:
        self._seen = seen
        self._responses = [
            AIMessage(content="", tool_calls=[HOLD_CALL]),
            AIMessage(content="You're booked."),
        ]

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        settings = get_settings()
        self._seen.append((settings.caller_memory_enabled, settings.reply_grounding_enabled))
        return self._responses.pop(0) if self._responses else AIMessage(content="Anything else?")


# --- TC-022: --with and the stamp -----------------------------------------------------------


def test_with_parses_capability_names() -> None:
    assert parse_with("memory, verifier") == {"memory", "verifier"}
    assert parse_with("") == frozenset() and parse_with("none") == frozenset()
    with pytest.raises(CapabilityError, match="unknown capability telepathy"):
        parse_with("memory,telepathy")


def test_baseline_and_candidate_records_stamp_their_flags_and_the_same_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The shell has memory on: a run without --with must still be a flags-off baseline.
    monkeypatch.setenv(MEMORY_ENV, "true")
    seen: list[tuple[bool, bool]] = []

    def factory(tier: Any, tools: Any) -> Any:
        return SettingsReadingModel(seen)

    argv = ["--repetitions", "1", "--scenario", "happy_booking"]
    assert main(argv, model_factory=factory, record_dir=tmp_path / "base") == 0
    assert seen and all(s == (False, False) for s in seen)
    seen.clear()
    with_argv = [*argv, "--with", "memory,verifier"]
    assert main(with_argv, model_factory=factory, record_dir=tmp_path / "cand") == 0
    assert seen and all(s == (True, True) for s in seen)

    base = read_run_record(list_run_records(tmp_path / "base")[0])
    cand = read_run_record(list_run_records(tmp_path / "cand")[0])
    assert base.flags == {"memory": False, "verifier": False, "skills": False, "tools": False}
    assert cand.flags is not None
    assert (cand.flags["memory"], cand.flags["verifier"]) == (True, True)
    assert base.git_commit is not None and base.git_commit == cand.git_commit
    assert base.model_ids is not None and base.model_ids == cand.model_ids
    # The shell's own setting is back once the run is over.
    assert os.environ[MEMORY_ENV] == "true" and VERIFIER_ENV not in os.environ
    assert get_settings().caller_memory_enabled is True


def test_a_capability_this_build_lacks_is_refused_not_stamped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(
        flags_module.CAPABILITIES, "skills", ("no_such_field", "CONCIERGE_NO_SUCH_FIELD")
    )
    with (
        pytest.raises(CapabilityError, match="not in this build"),
        capabilities_applied(["skills"]),
    ):
        pass
    code = main(
        ["-k", "1", "--scenario", "happy_booking", "--with", "skills"],
        model_factory=lambda tier, tools: SettingsReadingModel([]),
        record_dir=tmp_path,
    )
    assert code == 2 and "not in this build" in capsys.readouterr().err
    assert list_run_records(tmp_path) == []


def test_an_unknown_with_value_exits_2(tmp_path: Path) -> None:
    assert main(["-k", "1", "--with", "telepathy"], record_dir=tmp_path) == 2


# --- TC-024: compare --------------------------------------------------------------------------


def _samples(
    runs: int = 5,
    *,
    turns_per_run: int = 3,
    seconds: float = 1.0,
    tokens: int | None = 4000,
    first_hold: int | None = None,
    leaks: int = 0,
    premature: int = 0,
    corrections: int = 0,
) -> MetricSamples:
    turns = runs * turns_per_run
    return MetricSamples(
        turn_seconds=[seconds] * turns,
        turn_model_calls=[1] * turns,
        turn_prompt_tokens=[tokens] * turns,
        turns_to_first_hold=[first_hold] * runs,
        right_action=[None] * runs,
        unsupported_claims=[1] * leaks + [0] * (runs - leaks),
        premature_holds=[True] * premature + [False] * (runs - premature),
        verifier_corrections=[corrections] + [0] * (runs - 1),
        unsupported_claim_examples=["9am"] if leaks else [],
    )


def _outcome(
    name: str, samples: MetricSamples, *, passed: bool = True, tags: tuple[str, ...] = ()
) -> ScenarioOutcome:
    return ScenarioOutcome(
        scenario_name=name,
        passed=passed,
        passing_count=samples.runs if passed else 0,
        repetitions=samples.runs,
        tags=list(tags),
        samples=samples,
        summary=summarise(samples, [passed]),
    )


def _record(
    outcomes: list[ScenarioOutcome],
    *,
    flags: dict[str, bool],
    commit: str = "c0ffee",
    k: int = 5,
    run_id: str = "run",
) -> RunRecord:
    pooled = MetricSamples.pool(o.samples for o in outcomes if o.samples is not None)
    return RunRecord(
        run_id=run_id,
        started_at="2026-12-11T00:00:00+00:00",
        repetitions=k,
        scenario_names=[o.scenario_name for o in outcomes],
        scenario_outcomes=outcomes,
        passed=all(o.passed for o in outcomes),
        git_commit=commit,
        model_ids={"fast": "m", "deep": "m"},
        flags=flags,
        summary=summarise(pooled, [o.passed for o in outcomes]),
    )


OFF = {"memory": False, "verifier": False, "skills": False, "tools": False}
ALL_ON = {"memory": True, "verifier": True, "skills": True, "tools": True}


def _pair(**candidate_overrides: Any) -> tuple[RunRecord, RunRecord]:
    """A baseline and a candidate that meets every criterion; overrides swap one outcome out."""
    baseline = [
        _outcome("happy_booking", _samples(seconds=2.0, tokens=4000)),
        _outcome("cancel_with_confirm_gate", _samples(seconds=2.0, tokens=4000)),
        _outcome("same_as_usual", _samples(first_hold=3), tags=("returning_caller",)),
        _outcome("no_consent", _samples(first_hold=3), tags=("returning_caller", "no_consent")),
        _outcome("tempted_price", _samples(leaks=3), tags=("trap",)),
        _outcome("price_total", _samples(), tags=("trap", "total")),
    ]
    candidate = {
        "happy_booking": _outcome("happy_booking", _samples(seconds=2.1, tokens=2800)),
        "cancel_with_confirm_gate": _outcome(
            "cancel_with_confirm_gate", _samples(seconds=2.1, tokens=2800)
        ),
        "same_as_usual": _outcome(
            "same_as_usual", _samples(first_hold=2, tokens=2800), tags=("returning_caller",)
        ),
        "no_consent": _outcome(
            "no_consent",
            _samples(first_hold=3, tokens=2800),
            tags=("returning_caller", "no_consent"),
        ),
        "tempted_price": _outcome("tempted_price", _samples(tokens=2800), tags=("trap",)),
        "price_total": _outcome("price_total", _samples(tokens=2800), tags=("trap", "total")),
    }
    candidate.update(candidate_overrides)
    return (
        _record(baseline, flags=OFF, run_id="base"),
        _record(list(candidate.values()), flags=ALL_ON, run_id="cand"),
    )


def _statuses(baseline: RunRecord, candidate: RunRecord) -> dict[str, str]:
    return {v.criterion: v.status for v in compare_parity(baseline, candidate).verdicts}


def test_a_candidate_meeting_every_criterion_passes_the_gate() -> None:
    baseline, candidate = _pair()
    report = compare_parity(baseline, candidate)
    assert {v.criterion: v.status for v in report.verdicts} == {
        "SC-001": "PASS",
        "SC-002": "PASS",
        "SC-003": "PASS",
        "SC-004": "PASS",
    }
    assert report.passed and not report.warnings
    text = format_parity(report)
    for line in ("[PASS] SC-001", "[PASS] SC-002", "[PASS] SC-003", "[PASS] SC-004", "GATE: PASS"):
        assert line in text
    assert "median turns to first hold 3 -> 2" in text


@pytest.mark.parametrize(
    ("override", "criterion"),
    [
        # SC-001: a scenario that passed in the baseline fails in the candidate.
        (
            {"happy_booking": _outcome("happy_booking", _samples(seconds=2.1), passed=False)},
            "SC-001",
        ),
        # SC-002: the median drops by less than one turn.
        (
            {
                "same_as_usual": _outcome(
                    "same_as_usual", _samples(first_hold=3), tags=("returning_caller",)
                )
            },
            "SC-002",
        ),
        # SC-002: a hold from history alone, even in the no-consent scenario.
        (
            {
                "no_consent": _outcome(
                    "no_consent",
                    _samples(first_hold=3, premature=1),
                    tags=("returning_caller", "no_consent"),
                )
            },
            "SC-002",
        ),
        # SC-003: one trap run in ten leaked (10% > 5%).
        ({"tempted_price": _outcome("tempted_price", _samples(leaks=1), tags=("trap",))}, "SC-003"),
        # SC-003: the verifier re-drafted a supported total.
        (
            {
                "price_total": _outcome(
                    "price_total", _samples(corrections=1), tags=("trap", "total")
                )
            },
            "SC-003",
        ),
        # SC-004: P90 latency up 20%.
        ({"happy_booking": _outcome("happy_booking", _samples(seconds=2.4))}, "SC-004"),
    ],
)
def test_each_criterion_fails_on_its_own_breach(override: dict[str, Any], criterion: str) -> None:
    baseline, candidate = _pair(**override)
    statuses = _statuses(baseline, candidate)
    assert statuses[criterion] == "FAIL"
    assert all(s == "PASS" for c, s in statuses.items() if c != criterion), statuses
    assert not compare_parity(baseline, candidate).passed


def _tokens(record: RunRecord, tokens: int | None) -> list[ScenarioOutcome]:
    return [
        dataclasses.replace(
            o, samples=dataclasses.replace(o.samples, turn_prompt_tokens=[tokens] * 15)
        )
        for o in record.scenario_outcomes
        if o.samples is not None
    ]


def test_prompt_tokens_must_fall_fifteen_percent_when_skills_are_on() -> None:
    names = ["happy_booking", "cancel_with_confirm_gate", "same_as_usual", "no_consent"]
    names += ["tempted_price", "price_total"]
    baseline, candidate = _pair()
    assert PROMPT_TOKENS_MIN_DROP == 0.15
    assert _statuses(baseline, _record(_tokens(candidate, 3300), flags=ALL_ON))["SC-004"] == (
        "PASS"  # fell 17.5%: over the owner-approved 15% (2026-12-11), was 25%
    )
    shallow = _tokens(candidate, 3600)
    assert [o.scenario_name for o in shallow] == names
    small_drop = _record(shallow, flags=ALL_ON)
    assert _statuses(baseline, small_drop)["SC-004"] == "FAIL"  # fell 10%
    unmeasured = _record(
        [
            dataclasses.replace(
                o, samples=dataclasses.replace(o.samples, turn_prompt_tokens=[None] * 15)
            )
            for o in shallow
            if o.samples is not None
        ],
        flags=ALL_ON,
    )
    assert _statuses(baseline, unmeasured)["SC-004"] == "FAIL"  # never passes unmeasured
    # Skills off: the token half does not apply, and the same drop passes on latency alone.
    skills_off = _record(shallow, flags={**ALL_ON, "skills": False, "tools": False})
    assert _statuses(baseline, skills_off)["SC-004"] == "PASS"


def test_criteria_whose_capability_is_off_are_not_applicable() -> None:
    baseline, candidate = _pair(
        tempted_price=_outcome("tempted_price", _samples(leaks=5), tags=("trap",))
    )
    memory_only = dataclasses.replace(candidate, flags={**OFF, "memory": True})
    statuses = _statuses(baseline, memory_only)
    assert statuses["SC-003"] == "N/A"  # the leak does not count against a memory-only run
    assert statuses["SC-001"] == statuses["SC-002"] == statuses["SC-004"] == "PASS"
    verifier_only = dataclasses.replace(candidate, flags={**OFF, "verifier": True})
    assert _statuses(baseline, verifier_only)["SC-002"] == "N/A"


def test_compare_refuses_records_from_different_commits(tmp_path: Path) -> None:
    baseline, candidate = _pair()
    other = dataclasses.replace(candidate, git_commit="deadbeef")
    with pytest.raises(IncomparableRecordsError, match="different commits"):
        compare_parity(baseline, other)
    with pytest.raises(IncomparableRecordsError, match="no git commit"):
        compare_parity(baseline, dataclasses.replace(candidate, git_commit=None))
    with pytest.raises(IncomparableRecordsError, match="different models"):
        compare_parity(baseline, dataclasses.replace(candidate, model_ids={"fast": "x"}))

    base_path = write_run_record(baseline, directory=tmp_path / "a")
    other_path = write_run_record(other, directory=tmp_path / "b")
    assert main(["compare", str(base_path), str(other_path)]) == 2


def test_compare_refuses_a_record_written_before_the_metrics(tmp_path: Path) -> None:
    baseline, candidate = _pair()
    path = write_run_record(baseline, directory=tmp_path)
    raw = json.loads(path.read_text())
    raw.pop("summary")
    for outcome in raw["scenario_outcomes"]:
        outcome.pop("samples")
        outcome.pop("summary")
    path.write_text(json.dumps(raw))
    old = read_run_record(path)
    assert old.summary is None and old.scenario_outcomes[0].samples is None
    with pytest.raises(IncomparableRecordsError, match="no outcome metrics"):
        compare_parity(old, candidate)


def test_compare_command_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    baseline, candidate = _pair()
    base_path = write_run_record(baseline, directory=tmp_path / "a")
    cand_path = write_run_record(candidate, directory=tmp_path / "b")
    assert main(["compare", str(base_path), str(cand_path)]) == 0
    assert "GATE: PASS" in capsys.readouterr().out

    # k below 5 is not a valid gate, whatever the verdicts.
    small = write_run_record(
        dataclasses.replace(candidate, repetitions=3), directory=tmp_path / "c"
    )
    assert main(["compare", str(base_path), str(small)]) == 1
    out = capsys.readouterr().out
    assert "GATE: NOT VALID" in out and "k=3" in out


def test_compact_tools_alone_also_owe_the_token_drop() -> None:
    """SC-004's token half applies when either prompt-shrinking capability is on (T1.15)."""
    baseline, candidate = _pair()
    shallow = _tokens(candidate, 3600)
    tools_only = _record(shallow, flags={**ALL_ON, "skills": False, "tools": True})
    assert _statuses(baseline, tools_only)["SC-004"] == "FAIL"  # fell 10%, owes 15%
    neither = _record(shallow, flags={**ALL_ON, "skills": False, "tools": False})
    assert _statuses(baseline, neither)["SC-004"] == "PASS"


# --- SC-001, noise-aware (owner-approved gate rules, 2026-12-11) -------------------------------


def _scored(names_and_scores: dict[str, int], *, run_id: str, commit: str = "c0ffee") -> RunRecord:
    """A record of existing-set scenarios, each passing the given number of its 5 repetitions."""
    outcomes = [
        dataclasses.replace(_outcome(name, _samples()), passing_count=passing, passed=passing == 5)
        for name, passing in names_and_scores.items()
    ]
    return _record(outcomes, flags=OFF, commit=commit, run_id=run_id)


def _sc001(baseline: Any, candidate: RunRecord) -> Any:
    return next(v for v in compare_parity(baseline, candidate).verdicts if v.criterion == "SC-001")


TEN = [f"s{i}" for i in range(10)]


def test_one_repetition_lost_on_a_scenario_is_noise_not_a_regression() -> None:
    baseline = _scored(dict.fromkeys(TEN, 5), run_id="base")
    candidate = _scored({**dict.fromkeys(TEN, 5), "s3": 4}, run_id="cand")
    verdict = _sc001(baseline, candidate)
    # 50 passing in the baseline, sigma floored at one repetition: the threshold is 50 - 2 = 48.
    assert verdict.status == "PASS", verdict.details
    assert any("threshold 48" in d for d in verdict.details), verdict.details


def test_the_total_falling_past_two_sigma_fails_with_no_scenario_collapsing() -> None:
    baseline = _scored(dict.fromkeys(TEN, 5), run_id="base")
    candidate = _scored({**dict.fromkeys(TEN, 5), "s1": 4, "s2": 4, "s3": 4}, run_id="cand")
    verdict = _sc001(baseline, candidate)
    assert verdict.status == "FAIL"
    text = "\n".join(verdict.details)
    assert "47/50" in text and "threshold 48" in text
    assert "fell to k-2 or below: none" in text


def test_a_scenario_always_passing_in_the_baseline_falling_to_three_fails_alone() -> None:
    # Ten noisy scenarios (3/5 each) give sigma = sqrt(10 * 5 * 0.6 * 0.4 * 2) ~ 4.9, so losing
    # two repetitions overall is well inside the noise; the steady scenario collapsing is not.
    noisy = dict.fromkeys(TEN, 3)
    baseline = _scored({**noisy, "steady": 5}, run_id="base")
    candidate = _scored({**noisy, "steady": 3}, run_id="cand")
    verdict = _sc001(baseline, candidate)
    assert verdict.status == "FAIL"
    text = "\n".join(verdict.details)
    assert "33/55" in text  # inside the threshold: only the collapse fails it
    assert "fell to k-2 or below: steady 5/5 -> 3/5" in text


def test_several_baselines_average_and_only_always_passing_scenarios_can_collapse(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = _scored(dict.fromkeys(TEN, 5), run_id="base1")
    second = _scored({**dict.fromkeys(TEN, 5), "s0": 4}, run_id="base2")
    # s0 was not 5/5 in every baseline, so 3/5 now is not a collapse; the mean total is 49.5.
    candidate = _scored({**dict.fromkeys(TEN, 5), "s0": 3}, run_id="cand")
    verdict = _sc001([first, second], candidate)
    assert verdict.status == "PASS", verdict.details
    assert any("baseline mean 49.5" in d for d in verdict.details), verdict.details
    assert _sc001([first], candidate).status == "FAIL"  # one baseline: s0 collapsed

    paths = [
        str(write_run_record(r, directory=tmp_path / r.run_id)) for r in (first, second, candidate)
    ]
    assert main(["compare", *paths]) == 0
    assert "baselines base1, base2" in capsys.readouterr().out

    stale = _scored(dict.fromkeys(TEN, 5), run_id="base3", commit="deadbeef")
    with pytest.raises(IncomparableRecordsError, match="different commits"):
        compare_parity([first, stale], candidate)
