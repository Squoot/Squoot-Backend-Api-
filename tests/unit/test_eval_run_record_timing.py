"""Run-record timing/model-id aggregates (#71) — TC-005, TC-006, TC-007.

Carries #70's per-turn ``TurnTrace.duration_seconds``/``agent_passes``/``tool_call_count`` up
through ``RepetitionResult`` (``run.py``) into ``ScenarioOutcome``/``RunRecord`` (``records.py``)
and persists them, plus the resolved model id per tier. No network, ever (INV-001): every test
drives the harness with a deterministic scripted ``model_factory``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk

from concierge.evals.records import (
    RunRecord,
    ScenarioOutcome,
    build_run_record,
    read_run_record,
    write_run_record,
)
from concierge.evals.run import run_scenarios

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


class _ScriptedModel:
    """Replays a fixed list of AI messages, then a filler reply — matches the convention in
    ``test_eval_run_tracking.py``. Returns ``AIMessageChunk`` (not ``AIMessage``) because the
    runner's ``agent_passes``/``tool_call_count`` counting (#70) keys off ``AIMessage |
    AIMessageChunk`` isinstance checks, and the real graph's model always streams chunks.
    """

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessageChunk:
        if self._responses:
            msg = self._responses.pop(0)
            return AIMessageChunk(content=msg.content, tool_calls=msg.tool_calls)
        return AIMessageChunk(content="Anything else I can help with?")


def _scripted_factory(responses: list[AIMessage]) -> Any:
    return lambda tier, tools: _ScriptedModel(list(responses))


_always_books_factory = _scripted_factory(
    [
        AIMessage(content="", tool_calls=[HOLD_CALL]),
        AIMessage(content="You're booked. Anything else?"),
    ]
)


# ---------------------------------------------------------------------------------------------
# TC-005 (FR-003) — two runs against different configured models are distinguishable on disk.
# ---------------------------------------------------------------------------------------------


async def test_two_records_built_against_different_model_ids_are_distinguishable(
    tmp_path: Path,
) -> None:
    result = await run_scenarios(
        repetitions=1, scenario_name="happy_booking", model_factory=_always_books_factory
    )

    record_a = build_run_record(
        result,
        run_id="run-a",
        git_commit=None,
        model_ids={"fast": "model-one", "deep": "model-one"},
    )
    record_b = build_run_record(
        result,
        run_id="run-b",
        git_commit=None,
        model_ids={"fast": "model-two", "deep": "model-two"},
    )

    path_a = write_run_record(record_a, directory=tmp_path)
    path_b = write_run_record(record_b, directory=tmp_path)
    read_a = read_run_record(path_a)
    read_b = read_run_record(path_b)

    assert read_a.model_ids == {"fast": "model-one", "deep": "model-one"}
    assert read_b.model_ids == {"fast": "model-two", "deep": "model-two"}
    assert read_a.model_ids != read_b.model_ids, (
        "records built against different models must be distinguishable by model_ids (FR-003)"
    )


def test_build_run_record_resolves_model_ids_from_settings_by_default() -> None:
    """Both tiers currently resolve to the SAME id in dev — expected and correct to record, not a
    bug (per the issue's explicit instruction not to "fix" the config). The default ``__auto__``
    path still reports per-tier keys, even when their values collide.
    """
    from concierge.brain.model import model_id_for
    from concierge.config import ModelTier, get_settings

    settings = get_settings()
    expected = {tier.value: model_id_for(tier) for tier in ModelTier}

    empty_result_record = build_run_record(
        _EmptyRunResult(),
        run_id="run-auto",
        git_commit=None,  # type: ignore[arg-type]
    )
    assert empty_result_record.model_ids == expected
    assert empty_result_record.model_providers == {
        tier.value: settings.provider_for(tier) for tier in ModelTier
    }


@pytest.mark.parametrize(
    ("provider", "env", "model"),
    [
        ("claude_cli", {"CONCIERGE_CLAUDE_CLI_MODEL_FAST": "sonnet"}, "sonnet"),
        (
            "deepseek",
            {"CONCIERGE_DEEPSEEK_API_KEY": "test-key", "CONCIERGE_DEEPSEEK_MODEL_FAST": "ds-flash"},
            "ds-flash",
        ),
    ],
)
def test_a_named_providers_record_names_its_real_model(
    monkeypatch: pytest.MonkeyPatch, provider: str, env: dict[str, str], model: str
) -> None:
    """FX-02: R4 (DeepSeek) and R5 (claude_cli) recorded "" for both tiers, because the record
    read only the Bedrock endpoint's id. It reads the id the brain asks its provider for."""
    from concierge.config import get_settings

    monkeypatch.setenv("CONCIERGE_MODEL_PROVIDER_FAST", provider)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    try:
        record = build_run_record(_EmptyRunResult(), run_id="r", git_commit=None)
    finally:
        get_settings.cache_clear()
    assert record.model_ids is not None and record.model_ids["fast"] == model
    assert record.model_providers is not None and record.model_providers["fast"] == provider


class _EmptyRunResult:
    """Minimal stand-in with the two attributes ``build_run_record`` reads, avoiding a real graph
    invocation for a test that only cares about the ``model_ids`` default-resolution path.
    """

    repetitions = 0
    scenario_results: list[Any] = []
    passed = False


# ---------------------------------------------------------------------------------------------
# TC-006 (FR-004) — write -> read round-trip preserves timing.
# ---------------------------------------------------------------------------------------------


async def test_write_read_round_trip_preserves_timing_aggregates(tmp_path: Path) -> None:
    result = await run_scenarios(
        repetitions=2, scenario_name="happy_booking", model_factory=_always_books_factory
    )
    record = build_run_record(result, run_id="run-timing", git_commit=None, model_ids=None)
    path = write_run_record(record, directory=tmp_path)
    read_back = read_run_record(path)

    outcome = next(o for o in read_back.scenario_outcomes if o.scenario_name == "happy_booking")

    # The scenario actually called a tool and took real (monotonic) time across 2 turns x 2 reps —
    # proves this is measuring something real, not defaulting to zero/None by accident.
    assert outcome.total_duration_seconds is not None
    assert outcome.total_duration_seconds >= 0
    assert outcome.total_agent_passes == 4  # 2 turns/rep x 2 reps, one pass each (no escalation)
    assert outcome.total_tool_call_count == 2  # one hold_create_booking call per rep

    # Round-trip equality: what was written is exactly what comes back.
    assert outcome.total_duration_seconds == record.scenario_outcomes[0].total_duration_seconds
    assert outcome.total_agent_passes == record.scenario_outcomes[0].total_agent_passes
    assert outcome.total_tool_call_count == record.scenario_outcomes[0].total_tool_call_count


def test_run_record_is_readable_json_on_disk_with_timing(tmp_path: Path) -> None:
    record = RunRecord(
        run_id="abc123",
        started_at="2026-08-24T10:00:00+00:00",
        repetitions=2,
        scenario_names=["happy_booking"],
        scenario_outcomes=[
            ScenarioOutcome(
                scenario_name="happy_booking",
                passed=True,
                passing_count=2,
                repetitions=2,
                total_duration_seconds=1.25,
                total_agent_passes=4,
                total_tool_call_count=2,
            )
        ],
        passed=True,
        git_commit="deadbeef",
        traced=False,
        tags=["eval-harness"],
        model_ids={"fast": "fast-id", "deep": "deep-id"},
    )
    path = write_run_record(record, directory=tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))

    assert raw["model_ids"] == {"fast": "fast-id", "deep": "deep-id"}
    outcome_raw = raw["scenario_outcomes"][0]
    assert outcome_raw["total_duration_seconds"] == 1.25
    assert outcome_raw["total_agent_passes"] == 4
    assert outcome_raw["total_tool_call_count"] == 2

    read_back = read_run_record(path)
    assert read_back.model_ids == {"fast": "fast-id", "deep": "deep-id"}
    assert read_back.scenario_outcomes[0].total_duration_seconds == 1.25


# ---------------------------------------------------------------------------------------------
# TC-007 (FR-005) — a pre-feature record (no timing fields at all) loads; timing reads as absent,
# not as zero.
# ---------------------------------------------------------------------------------------------


def test_pre_feature_record_with_no_timing_fields_loads_with_timing_absent(tmp_path: Path) -> None:
    """Construct a record JSON exactly as #54 would have written it — no ``total_duration_seconds``
    / ``total_agent_passes`` / ``total_tool_call_count`` / ``model_ids`` keys anywhere — and assert
    it loads without error and every new field reads as ``None``, never ``0.0``/``0``.
    """
    pre_feature_json = {
        "run_id": "old-run",
        "started_at": "2026-08-01T00:00:00+00:00",
        "repetitions": 2,
        "scenario_names": ["happy_booking"],
        "scenario_outcomes": [
            {
                "scenario_name": "happy_booking",
                "passed": True,
                "passing_count": 2,
                "repetitions": 2,
                "subjective_failed": False,
                # no timing keys at all — the pre-#71 shape.
            }
        ],
        "passed": True,
        "git_commit": "oldcommit",
        "traced": False,
        "tags": ["eval-harness"],
        # no "model_ids" key at all — the pre-#71 shape.
    }
    path = tmp_path / "old-run.json"
    path.write_text(json.dumps(pre_feature_json), encoding="utf-8")

    read_back = read_run_record(path)

    assert read_back.run_id == "old-run"
    assert read_back.model_ids is None, "pre-feature record has no model_ids -> must read as None"

    outcome = read_back.scenario_outcomes[0]
    assert outcome.total_duration_seconds is None, "absent timing must read as None, not 0.0"
    assert outcome.total_agent_passes is None, "absent pass count must read as None, not 0"
    assert outcome.total_tool_call_count is None, "absent tool-call count must read as None, not 0"

    # Sanity: everything else the old record DID carry is still read correctly.
    assert outcome.scenario_name == "happy_booking"
    assert outcome.passed is True
    assert outcome.passing_count == 2
    assert outcome.repetitions == 2


def test_a_naive_splat_would_have_raised_on_a_record_missing_a_required_field(
    tmp_path: Path,
) -> None:
    """Demonstrates the exact asymmetry the issue calls out: ``ScenarioOutcome(**o)`` (the OLD
    ``read_run_record`` reading style) raises ``TypeError`` on a dict missing a required (no-default)
    field like ``repetitions`` — proving why the fix (``_read_scenario_outcome``'s field-by-field
    ``.get`` reading, exercised via ``read_run_record`` in the test above) is load-bearing and not
    incidental. A record missing ``repetitions`` is unrealistic in practice (it predates even #54),
    but it is the smallest concrete case that makes the splat's fragility fail loudly rather than
    silently, and is exactly the failure mode #71's own required-field addition would have hit had
    the reader not been fixed.
    """
    import pytest

    raw_outcome = {
        "scenario_name": "happy_booking",
        "passed": True,
        "passing_count": 2,
        # "repetitions" deliberately omitted — a required field with no dataclass default.
    }
    with pytest.raises(TypeError):
        ScenarioOutcome(**raw_outcome)

    # The actual fix does not hit this at all: read_run_record on a record missing the SAME field
    # degrades to whatever `.get` would return -- but since `repetitions` has no `.get` default in
    # `_read_scenario_outcome` either (it's a genuinely required piece of `m/k` data), the honest
    # contract is a KeyError from raw["repetitions"], not a silent wrong value. What #71 fixes is
    # specifically the NEW optional fields (timing, model_ids), which DO get `.get` defaults.
    full_record_missing_repetitions = {
        "run_id": "r",
        "started_at": "2026-08-01T00:00:00+00:00",
        "repetitions": 1,
        "scenario_names": ["happy_booking"],
        "scenario_outcomes": [raw_outcome],
        "passed": True,
    }
    path = tmp_path / "missing-field.json"
    path.write_text(json.dumps(full_record_missing_repetitions), encoding="utf-8")
    with pytest.raises(KeyError):
        read_run_record(path)
