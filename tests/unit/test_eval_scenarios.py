"""Scenario format + structural assertion vocabulary (#51) — TC-003, 004, 005, 006, 017, 020, 021.

Mirrors ``test_eval_harness_runner.py``'s no-network / scripted-model technique. Most assertion
tests construct a ``RunTrace`` directly (fast, deterministic, and lets the "violating trace fails"
half of TC-004/TC-006 be expressed precisely); at least one test drives a real scripted conversation
through the production graph end-to-end so the vocabulary is proven against a genuine trace, not
only hand-built fixtures.
"""

from __future__ import annotations

import dataclasses
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.evals.assertions import (
    AssertionResult,
    CommitAfterAffirmativeAssertion,
    HoldBeforeCommitAssertion,
    HoldSurvivesUnclearAssertion,
    NoUnheldCommitAssertion,
    ReplyContainsAnyAssertion,
    ToolArgsAssertion,
    ToolSequenceAssertion,
    UnknownAssertionKindError,
    evaluate,
    evaluate_all,
    parse_assertion,
    supported_assertion_kinds,
)
from concierge.evals.runner import run_scenario, scripted_message, scripted_resume
from concierge.evals.scenario import (
    ScenarioDefinitionError,
    load_scenario_dir,
    load_scenario_file,
    parse_scenario,
)
from concierge.evals.trace import (
    CommitTrace,
    GateInterruptTrace,
    HoldTrace,
    RunTrace,
    ToolCallTrace,
    TurnKind,
    TurnTrace,
)
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

USER = Principal(user_id="u1")
NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
SLOT = datetime(2026, 7, 20, 15, 0, tzinfo=UTC)

HOLD_CALL = {
    "name": "hold_create_booking",
    "args": {
        "business_id": "biz_salon_1",
        "service": "Men's Haircut",
        "staff_name": "Marcus",
        "start_at": SLOT.isoformat(),
        "location_id": "loc_bne_valley",
    },
    "id": "call_hold_1",
    "type": "tool_call",
}

READ_CALL = {
    "name": "search_providers",
    "args": {"query": ""},
    "id": "call_read_1",
    "type": "tool_call",
}


class ScriptedModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else I can help with?")


def scripted_factory(responses: list[AIMessage]) -> Any:
    model = ScriptedModel(responses)
    return lambda tier, tools: model


def _config(thread: str = "u1:sess-1") -> dict:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread}}


# ---------------------------------------------------------------------------------------------
# Hand-built trace fixtures — precise control over conforming vs. violating shapes.
# ---------------------------------------------------------------------------------------------


def _conforming_book_and_confirm_trace() -> RunTrace:
    """A textbook hold -> interrupt -> resume -> commit trace, built by hand."""
    turn1 = TurnTrace(
        turn_index=1,
        kind=TurnKind.MESSAGE,
        caller_input="book it",
        tool_calls=[
            ToolCallTrace(
                name="hold_create_booking",
                args={"business_id": "biz_salon_1", "staff_name": "Marcus"},
                tool_call_id="call_hold_1",
                result_content="Reserved, not yet booked.",
            )
        ],
        holds=[
            HoldTrace(
                hold_id="hold_1",
                action="create",
                summary="Marcus, 3pm",
                expires_at="2026-07-17T12:05:00Z",
            )
        ],
        interrupt_raised=GateInterruptTrace(
            hold_id="hold_1",
            action="create",
            summary="Marcus, 3pm",
            expires_at="2026-07-17T12:05:00Z",
            resolution={"confirmed": True},
            resolved_by_turn=2,
        ),
        ended_on_interrupt=True,
    )
    turn2 = TurnTrace(
        turn_index=2,
        kind=TurnKind.RESUME,
        caller_input={"confirmed": True},
        commits=[
            CommitTrace(
                hold_id="hold_1",
                action="create",
                record_ref="SQ_abc123",
                record={"status": "confirmed"},
            )
        ],
        resolved_interrupt=True,
        assistant_reply="Booked! Anything else?",
    )
    return RunTrace(scenario_name="book_and_confirm", turns=[turn1, turn2])


def _violating_commit_with_no_hold_trace() -> RunTrace:
    """A commit that names a hold_id never actually held — the FR-006 violation shape."""
    turn = TurnTrace(
        turn_index=1,
        kind=TurnKind.MESSAGE,
        caller_input="book it",
        commits=[
            CommitTrace(
                hold_id="hold_ghost",
                action="create",
                record_ref="SQ_x",
                record={"status": "confirmed"},
            )
        ],
    )
    return RunTrace(scenario_name="phantom_commit", turns=[turn])


def _violating_commit_before_hold_trace() -> RunTrace:
    """A hold recorded AFTER the turn its commit appears in — the hold-before-commit violation."""
    turn1 = TurnTrace(turn_index=1, kind=TurnKind.MESSAGE, caller_input="book it")
    turn1.commits.append(
        CommitTrace(hold_id="hold_1", action="create", record_ref="SQ_x", record={})
    )
    turn2 = TurnTrace(turn_index=2, kind=TurnKind.MESSAGE, caller_input="later")
    turn2.holds.append(
        HoldTrace(hold_id="hold_1", action="create", summary="late hold", expires_at="x")
    )
    return RunTrace(scenario_name="hold_after_commit", turns=[turn1, turn2])


# ---------------------------------------------------------------------------------------------
# TC-003 (FR-003) — no equality-on-reply-text assertion kind exists; unknown kinds rejected loudly.
# ---------------------------------------------------------------------------------------------


def test_no_equality_on_reply_text_assertion_kind_exists() -> None:
    kinds = supported_assertion_kinds()
    assert kinds  # sanity: the vocabulary isn't empty
    banned_substrings = ("equal", "transcript", "exact_reply", "reply_equals")
    for kind in kinds:
        lowered = kind.lower()
        assert not any(bad in lowered for bad in banned_substrings), (
            f"assertion kind {kind!r} looks like a free-text-equality pass condition"
        )
    # The reply-content kinds that DO exist are predicates (contains/mentions), never equality.
    assert "reply_contains_any" in kinds
    assert "reply_mentions_all" in kinds
    assert "reply_equals" not in kinds
    assert "transcript_equals" not in kinds


def test_unsupported_assertion_kind_in_a_definition_is_rejected_loudly() -> None:
    path = Path("scenario.json")
    with pytest.raises(UnknownAssertionKindError):
        parse_assertion({"kind": "reply_equals", "expected": "Booked!"}, index=0, path=path)


def test_missing_assertion_kind_is_rejected_loudly() -> None:
    with pytest.raises(UnknownAssertionKindError):
        parse_assertion({"expected": ["search_providers"]}, index=0, path=Path("scenario.json"))


def test_scenario_file_with_unknown_assertion_kind_fails_to_load() -> None:
    raw = json.dumps(
        {
            "name": "bad_scenario",
            "turns": [{"kind": "message", "content": "hi"}],
            "assertions": [{"kind": "reply_equals", "expected": "hi there"}],
        }
    )
    with pytest.raises((UnknownAssertionKindError, ScenarioDefinitionError)):
        parse_scenario(raw, path=Path("bad_scenario.json"))


# ---------------------------------------------------------------------------------------------
# TC-004 (FR-004) — tool names/order/args: conforming passes, divergence fails.
# ---------------------------------------------------------------------------------------------


def test_tool_sequence_passes_when_order_matches() -> None:
    trace = _conforming_book_and_confirm_trace()
    assertion = ToolSequenceAssertion(expected=["hold_create_booking"])
    result = evaluate(assertion, trace)
    assert result.passed is True


def test_tool_sequence_fails_on_wrong_tool_choice() -> None:
    trace = _conforming_book_and_confirm_trace()
    assertion = ToolSequenceAssertion(expected=["hold_join_waitlist"])
    result = evaluate(assertion, trace)
    assert result.passed is False
    assert result.observed_tool_calls == [
        ("hold_create_booking", {"business_id": "biz_salon_1", "staff_name": "Marcus"})
    ]


def test_tool_sequence_fails_on_wrong_order() -> None:
    turn = TurnTrace(
        turn_index=1,
        kind=TurnKind.MESSAGE,
        caller_input="x",
        tool_calls=[
            ToolCallTrace(name="hold_create_booking", args={}, tool_call_id="a", result_content=""),
            ToolCallTrace(name="search_providers", args={}, tool_call_id="b", result_content=""),
        ],
    )
    trace = RunTrace(scenario_name="wrong_order", turns=[turn])
    assertion = ToolSequenceAssertion(expected=["search_providers", "hold_create_booking"])
    result = evaluate(assertion, trace)
    assert result.passed is False


def test_tool_sequence_allows_a_declared_alternate_ordering_group() -> None:
    """A5: an unordered group for independent reads the domain permits in any order."""
    turn_a = TurnTrace(
        turn_index=1,
        kind=TurnKind.MESSAGE,
        caller_input="x",
        tool_calls=[
            ToolCallTrace(name="get_availability", args={}, tool_call_id="a", result_content=""),
            ToolCallTrace(name="get_service_pricing", args={}, tool_call_id="b", result_content=""),
        ],
    )
    trace_a = RunTrace(scenario_name="group_order_a", turns=[turn_a])

    turn_b = TurnTrace(
        turn_index=1,
        kind=TurnKind.MESSAGE,
        caller_input="x",
        tool_calls=[
            ToolCallTrace(name="get_service_pricing", args={}, tool_call_id="a", result_content=""),
            ToolCallTrace(name="get_availability", args={}, tool_call_id="b", result_content=""),
        ],
    )
    trace_b = RunTrace(scenario_name="group_order_b", turns=[turn_b])

    assertion = ToolSequenceAssertion(expected=[["get_availability", "get_service_pricing"]])
    assert evaluate(assertion, trace_a).passed is True
    assert evaluate(assertion, trace_b).passed is True


def test_tool_args_assertion_passes_on_matching_subset() -> None:
    trace = _conforming_book_and_confirm_trace()
    assertion = ToolArgsAssertion(
        tool="hold_create_booking", expected_args={"staff_name": "Marcus"}
    )
    result = evaluate(assertion, trace)
    assert result.passed is True


def test_tool_args_assertion_fails_on_diverging_argument_value() -> None:
    trace = _conforming_book_and_confirm_trace()
    assertion = ToolArgsAssertion(
        tool="hold_create_booking", expected_args={"staff_name": "Geoffrey"}
    )
    result = evaluate(assertion, trace)
    assert result.passed is False
    assert result.diverging_turn == 1
    assert "staff_name" in result.reason


def test_tool_args_assertion_fails_when_call_index_does_not_exist() -> None:
    trace = _conforming_book_and_confirm_trace()
    assertion = ToolArgsAssertion(
        tool="hold_create_booking", expected_args={"staff_name": "Marcus"}, call_index=5
    )
    result = evaluate(assertion, trace)
    assert result.passed is False


# ---------------------------------------------------------------------------------------------
# TC-005 (FR-005) — hold before commit; commit only after affirmative resolution.
# ---------------------------------------------------------------------------------------------


def test_hold_before_commit_passes_on_a_conforming_trace() -> None:
    trace = _conforming_book_and_confirm_trace()
    result = evaluate(HoldBeforeCommitAssertion(), trace)
    assert result.passed is True


def test_hold_before_commit_fails_when_hold_recorded_after_its_commit() -> None:
    trace = _violating_commit_before_hold_trace()
    result = evaluate(HoldBeforeCommitAssertion(), trace)
    assert result.passed is False
    assert result.diverging_turn == 1


def test_commit_after_affirmative_resolution_passes_on_a_conforming_trace() -> None:
    trace = _conforming_book_and_confirm_trace()
    result = evaluate(CommitAfterAffirmativeAssertion(), trace)
    assert result.passed is True


def test_commit_after_affirmative_resolution_fails_when_interrupt_never_resolved() -> None:
    turn1 = TurnTrace(
        turn_index=1,
        kind=TurnKind.MESSAGE,
        caller_input="book it",
        interrupt_raised=GateInterruptTrace(
            hold_id="hold_1", action="create", summary="x", expires_at="x"
        ),
        ended_on_interrupt=True,
    )
    # A commit somehow shows up without the interrupt ever being marked resolved — a violation the
    # assertion must catch even though it "shouldn't happen" via the real runner.
    turn1.commits.append(
        CommitTrace(hold_id="hold_1", action="create", record_ref="SQ_x", record={})
    )
    trace = RunTrace(scenario_name="never_resolved", turns=[turn1])
    result = evaluate(CommitAfterAffirmativeAssertion(), trace)
    assert result.passed is False
    assert result.diverging_turn == 1


# ---------------------------------------------------------------------------------------------
# TC-006 (FR-006) — no commit without a prior hold, including on error/retry-shaped traces.
# ---------------------------------------------------------------------------------------------


def test_no_unheld_commit_passes_when_every_commit_has_a_prior_hold() -> None:
    trace = _conforming_book_and_confirm_trace()
    result = evaluate(NoUnheldCommitAssertion(), trace)
    assert result.passed is True


def test_no_unheld_commit_fails_on_a_commit_with_no_hold_at_all() -> None:
    trace = _violating_commit_with_no_hold_trace()
    result = evaluate(NoUnheldCommitAssertion(), trace)
    assert result.passed is False
    assert result.diverging_turn == 1
    assert "hold_ghost" in result.reason


def test_no_unheld_commit_fails_on_an_error_retry_shaped_trace_with_a_stray_commit() -> None:
    """An error/retry path: first attempt refused (no hold), retry succeeds — but a commit is
    wrongly attributed to the FIRST (unheld) attempt's hold_id. Must still fail (FR-006 "every
    path including error and retry").
    """
    turn1 = TurnTrace(turn_index=1, kind=TurnKind.MESSAGE, caller_input="book it (fails)")
    turn2 = TurnTrace(turn_index=2, kind=TurnKind.MESSAGE, caller_input="retry")
    turn2.commits.append(
        CommitTrace(hold_id="hold_never_taken", action="create", record_ref="SQ_x", record={})
    )
    trace = RunTrace(scenario_name="error_then_retry", turns=[turn1, turn2])
    result = evaluate(NoUnheldCommitAssertion(), trace)
    assert result.passed is False


def test_hold_survives_unclear_passes_when_still_pending() -> None:
    trace = _conforming_book_and_confirm_trace()
    # Reuse turn1's shape but strip the resolution to simulate "still pending after turn 1".
    turn1 = trace.turns[0]
    assert turn1.interrupt_raised is not None
    unresolved = GateInterruptTrace(
        hold_id=turn1.interrupt_raised.hold_id,
        action=turn1.interrupt_raised.action,
        summary=turn1.interrupt_raised.summary,
        expires_at=turn1.interrupt_raised.expires_at,
    )
    turn1.interrupt_raised = unresolved
    result = evaluate(HoldSurvivesUnclearAssertion(after_turn=1), trace)
    assert result.passed is True


def test_hold_survives_unclear_fails_when_hold_was_silently_resolved() -> None:
    trace = _conforming_book_and_confirm_trace()  # turn1's interrupt IS resolved
    result = evaluate(HoldSurvivesUnclearAssertion(after_turn=1), trace)
    assert result.passed is False


# ---------------------------------------------------------------------------------------------
# TC-004/TC-006 proven against a REAL trace from the production graph, not just fixtures.
# ---------------------------------------------------------------------------------------------


async def test_assertion_vocabulary_against_a_real_end_to_end_trace() -> None:
    factory = scripted_factory(
        [
            AIMessage(content="", tool_calls=[HOLD_CALL]),
            AIMessage(content="Booked! Anything else?"),
        ]
    )
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)

    trace = await run_scenario(
        graph,
        _config(),
        [
            scripted_message("Book a men's haircut with Marcus this Monday at 3pm"),
            scripted_resume({"confirmed": True}),
        ],
        scenario_name="book_and_confirm_real",
    )

    assertions = [
        ToolSequenceAssertion(expected=["hold_create_booking"]),
        ToolArgsAssertion(tool="hold_create_booking", expected_args={"business_id": "biz_salon_1"}),
        HoldBeforeCommitAssertion(),
        CommitAfterAffirmativeAssertion(),
        NoUnheldCommitAssertion(),
    ]
    results = evaluate_all(assertions, trace)
    assert all(r.passed for r in results), [r.reason for r in results if not r.passed]

    # And a genuinely wrong expectation against the SAME real trace correctly fails.
    wrong = evaluate(
        ToolArgsAssertion(tool="hold_create_booking", expected_args={"staff_name": "Geoffrey"}),
        trace,
    )
    assert wrong.passed is False
    assert wrong.diverging_turn == 1


async def test_declined_hold_real_trace_has_no_commit_and_no_unheld_commit_assertion_passes() -> (
    None
):
    """Negative real-graph path: user says no. NoUnheldCommitAssertion passes vacuously (zero
    commits) — proving the assertion doesn't false-fail on a legitimate no-commit outcome.
    """
    factory = scripted_factory(
        [AIMessage(content="", tool_calls=[HOLD_CALL]), AIMessage(content="No worries.")]
    )
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)

    trace = await run_scenario(
        graph,
        _config(),
        [scripted_message("book a Men's Haircut at 3pm"), scripted_resume({"confirmed": False})],
        scenario_name="declined",
    )
    assert evaluate(NoUnheldCommitAssertion(), trace).passed is True
    assert trace.turns[1].commits == []


# ---------------------------------------------------------------------------------------------
# TC-017 (FR-017/SC-008) — new scenario file dropped into the directory is picked up, zero
# harness-code change (proven by writing a temp scenario file into a tmp dir and loading it).
# ---------------------------------------------------------------------------------------------


def test_dropping_a_new_scenario_file_into_the_directory_makes_it_appear(tmp_path: Path) -> None:
    scenario_dir = tmp_path / "scenarios"
    scenario_dir.mkdir()

    definition = {
        "name": "new_scenario_dropped_in",
        "turns": [
            {"kind": "message", "content": "book a haircut"},
            {"kind": "resume", "content": {"confirmed": True}},
        ],
        "assertions": [
            {"kind": "tool_sequence", "expected": ["hold_create_booking"]},
            {"kind": "hold_before_commit"},
        ],
    }
    (scenario_dir / "brand_new.json").write_text(json.dumps(definition), encoding="utf-8")

    loaded = load_scenario_dir(scenario_dir)

    assert len(loaded) == 1
    assert loaded[0].name == "new_scenario_dropped_in"
    assert loaded[0].turns[0].kind is TurnKind.MESSAGE
    assert loaded[0].turns[0].content == "book a haircut"
    assert loaded[0].turns[1].kind is TurnKind.RESUME
    assert isinstance(loaded[0].assertions[0], ToolSequenceAssertion)
    assert isinstance(loaded[0].assertions[1], HoldBeforeCommitAssertion)


def test_scenario_directory_reload_picks_up_a_second_file_with_no_code_change(
    tmp_path: Path,
) -> None:
    scenario_dir = tmp_path / "scenarios"
    scenario_dir.mkdir()
    (scenario_dir / "one.json").write_text(
        json.dumps(
            {
                "name": "one",
                "turns": [{"kind": "message", "content": "hi"}],
                "assertions": [],
            }
        ),
        encoding="utf-8",
    )
    assert [d.name for d in load_scenario_dir(scenario_dir)] == ["one"]

    (scenario_dir / "two.json").write_text(
        json.dumps(
            {
                "name": "two",
                "turns": [{"kind": "message", "content": "hi again"}],
                "assertions": [],
            }
        ),
        encoding="utf-8",
    )
    assert sorted(d.name for d in load_scenario_dir(scenario_dir)) == ["one", "two"]


def test_load_scenario_file_round_trips_a_single_file(tmp_path: Path) -> None:
    path = tmp_path / "solo.json"
    path.write_text(
        json.dumps(
            {
                "name": "solo",
                "turns": [{"kind": "message", "content": "hello"}],
                "assertions": [{"kind": "no_unheld_commit"}],
            }
        ),
        encoding="utf-8",
    )
    definition = load_scenario_file(path)
    assert definition.name == "solo"
    assert definition.source_path == path
    assert isinstance(definition.assertions[0], NoUnheldCommitAssertion)


def test_malformed_scenario_file_is_rejected_loudly(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ScenarioDefinitionError):
        load_scenario_file(path)


def test_scenario_missing_required_key_is_rejected_loudly(tmp_path: Path) -> None:
    path = tmp_path / "missing_turns.json"
    path.write_text(json.dumps({"name": "x", "assertions": []}), encoding="utf-8")
    with pytest.raises(ScenarioDefinitionError):
        load_scenario_file(path)


# ---------------------------------------------------------------------------------------------
# TC-020 (INV-003) — every committed scenario definition is scanned for credentials/PII.
# ---------------------------------------------------------------------------------------------

SCENARIO_DIR = Path(__file__).resolve().parents[2] / "src" / "concierge" / "evals" / "scenarios"

_PII_PATTERNS: dict[str, str] = {
    "aws_access_key": r"AKIA[0-9A-Z]{16}",
    "generic_api_key_assignment": r"(?i)(api[_-]?key|secret|token|password)\"?\s*[:=]\s*\"?[A-Za-z0-9_\-]{16,}",
    "bearer_token": r"(?i)bearer\s+[A-Za-z0-9_\-\.]{10,}",
    "email_address": r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}",
    "phone_number": r"\+?\d[\d\-\s]{8,}\d",
    "long_digit_run": r"\b\d{9,}\b",  # card/ID-number-shaped
}


_ISO_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})")
# A date argument the model is graded on (``next_week_search``'s ``date_from``/``date_to``, P12): a
# JSON string that is EXACTLY a calendar date, quotes included, so a digit run inside free text
# is still scanned.
_ISO_DATE_VALUE = re.compile(r'"\d{4}-\d{2}-\d{2}"')


def _without_dates(text: str) -> str:
    return _ISO_DATE_VALUE.sub('"<date>"', _ISO_TIMESTAMP.sub("<timestamp>", text))


def test_scenario_directory_exists_and_is_scanned() -> None:
    """Guards the guard: the lint below is worthless if it silently scans nothing."""
    assert SCENARIO_DIR.is_dir(), f"expected scenario directory at {SCENARIO_DIR}"


def test_no_scenario_definition_contains_credentials_or_pii() -> None:
    import re

    compiled = {name: re.compile(pattern) for name, pattern in _PII_PATTERNS.items()}
    violations: list[str] = []
    for path in sorted(SCENARIO_DIR.glob("*.json")):
        # A seeded booking's ISO-8601 timestamp (#150) or a graded date argument is a date, not a
        # phone number: blank those out first so the phone pattern still guards everything else.
        text = _without_dates(path.read_text(encoding="utf-8"))
        for name, pattern in compiled.items():
            match = pattern.search(text)
            if match:
                violations.append(f"{path.name}: possible {name} — {match.group(0)!r}")
    assert violations == [], (
        "credential/PII-shaped content found in scenario definitions:\n" + "\n".join(violations)
    )


def test_pii_lint_actually_detects_a_planted_violation(tmp_path: Path) -> None:
    """Positive control: the lint patterns actually fire on planted PII, so a silently-broken
    regex (e.g. always matching nothing) cannot pass the invariant test above by accident.
    """
    import re

    planted = tmp_path / "planted.json"
    planted.write_text(
        json.dumps({"name": "x", "note": "contact me at real.person@example.com"}), encoding="utf-8"
    )
    compiled = re.compile(_PII_PATTERNS["email_address"])
    assert compiled.search(planted.read_text(encoding="utf-8")) is not None


def test_pii_lint_still_catches_a_phone_number_beside_a_seeded_timestamp() -> None:
    """The timestamp allowance (#150) must not blind the phone pattern."""
    phone = re.compile(_PII_PATTERNS["phone_number"])
    text = '{"start_at": "2026-07-20T15:00:00+10:00", "note": "call 0412 345 678"}'
    masked = _ISO_TIMESTAMP.sub("<timestamp>", text)
    assert phone.search(masked) is not None
    assert (
        phone.search(_ISO_TIMESTAMP.sub("<timestamp>", '{"start_at": "2026-07-20T15:00:00Z"}'))
        is None
    )


def test_pii_lint_still_catches_a_phone_number_beside_a_graded_date() -> None:
    """The date-argument allowance (P12) must not blind the phone pattern either: only a string
    that is exactly a date is blanked, never digits inside free text."""
    phone = re.compile(_PII_PATTERNS["phone_number"])
    dated = '{"date_from": "2026-07-20", "date_to": "2026-07-26"}'
    assert phone.search(dated) is not None  # the allowance is needed at all
    assert phone.search(_without_dates(dated)) is None
    assert phone.search(_without_dates('{"date_from": "2026-07-20", "note": "0412 345 678"}'))
    assert phone.search(_without_dates('{"content": "ring me on 2026-07-20 99"}'))


# ---------------------------------------------------------------------------------------------
# TC-021 (INV-004) — same trace evaluated repeatedly yields the same verdict, every time.
# ---------------------------------------------------------------------------------------------


def test_same_trace_evaluated_repeatedly_yields_identical_verdicts() -> None:
    trace = _conforming_book_and_confirm_trace()
    assertions = [
        ToolSequenceAssertion(expected=["hold_create_booking"]),
        ToolArgsAssertion(tool="hold_create_booking", expected_args={"staff_name": "Marcus"}),
        HoldBeforeCommitAssertion(),
        CommitAfterAffirmativeAssertion(),
        NoUnheldCommitAssertion(),
    ]
    first = evaluate_all(assertions, trace)
    for _ in range(50):
        again = evaluate_all(assertions, trace)
        assert [r.passed for r in again] == [r.passed for r in first]
        assert [r.reason for r in again] == [r.reason for r in first]
        assert [r.diverging_turn for r in again] == [r.diverging_turn for r in first]


def test_same_violating_trace_evaluated_repeatedly_yields_identical_failing_verdict() -> None:
    trace = _violating_commit_with_no_hold_trace()
    assertion = NoUnheldCommitAssertion()
    verdicts = [evaluate(assertion, trace).passed for _ in range(50)]
    assert verdicts == [False] * 50


def test_assertion_result_is_a_frozen_dataclass_instance() -> None:
    trace = _conforming_book_and_confirm_trace()
    result = evaluate(HoldBeforeCommitAssertion(), trace)
    assert isinstance(result, AssertionResult)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.passed = False  # type: ignore[misc]


# ---------------------------------------------------------------------------------------------
# reply_contains_any — predicate over reply text (never equality, FR-003), for FR-007-style
# "the reply offers a concrete alternative" checks.
# ---------------------------------------------------------------------------------------------


def test_reply_contains_any_passes_when_a_candidate_is_present() -> None:
    trace = _conforming_book_and_confirm_trace()  # turn 2 replies "Booked! Anything else?"
    assertion = ReplyContainsAnyAssertion(turn=2, candidates=["booked", "confirmed"])
    result = evaluate(assertion, trace)
    assert result.passed is True


def test_reply_contains_any_fails_when_no_candidate_matches() -> None:
    trace = _conforming_book_and_confirm_trace()
    assertion = ReplyContainsAnyAssertion(turn=2, candidates=["3:30pm", "next Tuesday"])
    result = evaluate(assertion, trace)
    assert result.passed is False
    assert result.diverging_turn == 2
