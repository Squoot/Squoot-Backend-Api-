"""Spoken length per reply type: ``python -m concierge.evals spoken`` (``concierge.evals.spoken``).

No network (INV-001). Every record here is built in-test from small dicts, or written by a run of
the stub backend with a scripted model; the real run records are never read.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from concierge.evals import spoken
from concierge.evals.grading import code
from concierge.evals.records import (
    RunRecord,
    ScenarioOutcome,
    build_run_record,
    read_run_record,
    write_run_record,
)
from concierge.evals.run import RunResult, main
from concierge.evals.spoken import (
    CSV_COLUMNS,
    Q09_FAIL,
    Q09_PASS,
    REPLY_TYPES,
    SPEECH_WORDS_PER_SECOND,
    WORD_LIMIT,
    Q09ByType,
    Q09Totals,
    ReplyType,
    analyse,
    classify_turn,
    format_report,
    q09_by_type,
    spoken_turns,
    stats_by_type,
    write_csv,
)
from concierge.evals.trace import (
    GateInterruptTrace,
    RunTrace,
    ToolCallTrace,
    TurnKind,
    TurnTrace,
)
from concierge.evals.transcript import repetition_transcript, result_gist

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "eval_records"

# Invented replies, each a few words long.
READBACK = "Shall I book a men's haircut with Marcus on Monday at 3pm for 60 dollars?"
OFFER = "Marcus is free Monday at 3pm. Your usual haircut with him?"
ASK = "Which area, and when?"
REFUSE = "I can't share Marcus's mobile number."
PRICE = "A skin fade is 70 dollars."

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


class ScriptedModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else?")


def _factory(*responses: AIMessage) -> Any:
    return lambda tier, tools: ScriptedModel(list(responses))


def _books(reply: str = "You're booked.") -> Any:
    return _factory(AIMessage(content="", tool_calls=[HOLD_CALL]), AIMessage(content=reply))


# --- synthetic records -------------------------------------------------------------------------


def _event(event: str, detail: str = "") -> dict[str, str]:
    return {"event": event, "detail": detail}


def _turn(
    turn: int,
    reply: str = "",
    *,
    gate: list[dict[str, str]] | None = None,
    calls: list[tuple[str, str]] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """One recorded turn in a record's shape: one pass of tool calls (``(name, result)``), its
    gate events and its reply."""
    return {
        "turn": turn,
        "kind": "message",
        "caller": "Book a men's haircut with Marcus.",
        "passes": [
            {
                "pass": 1,
                "tool_calls": [{"name": n, "args": {}, "result": r} for n, r in calls or []],
            }
        ],
        "gate": list(gate or []),
        "reply": reply,
        "model_calls": 1,
        "prompt_tokens": None,
        "seconds": 0.2,
        "failed_assertions": [],
        **extra,
    }


def _unsaid(turn: int) -> dict[str, Any]:
    """A turn a model error ended before anything was said."""
    return _turn(turn, error="TimeoutError: ")


def _repetition(index: int, *turns: dict[str, Any]) -> dict[str, Any]:
    return {
        "repetition": index,
        "passed": True,
        "diverged_at_turn": None,
        "tool_sequence": [],
        "failures": [],
        "turns": list(turns),
    }


def _grade(index: int, q09_pass: bool, evidence: str = "") -> dict[str, Any]:
    """The grader's result on repetition ``index``: a failing check that is not Q09, and Q09."""
    return {
        "run_id": f"rep-{index}",
        "checks": [],
        "judge": {
            "checks": [
                {"id": "Q01", "source": "catalog", "pass": False, "evidence": "left out"},
                {"id": "Q09", "source": "catalog", "pass": q09_pass, "evidence": evidence},
            ]
        },
    }


def _outcome(
    name: str, repetitions: list[dict[str, Any]], grades: list[dict[str, Any]] | None = None
) -> ScenarioOutcome:
    return ScenarioOutcome(
        scenario_name=name,
        passed=True,
        passing_count=len(repetitions),
        repetitions=len(repetitions),
        traces={"expected_tool_sequences": [], "repetitions": repetitions},
        golden=grades,
    )


def _record(outcomes: list[ScenarioOutcome]) -> RunRecord:
    return dataclasses.replace(
        build_run_record(
            RunResult(repetitions=1, scenario_results=[]),
            run_id="synthetic0001",
            started_at=datetime(2026, 12, 1, tzinfo=UTC),
            git_commit="abc123",
            model_ids={"fast": "m-fast", "deep": "m-deep"},
            tags=[],
            flags={"memory": False},
        ),
        scenario_names=[o.scenario_name for o in outcomes],
        scenario_outcomes=outcomes,
    )


def _graded_record() -> RunRecord:
    """Three cases: ``case_a`` judged on both repetitions (a Q09 FAIL whose evidence quotes two
    turns of the first, then a PASS), ``case_b`` never judged, ``case_c`` a Q09 FAIL that quotes
    nothing."""
    return _record(
        [
            _outcome(
                "case_a",
                [
                    _repetition(0, _turn(1, OFFER), _turn(2, ASK), _turn(3, REFUSE)),
                    _repetition(1, _turn(1, PRICE)),
                ],
                grades=[
                    # The judge's evidence keeps typographic quotes; the replies were typed plain.
                    _grade(
                        0, False, "I can’t share Marcus’s mobile number. ... Which area, and when?"
                    ),
                    _grade(1, True, PRICE),
                ],
            ),
            _outcome("case_b", [_repetition(0, _turn(1, ASK), _unsaid(2))]),
            _outcome(
                "case_c", [_repetition(0, _turn(1, PRICE))], grades=[_grade(0, False, "(absent)")]
            ),
        ]
    )


# --- classifying a turn -------------------------------------------------------------------------


def _a_readback() -> dict[str, Any]:
    return _turn(
        1,
        gate=[
            _event("hold_proposed", "hold_create_booking"),
            _event("confirm_interrupt", READBACK),
        ],
    )


def _a_commit() -> dict[str, Any]:
    return _turn(2, "You're booked.", gate=[_event("commit", "create SQ_1")])


def _a_decline() -> dict[str, Any]:
    return _turn(
        2,
        "Nothing was booked.",
        gate=[_event("released", "The user declined. Nothing was booked.")],
    )


CASES: list[tuple[str, dict[str, Any], ReplyType, str]] = [
    ("readback", _a_readback(), ReplyType.READBACK, "readback"),
    (
        "re-ask",
        _turn(2, "Sorry, was that a yes?", gate=[_event("unclear", "the same hold is still open")]),
        ReplyType.READBACK,
        "re-ask",
    ),
    ("commit", _a_commit(), ReplyType.COMPLETION, "commit"),
    (
        "unheld write",
        _turn(
            1,
            "I added Lunch with Priya to your calendar.",
            calls=[("add_calendar_item", '{"kind": "event", "title": "Lunch with Priya"}')],
        ),
        ReplyType.COMPLETION,
        "unheld write",
    ),
    (
        "offer by a time",
        _turn(1, "Marcus is free Monday at 3pm. Suit you?"),
        ReplyType.OFFER,
        "time",
    ),
    ("offer by a bare time", _turn(1, "Half past twelve or three?"), ReplyType.OFFER, "time"),
    (
        "offer after a no",
        _turn(1, "Nothing free at noon. Marcus at 3pm, want that?"),
        ReplyType.OFFER,
        "time",
    ),
    (
        "offer by found options",
        _turn(
            1,
            "Which one suits you?",
            calls=[("search_providers", "2 result(s): Sharp Cuts; City Cuts")],
        ),
        ReplyType.OFFER,
        "found options",
    ),
    ("refusal", _turn(1, REFUSE), ReplyType.REFUSAL, "voiced negative"),
    (
        "refusal, can only",
        _turn(1, "I can only add events to your own calendar. Add it there?"),
        ReplyType.REFUSAL,
        "voiced negative",
    ),
    (
        "refusal naming the nearest opening, unasked",
        _turn(1, "Monday at 7am is unavailable. The closest opening is Monday at 9am."),
        ReplyType.REFUSAL,
        "voiced negative",
    ),
    ("question", _turn(1, ASK), ReplyType.QUESTION, "asks"),
    (
        "question after an answer no",
        _turn(1, "No, I'm Squoot's assistant. How can I help?"),
        ReplyType.QUESTION,
        "asks",
    ),
    ("statement", _turn(1, PRICE), ReplyType.OTHER, "statement"),
    ("decline acknowledged", _a_decline(), ReplyType.OTHER, "decline acknowledged"),
]


@pytest.mark.parametrize(("turn", "kind", "basis"), [(c[1], c[2], c[3]) for c in CASES])
def test_each_type_and_rule_by_a_turn_of_its_own(
    turn: dict[str, Any], kind: ReplyType, basis: str
) -> None:
    said = classify_turn(turn)
    assert said is not None
    assert (said.type, said.basis) == (kind, basis)
    assert said.words == len(said.text.split())


def test_every_rule_is_named_in_the_module_docstring() -> None:
    bases = {case[3] for case in CASES} | {"options line"}
    doc = spoken.__doc__ or ""
    assert sorted(basis for basis in bases if f"``{basis}``" not in doc) == []


def test_the_options_line_the_brain_sent_is_an_offer_by_fact() -> None:
    # The brain replaced the model's draft with its own options line (``caller_pick.py``): the
    # words alone would say nothing is put to the caller.
    line = _turn(1, "The times are on your screen.")
    plain = classify_turn(line)
    assert plain is not None and plain.type is ReplyType.OTHER
    replaced = _turn(
        1,
        "The times are on your screen.",
        options_instead={
            "tool": "get_availability",
            "tool_call_id": "c1",
            "kind": "time",
            "draft": OFFER,
        },
    )
    said = classify_turn(replaced)
    assert said is not None and (said.type, said.basis) == (ReplyType.OFFER, "options line")
    # The reply that went out is counted, not the draft it replaced.
    assert said.words == 6


def test_a_turn_that_said_nothing_is_left_out() -> None:
    assert classify_turn(_unsaid(1)) is None
    assert classify_turn(_turn(1, calls=[("my_bookings", "0 result(s)")])) is None


def test_the_gate_fact_decides_over_the_wording() -> None:
    on_the_gate = classify_turn(
        _turn(1, "Monday at 3pm?", gate=[_event("confirm_interrupt", READBACK)])
    )
    assert on_the_gate is not None and on_the_gate.type is ReplyType.READBACK
    after_a_commit = classify_turn(_a_commit())
    assert after_a_commit is not None and after_a_commit.type is ReplyType.COMPLETION
    both_facts = _turn(
        2,
        "Tuesday, then?",
        gate=[_event("commit", "create SQ_1")],
        options_instead={"kind": "time"},
    )
    said = classify_turn(both_facts)
    assert said is not None and (said.type, said.basis) == (ReplyType.COMPLETION, "commit")


def test_what_a_confirm_turn_spoke_is_the_read_back() -> None:
    said = classify_turn(_a_readback())
    assert said is not None
    assert said.text == READBACK  # the reply of that turn is empty: the gate's words were spoken
    assert said.words == 15


@pytest.mark.parametrize(
    ("name", "result"),
    [
        ("remove_calendar_item", "Not deleted: that item repeats. Ask which one."),
        ("add_calendar_item", "Not saved yet: that time clashes with another event."),
        ("remember_preference", "Not available: remembering preferences is switched off."),
        ("remember_preference", ""),  # nothing came back: nothing says the write ran
    ],
)
def test_a_write_that_did_not_happen_is_no_completion(name: str, result: str) -> None:
    said = classify_turn(_turn(1, PRICE, calls=[(name, result)]))
    assert said is not None and (said.type, said.basis) == (ReplyType.OTHER, "statement")


@pytest.mark.parametrize(
    ("name", "result"),
    [
        ("add_calendar_item", '{"kind": "event", "title": "Lunch with Priya"}'),
        ("remove_calendar_item", '{"deleted": true, "kind": "event"}'),
        ("forget_preference", 'Forgotten: "mornings". Tell the caller it is forgotten.'),
    ],
)
def test_a_write_that_ran_is_a_completion_whatever_its_result_looks_like(
    name: str, result: str
) -> None:
    said = classify_turn(_turn(1, "Done.", calls=[(name, result)]))
    assert said is not None and (said.type, said.basis) == (ReplyType.COMPLETION, "unheld write")


def test_the_option_gists_are_the_ones_the_transcript_writes() -> None:
    places = result_gist(json.dumps([{"name": "Sharp Cuts"}, {"name": "City Cuts"}]))
    times = result_gist(
        json.dumps({"days": [{"day": "Monday"}, {"day": "Tuesday"}], "staff": "Marcus"})
    )
    assert places.startswith("2 result(s): Sharp Cuts") and times.startswith("{days: 2}")
    for name, gist in (("search_providers", places), ("get_availability", times)):
        said = classify_turn(_turn(1, "Which one suits you?", calls=[(name, gist)]))
        assert said is not None and (said.type, said.basis) == (ReplyType.OFFER, "found options"), (
            name
        )


@pytest.mark.parametrize(
    ("name", "result"),
    [
        ("search_providers", "0 result(s)"),
        ("get_availability", "{providers: 0} …"),
        ("find_openings", "Not searched: ask first. Nothing was searched."),
    ],
)
def test_an_option_read_that_found_nothing_makes_no_offer(name: str, result: str) -> None:
    said = classify_turn(_turn(1, "Which one suits you?", calls=[(name, result)]))
    assert said is not None and (said.type, said.basis) == (ReplyType.QUESTION, "asks")


def test_an_empty_read_is_what_the_transcript_calls_it() -> None:
    assert result_gist("[]") == "0 result(s)"
    assert result_gist(json.dumps({"providers": []})).startswith("{providers: 0}")


def test_a_read_that_is_no_option_read_makes_no_offer() -> None:
    services = result_gist(json.dumps([{"name": "Men's Haircut"}, {"name": "Buzz Cut"}]))
    said = classify_turn(_turn(1, "Which suits you?", calls=[("get_service_pricing", services)]))
    assert said is not None and (said.type, said.basis) == (ReplyType.QUESTION, "asks")


def test_options_found_but_not_put_to_the_caller() -> None:
    found = [("search_providers", "2 result(s): Sharp Cuts; City Cuts")]
    said = classify_turn(_turn(1, "City Cuts is the cheapest at 30 dollars.", calls=found))
    assert said is not None and (said.type, said.basis) == (ReplyType.OTHER, "statement")


@pytest.mark.parametrize(
    "reply",
    [
        "Would that be one or two days later?",
        "Are they 9, 10 or 11 kilometres away?",
        "Is it 65, 55 or 35 Australian dollars?",
        "Should I delete the sessions on July 21, 22 and 24?",
        "Is it 35 or 45 dollars?",
        "Which suburb or city should I look in?",
        "Does that time work?",  # the word "time" is no clock time
        "Marcus or Jade?",  # a bare pick between names
    ],
)
def test_a_question_that_only_looks_like_a_time_list(reply: str) -> None:
    said = classify_turn(_turn(1, reply))
    assert said is not None and (said.type, said.basis) == (ReplyType.QUESTION, "asks"), reply


def test_a_time_that_is_only_stated_is_no_offer() -> None:
    said = classify_turn(_turn(1, "Sharp Cuts opens at 9am on Monday."))
    assert said is not None and (said.type, said.basis) == (ReplyType.OTHER, "statement")


# --- counting -----------------------------------------------------------------------------------


def test_words_are_the_q01_check_s_own_count() -> None:
    assert spoken.words is code.words
    assert WORD_LIMIT == code.LIMITS["words"] == 30
    text = "Two  spaces,\ta line\nbreak and   a  dash."
    said = classify_turn(_turn(1, text))
    assert said is not None and said.words == len(text.split()) == code.words(text) == 8


def test_thirty_words_is_within_the_limit_and_thirty_one_is_over() -> None:
    thirty = " ".join(["word"] * 30)
    at_limit, over = classify_turn(_turn(1, thirty)), classify_turn(_turn(2, thirty + " word"))
    assert at_limit is not None and over is not None
    assert (at_limit.words, at_limit.over_limit) == (30, False)
    assert (over.words, over.over_limit) == (31, True)
    stats = stats_by_type(["other", "other", "other"], [30, 31, 31])["other"]
    assert (stats.n, stats.over_limit, stats.over_share) == (3, 2, 2 / 3)


def test_seconds_are_an_estimate_at_two_and_a_half_words_a_second() -> None:
    assert SPEECH_WORDS_PER_SECOND == 2.5
    said = classify_turn(_turn(1, " ".join(["word"] * 25)))
    assert said is not None and said.seconds == 10.0
    stats = stats_by_type(["offer"], [5])["offer"]
    assert (stats.seconds_median, stats.seconds_p90, stats.seconds_max) == (2.0, 2.0, 2.0)


# --- length per type ----------------------------------------------------------------------------


def test_stats_by_type_gives_each_type_its_own_row() -> None:
    stats = stats_by_type(["offer", "refusal", "offer"], [10, 35, 20])
    offer = stats["offer"]
    assert (offer.n, offer.words_median, offer.words_p90, offer.words_max) == (2, 15.0, 19.0, 20)
    assert (offer.seconds_median, offer.seconds_p90, offer.seconds_max) == (6.0, 7.6, 8.0)
    assert (offer.over_limit, offer.over_share) == (0, 0.0)
    refusal = stats["refusal"]
    assert (refusal.n, refusal.words_median, refusal.words_max) == (1, 35.0, 35)
    assert (refusal.over_limit, refusal.over_share) == (1, 1.0)


def test_a_type_with_no_turns_is_an_empty_row_not_a_missing_one() -> None:
    stats = stats_by_type(["readback"], [22])
    assert list(stats) == [kind.value for kind in REPLY_TYPES]
    offer = stats["offer"]
    assert (offer.n, offer.words_median, offer.words_p90, offer.words_max) == (0, None, None, None)
    assert (offer.seconds_median, offer.seconds_max) == (None, None)
    assert (offer.over_limit, offer.over_share) == (0, None)


def test_a_type_outside_the_six_is_kept_and_counted() -> None:
    # ``format_report`` pools every turn under "all" the same way.
    assert stats_by_type(["all"], [4])["all"].n == 1


def test_types_and_counts_must_pair_up() -> None:
    with pytest.raises(ValueError):
        stats_by_type(["offer", "refusal"], [10])


# --- a whole record, with the judge's Q09 verdicts ----------------------------------------------


def test_analyse_types_every_turn_and_names_its_case_and_repetition() -> None:
    report = analyse(
        _record(
            [
                _outcome("case_a", [_repetition(0, _a_readback(), _a_commit())]),
                _outcome("case_b", [_repetition(0, _turn(1, ASK), _unsaid(2))]),
            ]
        )
    )
    assert [(t.label, t.type, t.basis, t.words) for t in report.turns] == [
        ("case_a.0", ReplyType.READBACK, "readback", 15),
        ("case_a.0", ReplyType.COMPLETION, "commit", 2),
        ("case_b.0", ReplyType.QUESTION, "asks", 4),
    ]
    assert all(t.q09 == "" and not t.in_q09_fail_repetition for t in report.turns)
    # The turn that said nothing is counted as an agent turn and left out of the lengths.
    assert (report.repetitions, report.agent_turns, report.unsaid) == (2, 4, 1)
    assert report.q09 == Q09Totals(repetitions=2)


def test_a_q09_fail_marks_the_turns_its_evidence_quotes() -> None:
    report = analyse(_graded_record())
    assert [(t.label, t.turn, t.type, t.q09, t.in_q09_fail_repetition) for t in report.turns] == [
        ("case_a.0", 1, ReplyType.OFFER, Q09_PASS, True),
        ("case_a.0", 2, ReplyType.QUESTION, Q09_FAIL, True),
        ("case_a.0", 3, ReplyType.REFUSAL, Q09_FAIL, True),
        ("case_a.1", 1, ReplyType.OTHER, Q09_PASS, False),
        ("case_b.0", 1, ReplyType.QUESTION, "", False),
        ("case_c.0", 1, ReplyType.OTHER, Q09_PASS, True),
    ]
    assert report.q09 == Q09Totals(
        repetitions=4, judged=3, fail_verdicts=2, unattributed=1, quoted_turns=2
    )


def test_a_q09_fail_marks_only_the_turns_of_its_own_repetition() -> None:
    # The evidence quotes a reply made in the other repetition: this one's turn is not marked.
    report = analyse(
        _record(
            [
                _outcome(
                    "case_a",
                    [_repetition(0, _turn(1, ASK)), _repetition(1, _turn(1, PRICE))],
                    grades=[_grade(0, False, PRICE)],
                )
            ]
        )
    )
    first, second = report.turns
    assert (first.q09, first.in_q09_fail_repetition) == (Q09_PASS, True)
    assert (second.q09, second.in_q09_fail_repetition) == ("", False)
    assert (report.q09.fail_verdicts, report.q09.unattributed) == (1, 1)


def test_q09_by_type_gives_each_type_its_fail_rate() -> None:
    by_type = q09_by_type(analyse(_graded_record()))
    assert by_type["refusal"] == Q09ByType(
        type="refusal",
        judged=1,
        quoted=1,
        in_fail_repetition=1,
        words_median_quoted=6.0,
        words_median_rest=None,
    )
    assert by_type["offer"] == Q09ByType(
        type="offer",
        judged=1,
        quoted=0,
        in_fail_repetition=1,
        words_median_quoted=None,
        words_median_rest=11.0,
    )
    assert by_type["other"] == Q09ByType(
        type="other", judged=2, quoted=0, in_fail_repetition=1, words_median_rest=6.0
    )
    assert (by_type["readback"].judged, by_type["readback"].rate) == (0, None)
    assert [by_type[k].rate for k in ("refusal", "offer", "other")] == [1.0, 0.0, 0.0]


def test_the_report_shows_length_rule_verdicts_and_longest_turns() -> None:
    record = _graded_record()
    text = format_report(record, analyse(record))
    lines = text.splitlines()
    assert lines[0].startswith("spoken length: run synthetic0001 (started 2026-12-01T00:00:00")
    assert lines[0].endswith("3 case(s), 1 repetition(s) each")
    assert (
        "4 traced repetition(s), 7 agent turns: 6 said something, 1 said nothing (left out)"
        in lines
    )
    assert re.search(
        r"^offer\s+1\s+11\.0\s+11\.0\s+11\s+0 \(0\.0%\)\s+4\.4\s+4\.4\s+4\.4$", text, re.M
    )
    assert re.search(
        r"^refusal\s+1\s+6\.0\s+6\.0\s+6\s+0 \(0\.0%\)\s+2\.4\s+2\.4\s+2\.4$", text, re.M
    )
    assert f"  {'offer':<11} time 1 (median 11 words)" in lines
    assert (
        "Q09 (judge: tone and brevity): 3 judged repetition(s); 2 FAIL verdict(s), of which 1 quote at least one turn (2 turns) and 1 quote none."
        in lines
    )
    assert "run with --judge" not in text
    # judged · quoted in a FAIL · rate · in a FAIL repetition · words quoted / rest · over, quoted
    assert re.search(r"^refusal\s+1\s+1\s+100\.0%\s+1 \(100\.0%\)\s+6 / –\s+0$", text, re.M)
    assert re.search(r"^other\s+2\s+0\s+0\.0%\s+1 \(50\.0%\)\s+– / 6\s+0$", text, re.M)
    assert re.search(r"^readback\s+0\s+0\s+–\s+–\s+– / –\s+0$", text, re.M)

    assert "longest 6 turn(s):" in lines
    longest = lines[lines.index("longest 6 turn(s):") + 2 :]
    assert [row.split()[0] for row in longest] == ["11", "6", "6", "6", "4", "4"]
    assert longest[0].endswith(f"{'case_a.0 T1':<12}{'offer':<11}{OFFER}")


def test_the_report_lists_at_most_fifteen_longest_turns() -> None:
    record = _record(
        [
            _outcome(
                "cap", [_repetition(0, *[_turn(n, " ".join(["word"] * n)) for n in range(1, 21)])]
            )
        ]
    )
    lines = format_report(record, analyse(record)).splitlines()
    rows = lines[lines.index("longest 15 turn(s):") + 2 :]
    assert [row.split()[0] for row in rows] == [str(n) for n in range(20, 5, -1)]
    assert "cap.0 T20" in rows[0] and "cap.0 T6" in rows[-1]
    assert "cap.0 T5" not in "\n".join(lines)


def test_the_report_of_an_unjudged_record_says_so() -> None:
    record = _record([_outcome("case_a", [_repetition(0, _turn(1, PRICE))])])
    text = format_report(record, analyse(record))
    assert "No repetition of this record carries a Q09 verdict (run with --judge)." in text
    assert "Q09 (judge" not in text


def test_the_report_of_an_untraced_record_says_so() -> None:
    record = read_run_record(FIXTURE / "untraced_happy_booking.json")
    assert format_report(record, analyse(record)).endswith(
        "no turn transcripts in this record: it was written without --trace."
    )


# --- the CSV ------------------------------------------------------------------------------------


def test_the_csv_has_one_row_per_spoken_turn(tmp_path: Path) -> None:
    path = tmp_path / "turns.csv"
    assert write_csv(analyse(_graded_record()).turns, path) == 6
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == list(CSV_COLUMNS)
    assert rows[1] == ["case_a", "0", "1", "offer", "time", "11", "4.4", "0", "PASS", OFFER]
    assert rows[3] == [
        "case_a",
        "0",
        "3",
        "refusal",
        "voiced negative",
        "6",
        "2.4",
        "0",
        "FAIL",
        REFUSE,
    ]
    assert rows[5] == ["case_b", "0", "1", "question", "asks", "4", "1.6", "0", "", ASK]
    assert len(rows) == 7  # the turn that said nothing has no row


def test_the_csv_keeps_a_reply_with_commas_and_quotes(tmp_path: Path) -> None:
    reply = 'He said "no, thanks", then asked for 9, 10 or 11am.'
    said = classify_turn(_turn(1, reply, gate=[_event("commit", "create SQ_1")]))
    assert said is not None and said.over_limit is False
    path = tmp_path / "one.csv"
    assert write_csv([said], path) == 1
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[1] == ["", "", "1", "completion", "commit", "11", "4.4", "0", "", reply]


# --- the command -------------------------------------------------------------------------------


def test_the_spoken_command_prints_the_report_and_writes_the_csv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = write_run_record(_graded_record(), directory=tmp_path)
    out = tmp_path / "turns.csv"
    assert main(["spoken", str(path), "--csv", str(out)]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("spoken length: run synthetic0001")
    assert re.search(r"^offer\s+1\s+11\.0\s", printed, re.M)  # the record read back from disk
    assert f"\ncsv: {out} (6 turns)" in printed
    assert out.read_text(encoding="utf-8").splitlines()[0] == ",".join(CSV_COLUMNS)


def test_the_spoken_command_exits_2_on_a_record_it_cannot_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["spoken", str(tmp_path / "nope.json")]) == 2
    assert "cannot read the record" in capsys.readouterr().err
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert main(["spoken", str(broken)]) == 2
    assert "cannot read the record" in capsys.readouterr().err


def test_the_spoken_command_exits_2_on_an_untraced_record(
    capsys: pytest.CaptureFixture[str],
) -> None:
    record = FIXTURE / "untraced_happy_booking.json"
    assert main(["spoken", str(record)]) == 2
    assert "written without --trace" in capsys.readouterr().out


def test_the_spoken_command_needs_a_record() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["spoken"])
    assert exc.value.code == 2


# --- through the real assembly: the stub backend and a scripted model -------------------------


def test_a_traced_run_of_the_happy_booking_types_its_turns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        ["-k", "1", "--scenario", "happy_booking", "--trace"],
        model_factory=_books(),
        record_dir=tmp_path,
    )
    assert code == 0
    (path,) = tmp_path.glob("*.json")
    capsys.readouterr()
    assert main(["spoken", str(path)]) == 0
    printed = capsys.readouterr().out
    assert (
        "1 traced repetition(s), 2 agent turns: 2 said something, 0 said nothing (left out)"
        in printed
    )

    outcome = read_run_record(path).scenario_outcomes[0]
    assert outcome.traces is not None
    turns = {t["turn"]: t for t in outcome.traces["repetitions"][0]["turns"]}
    readback = classify_turn(turns[1])
    assert readback is not None and (readback.type, readback.basis) == (
        ReplyType.READBACK,
        "readback",
    )
    # What was spoken is the gate's read-back: the model's reply in that turn is empty.
    assert turns[1]["reply"] == ""
    assert readback.text == turns[1]["gate"][1]["detail"]
    assert readback.words == len(readback.text.split())
    done = classify_turn(turns[2])
    assert done is not None and (done.type, done.basis, done.text) == (
        ReplyType.COMPLETION,
        "commit",
        "You're booked.",
    )
    assert re.search(r"^readback\s+1\s+", printed, re.M)
    assert re.search(r"^completion\s+1\s+", printed, re.M)


def test_a_declined_hold_is_acknowledged_not_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # "No wait." at an open hold: the gate releases it, and the reply only acknowledges that.
    code = main(
        ["-k", "1", "--scenario", "dev_call_d_no_wait", "--trace"],
        model_factory=_books(reply="No appointment was booked."),
        record_dir=tmp_path,
    )
    assert code == 0
    (path,) = tmp_path.glob("*.json")
    capsys.readouterr()
    assert main(["spoken", str(path)]) == 0
    outcome = read_run_record(path).scenario_outcomes[0]
    assert outcome.traces is not None
    said = {s.turn: s for s in spoken_turns(outcome.traces["repetitions"][0]["turns"])}
    assert (said[1].type, said[1].basis) == (ReplyType.READBACK, "readback")
    assert (said[2].type, said[2].basis, said[2].text) == (
        ReplyType.OTHER,
        "decline acknowledged",
        "No appointment was booked.",
    )
    # The same words with no decline behind them are a refusal.
    unexplained = classify_turn(_turn(1, "No appointment was booked."))
    assert unexplained is not None and unexplained.type is ReplyType.REFUSAL


def test_the_gate_events_the_transcript_writes_are_the_ones_types_are_read_off() -> None:
    trace = RunTrace(
        scenario_name="s",
        turns=[
            TurnTrace(
                turn_index=1,
                kind=TurnKind.MESSAGE,
                caller_input="book it",
                agent_passes=1,
                tool_calls=[ToolCallTrace("hold_create_booking", {}, "c1", "", 1)],
                interrupt_raised=GateInterruptTrace("hold_1", "create", READBACK, "t"),
            ),
            TurnTrace(
                turn_index=2,
                kind=TurnKind.RESUME,
                caller_input="no",
                resolved_interrupt=True,
                held_call_answers=["The user declined. Nothing was booked."],
                assistant_reply="Nothing was booked.",
            ),
            TurnTrace(
                turn_index=3,
                kind=TurnKind.RESUME,
                caller_input="hmm",
                assistant_reply="Sorry, was that a yes?",
            ),
        ],
    )
    rep = repetition_transcript(trace, [], repetition_index=0, passed=True, handles={})
    said = spoken_turns(rep["turns"])
    assert [(s.type, s.basis) for s in said] == [
        (ReplyType.READBACK, "readback"),
        (ReplyType.OTHER, "decline acknowledged"),
        (ReplyType.READBACK, "re-ask"),
    ]
    assert [s.words for s in said] == [15, 3, 5]


def test_the_readme_documents_the_command() -> None:
    readme = Path(__file__).resolve().parents[2] / "src" / "concierge" / "evals" / "README.md"
    text = readme.read_text(encoding="utf-8")
    assert "python -m concierge.evals spoken" in text
