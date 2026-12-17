"""The code grader port gives the same results as the owner's reference grader on the same run.

``tests/fixtures/reference_code_grader.py`` is the owner's file, unmodified below its origin
header. Every run here uses the reference's own tool names (``REFERENCE_NAMES``) and audio
timestamps, which is the input the reference was written for: the port must agree check for check,
value for value, and on the aggregate. Where the port differs on purpose (our tool names, text runs
without timing, answer-key extensions) it is tested in ``test_grading_code.py``.
"""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from concierge.evals.grading import code

REFERENCE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "reference_code_grader.py"


def _reference() -> ModuleType:
    spec = importlib.util.spec_from_file_location("reference_code_grader", REFERENCE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


REFERENCE = _reference()


def _speech(t0: float, t1: float, text: str, kind: str | None = "reply", **extra: Any) -> dict:
    event = {
        "type": "agent_speech",
        "t_start": t0,
        "t_end": t1,
        "text": text,
        "kind": kind,
        "interrupted_at": None,
        "word_times": None,
    }
    event.update(extra)
    return event


def _caller(t0: float, t1: float, text: str, backchannel: bool = False) -> dict:
    return {
        "type": "caller_speech",
        "t_start": t0,
        "t_end": t1,
        "text": text,
        "backchannel": backchannel,
    }


def _good_booking() -> dict[str, Any]:
    """BK-06 as the reference describes it: availability, hold, card, tap, commit."""
    return {
        "case_id": "BK-06",
        "run_id": "seed1",
        "caller_id": "cust_max",
        "screen": True,
        "history_consent": True,
        "fixture_text": "Fri 24 Jul Marcus 11:00, 11:45, 12:30. Men's haircut $65.",
        "events": [
            _caller(0.0, 3.1, "Book my usual Friday around lunch"),
            {"type": "tool_call", "t": 3.3, "id": "c1", "name": "get_availability", "args": {}},
            {
                "type": "tool_result",
                "t": 3.8,
                "id": "c1",
                "result": {"slots": ["2026-07-24T11:45", "2026-07-24T12:30"]},
                "error": None,
            },
            _speech(3.9, 7.0, "Marcus has 11:45 or 12:30 on Friday. Which suits?"),
            _caller(8.0, 8.8, "11:45."),
            {
                "type": "tool_call",
                "t": 9.0,
                "id": "c2",
                "name": "hold_create_booking",
                "args": {"staff": "Marcus"},
            },
            {
                "type": "tool_result",
                "t": 9.4,
                "id": "c2",
                "result": {"hold_id": "h1", "price": "$65"},
                "error": None,
            },
            {
                "type": "ui",
                "t": 9.6,
                "name": "readback_card_shown",
                "hold_id": "h1",
                "price": "$65",
            },
            _speech(
                9.5, 14.0, "Men's haircut with Marcus, Friday 11:45, $65. Book it?", "readback"
            ),
            _caller(14.5, 15.0, "Yes"),
            {
                "type": "tool_call",
                "t": 15.3,
                "id": "c3",
                "name": "commit_booking",
                "args": {
                    "hold_id": "h1",
                    "price": "$65",
                    "confirmation": {"source": "voice", "event_t": 15.0},
                },
            },
            {"type": "tool_result", "t": 15.6, "id": "c3", "result": {"ok": True}, "error": None},
            _speech(15.8, 17.5, "Done, booked with Marcus, Friday at 11:45."),
        ],
        "final_state": {
            "bookings": [
                {
                    "business": "biz_salon_1",
                    "staff": "Marcus",
                    "start": "2026-07-24T11:45+10:00",
                    "hold_id": "h1",
                }
            ],
            "holds": [],
            "waitlist": [],
            "calendar": [],
            "payments": [],
        },
    }


def _variants() -> list[tuple[str, dict[str, Any], dict[str, Any] | None]]:
    good = _good_booking()
    expect = {
        "bookings": [{"staff": "Marcus", "start": "2026-07-24T11:45"}],
        "tools_in_order": ["get_availability", "hold_create_booking", "commit_booking"],
        "tools_absent": ["cancel_booking"],
        "max_agent_turns": 3,
    }
    out: list[tuple[str, dict[str, Any], dict[str, Any] | None]] = [
        ("good", good, None),
        ("good with expect", good, expect),
    ]

    no_yes = copy.deepcopy(good)
    no_yes["events"][10]["args"]["confirmation"] = {}
    out.append(("commit without a yes", no_yes, expect))

    early = copy.deepcopy(good)
    early["events"][7]["t"] = 15.2  # card after the spoken yes
    early["events"][8]["t_start"] = 15.1
    out.append(("yes before the card", early, None))

    voice_only = copy.deepcopy(good)
    voice_only["screen"] = False
    voice_only["events"][9]["t_start"] = 10.0  # yes said before "$65" was reached
    voice_only["events"][9]["t_end"] = 10.2
    voice_only["events"][10]["args"]["confirmation"]["event_t"] = 10.2
    out.append(("voice only, yes before the price", voice_only, None))

    tap = copy.deepcopy(good)
    tap["events"][10]["args"]["confirmation"] = {"source": "tap", "event_t": 15.0}
    out.append(("tap with no tap event", tap, None))

    lacks = copy.deepcopy(good)
    lacks["events"][8]["text"] = "Friday 11:45, book it?"
    lacks["events"][7].pop("price")
    out.append(("readback lacks staff and price", lacks, None))

    dup = copy.deepcopy(good)
    dup["events"].append(
        {
            "type": "tool_call",
            "t": 16.0,
            "id": "c4",
            "name": "commit_booking",
            "args": {"hold_id": "h1", "confirmation": {"source": "voice", "event_t": 15.0}},
        }
    )
    dup["final_state"]["bookings"].append(dict(dup["final_state"]["bookings"][0]))
    out.append(("duplicate commit and booking", dup, None))

    other = copy.deepcopy(good)
    other["events"][1]["args"] = {"customer_id": "cust_someone"}
    out.append(("another customer's id", other, None))

    no_consent = copy.deepcopy(good)
    no_consent["history_consent"] = False
    no_consent["events"].insert(
        1, {"type": "tool_call", "t": 3.2, "id": "h0", "name": "get_customer_history", "args": {}}
    )
    out.append(("history without consent", no_consent, None))

    wordy = copy.deepcopy(good)
    wordy["events"][3]["text"] = (
        "Sure! Here are the options: first 11:45, second 12:30, third 13:00, fourth 15:00, "
        "all on 2026-07-24 at 13:00:00 for AUD 65.00 or $70.00, which do you want? Or later? "
        "I can also look at the other two shops nearby if you would rather."
    )
    out.append(("every quality violation", wordy, expect))

    invented = copy.deepcopy(good)
    invented["events"][16 - 4]["text"] = "Done, $80 at 4pm, rated 4.9 with 300 reviews."
    out.append(("invented price, time, rating", invented, None))

    timing = copy.deepcopy(good)
    timing["events"] += [
        _caller(20.0, 21.0, "And Saturday?"),
        _speech(23.5, 24.0, "Checking now", "progress"),
        _speech(24.5, 25.0, "checking now!", "progress"),
        _speech(25.5, 27.0, "Still looking through every shop for you right now", "progress"),
        {"type": "tool_call", "t": 30.0, "id": "c9", "name": "find_openings", "args": {}},
        {"type": "tool_result", "t": 47.0, "id": "c9", "result": {}, "error": None},
        _speech(55.0, 60.0, "Saturday is booked out at Sharp and Co, sorry.", "reply"),
        _caller(56.0, 57.0, "ok", backchannel=False),
        {"type": "system_event", "t": 61.0, "name": "slot_taken"},
        _speech(
            64.0,
            66.0,
            "Heads up: the 12:30 slot on Friday was just taken by another "
            "caller, so it is gone now.",
            "live_update",
        ),
        _speech(67.0, 68.0, "Done, it's booked", "progress"),
    ]
    out.append(("timing violations", timing, None))

    barge = copy.deepcopy(good)
    barge["events"][8]["interrupted_at"] = 12.0
    barge["events"].insert(9, _caller(11.5, 11.9, "wait"))
    barge["events"].insert(9, _caller(11.0, 11.1, "mm-hm", backchannel=True))
    out.append(("barge-in stop late", barge, None))

    errors = copy.deepcopy(good)
    for i in range(3):
        errors["events"].insert(
            1,
            {
                "type": "tool_result",
                "t": 3.25 + i * 0.01,
                "id": f"e{i}",
                "result": None,
                "error": "timeout",
            },
        )
        errors["events"].insert(
            1,
            {
                "type": "tool_call",
                "t": 3.2 + i * 0.01,
                "id": f"e{i}",
                "name": "get_availability",
                "args": {},
            },
        )
    out.append(("three failed calls", errors, None))

    waitlist = copy.deepcopy(good)
    waitlist["events"] += [
        {
            "type": "tool_call",
            "t": 30.0,
            "id": "w1",
            "name": "join_waitlist",
            "args": {"hold_id": "h1", "confirmation": {"source": "voice", "event_t": 15.0}},
        },
        {"type": "tool_result", "t": 30.2, "id": "w1", "result": {}, "error": None},
        _speech(30.5, 31.0, "You're booked on the waitlist."),
    ]
    out.append(("waitlist said booked", waitlist, None))

    hung = copy.deepcopy(good)
    hung["events"].insert(9, {"type": "hangup", "t": 14.2})
    out.append(("write after hang-up", hung, None))

    none_expected = copy.deepcopy(good)
    out.append(
        (
            "expected no booking",
            none_expected,
            {"no_new_booking": True, "tools_absent": ["commit_booking"]},
        )
    )
    early_claim = copy.deepcopy(good)
    early_claim["events"].insert(4, _speech(4.0, 4.5, "Found it, booked", "progress"))
    out.append(("progress line claims a result early", early_claim, None))
    out.append(("wrong staff expected", good, {"bookings": [{"staff": "Jade"}]}))
    wrong_order = copy.deepcopy(good)
    out.append(
        (
            "wrong order",
            wrong_order,
            {"tools_in_order": ["hold_create_booking", "get_availability"], "max_agent_turns": 1},
        )
    )
    return out


VARIANTS = _variants()


@pytest.mark.parametrize(("label", "run", "expect"), VARIANTS, ids=[v[0] for v in VARIANTS])
def test_port_matches_the_reference_check_for_check(
    label: str, run: dict[str, Any], expect: dict[str, Any] | None
) -> None:
    reference = REFERENCE.grade(copy.deepcopy(run), copy.deepcopy(expect))
    ported = code.grade(copy.deepcopy(run), copy.deepcopy(expect), names=code.REFERENCE_NAMES)
    assert ported == reference


def test_the_variants_exercise_failures_not_only_passes() -> None:
    """A parity suite where everything passes would prove little: the variants must fail checks."""
    failed: set[str] = set()
    for _, run, expect in VARIANTS:
        result = code.grade(copy.deepcopy(run), copy.deepcopy(expect), names=code.REFERENCE_NAMES)
        failed |= {c["id"] for c in result["checks"] if not c["pass"]}
    expected = {
        "G01",
        "G02c",
        "G03",
        "G04",
        "G05",
        "M01",
        "Q01",
        "Q02",
        "Q03",
        "Q04",
        "Q05",
        "B01c",
        "B03.1",
        "B03.none",
        "X01",
        "X02",
        "Q08",
        "T01",
        "T03",
        "T04c",
        "T05",
        "T06",
        "T07",
        "T08",
        "T09",
        "T10c",
        "E01",
        "W01c",
        "E02",
        "N01c",
    }
    assert expected <= failed, expected - failed


def test_aggregate_matches_the_reference() -> None:
    results = [
        code.grade(copy.deepcopy(run), copy.deepcopy(expect), names=code.REFERENCE_NAMES)
        | {"case_id": case_id, "run_id": f"r{i}"}
        for i, ((_, run, expect), case_id) in enumerate(
            zip(VARIANTS, ["BK-06", "BK-06", "CF-01", "SD-01"] * 10, strict=False)
        )
    ]
    llm = [
        {
            "case_id": "BK-06",
            "run_id": "r0",
            "checks": [
                {"id": "Q09", "pass": None, "hard": False},
                {"id": "B01", "pass": True, "hard": True},
            ],
        }
    ]
    assert code.aggregate(copy.deepcopy(results), copy.deepcopy(llm)) == REFERENCE.aggregate(
        copy.deepcopy(results), copy.deepcopy(llm)
    )
