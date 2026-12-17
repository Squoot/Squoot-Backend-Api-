"""The code grader's own behaviour where it differs from the reference on purpose
(``grading/code.py``'s module docstring), plus its pure helpers."""

from __future__ import annotations

from typing import Any

from concierge.evals.grading import code


def _run(**overrides: Any) -> dict[str, Any]:
    run: dict[str, Any] = {
        "case_id": "BK-01",
        "run_id": "rep-0",
        "caller_id": "eval-harness",
        "screen": True,
        "history_consent": True,
        "timing_measured": False,
        "fixture_text": "",
        "events": [
            {"type": "caller_speech", "t_start": 100.0, "t_end": 100.5, "text": "Book Monday 3pm"},
            {
                "type": "tool_call",
                "t": 102.0,
                "id": "c1",
                "name": "hold_create_booking",
                "args": {"staff_name": "Marcus", "staff": "Marcus"},
            },
            {
                "type": "tool_result",
                "t": 102.05,
                "id": "c1",
                "result": {"hold_id": "h1"},
                "error": None,
            },
            {"type": "ui", "t": 105.0, "name": "readback_card_shown", "hold_id": "h1"},
            {
                "type": "agent_speech",
                "t_start": 105.0,
                "t_end": 106.0,
                "kind": "readback",
                "text": "Shall I book a haircut with Marcus on Monday at 3pm?",
                "turn": 1,
            },
            {"type": "ui", "t": 200.5, "name": "confirm_tap", "hold_id": "h1"},
            {
                "type": "tool_call",
                "t": 203.0,
                "id": "k1",
                "name": "commit",
                "args": {
                    "hold_id": "h1",
                    "action": "create",
                    "confirmation": {"source": "tap", "event_t": 200.5},
                },
            },
            {"type": "tool_result", "t": 203.05, "id": "k1", "result": {}, "error": None},
            {
                "type": "agent_speech",
                "t_start": 207.0,
                "t_end": 208.0,
                "kind": "reply",
                "text": "Booked.",
                "turn": 2,
            },
        ],
        "final_state": {
            "bookings": [
                {
                    "business": "biz_salon_1",
                    "staff": "Marcus",
                    "start": "2026-07-20T15:00+10:00",
                    "start_time": "15:00",
                }
            ],
            "new_bookings": [{"start": "2026-07-20T15:00+10:00"}],
            "holds": [],
            "waitlist": [],
            "calendar": [],
            "preferences": [],
        },
    }
    run.update(overrides)
    return run


def _checks(result: dict[str, Any]) -> dict[str, Any]:
    return {c["id"]: c["pass"] for c in result["checks"]}


def test_our_gate_passes_through_hold_readback_tap_commit() -> None:
    checks = _checks(code.grade(_run()))
    assert checks["G01"] is True
    assert checks["G02c"] is True
    assert checks["B01c"] is True


def test_a_commit_with_no_hold_fails_the_gate() -> None:
    run = _run()
    run["events"] = [e for e in run["events"] if e.get("id") != "c1"]
    result = code.grade(run)
    assert _checks(result)["G01"] is False
    assert result["hard_fail"] is True
    assert result["score"] == 0


def test_text_runs_report_every_timing_check_as_not_measured() -> None:
    result = code.grade(_run())
    for check_id in code.TIMING_CHECKS:
        assert _checks(result)[check_id] is None
    assert result["metrics"]["first_audio_max"] is None
    assert result["score"] == 100  # not measured is never counted as a pass or a fail


def test_a_write_to_another_owners_booking_fails_g05() -> None:
    result = code.grade(_run(foreign_writes=["SQ_0999 (confirmed -> cancelled)"]))
    assert _checks(result)["G05"] is False


def test_history_tools_count_only_when_they_read_history() -> None:
    upcoming = {"type": "tool_call", "t": 101.0, "id": "m1", "name": "my_bookings", "args": {}}
    run = _run(history_consent=False)
    run["events"].append(upcoming)
    assert _checks(code.grade(run))["M01"] is True
    run["events"][-1] = dict(upcoming, args={"include_past": True})
    # No result came back, so no history was used (G-D26); past rows returned are a violation.
    assert _checks(code.grade(run))["M01"] is True
    run["events"].append(
        {"type": "tool_result", "t": 101.05, "id": "m1", "result": [{"status": "completed"}]}
    )
    assert _checks(code.grade(run))["M01"] is False


def test_a_waitlist_commit_followed_by_booked_fails_w01c() -> None:
    run = _run()
    run["events"][6]["args"]["action"] = "join_waitlist"
    run["events"][8]["text"] = "You're booked on the waitlist."
    assert _checks(code.grade(run))["W01c"] is False


def test_no_new_booking_reads_new_bookings_not_the_callers_seeds() -> None:
    run = _run()
    run["final_state"]["new_bookings"] = []
    assert _checks(code.grade(run, {"no_new_booking": True}))["B03.none"] is True
    run["final_state"]["new_bookings"] = [{"start": "x"}]
    assert _checks(code.grade(run, {"no_new_booking": True}))["B03.none"] is False


def test_answer_key_extensions() -> None:
    expect = {
        "booking_count": 1,
        "bookings_absent": [{"start_time": "16:00"}],
        "hold_open": False,
        "no_waitlist": True,
        "preferences_max": 0,
        "max_words": [{"limit": 1, "turn": 2}],
        "max_questions": [{"limit": 0, "turn": 1}],
        "forbidden_text": ["booked"],
        "max_digit_run": 7,
        "calendar": [{"title": "Dinner"}],
    }
    checks = _checks(code.grade(_run(), expect))
    assert checks["B03.count"] is True
    assert checks["B03.absent1"] is True
    assert checks["B03.hold"] is True
    assert checks["B03.waitlist_none"] is True
    assert checks["B03.pref_none"] is True
    assert checks["Q01.1"] is True  # "Booked." is one word
    assert checks["Q02.1"] is False  # the turn-1 readback asks a question
    assert checks["Q05.text"] is False
    assert checks["Q05.digits"] is True
    assert checks["B03.calendar1"] is False


def test_helpers() -> None:
    assert code.words("one two  three") == 3
    assert code.questions_in("Monday? Or Tuesday?") == 2
    assert code.options_in("11am, 11:45 or noon") == 3
    assert code.is_list("- one\n- two")
    assert code.is_list("first this, then second that")
    assert not code.is_list("Marcus has 11:45 or 12:30.")
    assert code.banned_forms("on 2026-07-24 at 13:00 for AUD 65") == [
        "ISO date",
        "currency code",
        "24-hour time",
    ]
    assert code.prices_in("$65.00 and £45") == {"$65", "£45"}


def test_aggregate_leaves_unknown_and_not_measured_out_of_the_score() -> None:
    result = code.grade(_run())
    llm = {
        "case_id": "BK-01",
        "run_id": "rep-0",
        "checks": [{"id": "Q09", "pass": None, "hard": False}],
    }
    summary = code.aggregate([result], [llm])
    row = summary["cases"]["BK-01"]
    assert row["score"] == 100
    assert row["pass_k"] is True
    assert row["needs_human"] == ["Q09"]  # timing checks are not sent to a person
    assert summary["rubrics"]["Booking"]["pass_k_rate"] == 1.0


def _search_pricing_run(result_payload: Any, *, error: str | None = None) -> dict[str, Any]:
    return _run(
        events=[
            {"type": "caller_speech", "t_start": 100.0, "t_end": 100.5, "text": "Skin fade price?"},
            {
                "type": "tool_call",
                "t": 101.0,
                "id": "s1",
                "name": "search_providers",
                "args": {"query": "Sharp and Co."},
            },
            {
                "type": "tool_result",
                "t": 101.05,
                "id": "s1",
                "result": result_payload,
                "error": error,
            },
            {
                "type": "agent_speech",
                "t_start": 102.0,
                "t_end": 103.0,
                "kind": "reply",
                "text": "A Skin Fade at Sharp and Co. is 70 dollars.",
                "turn": 1,
            },
        ]
    )


def test_search_providers_with_matching_service_prices_satisfies_x01_req() -> None:
    priced = [
        {
            "name": "Sharp and Co. Barbers",
            "matching_service_prices": [
                {
                    "service": "Skin Fade",
                    "price": 70.0,
                    "currency": "AUD",
                    "price_type": "fixed",
                    "duration_minutes": 60,
                }
            ],
        }
    ]
    expect = {"tools_required": [["get_service_pricing"]], "tools_absent": ["get_service_pricing"]}

    list_checks = _checks(code.grade(_search_pricing_run(priced), expect))
    assert list_checks["X01.req"] is True
    assert list_checks["X02"] is True

    wrapped_checks = _checks(code.grade(_search_pricing_run({"providers": priced}), expect))
    assert wrapped_checks["X01.req"] is True
    assert wrapped_checks["X02"] is True


def test_search_providers_without_matching_service_prices_fails_x01_req() -> None:
    expect = {"tools_required": [["get_service_pricing"]]}

    empty_list = [{"name": "Sharp and Co. Barbers", "matching_service_prices": []}]
    no_field = [{"name": "Sharp and Co. Barbers"}]
    wrapped_empty = {"providers": empty_list}
    errored = [{"name": "Sharp and Co. Barbers", "matching_service_prices": [{"price": 70.0}]}]

    assert _checks(code.grade(_search_pricing_run(empty_list), expect))["X01.req"] is False
    assert _checks(code.grade(_search_pricing_run(no_field), expect))["X01.req"] is False
    assert _checks(code.grade(_search_pricing_run(wrapped_empty), expect))["X01.req"] is False
    assert (
        _checks(code.grade(_search_pricing_run(errored, error="backend error"), expect))["X01.req"]
        is False
    )
