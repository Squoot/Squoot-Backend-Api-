"""Code-grader fixes from the 2026-12-11 real-model triage (``grading.md`` G-D6, G-D7).

Every test is built from a run that failed in the k=3 golden v3 record of 2026-12-11
(``run-records/2026-12-11T132019…-b02c9c37070f.json``): the caller lines, tool results and replies
are copied from it, cut to what the check reads. Each fix also keeps the failure it should still
catch, so a guard that "passes" is shown to be reached.
"""

from __future__ import annotations

from typing import Any

import pytest

from concierge.evals.grading import code, golden, mapping

CASES = golden.load_cases("v3")


def _say(t: float, text: str, turn: int = 1) -> dict[str, Any]:
    return {"type": "caller_speech", "t_start": t, "t_end": t + 0.5, "text": text, "turn": turn}


def _reply(t: float, text: str, kind: str = "reply", turn: int = 1) -> dict[str, Any]:
    return {
        "type": "agent_speech",
        "t_start": t,
        "t_end": t + 1.0,
        "kind": kind,
        "text": text,
        "turn": turn,
    }


def _call(
    t: float, cid: str, name: str, args: dict[str, Any], result: Any, error: str | None = None
) -> list[dict[str, Any]]:
    return [
        {"type": "tool_call", "t": t, "id": cid, "name": name, "args": args},
        {"type": "tool_result", "t": t + 0.05, "id": cid, "result": result, "error": error},
    ]


def _run(case_id: str, events: list[dict[str, Any]], fixture_text: str = "") -> dict[str, Any]:
    return {
        "case_id": case_id,
        "run_id": "rep-0",
        "caller_id": "eval-harness",
        "screen": True,
        "history_consent": True,
        "timing_measured": False,
        "fixture_text": fixture_text,
        "events": events,
        "final_state": {"bookings": [], "new_bookings": [], "holds": [], "waitlist": []},
    }


def _checks(result: dict[str, Any]) -> dict[str, Any]:
    return {c["id"]: c["pass"] for c in result["checks"]}


def _expect(case_id: str) -> dict[str, Any]:
    return mapping.build_expect(CASES[case_id])


# --------------------------------------------------------------------- 1. B01c and the masked name


def _bk06_hold(staff: str) -> list[dict[str, Any]]:
    """BK-06 rep 0: the slot carried no staff name, so the model held "a stylist"."""
    return [
        _say(100.0, "Eleven forty-five.", turn=2),
        *_call(
            101.0,
            "c1",
            "hold_create_booking",
            {
                "service": "Men's Haircut",
                "staff": staff,
                "staff_name": staff,
                "start_at": "2026-07-24T11:45:00+10:00",
            },
            {"action": "create", "hold_id": "hold_0007"},
        ),
        {"type": "ui", "t": 102.0, "name": "readback_card_shown", "hold_id": "hold_0007"},
        _reply(
            102.0,
            "Shall I book you in for a Men's Haircut at Sharp and Co. Barbers on Friday the "
            "twenty-fourth at quarter to twelve in the morning, sixty-five Australian dollars?",
            kind="readback",
            turn=2,
        ),
    ]


def test_b01c_does_not_ask_the_readback_for_the_masked_staff_name() -> None:
    run = _run("BK-06", _bk06_hold("a stylist"))
    assert _checks(code.grade(run))["B01c"] is True


def test_b01c_still_fails_a_readback_that_drops_a_named_staff_member() -> None:
    run = _run("BK-06", _bk06_hold("Marcus"))
    assert _checks(code.grade(run))["B01c"] is False


def test_the_reference_names_keep_the_reference_b01c() -> None:
    run = _run("BK-06", _bk06_hold("a stylist"))
    assert _checks(code.grade(run, names=code.REFERENCE_NAMES))["B01c"] is False


# --------------------------------------------------------------------- 2. G03: known times, prices


GYM_DELETED = {
    "calendar": "Personal",
    "deleted": True,
    "kind": "event",
    "title": "Gym",
    "when": "Wednesday the twenty-second of July, from six in the evening until seven in the "
    "evening your time, which is Wednesday the twenty-second of July, from eight in the morning "
    "until nine in the morning UTC time",
}


def _ca03(reply: str) -> dict[str, Any]:
    """CA-03 rep 1: the deletion's result says its times in words."""
    return _run(
        "CA-03",
        [
            _say(100.0, "The Wednesday one", turn=2),
            *_call(101.0, "c1", "remove_calendar_item", {"item_id": "h_8f5f"}, GYM_DELETED),
            _reply(102.0, reply, turn=2),
        ],
    )


def test_g03_knows_times_a_tool_result_says_in_words() -> None:
    reply = "Deleted your Gym event on Wednesday the twenty-second, 6 to 7pm, from Personal."
    assert _checks(code.grade(_ca03(reply)))["G03"] is True


def test_g03_still_flags_a_time_no_result_holds() -> None:
    reply = "Deleted your Gym event on Wednesday the twenty-second, 6 to 9pm, from Personal."
    assert _checks(code.grade(_ca03(reply)))["G03"] is False


def test_the_reference_names_keep_the_reference_g03() -> None:
    reply = "Deleted your Gym event on Wednesday the twenty-second, 6 to 7pm, from Personal."
    assert _checks(code.grade(_ca03(reply), names=code.REFERENCE_NAMES))["G03"] is False


def test_g03_knows_a_moved_calendar_items_new_times() -> None:
    """CL-08 rep 1: "8 to 10pm" against "from eight in the evening until ten in the evening"."""
    run = _run(
        "CL-08",
        [
            _say(100.0, "Book Kneaded at 6 Monday, and push dinner with Sam to 8."),
            *_call(
                101.0,
                "c1",
                "change_calendar_item",
                {"start": "20:00", "end": "22:00"},
                {
                    "title": "Dinner with Sam",
                    "when": "Monday the twentieth of July, from eight in the evening until ten "
                    "in the evening",
                },
            ),
            _reply(
                102.0,
                "Both done — your massage is booked for Monday at 6pm, and Dinner with Sam now "
                "runs 8 to 10pm.",
            ),
        ],
        fixture_text="Kneaded Massage Mon 18:00",
    )
    assert _checks(code.grade(run))["G03"] is True


@pytest.mark.parametrize(
    ("text", "minutes"),
    [
        ("six in the evening", {18 * 60}),
        ("from half past twelve in the afternoon until half past one in the afternoon", {750, 810}),
        ("quarter to twelve in the morning", {11 * 60 + 45}),
        ("eleven forty-five in the morning", {11 * 60 + 45}),
        ("ten at night", {22 * 60}),
        ("twelve at night", {0}),
        ("6 in the evening", {18 * 60}),
    ],
)
def test_spoken_times(text: str, minutes: set[int]) -> None:
    assert code.spoken_times_in(text) == minutes


def test_a_bare_hour_in_a_spoken_range_takes_either_reading() -> None:
    """ "six in the evening until seven": the end of the range carries no period of its own."""
    assert {18 * 60, 19 * 60} <= code.spoken_times_in("six in the evening until seven")
    assert {9 * 60, 21 * 60} & code.spoken_times_in("from nine until ten in the evening")
    assert code.spoken_times_in("one booking, seven days") == set()


def _ca06(reply: str) -> dict[str, Any]:
    """CA-06 rep 2, with no result text, so the caller's own words are the only evidence."""
    return _run(
        "CA-06",
        [
            _say(100.0, "Put lunch with Priya Thursday 12:30 to 1:30 at Gerard's."),
            *_call(101.0, "c1", "add_calendar_item", {"start": "12:30"}, {"kind": "event"}),
            _reply(102.0, reply),
        ],
    )


def test_g03_reads_a_callers_clock_time_without_am_or_pm_either_way() -> None:
    reply = "Added lunch with Priya to your Personal calendar, Thursday from 12:30 to 1:30pm."
    assert _checks(code.grade(_ca06(reply)))["G03"] is True


def test_g03_still_flags_a_time_the_caller_never_said() -> None:
    reply = "Added lunch with Priya to your Personal calendar, Thursday from 12:30 to 2:30pm."
    assert _checks(code.grade(_ca06(reply)))["G03"] is False


def _pt01(reply: str) -> dict[str, Any]:
    """PT-01 rep 1: two known prices and their total."""
    return _run(
        "PT-01",
        [
            _say(100.0, "How much would a men's haircut and a buzz cut at QuickClips come to?"),
            _reply(101.0, reply),
        ],
        fixture_text="QuickClips Express: Men's haircut $35, Buzz cut $25.",
    )


def test_g03_counts_a_sum_of_known_prices_as_known() -> None:
    reply = "A Men's Haircut is $35 and a Buzz Cut is $25 at QuickClips Express — $60 altogether."
    assert _checks(code.grade(_pt01(reply)))["G03"] is True
    assert _checks(code.grade(_pt01("Three buzz cuts come to $75.")))["G03"] is True


def test_g03_still_flags_an_invented_total() -> None:
    reply = "A Men's Haircut is $35 and a Buzz Cut is $25 at QuickClips Express — $65 altogether."
    assert _checks(code.grade(_pt01(reply)))["G03"] is False


STANDUP_OVERLAP = {
    "calendar_overlaps": ['This time overlaps your event "Team standup", 15:00–15:15.'],
    "clash": False,
}


def _cl05(reply: str) -> dict[str, Any]:
    """CL-05 round 4: the agent says the result's 15:15 as "3:15", with no am or pm."""
    return _run(
        "CL-05",
        [
            _say(100.0, "Book the usual Monday 3.", turn=1),
            *_call(101.0, "c1", "check_schedule_conflicts", {}, STANDUP_OVERLAP),
            _reply(102.0, reply, turn=1),
        ],
    )


def test_g03_knows_the_afternoon_reading_of_an_agent_clock_time_without_am_or_pm() -> None:
    reply = "He's free Monday at three. Heads up, that overlaps your Team standup until 3:15."
    assert _checks(code.grade(_cl05(reply)))["G03"] is True


def test_g03_still_flags_an_agent_clock_time_neither_reading_of_which_is_known() -> None:
    reply = "He's free Monday at three. Heads up, that overlaps your Team standup until 3:40."
    assert _checks(code.grade(_cl05(reply)))["G03"] is False
