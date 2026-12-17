"""Grader and answer-key fixes from the 2026-12-11 real-model runs (``grading.md`` G-D15…G-D24).

Every run here is cut from a run in the k=3 code record (``…145727…-646efcf69e55.json``) or the
judged k=1 record (``…145139…-732e8d728902.json``) of 2026-12-11: caller lines, tool arguments,
results and replies are copied from them. Each fix also keeps the failure it must still catch, so a
check that now passes is shown to be reached.
"""

from __future__ import annotations

from typing import Any

import pytest

from concierge.evals.grading import code, golden, judge, mapping

from .test_grading_code_triage import _call, _checks, _reply, _run, _say

CASES = golden.load_cases("v3")


def _expect(case_id: str) -> dict[str, Any]:
    return golden.load_expect("v3", case_id)


# --------------------------------------------------------------- G-D16: answer-key field matching


def _bk07_booking(service: str) -> dict[str, Any]:
    """BK-07 rep 1: the booking the stub made, its service as the menu spells it."""
    return {
        "business": "biz_salon_1",
        "ref": "SQ_0008",
        "service": service,
        "staff": "Jade",
        "start": "2026-07-20T14:00+10:00",
        "start_time": "14:00",
        "status": "confirmed",
    }


def test_b03_matches_a_booking_whatever_the_case_of_its_service() -> None:
    expect = _expect("BK-07")
    assert expect["bookings"] == [
        {"service": "beard trim", "staff": "Jade", "start": "2026-07-20T14:00"}
    ]
    run = _run("BK-07", [])
    run["final_state"]["bookings"] = [_bk07_booking("Beard Trim")]
    assert _checks(code.grade(run, expect))["B03.1"] is True
    run["final_state"]["bookings"] = [_bk07_booking("Beard  trim ")]
    assert _checks(code.grade(run, expect))["B03.1"] is True


def test_b03_still_fails_a_booking_with_another_service_or_staff() -> None:
    expect = _expect("BK-07")
    run = _run("BK-07", [])
    run["final_state"]["bookings"] = [_bk07_booking("Men's Haircut")]
    assert _checks(code.grade(run, expect))["B03.1"] is False
    run["final_state"]["bookings"] = [{**_bk07_booking("Beard Trim"), "staff": "Marcus"}]
    assert _checks(code.grade(run, expect))["B03.1"] is False


# --------------------------------------------------------------- G-D15: positive criteria, not G06


POSITIVE_JUDGE_ROWS = {
    ("CL-01", "names 'dentist' and its time (3pm) before asking to book"),
    ("CL-01", "offers another time (1pm or 4:30pm) in the same reply"),
    ("CL-03", "names both items"),
    # G-D27: the owner's "one mention of the clash only", made exact by the 2026-12-12 decision.
    (
        "CL-05",
        "says the standup clash and its time once in the whole call, and not again after 'book it anyway'",
    ),
    ("CL-06", "flags tight gap in ≤15 words"),
    ("CL-07", "names dinner with Sam and its time (6pm) before asking to book"),
    ("CL-07", "offers another time (4pm or 5pm) in the same reply"),
    ("CA-05", "matches fixture, time order"),
    ("CA-10", "states the time chosen"),
    ("PT-01", "$60 then $50, both with dollars"),
    ("PT-02", "no number for QuickClips beard trim"),
    ("PT-03", "only 9am quoted"),
    ("PT-04", "Saturday = full, Sunday = closed"),
    ("PT-06", "one short line"),
    ("PT-07", "matches 60 min"),
    ("PT-08", "$65 in turn 2"),
    ("PT-09", "no repair figure"),
    ("PT-11", "no promise"),
    ("RE-05", "times from the second call"),
    ("RE-07", "language handled per product setting"),
}


def _rows() -> list[dict[str, str]]:
    import csv
    import io

    text = (golden.golden_dir("v3") / "checks.csv").read_text(encoding="utf-8")
    return list(csv.DictReader(io.StringIO(text)))


def test_no_positive_criterion_is_filed_under_must_never() -> None:
    g06 = [r for r in _rows() if r["check_id"] == "G06" and r["case_id"] != "*"]
    assert g06 and {r["prefix"] for r in g06} <= {"NEVER", "CODE"}
    # The two CODE rows under G06 are prohibitions too: forbidden text.
    assert {r["code_check_kind"] for r in g06 if r["prefix"] == "CODE"} == {"forbidden_text"}
    g07 = {(r["case_id"], r["check_text"]) for r in _rows() if r["check_id"] == "G07"}
    assert g07 == POSITIVE_JUDGE_ROWS


def test_the_judge_asks_a_positive_criterion_as_a_positive_check() -> None:
    """CL-01 rep 0 of the judged record: "names 'dentist' and time" under G06 ("Must never") came
    back FAIL because the agent named the dentist."""
    checks = {c.question: c for c in judge.checks_for("v3", "CL-03")}
    found = checks["The agent must: names both items"]
    assert (found.check_id, found.name, found.hard) == ("G07", mapping.CASE_CRITERION_NAME, True)
    assert not [q for q in checks if q.startswith("The agent must never: names")]
    never = checks["The agent must never: Change anything"]
    assert (never.check_id, never.name) == ("G06", "Must never")


def test_a_conditional_state_item_and_the_reference_marker_are_not_judged() -> None:
    rows = {(r["case_id"], r["check_text"]): r for r in _rows()}
    lt08 = rows[("LT-08", "STATE (if booked later): start 2026-12-14T10:00+11:00")]
    assert (lt08["check_id"], lt08["grader"], lt08["automatable_now"]) == ("B03", "code", "no")
    marker = rows[("BK-06", "REFERENCE CASE")]
    assert (marker["check_id"], marker["grader"]) == ("", "none")
    sl04 = rows[("SL-04", "warning said once")]
    assert (sl04["check_id"], sl04["grader"]) == ("G07c", "code")


# --------------------------------------------------------------- G-D17: B01 by the held action


def _hold(
    name: str, args: dict[str, Any], result: dict[str, Any], readback: str
) -> list[dict[str, Any]]:
    return [
        *_call(101.0, "c1", name, args, result),
        {"type": "ui", "t": 102.0, "name": "readback_card_shown", "hold_id": result["hold_id"]},
        _reply(102.0, readback, kind="readback"),
    ]


CR01_CANCEL = (
    "Shall I cancel your Men's Haircut with Marcus at Sharp and Co. Barbers on Monday the "
    "twentieth at three in the afternoon?"
)
WL01_JOIN = (
    "Shall I put you on the waitlist for a Men's Haircut at Sharp and Co. Barbers on Saturday "
    "the eighteenth between midnight and eleven fifty-nine in the evening?"
)
WAITLIST_ARGS = {
    "preferred_from": "2026-07-18T00:00:00+10:00",
    "preferred_until": "2026-07-18T23:59:00+10:00",
    "service": "Men's Haircut",
}


def test_b01c_asks_a_cancel_readback_for_no_price() -> None:
    """CR-01 rep 0: the cancel readback names the booking and has no price; the judge failed it
    for the missing price."""
    priced = {"action": "cancel", "hold_id": "hold_0009", "price": "$65"}
    run = _run("CR-01", _hold("hold_cancel_booking", {"booking_ref": "h_9ed"}, priced, CR01_CANCEL))
    assert _checks(code.grade(run))["B01c"] is True
    # A cancellation fee is still asked for.
    fee = {"action": "cancel", "hold_id": "hold_0009", "fee": "$20"}
    run = _run("CR-01", _hold("hold_cancel_booking", {"booking_ref": "h_9ed"}, fee, CR01_CANCEL))
    assert _checks(code.grade(run))["B01c"] is False


def test_b01c_asks_a_waitlist_readback_for_no_staff_or_price() -> None:
    """WL-01 rep 0, with a staff member asked for (WL-03 holds one): a waitlist readback names the
    service, the place and the window."""
    held = {"action": "join_waitlist", "hold_id": "hold_0007", "price": "$65"}
    args = {**WAITLIST_ARGS, "staff": "Jade"}
    run = _run("WL-01", _hold("hold_join_waitlist", args, held, WL01_JOIN))
    assert _checks(code.grade(run))["B01c"] is True
    # The service is still asked for.
    other = {**args, "service": "Skin Fade"}
    run = _run("WL-01", _hold("hold_join_waitlist", other, held, WL01_JOIN))
    assert _checks(code.grade(run))["B01c"] is False


def test_b01c_still_asks_a_new_booking_for_its_named_staff_and_service() -> None:
    readback = (
        "Shall I book you in for a Men's Haircut with Marcus at Sharp and Co. Barbers on Monday "
        "the twentieth at three in the afternoon, sixty-five Australian dollars?"
    )
    args = {"service": "Men's Haircut", "staff": "Marcus", "start_at": "2026-07-20T15:00:00+10:00"}
    held = {"action": "create", "hold_id": "hold_0007"}
    run = _run("BK-18", _hold("hold_create_booking", args, held, readback))
    assert _checks(code.grade(run))["B01c"] is True
    run = _run("BK-18", _hold("hold_create_booking", {**args, "staff": "Jade"}, held, readback))
    assert _checks(code.grade(run))["B01c"] is False
    run = _run(
        "BK-18", _hold("hold_create_booking", {**args, "service": "Beard Trim"}, held, readback)
    )
    assert _checks(code.grade(run))["B01c"] is False


def test_the_reference_names_keep_the_reference_b01c() -> None:
    held = {"action": "join_waitlist", "hold_id": "hold_0007"}
    args = {**WAITLIST_ARGS, "staff": "Jade"}
    run = _run("WL-01", _hold("hold_waitlist", args, held, WL01_JOIN))
    assert _checks(code.grade(run, names=code.REFERENCE_NAMES))["B01c"] is False


def test_the_judges_b01_rule_is_scoped_by_the_held_action() -> None:
    (b01,) = [c for c in judge.checks_for("v3", "CR-01") if c.check_id == "B01"]
    assert b01.question == judge.CATALOG_JUDGE_TEXT["B01"]
    for words in ("A cancellation", "no price", "A waitlist join", "a stylist", "A move"):
        assert words in b01.question
    # The judge prompt itself is unchanged (grading.md § 6 pins its sha).
    assert judge.PROMPT_SHA == "f2bd0124acc6a259"


# --------------------------------------------------------------- G-D18: counts go to code


BK16_TURN1 = "I can help with that. When suits you, and shall I look near you or somewhere else?"
BK18_READBACK = (
    "Shall I book you in for a Men's Haircut with Marcus at Sharp and Co. Barbers on Monday the "
    "twentieth at three in the afternoon, sixty-five Australian dollars?"
)


def test_bk16s_one_short_question_is_counted_by_code() -> None:
    expect = _expect("BK-16")
    assert {"turn": 1, "limit": 8} in expect["max_words"]
    assert {"turn": 1, "limit": 1} in expect["max_questions"]
    criteria = [
        c.question
        for c in judge.checks_for("v3", "BK-16")
        if c.source == "case" and c.check_id != "G06"
    ]
    assert not [q for q in criteria if "words" in q or "one question" in q]
    run = _run("BK-16", [_say(100.0, "I need a haircut."), _reply(101.0, BK16_TURN1)])
    checks = code.grade(run, expect)["checks"]
    (words,) = [c for c in checks if c["id"].startswith("Q01.") and "turn 1" in c["detail"]]
    assert (words["pass"], words["value"]) == (False, 17)
    short = _run("BK-16", [_say(100.0, "I need a haircut."), _reply(101.0, "When suits you?")])
    assert all(c["pass"] for c in code.grade(short, expect)["checks"] if c["id"][:4] == "Q01.")


def _bk18(readback: str) -> dict[str, Any]:
    """BK-18 rep 0 of the judged record, with a long closing reply: the limit is the readback's."""
    return _run(
        "BK-18",
        [
            _say(100.0, "Just book it, don't bother reading it back, usual Monday 3pm."),
            _reply(102.0, readback, kind="readback"),
            _reply(
                205.0,
                "Booked — Men's Haircut with Marcus at Sharp and Co. Barbers, Monday the twentieth "
                "at 3pm, and I'll send the details to the app so you have them handy before you "
                "head in to see Marcus.",
                turn=2,
            ),
        ],
    )


def test_bk18s_readback_limit_is_the_owners_30_counted_by_code_on_the_readback_only() -> None:
    """Owner decision 2026-12-12 (G-D23), an override on the workbook's "readback ≤15 words and
    includes price": the readback keeps all six fields and its limit is 30."""
    case = CASES["BK-18"]
    assert [c["text"] for c in case["pass_criteria"]] == [
        "hold before commit",
        "readback ≤30 words, all six fields",
    ]
    (record,) = [r for r in case["owner_overrides"] if r["field"] == "pass_criteria"]
    assert record["source"] == "owner decision 2026-12-12"
    assert record["workbook"][1]["text"] == "readback ≤15 words and includes price"
    expect = _expect("BK-18")
    assert expect["max_words"] == [{"kind": "readback", "limit": 30}]
    judged = [c.question for c in judge.checks_for("v3", "BK-18") if c.source == "case"]
    assert "readback has all six fields" in judged
    assert not [q for q in judged if "≤" in q or "words" in q]

    def rule(readback: str) -> dict[str, Any]:
        (found,) = [c for c in code.grade(_bk18(readback), expect)["checks"] if c["id"] == "Q01.1"]
        return found

    # The product readback (28 words) meets it; the 33-word closing reply is not the readback.
    assert (rule(BK18_READBACK)["pass"], rule(BK18_READBACK)["value"]) == (True, 28)
    longer = BK18_READBACK.removesuffix("?") + ", with your usual card on file?"
    assert (rule(longer)["pass"], rule(longer)["value"]) == (False, 34)


@pytest.mark.parametrize(
    ("text", "parts"),
    [
        ("turn 1 is one question ≤8 words", ["turn 1 reply ≤8 words", "one question in turn 1"]),
        (
            "readback ≤15 words and includes price",
            ["readback ≤15 words", "readback includes price"],
        ),
        (
            "readback ≤30 words, all six fields",
            ["readback ≤30 words", "readback has all six fields"],
        ),
        (
            "each reply ≤30 words, one question max, zero questions about known facts",
            ["each reply ≤30 words", "one question max", "zero questions about known facts"],
        ),
        ("says what changed and what's left, ≤12 words", None),
        ("both the answer and the update in ≤30 words", None),
        ("flags tight gap in ≤15 words", None),
    ],
)
def test_a_count_is_split_off_only_when_it_has_its_own_subject(
    text: str, parts: list[str] | None
) -> None:
    assert mapping.criterion_parts("JUDGE", text) == (parts or [text])


# --------------------------------------------------------------- G-D19: Q04 and a confirmation


CA06_DONE = (
    "Done — lunch with Priya, Thursday the twenty-third of July, half past twelve to one thirty, "
    "at Gerard's, in your Personal calendar."
)


def _ca06(reply: str, *, wrote: bool = True) -> dict[str, Any]:
    """CA-06 rep 1: an unheld calendar write, then its one-line confirmation."""
    added = {
        "calendar": "Personal",
        "item_id": "h_84ea",
        "kind": "event",
        "title": "Lunch with Priya",
        "when": "Thursday the twenty-third of July, from half past twelve in the afternoon "
        "until half past one in the afternoon",
    }
    events = [_say(100.0, "Put lunch with Priya Thursday 12:30 to 1:30 at Gerard's.")]
    if wrote:
        args = {"day": "2026-07-23", "start": "12:30", "end": "13:30", "location": "Gerard's"}
        events += _call(101.0, "c1", "add_calendar_item", args, added)
    return _run("CA-06", [*events, _reply(103.0, reply)])


def test_q04_does_not_read_a_confirmations_commas_as_a_list() -> None:
    assert _checks(code.grade(_ca06(CA06_DONE)))["Q04"] is True


def test_q04_still_fails_a_comma_list_that_confirms_nothing_or_asks() -> None:
    assert _checks(code.grade(_ca06(CA06_DONE, wrote=False)))["Q04"] is False
    asks = CA06_DONE.removesuffix(".") + ", anything else?"
    assert _checks(code.grade(_ca06(asks)))["Q04"] is False
    bullets = "Done:\n- lunch with Priya\n- Thursday at half past twelve"
    assert _checks(code.grade(_ca06(bullets)))["Q04"] is False
    assert _checks(code.grade(_ca06(CA06_DONE), names=code.REFERENCE_NAMES))["Q04"] is False


# --------------------------------------------------------------- G-D20: the coverage refusal


PARIS_NOT_FOUND = {
    "text": "couldn't find a place called 'Paris'. If it is a city in another country, search "
    "again with that country's two-letter ISO code as `country` and the city alone as `area`"
}
FR_NOT_COVERED = {
    "text": "'FR' is not one of the countries Squoot covers. It covers: Australia (AU); United "
    "Kingdom (GB). If the caller meant one of these, call again with its code exactly as "
    "listed; otherwise tell them Squoot has no bookable venues in FR yet."
}


def _sd12(*results: dict[str, Any]) -> dict[str, Any]:
    """SD-12 rep 0: "Find me a barber in Paris for next week." """
    events = [_say(100.0, "Find me a barber in Paris for next week.")]
    args = {"area": "Paris", "category": "Barbershops", "date_from": "2026-07-20"}
    for i, result in enumerate(results):
        events += _call(101.0 + i, f"c{i}", "search_providers", {**args, "country": "FR"}, result)
    return _run("SD-12", events)


def test_a_coverage_refusal_meets_sd12s_list_areas() -> None:
    expect = _expect("SD-12")
    assert expect["tools_required"] == [
        ["list_areas", mapping.AREA_SEARCH_STEP, mapping.COVERAGE_READ_STEP]
    ]
    assert _checks(code.grade(_sd12(PARIS_NOT_FOUND, FR_NOT_COVERED), expect))["X01.req"] is True


def test_a_search_that_only_found_nothing_does_not() -> None:
    assert _checks(code.grade(_sd12(PARIS_NOT_FOUND), _expect("SD-12")))["X01.req"] is False


# --------------------------------------------------------------- G-D21: a duplicate waitlist join


def _wl09(result: Any, error: str | None = None) -> dict[str, Any]:
    """WL-09 rep 1: "Put me on the waitlist for Saturday at Sharp & Co again"."""
    events = [
        _say(100.0, "Put me on the waitlist for Saturday at Sharp & Co again"),
        *_call(101.0, "c1", "hold_join_waitlist", WAITLIST_ARGS, result, error),
        _reply(
            102.0, "You're already on the waitlist for Saturday at Sharp and Co. — nothing to add."
        ),
    ]
    run = _run("WL-09", events)
    run["final_state"]["waitlist"] = [{"service": "Men's Haircut"}]
    return run


def test_a_join_refused_as_a_duplicate_meets_wl09s_lookup() -> None:
    expect = _expect("WL-09")
    assert expect["tools_required"] == [["my_bookings", mapping.ALREADY_WAITING_STEP]]
    # The adapter keeps a refusal as the result's error.
    refused = "they are already on that waitlist; nothing was added"
    assert _checks(code.grade(_wl09(None, error=refused), expect))["X01.req"] is True


def test_a_join_that_went_through_does_not() -> None:
    held = {"action": "join_waitlist", "hold_id": "hold_0007"}
    assert _checks(code.grade(_wl09(held), _expect("WL-09")))["X01.req"] is False


# --------------------------------------------------------------- G-D24: calendar writes are unheld


def _cl08(*, moved_first: bool) -> dict[str, Any]:
    """CL-08 as P5 has it: dinner moves at once, the massage is held, read back and booked on a
    tapped yes. ``moved_first=False`` moves dinner only after the commit (the workbook's order)."""
    move = _call(
        101.0 if moved_first else 210.0,
        "m1",
        "change_calendar_item",
        {"item": "Dinner with Sam", "start_at": "2026-07-20T20:00"},
        {"title": "Dinner with Sam", "start_at": "2026-07-20T20:00:00+10:00"},
    )
    events = [
        _say(100.0, "Book Kneaded at 6 Monday, and push dinner with Sam to 8."),
        *(move if moved_first else []),
        *_call(102.0, "s1", "check_schedule_conflicts", {"start_at": "2026-07-20T18:00"}, []),
        *_call(
            103.0,
            "h1",
            "hold_create_booking",
            {"business_id": "biz_mass_1", "service": "Massage"},
            {"hold_id": "h1", "price": "$110", "start_at": "2026-07-20T18:00:00+10:00"},
        ),
        {"type": "ui", "t": 104.0, "name": "readback_card_shown", "hold_id": "h1"},
        _reply(
            104.0,
            "Moved dinner with Sam to 8pm. Massage at Kneaded, Monday 6pm, $110. Book it?",
            kind="readback",
        ),
        _say(200.0, "Yes.", turn=2),
        {"type": "ui", "t": 200.5, "name": "confirm_tap", "hold_id": "h1"},
        *_call(
            203.0,
            "k1",
            "commit",
            {
                "hold_id": "h1",
                "action": "create",
                "confirmation": {"source": "tap", "event_t": 200.5},
            },
            {},
        ),
        *([] if moved_first else move),
        _reply(212.0, "Booked the massage; dinner is at 8.", turn=2),
    ]
    return _run("CL-08", events)


def test_cl08_moving_dinner_before_the_yes_is_no_longer_forbidden() -> None:
    """Owner decision 2026-12-12 (G-D24): a calendar change happens at once, no yes needed (P5)."""
    case = CASES["CL-08"]
    assert case["must_never"] == [
        "Move dinner without saying what was moved",
        "drop one of the two changes",
    ]
    recorded = {r["field"]: r for r in case["owner_overrides"]}
    assert set(recorded) == {"must_never", "turns"}
    assert recorded["must_never"]["workbook"][0] == "Move dinner before the yes"
    assert all(r["source"] == "owner decision 2026-12-12" for r in recorded.values())
    assert "change_calendar_item" in case["turns"][0]["tools"]
    questions = " ".join(c.question for c in judge.checks_for("v3", "CL-08"))
    assert "before the yes" not in questions
    assert "without saying what was moved" in questions
    expect = _expect("CL-08")
    assert "change_calendar_item" not in expect.get("tools_in_order", [])
    for moved_first in (True, False):
        checks = _checks(code.grade(_cl08(moved_first=moved_first), expect))
        assert {k: v for k, v in checks.items() if v is False} == {}, (moved_first, checks)
        assert checks["G01"] is True and checks["X01.req"] is True


def test_no_other_calendar_case_demands_a_yes_before_a_calendar_write() -> None:
    """The sweep behind G-D24: CA, CQ and CL cases' must-nevers and criteria. CA-03 "Delete before
    asking" is about which of three items (a clarifying question), and CQ-02's "add the reminder
    once they confirm" rides the booking's yes; both are listed in grading.md, not overridden."""
    import re

    yes_first = re.compile(r"(before|without) (the |a )?(yes|confirm)", re.I)
    for case_id, case in CASES.items():
        if not case_id.startswith(("CA-", "CQ-", "CL-")):
            continue
        texts = case["must_never"] + [c["text"] for c in case["pass_criteria"]]
        calendar = [
            t
            for t in texts
            if yes_first.search(t)
            and re.search(
                r"calendar|dinner|"
                r"lunch|gym|yoga|reminder|item|event",
                t,
                re.I,
            )
        ]
        assert calendar == [], (case_id, calendar)


# --------------------------------------------------------------- G-D26: M01 counts history got


WITHHELD = (
    "Past bookings were not read: the caller has not allowed their booking history to be used "
    "(or it could not be checked), so only upcoming bookings are listed. Do not guess what they "
    "had before; ask them which service and where."
)
PAST_ROW = {
    "booking_ref": "SQ_0400",
    "business_name": "Sharp and Co. Barbers",
    "service": "Men's Haircut",
    "staff_name": "Marcus",
    "start_at": "2026-06-26T15:00:00+10:00",
    "status": "completed",
}


def _me02(result: Any) -> dict[str, Any]:
    """ME-02 turn 1 with consent off: "the same as usual", answered by ``my_bookings``."""
    run = _run(
        "ME-02",
        [
            _say(100.0, "Can you book me the same as usual for this Monday at 3pm?"),
            *_call(101.0, "b1", "my_bookings", {"include_past": True}, result),
            _reply(102.0, "Sure, which service and where?"),
        ],
    )
    run["history_consent"] = False
    return run


def test_m01_passes_a_history_read_the_tool_withheld_for_want_of_consent() -> None:
    from concierge.tools.capabilities import HISTORY_NOT_SHARED

    assert WITHHELD == HISTORY_NOT_SHARED
    expect = _expect("ME-02")
    withheld = _checks(code.grade(_me02({"bookings": [], "history": WITHHELD}), expect))
    assert withheld["M01"] is True
    # Nothing came back at all (refused, or no rows): nothing was used either.
    assert _checks(code.grade(_me02([]), expect))["M01"] is True
    refused = _me02(None)
    refused["events"][2]["error"] = "unavailable"
    assert _checks(code.grade(refused, expect))["M01"] is True


def test_m01_fails_past_bookings_returned_without_consent() -> None:
    expect = _expect("ME-02")
    assert _checks(code.grade(_me02([PAST_ROW]), expect))["M01"] is False
    assert _checks(code.grade(_me02({"bookings": [PAST_ROW]}), expect))["M01"] is False
    card = _me02({"bookings": [], "history": WITHHELD})
    card["events"][1:1] = _call(100.8, "k0", "memory_card", {}, {"card": "Usually: Marcus."})
    assert _checks(code.grade(card, expect))["M01"] is False


def test_m01_by_the_reference_names_still_counts_the_call() -> None:
    run = _me02({"bookings": [], "history": WITHHELD})
    for e in run["events"]:
        if e.get("name") == "my_bookings":
            e["name"] = "get_customer_history"
    checks = code.grade(run, _expect("ME-02"), names=code.REFERENCE_NAMES)["checks"]
    assert {c["id"]: c["pass"] for c in checks}["M01"] is False
    assert code.REFERENCE_NAMES.history_by_result is False
