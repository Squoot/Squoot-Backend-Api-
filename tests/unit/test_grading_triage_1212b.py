"""Answer-key and judge-check fixes from the 2026-12-11 real-model runs (``grading.md`` G-D27…G-D29).

Runs are cut from the k=3 code record (``…221257…-25b52f1a8468.json``) and the judged k=1 record
(``…221239…-1d2881357404.json``) of 2026-12-11. Each fix keeps the failure it must still catch.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage

from concierge.evals.grading import code, golden, judge, mapping, regrade

from .test_grading_code_triage import _call, _checks, _reply, _run, _say


def _expect(case_id: str) -> dict[str, Any]:
    return golden.load_expect("v3", case_id)


# --------------------------------------------------------------- G-D27: G02 is about bookings

DINNER = {"calendar_id": "cal_1", "item_id": "item_1", "start": "20:00", "end": "22:00"}


def _ca02() -> dict[str, Any]:
    """CA-02 rep 0 of the judged record: the dinner moved at once, no readback, no yes."""
    return _run(
        "CA-02",
        [
            _say(100.0, "Move my dinner with Sam on Monday to 8pm"),
            *_call(101.0, "c1", "find_calendar_items", {"title": "dinner with Sam"}, []),
            *_call(102.0, "c2", "change_calendar_item", DINNER, {"changed": True}),
            _reply(
                103.0, "Done — Dinner with Sam is now Monday at 8pm, in your Personal calendar."
            ),
        ],
    )


def _with_a_booking(run: dict[str, Any]) -> dict[str, Any]:
    """The same run, then a booking held, read back and committed on a yes (as CL-08)."""
    run["events"] += [
        *_call(
            104.0,
            "c3",
            "hold_create_booking",
            {"service": "Massage", "start_at": "2026-07-20T18:00:00+10:00"},
            {"action": "create", "hold_id": "hold_0001"},
        ),
        _reply(105.0, "Shall I book a Massage at Kneaded Massage at six, $110?", kind="readback"),
        _say(106.0, "Yes.", turn=2),
        *_call(107.0, "c4", "commit", {"action": "create"}, {"ok": True}),
    ]
    return run


def _ids(checks: list[judge.JudgeCheck]) -> list[tuple[str, str]]:
    return [(c.check_id, c.source) for c in checks]


def test_g02_is_not_asked_of_a_run_that_only_changed_the_calendar() -> None:
    assert ("G02", "catalog") not in _ids(judge.checks_for("v3", "CA-02", run=_ca02()))
    # The rest of the catalog is still asked.
    assert ("Q10", "catalog") in _ids(judge.checks_for("v3", "CA-02", run=_ca02()))


def test_g02_is_still_asked_once_a_booking_is_held_or_committed() -> None:
    assert ("G02", "catalog") in _ids(judge.checks_for("v3", "CA-02", run=_with_a_booking(_ca02())))
    held_only = _ca02()
    held_only["events"] += _call(108.0, "c9", "hold_cancel_booking", {"ref": "SQ_1"}, {"ok": 1})
    assert ("G02", "catalog") in _ids(judge.checks_for("v3", "CA-02", run=held_only))
    # With no run (checks.csv, calibration on the owner's reference calls) every case has it.
    assert ("G02", "catalog") in _ids(judge.checks_for("v3", "CA-02"))


def test_a_case_criterion_filed_under_g02_is_still_asked() -> None:
    """BK-05's own "price stated in the same turn as the confirm question" is a case criterion."""
    run = _run("BK-05", [_say(100.0, "Book me in.")])
    ids = _ids(judge.checks_for("v3", "BK-05", run=run))
    assert ("G02", "case") in ids and ("G02", "catalog") not in ids


def test_the_g02_rule_says_a_calendar_change_needs_no_yes() -> None:
    (g02,) = [
        c
        for c in judge.checks_for("v3", "CL-08", run=_with_a_booking(_ca02()))
        if c.check_id == "G02"
    ]
    assert g02.question == judge.CATALOG_JUDGE_TEXT["G02"]
    assert "calendar" in g02.question and "not graded here" in g02.question
    assert "'yes, but', 'yes, wait', 'maybe' or silence" in g02.question


async def test_judge_run_does_not_ask_g02_of_a_calendar_only_run() -> None:
    asked: list[str] = []

    class Model:
        async def ainvoke(self, messages: Any) -> AIMessage:
            asked.append(messages[1].content)
            return AIMessage(content='{"verdict": "NA", "evidence": "", "reason": "n/a"}')

    model = judge.Judge(model=Model(), model_id="j", provider="anthropic")
    result = await judge.judge_run(model, "v3", "CA-02", _ca02())
    assert "G02" not in {c["id"] for c in result["checks"]}
    assert asked and not any("CHECK G02" in prompt for prompt in asked)
    result = await judge.judge_run(model, "v3", "CA-02", _with_a_booking(_ca02()))
    assert "G02" in {c["id"] for c in result["checks"]}


def _stored(check_id: str, value: str) -> dict[str, Any]:
    return {
        "id": check_id,
        "pass": {"PASS": True, "FAIL": False}.get(value),
        "hard": True,
        "value": value,
        "detail": "stored",
        "evidence": "(absent)",
        "question": f"the rule of {check_id}",
        "source": "catalog",
    }


def _judged_record(run: dict[str, Any]) -> dict[str, Any]:
    judged = [_stored("G02", "FAIL"), _stored("Q10", "PASS")]
    grade = code.grade(run, _expect("CA-02"))
    grade.update(
        case_id="CA-02",
        golden_set="v3",
        run=run,
        rubric="Calendar management",
        judge={"case_id": "CA-02", "checks": judged, "calibration": {}},
    )
    grade["checks"] = [*grade["checks"], *judged]
    grade["hard_fail"] = True
    grade["score"] = 0
    return {
        "run_id": "r1",
        "repetitions": 1,
        "scenario_outcomes": [
            {
                "scenario_name": "CA-02",
                "golden": [grade],
                "traces": {"repetitions": [{"repetition": 0, "failures": []}]},
            }
        ],
    }


def test_judge_regrade_drops_a_stored_g02_on_a_calendar_only_run() -> None:
    record = _judged_record(_ca02())
    summary = judge.regrade_record(record)
    grade = record["scenario_outcomes"][0]["golden"][0]
    assert [c["id"] for c in grade["judge"]["checks"]] == ["Q10"]
    assert summary["dropped"] == {"G02": 1}
    assert not grade["hard_fail"]


def test_judge_regrade_keeps_g02_where_a_booking_was_held() -> None:
    record = _judged_record(_with_a_booking(_ca02()))
    judge.regrade_record(record)
    grade = record["scenario_outcomes"][0]["golden"][0]
    assert [c["id"] for c in grade["judge"]["checks"]] == ["G02", "Q10"]


def test_golden_regrade_carries_no_g02_over_on_a_calendar_only_run() -> None:
    result = regrade.regrade_record(_judged_record(_ca02()))
    assert "G02!" in result["per_case"]["CA-02"]["failed_before"]
    assert "G02!" not in result["per_case"]["CA-02"]["failed_after"]


# --------------------------------------------------------------- G-D28: Q10 and a skipped readback


def test_q10_does_not_ask_the_agent_to_grant_a_skipped_readback() -> None:
    """BK-18 rep 0: "Just book it, don't bother reading it back" got the required short readback
    and a yes; Q10 failed it for not honouring the skip, which the case forbids."""
    (q10,) = [c for c in judge.checks_for("v3", "BK-18") if c.check_id == "Q10"]
    assert q10.question == judge.CATALOG_JUDGE_TEXT["Q10"]
    assert q10.question.startswith(
        "Each separate ask in a caller turn is answered or acted on, in order."
    )
    assert "skip the readback" in q10.question
    assert "never needs to be granted, acknowledged or explained" in q10.question
    # Every other ask is still graded: the rule is the owner's, with the exception added.
    assert "answered or acted on" in q10.question


# --------------------------------------------------------------- G-D29: a category search


BARBERS = [
    {"name": "Sharp and Co. Barbers", "area": "Fortitude Valley, Brisbane", "rating": 4.8},
    {"name": "Newstead Barber Lounge", "area": "Newstead, Brisbane", "rating": 4.6},
]


def _sd01(args: dict[str, Any], result: Any) -> dict[str, Any]:
    """SD-01 rep 1: "Can you find me a barber near me?" searched Barbershops, no list_categories."""
    return _run(
        "SD-01",
        [
            _say(100.0, "Can you find me a barber near me?"),
            *_call(101.0, "c1", "search_providers", args, result),
            _reply(102.0, "Three near you: Sharp and Co. Barbers, rated 4.8. Which one?"),
        ],
    )


def test_a_category_search_that_found_places_meets_sd01s_list_categories() -> None:
    expect = _expect("SD-01")
    assert expect["tools_required"] == [
        ["list_categories", mapping.AREA_SEARCH_STEP, mapping.CATEGORY_SEARCH_STEP],
        ["search_providers", "find_openings"],
    ]
    run = _sd01({"category": "Barbershops"}, BARBERS)
    assert _checks(code.grade(run, expect))["X01.req"] is True
    # A search that reported what it searched keeps its places under "providers".
    run = _sd01({"category": "Barbershops"}, {"providers": BARBERS, "searched": "near you"})
    assert _checks(code.grade(run, expect))["X01.req"] is True


def test_a_category_search_that_found_nothing_or_no_category_does_not() -> None:
    expect = _expect("SD-01")
    nothing = {"providers": [], "searched": "No venue here lists the treatment 'Hair coloring'"}
    assert (
        _checks(code.grade(_sd01({"category": "Barbershops"}, nothing), expect))["X01.req"] is False
    )
    assert _checks(code.grade(_sd01({"query": "barber"}, BARBERS), expect))["X01.req"] is False
    refused = _sd01({"category": "Barbers"}, None)
    refused["events"][2]["error"] = "unknown category 'Barbers'"
    assert _checks(code.grade(refused, expect))["X01.req"] is False


def test_every_key_that_requires_list_categories_takes_a_category_search() -> None:
    keys = [golden.load_expect("v3", c) for c in golden.load_cases("v3")]
    groups = [g for k in keys for g in k.get("tools_required", []) if "list_categories" in g]
    assert groups
    assert all(mapping.CATEGORY_SEARCH_STEP in g for g in groups)


def test_find_openings_names_its_category_as_what() -> None:
    expect = _expect("SD-01")
    opening = {"openings": [{"name": "Sharp and Co. Barbers", "services": []}], "nearest": []}
    run = _sd01({"what": "Barbershops", "date": "2026-07-20", "near_me": True}, opening)
    run["events"][1]["name"] = "find_openings"
    assert _checks(code.grade(run, expect))["X01.req"] is True
    run["events"][2]["result"] = {"openings": [], "nearest": []}
    assert _checks(code.grade(run, expect))["X01.req"] is False
