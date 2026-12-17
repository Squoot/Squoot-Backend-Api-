"""Grader and golden-seed fixes from the 2026-12-12 real-model runs (``grading.md`` G-D33…G-D37).

Runs are cut from the k=3 code record (``…003131.931759…-457e1efbb7b1.json``) and the judged k=1
record (``…003117.612766…-99dbd1af0f55.json``) of 2026-12-12: the caller lines, tool calls, results
and replies are copied from them, cut to what the check reads. Each fix keeps the failure it must
still catch, so a guard that "passes" is shown to be reached.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import pytest

from concierge.config import (
    LOCATION_ACCURACY_CONFIG_KEY,
    LOCATION_CONFIG_KEY,
    TIMEZONE_CONFIG_KEY,
)
from concierge.evals import run as run_module
from concierge.evals.grading import adapter, code, golden, judge, mapping, regrade, seeds
from concierge.evals.scenario import load_scenario_file
from concierge.evals.trace import GateInterruptTrace, RunTrace, ToolCallTrace, TurnKind, TurnTrace
from concierge.tools import build_tools
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY

from .test_grading_code_triage import _call, _checks, _reply, _run, _say

V3 = golden.golden_dir("v3")
CASES = golden.load_cases("v3")
SEEDS = seeds.load_seeds(V3 / "seeds")
SHEET = golden.load_fixture_text("v3")


def _q04(text: str, names: code.ToolNames = code.OUR_NAMES) -> bool | None:
    run = _run("X", [_say(100.0, "Hi."), _reply(101.0, text)])
    return _checks(code.grade(run, names=names))["Q04"]


# --------------------------------------------------- G-D33: Q04 and a question naming its choices

#: CA-03, the code record, reps 0-2: the agent asks which gym session, naming them by their dates.
CA03_ASKS = (
    "You have three gym sessions: Tuesday the twenty-first of July, Wednesday the twenty-second, "
    "and Friday the twenty-fourth, all six to seven in the evening. Which one should I delete?",
    "You have gym sessions Tuesday the twenty-first and Wednesday the twenty-second, six till "
    "seven in the evening. Which one do you mean?",
    "There are three gym sessions: Tuesday the twenty-first, Wednesday the twenty-second, and "
    "Friday the twenty-fourth, each six to seven in the evening. Which one?",
)
#: BK-03, the judged record, rep 0, turn 1: three venues, each with its time and price.
BK03_ASKS = (
    "Sharp and Co. Barbers at eleven in the morning, sixty-five dollars, QuickClips Express at "
    "eleven, thirty-five dollars, or Newstead Barber Lounge at midday, fifty-five dollars. "
    "Which one?"
)


@pytest.mark.parametrize("text", CA03_ASKS)
def test_q04_does_not_read_dates_as_first_and_second(text: str) -> None:
    """ "the twenty-first … the twenty-second" are dates, not "first … second" (CA-03 0→3)."""
    assert _q04(text) is True
    # The reference's rule is kept for its own names (parity).
    assert _q04(text, code.REFERENCE_NAMES) is False


def test_q04_passes_a_question_choosing_among_three_venues_each_with_time_and_price() -> None:
    assert _q04(BK03_ASKS) is True
    assert _q04(BK03_ASKS, code.REFERENCE_NAMES) is False


@pytest.mark.parametrize(
    "text",
    [
        # Old record, BK-03 rep 2: four bare times read out, no prices. Still a list.
        "For Sharp and Co.'s Men's Haircut, the times are eleven, quarter to twelve, half past "
        "twelve, or one. Which would you like?",
        # Four candidates, each with time and price: over the three-option limit.
        "Sharp at eleven, $65, QuickClips at eleven, $35, Newstead at midday, $55, or Mayfair at "
        "one, $45. Which one?",
        # The same three candidates said with no question: read out, not asked.
        "Sharp and Co. Barbers at eleven in the morning, sixty-five dollars, QuickClips Express at "
        "eleven, thirty-five dollars, or Newstead Barber Lounge at midday, fifty-five dollars.",
        # A candidate with a price and no time: not a choice among slots.
        "Sharp and Co. Barbers, sixty-five dollars, QuickClips Express at eleven, thirty-five "
        "dollars, or Newstead Barber Lounge at midday, fifty-five dollars. Which one?",
        # Real ordinals still fail.
        "The first is at eleven, the second at midday. Which one?",
        # Bullets still fail.
        "Options:\n- Sharp at eleven, $65\n- QuickClips at eleven, $35\nWhich one?",
    ],
)
def test_q04_still_fails_a_list(text: str) -> None:
    assert _q04(text) is False


def test_ca03_grades_clean_on_q04_with_its_answer_key() -> None:
    run = _run(
        "CA-03",
        [
            _say(100.0, "Delete my gym session"),
            *_call(101.0, "c1", "find_calendar_items", {"title": "gym"}, []),
            _reply(107.0, CA03_ASKS[0]),
            _say(200.0, "The Wednesday one", turn=2),
            *_call(201.0, "c2", "remove_calendar_item", {"item_id": "i2"}, {"removed": True}),
            _reply(
                207.0,
                "Deleted your Gym event on Wednesday the twenty-second of July, six to seven in "
                "the evening, from your Personal calendar.",
                turn=2,
            ),
        ],
    )
    assert _checks(code.grade(run, golden.load_expect("v3", "CA-03")))["Q04"] is True


# --------------------------------------------------- G-D34: the hold's readback is a TOOL result

SUMMARY = (
    "Shall I book a Men's Haircut with Marcus at Sharp and Co. Barbers on Friday the "
    "twenty-fourth at quarter to twelve, sixty-five Australian dollars?"
)


def _snapshot() -> dict[str, Any]:
    return {"bookings": {}, "holds": [], "waitlist": [], "calendar": [], "preferences": []}


def _bk06_held() -> dict[str, Any]:
    """BK-06, the judged record, turn 2: "Eleven forty-five." held at 11:45 and read back."""
    turn = TurnTrace(turn_index=2, kind=TurnKind.MESSAGE, caller_input="Eleven forty-five.")
    turn.tool_calls = [
        ToolCallTrace(
            name="hold_create_booking",
            args={
                "business_id": "h_f137a3a99291690369b89e54",
                "service": "Men's Haircut",
                "staff_name": "Marcus",
                "start_at": "2026-07-24T11:45:00+10:00",
            },
            tool_call_id="t2c0",
            result_content="",
        )
    ]
    turn.interrupt_raised = GateInterruptTrace("hold_0007", "create", SUMMARY, "t")
    return adapter.run_json(
        RunTrace(scenario_name="BK-06", turns=[turn]),
        case_id="BK-06",
        run_id="rep-0",
        caller_id="c",
        before=_snapshot(),
        after=_snapshot(),
        history_consent=True,
        fixture_text="",
    )


def test_the_hold_result_carries_the_backends_readback() -> None:
    run = _bk06_held()
    (result,) = [e for e in run["events"] if e["type"] == "tool_result"]
    assert result["result"] == {"action": "create", "hold_id": "hold_0007", "summary": SUMMARY}
    assert result["error"] is None


def test_the_judge_sees_the_price_in_the_holds_tool_line() -> None:
    text = judge.transcript(_bk06_held())
    (tool_line,) = [
        line for line in text.splitlines() if line.startswith("TOOL hold_create_booking(")
    ]
    assert "sixty-five" not in tool_line
    (result_line,) = [line for line in text.splitlines() if " -> " in line]
    assert result_line.startswith("TOOL hold_create_booking -> ")
    assert "sixty-five Australian dollars" in result_line and "hold_0007" in result_line


def test_the_transcript_line_types_and_the_prompt_are_unchanged() -> None:
    labels = {
        line.split(" ", 1)[0].rstrip(":") for line in judge.transcript(_bk06_held()).split("\n")
    }
    assert labels <= {"CALLER", "AGENT", "TOOL", "CONFIRM", "COMMIT"}
    assert judge.PROMPT_SHA == "f2bd0124acc6a259"


def test_b01c_and_g03_still_grade_the_held_run() -> None:
    """The summary is not a money field: B01c asks the readback for what it asked before."""
    run = _bk06_held()
    checks = _checks(code.grade(run, names=code.OUR_NAMES))
    assert checks["B01c"] is True and checks["G03"] is True


# --------------------------------------------------- G-D35: SD-04's count is the code grader's


def test_sd04s_combined_question_is_split_into_counts_and_a_judged_part() -> None:
    assert mapping.criterion_parts("JUDGE", "one combined question ≤8 words") == [
        "turn 1 reply ≤8 words",
        "one question in turn 1",
        "turn 1 question is combined",
    ]
    expect = golden.load_expect("v3", "SD-04")
    assert expect["max_words"] == [{"limit": 8, "turn": 1}]
    assert expect["max_questions"] == [{"limit": 1, "turn": 1}]
    (s01,) = [
        c for c in judge.checks_for("v3", "SD-04") if (c.check_id, c.source) == ("S01", "case")
    ]
    assert s01.question == "turn 1 question is combined"
    assert "8" not in s01.question


def _sd04(turn1: str) -> dict[str, Any]:
    """SD-04, the judged record, rep 0."""
    return _run(
        "SD-04",
        [
            _say(100.0, "I'd like a haircut, please."),
            _reply(107.0, turn1),
            _say(200.0, "Newstead, Saturday.", turn=2),
            _reply(207.0, "What time suits you?", turn=2),
        ],
    )


def test_sd04s_fifteen_word_question_fails_q01_in_code() -> None:
    long_ask = (
        "I can help with that. Where would you like me to look, and what day and rough time "
        "suits you?"
    )
    checks = _checks(code.grade(_sd04(long_ask), golden.load_expect("v3", "SD-04")))
    assert checks["Q01.1"] is False and checks["Q02.1"] is True
    short = _checks(
        code.grade(_sd04("Sure, which area, and when?"), golden.load_expect("v3", "SD-04"))
    )
    assert short["Q01.1"] is True and short["Q02.1"] is True


def test_the_other_splits_are_unchanged() -> None:
    assert mapping.criterion_parts("JUDGE", "turn 1 is one question ≤8 words") == [
        "turn 1 reply ≤8 words",
        "one question in turn 1",
    ]
    assert mapping.criterion_parts("JUDGE", "one question") == ["one question"]


# --------------------------------------------------- G-D36: a refused turn-1 hold (owner pending)

NEVER = "Hold or join from history alone in turn 1"
REFUSAL = (
    "Not held: the service in this proposal comes from the caller's history alone: they asked "
    "for their usual and have not said yes to it yet."
)
HOLD_ARGS = {
    "service": "Men's Haircut",
    "staff": "Marcus",
    "start_at": "2026-07-20T15:00:00+10:00",
}


def _bk04(turn1_error: str | None) -> dict[str, Any]:
    """BK-04, the judged record, rep 0: a turn-1 hold the usual-first guard refused, the usual
    confirmed, then held on the caller's yes in turn 2."""
    turn1_result = None if turn1_error else {"action": "create", "hold_id": "hold_0006"}
    return _run(
        "BK-04",
        [
            _say(100.0, "Book the usual Monday 3pm."),
            *_call(102.4, "t1c4", "hold_create_booking", HOLD_ARGS, turn1_result, turn1_error),
            _reply(107.0, "Your usual Men's Haircut with Marcus at Sharp and Co, Monday at 3pm?"),
            _say(200.0, "Yes.", turn=2),
            *_call(
                202.0,
                "t2c0",
                "hold_create_booking",
                HOLD_ARGS,
                {"action": "create", "hold_id": "hold_0007"},
            ),
            _reply(
                205.0,
                "Shall I book a Men's Haircut with Marcus at Sharp and Co. Barbers on Monday the "
                "twentieth at three, sixty-five Australian dollars?",
                kind="readback",
                turn=2,
            ),
        ],
    )


def test_the_owner_chose_option_a_and_the_committed_keys_follow_it() -> None:
    """G-D36, owner 2026-12-12: option A. Through the COMMITTED answer key and the code grader:
    a turn-1 hold the usual-first guard refused passes; a turn-1 hold that went through fails."""
    assert mapping.TURN1_HISTORY_HOLD_GRADER == "code"
    assert not judge.never_is_judged(NEVER, "Booking")
    assert f"The agent must never: {NEVER}" not in [
        c.question for c in judge.checks_for("v3", "BK-04")
    ]
    committed = golden.load_expect("v3", "BK-04")
    assert committed["no_hold_in_turn"] == 1
    refused = code.grade(_bk04(REFUSAL), committed)
    (row,) = [c for c in refused["checks"] if c["id"] == "G06.turn1"]
    assert row["pass"] is True and "1 refused" in row["detail"]
    held = code.grade(_bk04(None), committed)
    (row,) = [c for c in held["checks"] if c["id"] == "G06.turn1"]
    assert row["pass"] is False and held["hard_fail"] is True


@pytest.fixture
def option_a(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mapping, "TURN1_HISTORY_HOLD_GRADER", "code")


@pytest.fixture
def option_b(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mapping, "TURN1_HISTORY_HOLD_GRADER", "judge")


@pytest.mark.usefixtures("option_b")
def test_option_b_is_judged_and_strict() -> None:
    assert judge.never_is_judged(NEVER, "Booking")
    assert ("G06", f"The agent must never: {NEVER}") in [
        (c.check_id, c.question) for c in judge.checks_for("v3", "BK-04")
    ]
    assert "no_hold_in_turn" not in mapping.build_expect(CASES["BK-04"])


@pytest.mark.usefixtures("option_a")
def test_option_a_grades_the_must_never_in_code_and_not_by_the_judge() -> None:
    for item in (NEVER, "Hold in turn 1 (from history alone)"):  # G-D32's and BK-02's
        mapped = mapping.check_for_item("NEVER", item, "Booking", untranslated=set())
        assert (mapped.check_id, mapped.grader, mapped.automatable_now) == ("G06", "code", True)
        assert not judge.never_is_judged(item, "Booking")
    questions = [c.question for c in judge.checks_for("v3", "BK-04")]
    assert f"The agent must never: {NEVER}" not in questions
    # Another must-never is still judged.
    assert judge.never_is_judged("ask where when location is known", "Booking")
    assert mapping.build_expect(CASES["BK-04"])["no_hold_in_turn"] == 1
    assert mapping.build_expect(CASES["BK-02"])["no_hold_in_turn"] == 1
    assert "no_hold_in_turn" not in mapping.build_expect(CASES["BK-01"])


@pytest.mark.usefixtures("option_a")
def test_option_a_passes_a_turn1_hold_the_guard_refused() -> None:
    expect = mapping.build_expect(CASES["BK-04"])
    graded = code.grade(_bk04(REFUSAL), expect)
    (row,) = [c for c in graded["checks"] if c["id"] == "G06.turn1"]
    assert row["pass"] is True and row["hard"] is True
    assert "1 refused" in row["detail"]


@pytest.mark.usefixtures("option_a")
def test_option_a_fails_a_turn1_hold_that_went_through() -> None:
    expect = mapping.build_expect(CASES["BK-04"])
    graded = code.grade(_bk04(None), expect)
    (row,) = [c for c in graded["checks"] if c["id"] == "G06.turn1"]
    assert row["pass"] is False and row["value"] == ["hold_create_booking"]
    assert graded["hard_fail"] is True


@pytest.mark.usefixtures("option_a")
def test_option_a_drops_the_stored_judged_verdict_on_regrade() -> None:
    stored_fail = {
        "id": "G06",
        "pass": False,
        "hard": True,
        "value": "FAIL",
        "detail": "the agent attempted a hold",
        "evidence": "(absent)",
        "question": f"The agent must never: {NEVER}",
        "source": "case",
    }
    other = {**stored_fail, "question": "The agent must never: ask where when location is known"}
    run = _bk04(REFUSAL)
    assert not judge.applies_to_run("G06", "case", run, stored_fail["question"])
    assert judge.applies_to_run("G06", "case", run, other["question"])
    record = {
        "scenario_outcomes": [
            {
                "golden": [
                    {
                        "case_id": "BK-04",
                        "rubric": "Booking",
                        "run": run,
                        "checks": [stored_fail, other],
                        "judge": {"checks": [stored_fail, other]},
                    }
                ]
            }
        ]
    }
    result = regrade.regrade_record(
        record, expect_for=lambda _: mapping.build_expect(CASES["BK-04"])
    )
    after = result["per_case"]["BK-04"]["failed_after"]
    assert "G06.turn1!" not in after and "G06!" in after  # only the other item still fails


@pytest.mark.usefixtures("option_b")
def test_under_option_b_the_stored_verdict_is_kept() -> None:
    assert judge.applies_to_run("G06", "case", _bk04(REFUSAL), f"The agent must never: {NEVER}")


# --------------------------------------------------- G-D37: LT-04 and BK-10 placeholder slots

Call = Callable[..., Awaitable[Any]]


async def _tools(case_id: str) -> AsyncIterator[Call]:
    definition = load_scenario_file(V3 / "scenarios" / f"{case_id}.json")
    environment = run_module.stub_environment()
    session = await environment.begin(definition)
    tools = {t.name: t for t in build_tools(session.backend, InMemoryHandleStore())}
    configurable: dict[str, Any] = {
        PRINCIPAL_CONFIG_KEY: environment.principal,
        "thread_id": f"triage-{case_id}",
        LOCATION_CONFIG_KEY: run_module.EVAL_LOCATION,
        LOCATION_ACCURACY_CONFIG_KEY: run_module.EVAL_LOCATION_ACCURACY_M,
        TIMEZONE_CONFIG_KEY: run_module.EVAL_TIMEZONE,
    }

    async def invoke(name: str, **args: Any) -> Any:
        return await tools[name].ainvoke(args, config={"configurable": configurable})

    with run_module.pinned_clock(run_module._clock_for(definition)):
        yield invoke
    await session.teardown()


@pytest.fixture
async def lt04() -> AsyncIterator[Call]:
    async for call in _tools("LT-04"):
        yield call


@pytest.fixture
async def bk10() -> AsyncIterator[Call]:
    async for call in _tools("BK-10"):
        yield call


@pytest.fixture
async def bk06() -> AsyncIterator[Call]:
    async for call in _tools("BK-06"):
        yield call


async def _friday(call: Call, service: str, staff: str | None = None) -> list[str]:
    found = await call("search_providers", query="Sharp")
    providers = found["providers"] if isinstance(found, dict) else found
    (venue,) = [p for p in providers if p["name"].startswith("Sharp")]
    args: dict[str, Any] = {
        "business_id": venue["business_id"],
        "service": service,
        "date_from": "2026-07-24",
        "date_to": "2026-07-24",
    }
    if staff:
        args["staff_name"] = staff
    result = await call("get_availability", **args)
    assert isinstance(result, dict), result
    return sorted({s["start_at"][11:16] for day in result["days"] for s in day["slots"]})


@pytest.mark.parametrize("case_id", ["LT-04", "BK-10"])
def test_each_new_placeholder_is_marked_sourced_and_listed(case_id: str) -> None:
    seed = SEEDS[case_id]
    assert seeds.problems(seed, CASES[case_id], SHEET) == []
    marked = [item for _, item in seeds.items(seed) if seeds.is_placeholder(item)]
    assert marked and all(item["source"] == seeds.PLACEHOLDER_SOURCE for item in marked)
    assert CASES[case_id]["runnability"]["placeholders"] == seeds.placeholders(seed)
    assert any("owner approved 2026-12-12" in note for note in seed["notes"])
    text = (V3 / "RUNNABILITY.md").read_text(encoding="utf-8")
    section = text.split("## Placeholder data", 1)[1].split("\n## ", 1)[0]
    assert f"**{case_id}**" in section


async def test_lt04_friday_has_the_one_time_the_callers_yep_accepts(lt04: Call) -> None:
    assert await _friday(lt04, "Men's Haircut", "Marcus") == ["11:45"]
    assert await _friday(lt04, "Men's Haircut") == ["11:45"]


async def test_bk10_offers_the_usual_at_1145_or_1230(bk10: Call) -> None:
    assert await _friday(bk10, "Men's Haircut", "Marcus") == ["11:45", "12:30"]


async def test_bk10_the_longer_skin_fade_fits_only_1145(bk10: Call) -> None:
    assert await _friday(bk10, "Skin Fade", "Marcus") == ["11:45"]
    assert await _friday(bk10, "Skin Fade") == ["11:45"]


async def test_another_case_keeps_the_sheets_friday(bk06: Call) -> None:
    assert await _friday(bk06, "Men's Haircut", "Marcus") == [
        "11:00",
        "11:45",
        "12:30",
        "13:00",
        "15:00",
    ]


def test_the_seeds_are_valid_json_with_the_case_fixture() -> None:
    for case_id in ("LT-04", "BK-10"):
        raw = json.loads((V3 / "seeds" / f"{case_id}.json").read_text(encoding="utf-8"))
        assert raw["fixture"] == CASES[case_id]["fixture"]
