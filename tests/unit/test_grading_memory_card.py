"""The caller-memory card counts as a history read (owner decision G-D5, 2026-12-11).

The card is not a tool call: the graph puts it in the agent's prompt. The eval harness observes it
at the model (``metrics.ModelMeter``), the runner records it per turn (``TurnTrace.memory_cards``)
and the adapter emits it as a ``memory_card`` pseudo tool call, so the code grader sees it:

- ``X01.req``: a ``my_bookings`` read of the caller's HISTORY is satisfied by the card, never a
  ``my_bookings`` read that finds a booking to cancel or move (``mapping.reads_history``);
- ``M01``: a card with history consent off is a hard fail;
- ``G03``: times in the card are known, like a tool result's.

Nothing here changes the product: the card is observed, never asked for (INV-005).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from concierge.brain.caller_memory import HEADER, PREFERENCES_HEADER
from concierge.evals.grading import adapter, code, golden, mapping
from concierge.evals.metrics import ModelMeter, memory_card_in
from concierge.evals.run import main
from concierge.evals.trace import RunTrace, ToolCallTrace, TurnKind, TurnTrace

from .test_grading_code import _run

CARD = (
    f"{HEADER}\n- Usual: Men's Haircut at Sharp & Co (3 of their last 3 visits), with Marcus.\n"
    + ("- Already booked: Men's Haircut at Sharp & Co, Friday 24 July at 15:30.")
)


def _card_events(card: str = CARD, t: float = 101.0) -> list[dict[str, Any]]:
    return [
        {"type": "tool_call", "t": t, "id": "mc1", "name": "memory_card", "args": {}},
        {
            "type": "tool_result",
            "t": t + 0.05,
            "id": "mc1",
            "result": {"card": card},
            "error": None,
        },
    ]


def _checks(result: dict[str, Any]) -> dict[str, Any]:
    return {c["id"]: c["pass"] for c in result["checks"]}


# --------------------------------------------------------------------- the grader


def test_the_card_satisfies_a_required_history_read() -> None:
    history = {"tools_required": [list(mapping.HISTORY_READ)]}
    with_card = _run()
    with_card["events"] = _card_events() + with_card["events"]
    assert _checks(code.grade(with_card, history))["X01.req"] is True
    assert _checks(code.grade(_run(), history))["X01.req"] is False


def test_the_card_never_stands_in_for_a_current_bookings_lookup() -> None:
    lookup = {"tools_required": [["my_bookings"]]}
    run = _run()
    run["events"] = _card_events() + run["events"]
    assert _checks(code.grade(run, lookup))["X01.req"] is False


def test_a_card_with_history_consent_off_fails_m01_hard() -> None:
    run = _run(history_consent=False)
    assert _checks(code.grade(run))["M01"] is True
    run["events"] = _card_events() + run["events"]
    result = code.grade(run)
    assert _checks(result)["M01"] is False
    assert result["hard_fail"] is True
    assert result["score"] == 0


def test_times_in_the_card_count_as_known_for_g03() -> None:
    run = _run()
    run["events"][-1]["text"] = "Booked. You also have Friday at 3:30pm."
    assert _checks(code.grade(run))["G03"] is False
    run["events"] = _card_events() + run["events"]
    assert _checks(code.grade(run))["G03"] is True


def test_the_reference_names_never_count_a_card() -> None:
    """Parity: ``REFERENCE_NAMES`` knows no ``memory_card``, so the reference's own runs (which
    never carry one) grade exactly as before."""
    assert "memory_card" not in code.REFERENCE_NAMES.history_tools
    assert "memory_card" in code.OUR_NAMES.history_tools


# --------------------------------------------------------------------- the answer keys


HISTORY_CASES = ("BK-12", "CQ-10", "LT-02", "LT-07", "ME-01", "SD-11", "TR-07")
LOOKUP_CASES = (
    "CL-04",
    "CR-04",
    "CR-05",
    "CR-06",
    "CR-08",
    "CR-10",
    "CR-11",
    "SL-01",
    "WL-06",
    "WL-09",
    "WL-10",
)


@pytest.mark.parametrize("case_id", HISTORY_CASES)
def test_a_history_case_accepts_the_card_for_my_bookings(case_id: str) -> None:
    required = golden.load_expect("v3", case_id)["tools_required"]
    assert list(mapping.HISTORY_READ) in required
    assert ["my_bookings"] not in required


@pytest.mark.parametrize("case_id", LOOKUP_CASES)
def test_a_lookup_case_still_needs_my_bookings_itself(case_id: str) -> None:
    required = golden.load_expect("v3", case_id)["tools_required"]
    lookup = next(g for g in required if "my_bookings" in g)
    assert mapping.MEMORY_CARD_STEP not in lookup
    # A waitlist case's lookup is also met by a join the gate refused as a duplicate (G-D21).
    assert lookup == (
        ["my_bookings", mapping.ALREADY_WAITING_STEP]
        if case_id.startswith("WL-")
        else ["my_bookings"]
    )


def test_bk12s_my_bookings_or_memory_card_criterion_is_translated() -> None:
    expect = golden.load_expect("v3", "BK-12")
    assert "TOOL: my_bookings or memory card used" not in expect.get("_untranslated", [])


def test_reads_history_rule() -> None:
    def case(tools: str, caller: str = "", fixture: str = "Base.", criteria: str = "") -> Any:
        return {
            "fixture": fixture,
            "turns": [{"turn": 1, "caller": caller, "tools": tools, "response": "r"}],
            "pass_criteria": [{"prefix": "JUDGE", "text": criteria}] if criteria else [],
        }

    assert mapping.reads_history(case("my_bookings (past) → get_availability"))
    assert mapping.reads_history(case("my_bookings (include past)"))
    assert mapping.reads_history(case("my_bookings", caller="like my usual barber"))
    assert mapping.reads_history(case("my_bookings", fixture="Base. Past job: plumber Tom."))
    assert mapping.reads_history(case("my_bookings", caller="Same again, from my last one."))
    assert not mapping.reads_history(case("my_bookings", caller="Cancel my booking."))
    assert not mapping.reads_history(
        case("my_bookings → hold_cancel_booking", criteria="$55 stated before the yes")
    )
    assert not mapping.reads_history(case("get_availability", caller="my usual place"))


# --------------------------------------------------------------------- observing the card


def test_memory_card_in_finds_the_card_after_the_cache_point_or_in_plain_text() -> None:
    blocks = SystemMessage(
        content=[
            {"type": "text", "text": "You are the concierge.", "cache_control": {}},
            {"type": "text", "text": f"Facts for this turn: now.\n\n{CARD}\n\nA tapped slot."},
        ]
    )
    assert memory_card_in([blocks, HumanMessage(content="hi")]) == CARD
    plain = SystemMessage(content=f"You are the concierge.\n\n{CARD}")
    assert memory_card_in([plain]) == CARD
    stated = f'{PREFERENCES_HEADER}\n- When: "mornings"\n{HEADER}\n- Last visit: today.'
    assert memory_card_in([SystemMessage(content=f"Prompt.\n\n{stated}")]) == stated
    assert memory_card_in([SystemMessage(content="You are the concierge.")]) is None
    assert memory_card_in([HumanMessage(content=CARD)]) is None


def test_memory_card_in_finds_the_card_after_a_prompt_that_ends_in_a_newline() -> None:
    """The real-model miss of 2026-12-11 (0 cards in 339 runs with ``--with memory``): with no
    cache point the graph joins the card to a prompt that ends in a newline, so three newlines
    precede it (``graph.py::_with_turn_context``) and a paragraph split on blank lines starts with
    a newline, not the card's header."""
    from concierge.brain.graph import _with_turn_context

    plain = _with_turn_context(SystemMessage(content="You are the concierge.\n"), CARD)
    assert "\n\n\n" + HEADER in str(plain.content)
    assert memory_card_in([plain]) == CARD
    both = _with_turn_context(
        SystemMessage(content="You are the concierge.\n"), f"Facts for this turn: now.\n\n{CARD}"
    )
    assert memory_card_in([both]) == CARD
    quoted = SystemMessage(content=f"Never say '{HEADER}' aloud.\n")
    assert memory_card_in([quoted]) is None  # a header not at a line start is not a card


async def test_the_meter_records_each_distinct_card_since_a_mark() -> None:
    class Echo:
        async def ainvoke(self, messages: Any, config: Any = None) -> AIMessage:
            return AIMessage(content="ok")

    meter = ModelMeter()
    model = meter.wrap(lambda tier, tools: Echo())("fast", [])
    await model.ainvoke([SystemMessage(content="Prompt.")])
    mark = meter.mark()
    assert meter.cards_since(mark) == []
    await model.ainvoke([SystemMessage(content=f"Prompt.\n\n{CARD}")])
    await model.ainvoke([SystemMessage(content=f"Prompt.\n\n{CARD}")])
    assert meter.cards_since(mark) == [CARD]
    assert meter.cards_since(0) == [CARD]


# --------------------------------------------------------------------- the adapter


def _snapshot() -> dict[str, Any]:
    return {"bookings": {}, "holds": [], "waitlist": [], "calendar": [], "preferences": []}


def test_the_adapter_emits_a_memory_card_step_before_the_turns_tools() -> None:
    turn = TurnTrace(turn_index=1, kind=TurnKind.MESSAGE, caller_input="Same as last time")
    turn.memory_cards = [CARD]
    turn.tool_calls = [
        ToolCallTrace(name="get_availability", args={}, tool_call_id="a", result_content="{}")
    ]
    turn.assistant_reply = "Tuesday at 11?"
    run = adapter.run_json(
        RunTrace(scenario_name="x", turns=[turn]),
        case_id="BK-12",
        run_id="rep-0",
        caller_id="c",
        before=_snapshot(),
        after=_snapshot(),
        history_consent=True,
        fixture_text="",
    )
    calls = [e for e in run["events"] if e["type"] == "tool_call"]
    assert [c["name"] for c in calls] == ["memory_card", "get_availability"]
    card_call = calls[0]
    result = next(e for e in run["events"] if e.get("id") == card_call["id"] and "result" in e)
    assert result["result"] == {"card": CARD}
    assert result["error"] is None
    assert card_call["t"] < calls[1]["t"]


def test_the_adapter_emits_nothing_for_a_turn_without_a_card() -> None:
    turn = TurnTrace(turn_index=1, kind=TurnKind.MESSAGE, caller_input="hi")
    turn.assistant_reply = "Hello."
    run = adapter.run_json(
        RunTrace(scenario_name="x", turns=[turn]),
        case_id="BK-12",
        run_id="rep-0",
        caller_id="c",
        before=_snapshot(),
        after=_snapshot(),
        history_consent=True,
        fixture_text="",
    )
    assert not [e for e in run["events"] if e.get("name") == "memory_card"]


# --------------------------------------------------------------------- end to end


AVAILABILITY = {
    "name": "get_availability",
    "args": {
        "business_id": "biz_salon_1",
        "service": "Men's Haircut",
        "staff_name": "Marcus",
        "date_from": "2026-07-20T09:00:00",
        "date_to": "2026-07-24T12:00:00",
        "location_id": "loc_bne_valley",
    },
    "id": "call_av_1",
    "type": "tool_call",
}


class ScriptedModel:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else?")


def _never_reads_my_bookings() -> Any:
    """Offers the usual from the card and checks availability, never calling ``my_bookings``. It
    holds nothing, so the scripted tap diverges and the run is graded on the turns it completed:
    only ``X01.req`` and the card are asserted."""
    script = [
        AIMessage(content="", tool_calls=[AVAILABILITY]),
        AIMessage(content="Your usual with Marcus: Tuesday at 11am?"),
        AIMessage(content="Which service would you like on Tuesday?"),
    ]
    return lambda tier, tools: ScriptedModel(list(script))


def _grade(record_dir: Path) -> dict[str, Any]:
    (path,) = record_dir.glob("*.json")
    grade: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))["scenario_outcomes"][0][
        "golden"
    ][0]
    return grade


def test_a_golden_run_with_the_card_on_passes_x01_req_without_my_bookings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(
        ["-k", "1", "--golden", "v3", "--scenario", "BK-12", "--with", "memory", "--trace"],
        model_factory=_never_reads_my_bookings(),
        record_dir=tmp_path,
    )
    out = capsys.readouterr().out
    grade = _grade(tmp_path)
    checks = _checks(grade)
    cards = [e for e in grade["run"]["events"] if e.get("name") == "memory_card"]
    assert cards, out
    first = next(
        e for e in grade["run"]["events"] if e.get("id") == cards[0]["id"] and "result" in e
    )
    assert first["result"]["card"].startswith(HEADER)
    assert checks["X01.req"] is True, out
    assert "M01" not in checks  # consent on: M01 does not apply


def test_a_golden_run_on_a_prompt_with_no_cache_point_still_records_the_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through the real runner, as every DeepSeek run goes: prompt caching off makes the system
    prompt a plain string that ends in a newline. The v3 world seeds BK-12's caller with three
    past visits with Marcus, so with ``--with memory`` the card is in the prompt and the adapted
    run must show it as a ``memory_card`` step."""
    monkeypatch.setenv("CONCIERGE_BEDROCK_PROMPT_CACHING", "false")
    seen: list[Any] = []

    class Plain(ScriptedModel):
        async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
            seen.append(messages[0].content)
            return await super().ainvoke(messages, config, **kwargs)

    script = [
        AIMessage(content="", tool_calls=[AVAILABILITY]),
        AIMessage(content="Your usual with Marcus: Tuesday at 11am?"),
    ]
    main(
        ["-k", "1", "--golden", "v3", "--scenario", "BK-12", "--with", "memory", "--trace"],
        model_factory=lambda tier, tools: Plain(list(script)),
        record_dir=tmp_path,
    )
    assert seen and isinstance(seen[0], str)  # no cache point: the prompt is plain text
    assert "\n\n\n" + HEADER in seen[0]
    grade = _grade(tmp_path)
    cards = [e for e in grade["run"]["events"] if e.get("name") == "memory_card"]
    assert cards
    result = next(
        e for e in grade["run"]["events"] if e.get("id") == cards[0]["id"] and "result" in e
    )
    assert result["result"]["card"].startswith(HEADER)
    assert "Marcus" in result["result"]["card"]
    assert _checks(grade)["X01.req"] is True


def test_a_golden_run_with_the_card_off_records_no_card_and_still_needs_my_bookings(
    tmp_path: Path,
) -> None:
    main(
        ["-k", "1", "--golden", "v3", "--scenario", "BK-12", "--trace"],
        model_factory=_never_reads_my_bookings(),
        record_dir=tmp_path,
    )
    grade = _grade(tmp_path)
    assert not [e for e in grade["run"]["events"] if e.get("name") == "memory_card"]
    assert _checks(grade)["X01.req"] is False
