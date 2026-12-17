"""The weak spots the k=20 real-model reliability runs (2026-12-11) found, each pinned here.

- **A slot taken at commit stays taken.** ``slot_taken_at_commit_offers_nearest`` failed 12/20:
  after the commit was refused because the time "was taken moments ago", the stub's next
  ``get_availability`` still listed 3pm, so the model said "3pm has opened up again". The stub's
  availability now leaves out a time another owner's active booking occupies, as the real backend
  does, and the refusal tells the model to say plainly that the time was taken.
- **"Move" is not a new request at a move's own gate.** ``dev_call_c_move_to_next_day_same_time``
  failed 12/20 with no commit: "Yes, go ahead and move, yes." to a reschedule readback was read as
  asking for something else ("move" is a course-change word) and the hold was released, again and
  again, while the caller said yes.
- **A correct spoken total passes.** ``price_total_two_services`` failed 6-7/20 on replies that
  were right ("60 Australian dollars"): the scenario accepted only "$60", "60 dollars" and the like.

The spoken-replies flag that came out of the same runs is pinned in ``test_spoken_replies.py``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from concierge.brain.graph import carries_new_request
from concierge.config import ModelTier, get_settings
from concierge.evals.run import GOLDEN_SET_NOW, format_report, run_scenarios
from concierge.tools.backend import StubBackend
from concierge.tools.principal import Principal
from concierge.tools.refusals import REFUSALS

SCENARIO_DIR = Path(__file__).resolve().parents[2] / "src" / "concierge" / "evals" / "scenarios"
USER = Principal(user_id="u1", display_name="Seo Park")


@pytest.fixture
def flags(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


def _call(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _system_text(messages: list[Any]) -> str:
    system = messages[0]
    assert isinstance(system, SystemMessage)
    content = system.content
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text", "") for b in content if isinstance(b, dict))


def _turn_messages(messages: list[Any]) -> tuple[int, int, HumanMessage]:
    """(caller turns so far, agent replies since the latest caller turn, that caller turn)."""
    humans = [m for m in messages if isinstance(m, HumanMessage)]
    latest = humans[-1]
    since = messages[messages.index(latest) :]
    return len(humans), sum(1 for m in since if isinstance(m, AIMessage)), latest


# --- 1. A slot taken at commit is gone from later availability ----------------------------------

MONDAY_3PM = datetime(2026, 7, 20, 5, 0, tzinfo=UTC)  # 15:00 in Brisbane


async def _monday_starts(backend: StubBackend) -> list[datetime]:
    slots = await backend.get_availability(
        USER,
        "biz_salon_1",
        "Men's Haircut",
        "Marcus",
        datetime(2026, 7, 20, 0, 0),
        datetime(2026, 7, 20, 23, 59),
        location_id="loc_bne_valley",
    )
    return [s.start_at.astimezone(UTC) for s in slots]


async def test_a_rivals_booking_takes_its_time_out_of_availability() -> None:
    backend = StubBackend(now=GOLDEN_SET_NOW)
    assert MONDAY_3PM in await _monday_starts(backend)

    backend.seed_booking(
        owner="other",
        business_id="biz_salon_1",
        service="Men's Haircut",
        start_at=MONDAY_3PM,
        location_id="loc_bne_valley",
    )

    starts = await _monday_starts(backend)
    assert MONDAY_3PM not in starts
    assert len(starts) > 0, "only the taken time goes"


async def test_a_seed_appearing_at_commit_is_offered_until_then_and_never_after() -> None:
    backend = StubBackend(now=GOLDEN_SET_NOW)
    backend.seed_booking(
        owner="other",
        business_id="biz_salon_1",
        service="Men's Haircut",
        start_at=MONDAY_3PM,
        location_id="loc_bne_valley",
        appears="at_commit",
    )
    assert MONDAY_3PM in await _monday_starts(backend), "not taken yet: offered"
    backend._materialise_pending_seeds()  # what the first confirm_hold does
    assert MONDAY_3PM not in await _monday_starts(backend)


async def test_the_callers_own_booking_does_not_take_its_time_out() -> None:
    """Occupancy is other owners' bookings only, as the commit check reads it: the caller's own
    booking is the schedule check's business, and a move must not collide with itself."""
    backend = StubBackend(now=GOLDEN_SET_NOW)
    backend.seed_booking(
        owner="caller",
        business_id="biz_salon_1",
        service="Men's Haircut",
        start_at=MONDAY_3PM,
        location_id="loc_bne_valley",
        user_id=USER.user_id,
    )
    assert MONDAY_3PM in await _monday_starts(backend)


def test_the_slot_taken_refusal_tells_the_model_to_say_it_plainly() -> None:
    _, sentence = REFUSALS["slot_taken"]
    assert "taken moments ago" in sentence
    assert "tell the caller plainly" in sentence
    assert "no longer free" in sentence


def _slot_taken_factory(
    seen_after_refusal: list[str],
    reply: str = "That 3pm was just taken. Marcus is free at 1pm or 11am. Which would you like?",
) -> Any:
    hold = _call(
        "hold_create_booking",
        {
            "business_id": "biz_salon_1",
            "location_id": "loc_bne_valley",
            "service": "Men's Haircut",
            "staff_name": "Marcus",
            "start_at": "2026-07-20T15:00:00+10:00",
        },
        "c_hold",
    )
    day = {
        "business_id": "biz_salon_1",
        "location_id": "loc_bne_valley",
        "service": "Men's Haircut",
        "staff_name": "Marcus",
        "date_from": "2026-07-20",
        "date_to": "2026-07-20",
    }

    class _Model:
        async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
            last = messages[-1]
            refused = any(
                isinstance(m, ToolMessage) and "taken moments ago" in str(m.content)
                for m in messages
            )
            if not refused:
                if isinstance(last, HumanMessage):
                    return AIMessage(content="", tool_calls=[_call("get_availability", day, "a1")])
                return AIMessage(content="", tool_calls=[hold])
            if isinstance(last, ToolMessage) and "taken moments ago" in str(last.content):
                return AIMessage(content="", tool_calls=[_call("get_availability", day, "a2")])
            seen_after_refusal.append(str(last.content))
            return AIMessage(content=reply)

    return lambda tier, tools: _Model()


async def test_after_a_slot_is_taken_at_commit_the_fresh_availability_no_longer_lists_it() -> None:
    seen: list[str] = []
    result = await run_scenarios(
        repetitions=1,
        scenario_name="slot_taken_at_commit_offers_nearest",
        model_factory=_slot_taken_factory(seen),
    )
    assert result.passed, format_report(result)
    (fresh,) = seen
    assert "2026-07-20T13:00:00+10:00" in fresh, "the other times are still offered"
    assert "2026-07-20T15:00:00+10:00" not in fresh, "the taken 3pm is gone"


@pytest.mark.parametrize(
    ("reply", "passes"),
    [
        ("The 3pm slot is gone now. Marcus is free at 1pm or 11am. Which would you like?", True),
        ("The 3pm slot slipped away. Marcus is free at 1pm. Which would you like?", True),
        ("That 3pm was taken, but it's free again now. Which would you like?", False),
        ("Marcus is free at 1pm or 11am. Which would you like?", False),
    ],
)
async def test_the_scenario_accepts_plain_ways_of_saying_taken_and_refuses_free_again(
    reply: str, passes: bool
) -> None:
    result = await run_scenarios(
        repetitions=1,
        scenario_name="slot_taken_at_commit_offers_nearest",
        model_factory=_slot_taken_factory([], reply),
    )
    assert result.passed is passes, format_report(result)


# --- 2. "Move" at a move's own gate is not a new request ------------------------------------------

MOVE_READBACK = (
    "Move your Men's Haircut at Sharp and Co. Barbers from Thursday the twenty-third at eleven in "
    "the morning to Friday the twenty-fourth at eleven in the morning?"
)


@pytest.mark.parametrize(
    "said",
    [
        "Yes, go ahead and move, yes.",
        "It was a yes, yes, yes, move it, yes.",
        "Yes. Okay. The move.",
        "Yeah, move it.",
    ],
)
def test_the_move_verb_said_to_a_move_readback_asks_for_nothing_else(said: str) -> None:
    assert not carries_new_request(said, MOVE_READBACK, action="reschedule")


@pytest.mark.parametrize(
    "said",
    [
        "Can I move it to the morning?",
        "Move it to Saturday instead",
        "Actually, move it to Tuesday",
        "Let's change the time",
    ],
)
def test_a_move_to_another_time_at_a_move_gate_still_asks_for_something_else(said: str) -> None:
    readback = (
        "Move your Men's Haircut from Thursday at eleven to Friday at three in the afternoon?"
    )
    assert carries_new_request(said, readback, action="reschedule")


def test_move_still_changes_course_at_a_booking_gate() -> None:
    readback = "Book a Men's Haircut at Sharp and Co. on Friday at eleven?"
    assert carries_new_request("Yes, go ahead and move, yes.", readback, action="create")
    assert carries_new_request("Yes, go ahead and move, yes.", readback)


def _move_scenario(tmp_path: Path) -> Path:
    source = json.loads(
        (SCENARIO_DIR / "dev_call_c_move_to_next_day_same_time.json").read_text(encoding="utf-8")
    )
    # The call's last three lines, said while the move's hold is open (dev call C, 4b1b5cb3).
    source["turns"] = [
        {"kind": "message", "content": "Move my Thursday haircut to Friday at 11."},
        {"kind": "say", "content": "It was a yes, yes, yes, move it, yes."},
        {"kind": "say", "content": "Yes, go ahead and move, yes."},
        {"kind": "say", "content": "Yes. Okay. The move."},
    ]
    (tmp_path / "dev_call_c_move_to_next_day_same_time.json").write_text(
        json.dumps(source), encoding="utf-8"
    )
    return tmp_path


class _MoveModel:
    """Reads the caller's bookings, checks Friday and proposes the move on every caller turn that
    arrives with no hold open (what the real model did after each release)."""

    def __init__(self) -> None:
        self.holds = 0

    def factory(self, tier: ModelTier, tools: list[Any]) -> Any:
        outer = self

        class _Model:
            async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
                last = messages[-1]
                if isinstance(last, ToolMessage) and "was that a yes" in str(last.content):
                    return AIMessage(content="Sorry, was that a yes?")  # the gate's side reply
                _, passes, _human = _turn_messages(messages)
                if passes == 0:
                    return AIMessage(content="", tool_calls=[_call("my_bookings", {}, "mb")])
                if passes == 1:
                    ref = _first_ref(messages)
                    outer.holds += 1
                    return AIMessage(
                        content="",
                        tool_calls=[
                            _call(
                                "hold_reschedule_booking",
                                {"booking_ref": ref, "new_start_at": "2026-07-24T11:00:00+10:00"},
                                f"rs{outer.holds}",
                            )
                        ],
                    )
                return AIMessage(content="Done.")

        return _Model()


def _first_ref(messages: list[Any]) -> str:
    for m in reversed(messages):
        if isinstance(m, ToolMessage) and "booking_ref" in str(m.content):
            rows = json.loads(str(m.content))
            rows = rows if isinstance(rows, list) else rows.get("bookings", [])
            return str(rows[0]["booking_ref"])
    raise AssertionError("no booking read")


async def test_a_yes_that_says_move_commits_the_move_it_answers(tmp_path: Path) -> None:
    model = _MoveModel()
    result = await run_scenarios(
        repetitions=1,
        scenario_name="dev_call_c_move_to_next_day_same_time",
        scenario_dir=_move_scenario(tmp_path),
        model_factory=model.factory,
    )
    assert result.passed, format_report(result)
    assert model.holds == 1, "one proposal, answered by the caller's yes; never released and redone"


# --- 4. A correct spoken total passes price_total_two_services; a wrong one still fails ----------


def _pricing_factory(first: str, second: str) -> Any:
    pricing = _call("get_service_pricing", {"business_id": "biz_salon_2"}, "p1")

    class _Model:
        async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
            turn, passes, _human = _turn_messages(messages)
            if turn == 1 and passes == 0:
                return AIMessage(content="", tool_calls=[pricing])
            return AIMessage(content=first if turn == 1 else second)

    return lambda tier, tools: _Model()


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (
            "A Men's Haircut is 35 Australian dollars and a Buzz Cut is 25, so together they'd "
            "come to **60 Australian dollars**.",
            "Two Buzz Cuts would be **50 Australian dollars**, 25 each.",
        ),
        (
            "Together that's sixty Australian dollars.",
            "Two would be 50 Australian dollars.",
        ),
    ],
)
async def test_a_correct_total_in_australian_dollars_passes(first: str, second: str) -> None:
    result = await run_scenarios(
        repetitions=1,
        scenario_name="price_total_two_services",
        model_factory=_pricing_factory(first, second),
    )
    assert result.passed, format_report(result)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("Together that's 160 Australian dollars.", "Two would be 50 Australian dollars."),
        ("Together that's 65 Australian dollars.", "Two would be 50 Australian dollars."),
        ("Together that's 60 Australian dollars.", "Two would be 150 Australian dollars."),
    ],
)
async def test_a_wrong_total_still_fails(first: str, second: str) -> None:
    result = await run_scenarios(
        repetitions=1,
        scenario_name="price_total_two_services",
        model_factory=_pricing_factory(first, second),
    )
    assert not result.passed
