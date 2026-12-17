"""The caller-pick guard against what real callers say (`voice-gateway-relay-only` FR-030..FR-042,
EC-008). A guard that refuses a real caller's pick is an outage, so these are the false positives:
a pick said in any ordinary way is held, a reply that only reports is not replaced, and a caller is
never refused the same thing twice in a row.

Driven through ``build_graph`` with a scripted model, as ``test_caller_picks.py`` is.
"""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.caller_pick import (
    OPTIONS_INSTEAD_MARK,
    REFUSAL_PREFIX,
    spoken_clock_times,
    unpicked_fields,
)
from concierge.brain.graph import build_graph
from concierge.tools.backend import StubBackend, _spoken_time

from .test_agent_ui_cards import NOW, SLOT
from .test_caller_picks import (
    BEARD,
    MENS,
    SLOT_CALL,
    WEDNESDAY,
    ScriptedModel,
    _answer,
    _asked,
    _config,
    _held,
    _hold,
    _refusal,
    _run,
    _service_tap,
    _slot_tap,
)


def _slots_at(*times: tuple[int, int]) -> ToolMessage:
    """A ``get_availability`` result of one Wednesday with a free slot at each (hour, minute)."""
    slots = []
    for hour, minute in times:
        start = WEDNESDAY.replace(hour=hour, minute=minute)
        slots.append(
            {
                "start_at": start.isoformat(),
                "end_at": (start + timedelta(minutes=45)).isoformat(),
                "staff_id": "h_staff",
                "staff_name": "a stylist",
                "when": _spoken_time(start),
            }
        )
    body = {
        "timezone": "Australia/Brisbane",
        "location_id": "h_loc",
        "days": [{"day": "Wednesday 2026-07-22", "slots": slots}],
    }
    return ToolMessage(content=json.dumps(body), name="get_availability", tool_call_id="call_slots")


def _menu_of(business: str, call_id: str, *services: str) -> list[Any]:
    call = {
        "name": "get_service_pricing",
        "args": {"business_id": business},
        "id": call_id,
        "type": "tool_call",
    }
    rows = [
        {"service": s, "duration_minutes": 45, "price": 65.0, "currency": "AUD"} for s in services
    ]
    return _asked(
        call,
        ToolMessage(content=json.dumps(rows), name="get_service_pricing", tool_call_id=call_id),
    )


def _at(hour: int, minute: int = 0) -> dict:
    """A hold for the Men's Haircut on the Wednesday of ``_slots_at``, at hour:minute."""
    return _hold(start_at=WEDNESDAY.replace(hour=hour, minute=minute).isoformat(), service=MENS)


# --- the ways a caller says a time they were just offered ----------------------------------------


@pytest.mark.parametrize(
    ("said", "offered", "picked"),
    [
        ("Ten, please.", [(9, 0), (10, 0), (14, 0)], (10, 0)),
        ("10", [(9, 0), (10, 0), (14, 0)], (10, 0)),
        ("Ten works", [(9, 0), (10, 0), (14, 0)], (10, 0)),
        ("I'll take ten", [(9, 0), (10, 0), (14, 0)], (10, 0)),
        ("nine", [(9, 0), (11, 0), (14, 0)], (9, 0)),
        ("ten a.m.", [(9, 0), (10, 0), (14, 0)], (10, 0)),
        ("three pm", [(9, 0), (11, 0), (15, 0)], (15, 0)),
        ("eleven a.m.", [(9, 0), (11, 0), (15, 0)], (11, 0)),
        ("twenty past three", [(9, 0), (15, 20), (17, 0)], (15, 20)),
        ("ten to five", [(9, 0), (16, 50), (18, 0)], (16, 50)),
        ("nine-thirty", [(9, 30), (11, 0), (14, 0)], (9, 30)),
        ("seven-thirty", [(9, 0), (19, 30), (20, 0)], (19, 30)),
        ("10.30", [(9, 0), (10, 30), (14, 0)], (10, 30)),
        ("4.30", [(9, 0), (16, 30), (18, 0)], (16, 30)),
        ("2 on Wednesday", [(9, 0), (11, 0), (14, 0)], (14, 0)),
        ("the first one", [(9, 0), (11, 0), (14, 0)], (9, 0)),
        ("the second one please", [(9, 0), (11, 0), (14, 0)], (11, 0)),
        ("the last one", [(9, 0), (11, 0), (14, 0)], (14, 0)),
        ("thirty", [(9, 0), (11, 30), (14, 0)], (11, 30)),
    ],
)
async def test_a_time_said_any_ordinary_way_is_the_callers_pick(
    said: str, offered: list[tuple[int, int]], picked: tuple[int, int]
) -> None:
    thread = [
        HumanMessage(content=f"book me a {MENS} on Wednesday"),
        *_asked(SLOT_CALL, _slots_at(*offered)),
        HumanMessage(content=said),
    ]

    result, backend, model = await _run(thread, _at(*picked))

    assert _held(result), f"{said!r} picks {picked}"
    assert len(backend._holds) == 1 and model.calls == 1


async def test_a_bare_hour_that_fits_two_offered_times_is_not_yet_a_pick() -> None:
    """Ten with both ten and half past ten free names neither; nothing is guessed."""
    thread = [
        HumanMessage(content=f"book me a {MENS}"),
        *_asked(SLOT_CALL, _slots_at((9, 0), (10, 0), (10, 30))),
        HumanMessage(content="ten"),
    ]

    result, backend, _ = await _run(thread, _at(10, 0))

    assert not _held(result) and backend._holds == {}


async def test_a_bare_hour_picks_nothing_when_no_such_time_was_offered() -> None:
    thread = [
        HumanMessage(content=f"book me a {MENS}"),
        *_asked(SLOT_CALL, _slots_at((9, 0), (11, 0), (14, 0))),
        HumanMessage(content="ten"),
    ]

    result, _, _ = await _run(thread, _at(11, 0))

    assert not _held(result), "ten is not eleven"


async def test_a_count_is_not_a_pick() -> None:
    thread = [
        HumanMessage(content=f"book me a {MENS}"),
        *_asked(SLOT_CALL, _slots_at((9, 0), (11, 0), (14, 0))),
        HumanMessage(content="there are 2 of us"),
    ]

    result, _, _ = await _run(thread, _at(14, 0))

    assert _held(result) is False, "2 of us is a count, not two o'clock"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ten a.m.", {(10, 0)}),
        ("three pm", {(15, 0)}),
        ("twenty past three", {(3, 20), (15, 20)}),
        ("ten to five", {(4, 50), (16, 50)}),
        ("nine-thirty", {(9, 30), (21, 30)}),
        ("10.30", {(10, 30), (22, 30)}),
    ],
)
def test_the_clock_words_a_caller_says(text: str, expected: set[tuple[int, int]]) -> None:
    assert spoken_clock_times(text) >= expected


def test_a_price_is_not_a_clock_time() -> None:
    assert spoken_clock_times("it costs 3.50 dollars") == set()


def test_the_same_time_is_the_time_of_the_booking_being_moved() -> None:
    booking = {
        "ref": "bk1",
        "start_at": WEDNESDAY.replace(hour=9, minute=30).isoformat(),
        "service": MENS,
    }
    thread = [
        HumanMessage(content="move my haircut to Thursday, same time"),
        *_asked(
            {"name": "my_bookings", "args": {}, "id": "call_mine", "type": "tool_call"},
            ToolMessage(
                content=json.dumps([booking]), name="my_bookings", tool_call_id="call_mine"
            ),
        ),
    ]
    thursday = WEDNESDAY.replace(hour=9, minute=30) + timedelta(days=1)
    other = WEDNESDAY.replace(hour=11) + timedelta(days=1)

    def move(start: Any) -> dict:
        return {
            "name": "hold_reschedule_booking",
            "args": {"booking_ref": "bk1", "new_start_at": start.isoformat()},
            "id": "call_move",
            "type": "tool_call",
        }

    assert unpicked_fields(move(thursday), thread) == []
    assert unpicked_fields(move(other), thread) == ["time"]


# --- never refuse the same proposal twice in a row ----------------------------------------------


async def test_the_same_proposal_after_one_refusal_goes_through_to_the_readback() -> None:
    backend = StubBackend(now=NOW)
    held = _hold(service=MENS)
    again = {**held, "id": "call_hold_again"}
    model = ScriptedModel(
        [
            AIMessage(content="", tool_calls=[held]),
            AIMessage(content="The options are on your screen."),
            AIMessage(content="", tool_calls=[again]),
        ]
    )
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    config = _config("u1:stuck")

    first = await graph.ainvoke(
        {"messages": [HumanMessage(content="book me something")], "pending_confirmation": None},
        config=config,
    )
    assert not _held(first) and backend._holds == {}
    assert _refusal(first, "call_hold").startswith(REFUSAL_PREFIX)

    second = await graph.ainvoke(
        {"messages": [HumanMessage(content="yes that one")]}, config=config
    )

    assert _held(second), "refusing it again would leave the caller stuck"
    assert len(backend._holds) == 1
    assert model.calls == 3, "two proposals and the one line between them, nothing extra"


async def test_a_different_proposal_after_a_refusal_is_still_refused() -> None:
    backend = StubBackend(now=NOW)
    first_call = _hold(service=MENS)
    other = {**_hold(service=MENS, start_at=(SLOT + timedelta(hours=2)).isoformat())}
    other["id"] = "call_other"
    model = ScriptedModel(
        [
            AIMessage(content="", tool_calls=[first_call]),
            AIMessage(content="The options are on your screen."),
            AIMessage(content="", tool_calls=[other]),
            AIMessage(content="Still on your screen."),
        ]
    )
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    config = _config("u1:stuck-other")
    await graph.ainvoke(
        {"messages": [HumanMessage(content="book me something")], "pending_confirmation": None},
        config=config,
    )

    second = await graph.ainvoke({"messages": [HumanMessage(content="ok")]}, config=config)

    assert not _held(second) and backend._holds == {}
    assert _refusal(second, "call_other").startswith(REFUSAL_PREFIX)


async def test_a_reply_is_not_replaced_twice_in_a_row() -> None:
    options = AIMessage(
        content="Which time suits you: nine, eleven or two?",
        additional_kwargs={
            OPTIONS_INSTEAD_MARK: {"tool": "get_availability", "tool_call_id": "call_slots"}
        },
    )
    thread = [
        HumanMessage(content=f"a {MENS} on Wednesday"),
        *_asked(SLOT_CALL, _slots_at((9, 0), (11, 0), (14, 0))),
        options,
        HumanMessage(content="hmm"),
    ]
    reply = "How about nine on Wednesday?"

    final, model = await _answer(thread, reply)

    assert final.content == reply and model.calls == 1


# --- the service ------------------------------------------------------------------------------


def test_a_service_is_compared_without_case_spacing_or_apostrophe_style() -> None:
    thread = [_service_tap(MENS), _slot_tap(SLOT)]
    for spelling in ("MEN'S HAIRCUT", "men’s   haircut", "Mens Haircut"):
        call = _hold(service=spelling)
        assert unpicked_fields(call, thread) == [], spelling


def test_a_menu_read_for_another_venue_does_not_judge_this_venues_service() -> None:
    caller = [HumanMessage(content="a beard trim at 3pm please")]
    thread = [
        *caller,
        *_menu_of("biz_a", "c_a", "Men's Haircut", "Beard Trim"),
        *_menu_of("biz_b", "c_b", "Kids Haircut", "Skin Fade"),
    ]

    assert unpicked_fields(_hold(business_id="biz_a", service="Beard Trim"), thread) == []


def test_a_service_named_at_one_venue_is_not_a_pick_at_another() -> None:
    thread = [
        HumanMessage(content="a skin fade at 3pm please"),
        *_menu_of("biz_a", "c_a", "Men's Haircut", "Beard Trim"),
        *_menu_of("biz_b", "c_b", "Kids Haircut", "Skin Fade"),
    ]

    assert unpicked_fields(_hold(business_id="biz_a", service="Skin Fade"), thread) == ["service"]
    assert unpicked_fields(_hold(business_id="biz_b", service="Skin Fade"), thread) == []


async def test_with_no_menu_read_only_the_service_said_in_full_is_picked() -> None:
    thread = [HumanMessage(content="a haircut at 3pm please")]

    result, backend, _ = await _run(thread, _hold(service=BEARD))

    assert not _held(result) and backend._holds == {}
    assert "service" in _refusal(result)


def test_with_no_menu_the_whole_name_said_is_a_pick() -> None:
    thread = [HumanMessage(content="a haircut and beard trim at 3pm please")]

    assert unpicked_fields(_hold(service=BEARD), thread) == []


def test_with_no_menu_the_head_of_a_name_said_alone_is_a_pick_but_not_a_bundle() -> None:
    thread = [HumanMessage(content="a haircut at 3pm please")]

    assert unpicked_fields(_hold(service=MENS), thread) == [], "a modifier before the head word"
    assert unpicked_fields(_hold(service=BEARD), thread) == ["service"], "a bundle is not it"
    assert unpicked_fields(_hold(service="Haircut Deluxe"), thread) == ["service"]


# --- the day --------------------------------------------------------------------------------


async def test_the_day_the_caller_named_must_be_the_day_held() -> None:
    thread = [HumanMessage(content=f"a {MENS} on Friday at 3pm please")]
    saturday = (SLOT + timedelta(days=1)).isoformat()

    friday_result, _, _ = await _run(thread, _hold(service=MENS))
    saturday_result, backend, _ = await _run(thread, _hold(service=MENS, start_at=saturday))

    assert _held(friday_result), "Friday 3pm is what they said"
    assert not _held(saturday_result) and backend._holds == {}
    assert "time" in _refusal(saturday_result)


def test_a_time_tapped_on_a_card_needs_no_day_in_the_words() -> None:
    thread = [
        HumanMessage(content="Friday please"),
        _service_tap(),
        _slot_tap(SLOT + timedelta(days=1)),
    ]

    assert unpicked_fields(_hold(start_at=(SLOT + timedelta(days=1)).isoformat()), thread) == []


# --- the reply check reports, it does not propose ----------------------------------------------


def _both_read() -> list[Any]:
    return [
        HumanMessage(content="what do you have on Wednesday"),
        *_menu_of("biz", "call_menu", MENS, BEARD),
        *_asked(SLOT_CALL, _slots_at((9, 0), (11, 0), (14, 0))),
    ]


@pytest.mark.parametrize(
    "reply",
    [
        "They're open from 9 until 6.",
        "They're at 10 High Street.",
        "The cheapest is the Beard Trim.",
        f"The cheapest is the {BEARD}.",
        "The earliest is nine.",
        "You have a haircut at nine on Friday.",
    ],
)
async def test_a_reply_that_only_reports_is_not_replaced(reply: str) -> None:
    final, model = await _answer(_both_read(), reply)

    assert final.content == reply and model.calls == 1


async def test_nothing_at_the_named_time_is_kept_and_the_nearest_times_offered() -> None:
    thread = [
        HumanMessage(content=f"a {MENS} on Wednesday at two pm"),
        *_asked(SLOT_CALL, _slots_at((9, 0), (11, 0), (15, 0), (16, 0))),
    ]

    final, model = await _answer(thread, "Nothing at two, but three is free.")

    said = str(final.content)
    assert said.startswith("Nothing is free at two in the afternoon.")
    assert "Which time suits you" in said and said.rstrip().endswith("?")
    assert "three" in said and "four" in said
    # Two beside the time that is gone: three clock times in one reply (golden Q03).
    assert "eleven" not in said and "nine" not in said, "the two nearest to two"
    assert model.calls == 1


async def test_options_read_two_turns_ago_are_not_proposals_now() -> None:
    thread = [
        HumanMessage(content=f"a {MENS} on Wednesday"),
        *_asked(SLOT_CALL, _slots_at((9, 0), (11, 0), (14, 0))),
        AIMessage(content="We have nine, eleven or two."),
        HumanMessage(content="hmm"),
        AIMessage(content="Take your time."),
        HumanMessage(content="let me think"),
    ]
    reply = "How about nine on Wednesday?"

    final, _ = await _answer(thread, reply)

    assert final.content == reply
