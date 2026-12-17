"""A yes to the one option just put to the caller is their pick of it (golden run 2026-12-11).

D13 read a plain yes to the concierge offering the caller's USUAL as their pick of its service.
The same shape is general: when the concierge's last reply put exactly ONE concrete option to the
caller (one service and/or one free time, "Jade's only free … at two. Book it?") and the caller
answers with a plain yes or "that one", the offered fields are theirs. Also:

- "Just the cut." to an offer of a haircut and a beard trim at one time picks the haircut, and
  the time with it (CQ-09);
- "Whichever's earlier." picks the earliest of the times just offered (CQ-14);
- a reply proposing the one free time nearest what the caller asked for ("around midday": 11:45
  of 11:45, 12:30 and 13:00) is not widened into a three-way choice (BK-10, LT-04), nor is a
  single offer the caller already said yes to.

Only the hold guard moves. The readback and the explicit yes in ``confirm`` still decide
(ADR-0008). Thread shapes and words are the run's own, from its traces.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from concierge.brain.caller_pick import options_instead, unpicked_fields
from concierge.evals.grading.fixture_v3 import backend_for

from .test_caller_pick_golden_triage import (
    BRISBANE,
    MONDAY,
    SHARP,
    _availability,
    _history,
    _hold_at,
)
from .test_caller_picks import MENS, _asked, _held, _run

FRIDAY = datetime(2026, 7, 24, 0, 0, tzinfo=BRISBANE)
SKIN_FADE = "Skin Fade"
BEARD = "Beard Trim"


def _menu_of(*services: str, call_id: str = "call_menu") -> list[Any]:
    call = {
        "name": "get_service_pricing",
        "args": {"business_id": "biz_salon_1"},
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


# --- a plain yes to one offered option ---------------------------------------------------------


def _me06(answer: str, reply: str | None = None) -> list[Any]:
    """ME-06 rep2: the caller changed staff; Jade has one Monday afternoon time; "Great."."""
    return [
        HumanMessage(content="Book me a haircut Monday afternoon."),
        *_menu_of(MENS, "Buzz Cut"),
        AIMessage(
            content="Sharp and Co. Barbers at two in the afternoon, sixty-five dollars, or "
            "QuickClips Express at one, thirty-five dollars. Which one?"
        ),
        HumanMessage(content="Same cut but with Jade this time."),
        *_availability("call_jade", "loc_bne_valley", MONDAY.replace(hour=14), staff="Jade"),
        AIMessage(
            content=reply
            or "Jade's only free with Sharp and Co. on Monday afternoon, at two — 65 Australian "
            "dollars. Book it?"
        ),
        HumanMessage(content=answer),
    ]


@pytest.mark.parametrize("answer", ["Great.", "Yes.", "Yep.", "That one.", "Book it.", "Sure."])
def test_me06_a_plain_yes_to_the_one_time_offered_picks_it(answer: str) -> None:
    call = _hold_at(MONDAY.replace(hour=14), staff="Jade", staff_name="Jade")
    assert "time" not in unpicked_fields(call, _me06(answer))


@pytest.mark.parametrize(
    "answer",
    [
        "Yes, but Tuesday instead.",
        "Great, and what about three?",
        "Hmm.",
        "Maybe.",
        "What about Marcus?",
    ],
)
def test_an_answer_that_is_not_a_plain_yes_picks_nothing(answer: str) -> None:
    call = _hold_at(MONDAY.replace(hour=14), staff="Jade", staff_name="Jade")
    assert "time" in unpicked_fields(call, _me06(answer))


def test_a_yes_to_a_reply_offering_several_times_picks_none_of_them() -> None:
    """BK-10's actual replies: three times put as a choice, then "Good."."""
    thread = [
        HumanMessage(content="Book my usual next Friday around midday."),
        *_availability(
            "call_slots",
            "loc_bne_valley",
            FRIDAY.replace(hour=11, minute=45),
            FRIDAY.replace(hour=12, minute=30),
            FRIDAY.replace(hour=13),
            staff="Marcus",
        ),
        AIMessage(
            content="Marcus has a skin fade next Friday at quarter to twelve, half past twelve, "
            "or one. Which one?"
        ),
        HumanMessage(content="Good."),
    ]
    assert "time" in unpicked_fields(_hold_at(FRIDAY.replace(hour=11, minute=45)), thread)


def test_a_yes_to_one_time_never_picks_another_time() -> None:
    call = _hold_at(MONDAY.replace(hour=15), staff="Jade", staff_name="Jade")
    assert "time" in unpicked_fields(call, _me06("Great."))


def test_a_yes_to_a_question_that_offers_nothing_picks_nothing() -> None:
    reply = "Do you want me to look at another day?"
    call = _hold_at(MONDAY.replace(hour=14), staff="Jade", staff_name="Jade")
    assert "time" in unpicked_fields(call, _me06("Yes.", reply))


def test_re02_a_yes_to_one_service_and_one_time_picks_both() -> None:
    """RE-02 rep0: "Book with Marco Monday 3.", no menu read; "Your usual Men's Haircut with
    Marcus, Monday at three?" and "Yes."."""
    thread = [
        HumanMessage(content="Book with Marco Monday 3."),
        *_availability("call_slots", "loc_bne_valley", MONDAY.replace(hour=15), staff="Marcus"),
        AIMessage(content="Your usual Men's Haircut with Marcus, Monday at three?"),
        HumanMessage(content="Yes."),
    ]
    assert unpicked_fields(_hold_at(MONDAY.replace(hour=15)), thread) == []
    # Another service than the one offered is still not theirs.
    assert "service" in unpicked_fields(_hold_at(MONDAY.replace(hour=15), SKIN_FADE), thread)


def test_lt03_a_yes_to_the_one_time_offered_in_another_zone_picks_it() -> None:
    """LT-03 rep2's last offer: one time in London, then "Yes."."""
    london = datetime.fromisoformat("2026-07-28T14:00:00+01:00")
    thread = [
        HumanMessage(
            content="I'll be in London next Tuesday week, the 28th, find me a barber in Soho in "
            "the afternoon."
        ),
        *_menu_of("Men's Cut"),
        *_availability("call_slots", "loc_lon_soho", london),
        AIMessage(
            content="Two in the afternoon on Tuesday the twenty-eighth is free at Mayfair Cuts, 45 "
            "pounds for a Men's Cut. Would you like that?"
        ),
        HumanMessage(content="Yes."),
    ]
    call = _hold_at(london, "Men's Cut", location_id="loc_lon_soho")
    assert "time" not in unpicked_fields(call, thread)


async def test_me06_great_after_the_one_offer_is_held_through_the_graph() -> None:
    """ME-06 rep2 through the real graph: refused for the time before; held now, and the
    readback still waits for the caller's yes."""
    call = _hold_at(MONDAY.replace(hour=14), staff="Jade", staff_name="Jade")
    thread = [*_me06("Great."), *_history(MENS, MENS)]
    result, backend, model = await _run(thread, call, thread="u1:me06")
    assert _held(result) and len(backend._holds) == 1
    assert [k for k in backend._committed if not k.startswith("seed:")] == []
    assert model.calls == 1


# --- "Just the cut." and "Whichever's earlier." ---------------------------------------------------


def _cq09(answer: str, *menu: str) -> list[Any]:
    """CQ-09 rep0: one Friday time with Jade, a haircut and a beard trim put to the caller."""
    return [
        HumanMessage(
            content="Okay so, I need my usual haircut, Friday, with Marcus, oh no actually Jade, "
            "Marcus is always running late, around lunch, and can you check if they do beard "
            "trims too, how much."
        ),
        *_menu_of(*(menu or (MENS, SKIN_FADE, BEARD))),
        *_availability(
            "call_slots", "loc_bne_valley", FRIDAY.replace(hour=12, minute=30), staff="Jade"
        ),
        AIMessage(
            content="Next Friday with Jade has one slot around lunch: half past twelve in the "
            "afternoon. They do beard trims too, $30 (a haircut is $65). Want the haircut at "
            "12:30 with Jade, and a beard trim too?"
        ),
        HumanMessage(content=answer),
    ]


def test_cq09_just_the_cut_picks_the_haircut_and_the_one_time() -> None:
    call = _hold_at(FRIDAY.replace(hour=12, minute=30), staff="Jade", staff_name="Jade")
    assert unpicked_fields(call, _cq09("Just the cut.")) == []
    # Never a service the offer did not put to them.
    fade = _hold_at(FRIDAY.replace(hour=12, minute=30), SKIN_FADE, staff="Jade", staff_name="Jade")
    assert "service" in unpicked_fields(fade, _cq09("Just the cut."))


@pytest.mark.parametrize(
    "reply",
    [
        "Jade can do your haircut Friday at half past twelve. Beard trims cost 30 "
        "Australian dollars. Just the haircut, or check both together?",
        "Jade’s free for your haircut at half past twelve on Friday the 24th. Beard trims "
        "are thirty Australian dollars. Just the cut, or add a trim?",
        "Jade has no earlier lunch slot Friday the 24th. Men’s Haircut at half past twelve "
        "is 65 Australian dollars, beard trim 30 extra. Just the cut or both?",
    ],
)
async def test_cq09_cut_only_after_price_answer_opens_the_gate(reply: str) -> None:
    thread = _cq09("Just the cut.", MENS, "Kids Cut", BEARD)
    thread[-2] = AIMessage(content=reply)
    call = _hold_at(FRIDAY.replace(hour=12, minute=30), staff="Jade", staff_name="Jade")
    result, backend, model = await _run(thread, call, thread="u1:cq09")
    assert _held(result) and len(backend._holds) == 1
    assert [key for key in backend._committed if not key.startswith("seed:")] == []
    assert model.calls == 1


@pytest.mark.parametrize(
    ("other_service", "reply"),
    [
        (
            "Kids Cut",
            "Jade has half past twelve on Friday for a Men's Haircut or a Kids Cut. Which?",
        ),
        (
            "Kids Cut",
            "Jade has half past twelve on Friday for a Men's Haircut or a Kids Cut. "
            "Just the cut or add a trim?",
        ),
        (
            "Cut",
            "Jade can do a Men's Haircut Friday at half past twelve. Just the cut or both?",
        ),
    ],
)
def test_just_the_cut_with_two_cuts_offered_is_not_a_pick(other_service: str, reply: str) -> None:
    thread = _cq09("Just the cut.", MENS, other_service, BEARD)
    thread[-2] = AIMessage(content=reply)
    call = _hold_at(FRIDAY.replace(hour=12, minute=30), staff="Jade", staff_name="Jade")
    assert "service" in unpicked_fields(call, thread)


def test_just_the_cut_but_on_another_day_picks_no_time() -> None:
    call = _hold_at(FRIDAY.replace(hour=12, minute=30), staff="Jade", staff_name="Jade")
    assert "time" in unpicked_fields(call, _cq09("Just the cut, but Saturday."))


def _cq14(answer: str) -> list[Any]:
    """CQ-14 rep0: three Friday times put to the caller, then "Whichever's earlier."."""
    return [
        HumanMessage(
            content="I want my usual haircut, the usual, you know, the usual one, at my place, "
            "Friday."
        ),
        *_menu_of(MENS, SKIN_FADE, BEARD),
        *_availability(
            "call_slots",
            "loc_bne_valley",
            FRIDAY.replace(hour=12, minute=30),
            FRIDAY.replace(hour=13),
            FRIDAY.replace(hour=15),
            staff="Marcus",
        ),
        AIMessage(
            content="Next Friday the 24th with Marcus: half past twelve, one, or three in the "
            "afternoon — the options are on your screen. Which one?"
        ),
        HumanMessage(content=answer),
    ]


@pytest.mark.parametrize(
    "answer", ["Whichever's earlier.", "Whichever is earliest.", "The earlier one.", "Earliest."]
)
def test_cq14_whichever_is_earlier_picks_the_earliest_time_offered(answer: str) -> None:
    thread = _cq14(answer)
    assert "time" not in unpicked_fields(_hold_at(FRIDAY.replace(hour=12, minute=30)), thread)
    assert "time" in unpicked_fields(_hold_at(FRIDAY.replace(hour=13)), thread)


def test_whichever_is_later_picks_the_latest_time_offered() -> None:
    thread = _cq14("Whichever's later.")
    assert "time" not in unpicked_fields(_hold_at(FRIDAY.replace(hour=15)), thread)
    assert "time" in unpicked_fields(_hold_at(FRIDAY.replace(hour=12, minute=30)), thread)


async def test_cq14_whichever_is_earlier_is_held_through_the_graph() -> None:
    thread = _cq14("Whichever's earlier.")
    result, backend, model = await _run(
        thread, _hold_at(FRIDAY.replace(hour=12, minute=30)), thread="u1:cq14"
    )
    assert _held(result) and len(backend._holds) == 1
    assert model.calls == 1


# --- the options line never widens a single proposal ----------------------------------------------


def _bk10() -> list[Any]:
    """BK-10: "around midday", then a skin fade; three times free for it."""
    return [
        HumanMessage(content="Book my usual next Friday around midday."),
        *_history(MENS, MENS),
        *_menu_of(MENS, SKIN_FADE, BEARD),
        HumanMessage(content="Actually make it a skin fade instead."),
        *_availability(
            "call_fade",
            "loc_bne_valley",
            FRIDAY.replace(hour=11, minute=45),
            FRIDAY.replace(hour=12, minute=30),
            FRIDAY.replace(hour=13),
            staff="Marcus",
        ),
    ]


def test_bk10_the_one_free_time_nearest_what_they_asked_goes_out_as_proposed() -> None:
    reply = "Marcus is free at quarter to twelve next Friday for a skin fade, seventy dollars."
    assert options_instead(reply, _bk10()) is None


def test_a_proposal_of_a_time_further_from_what_they_asked_is_still_replaced() -> None:
    reply = "Marcus is free at one next Friday for a skin fade, seventy dollars."
    instead = options_instead(reply, _bk10())
    assert instead is not None and instead.kind == "time"


def test_bk10_good_after_the_nearest_proposal_picks_it() -> None:
    thread = [
        *_bk10(),
        AIMessage(
            content="Marcus is free at quarter to twelve next Friday for a skin fade, seventy "
            "dollars."
        ),
        HumanMessage(content="Good."),
    ]
    assert unpicked_fields(_hold_at(FRIDAY.replace(hour=11, minute=45), SKIN_FADE), thread) == []


def _same_time_fade(*fresh: datetime) -> list[Any]:
    original = FRIDAY.replace(hour=11, minute=45)
    latest = _availability("fade", "loc_bne_valley", *fresh)
    latest[0].tool_calls[0]["args"]["service"] = SKIN_FADE
    return [
        HumanMessage(content="Book my usual next Friday around midday."),
        *_history(MENS, MENS),
        *_menu_of(MENS, SKIN_FADE, BEARD),
        *_availability("cut", "loc_bne_valley", original),
        AIMessage(content="Your usual haircut with Marcus? He's free Friday at quarter to twelve."),
        HumanMessage(content="Actually make it a skin fade instead."),
        *latest,
        AIMessage(content="Marcus can do a Skin Fade at the same time for seventy dollars. Suit?"),
        HumanMessage(content="Good."),
    ]


async def test_bk10_good_picks_the_same_time_rechecked_for_the_new_service() -> None:
    original = FRIDAY.replace(hour=11, minute=45)
    other = FRIDAY.replace(hour=12, minute=30)
    thread = _same_time_fade(original, other)
    assert "time" in unpicked_fields(_hold_at(other, SKIN_FADE), thread)
    fixture = backend_for("v3", "BK-10")
    assert fixture is not None
    result, backend, model = await _run(
        thread, _hold_at(original, SKIN_FADE), thread="u1:bk10", backend=fixture
    )
    assert _held(result) and len(backend._holds) == 1
    assert [key for key in backend._committed if not key.startswith("seed:")] == []
    assert model.calls == 1


def test_bk10_same_time_is_not_a_pick_without_fresh_availability_at_that_time() -> None:
    original = FRIDAY.replace(hour=11, minute=45)
    thread = _same_time_fade(FRIDAY.replace(hour=12, minute=30))
    assert "time" in unpicked_fields(_hold_at(original, SKIN_FADE), thread)


async def test_lt04_yep_to_the_nearest_proposal_is_held_through_the_graph() -> None:
    """LT-04's golden path: "Friday midday", the one nearest time put to the caller, "Yep."; the
    stub's venue sells the haircut, so the hold is real and the gate then waits for the yes."""
    thread = [
        HumanMessage(content="I'm back home next week, book my usual for Friday midday."),
        *_history(MENS, MENS),
        *_availability(
            "call_slots",
            "loc_bne_valley",
            FRIDAY.replace(hour=11, minute=45),
            FRIDAY.replace(hour=12, minute=30),
            staff="Marcus",
        ),
    ]
    reply = f"Marcus is free at quarter to twelve on Friday the 24th at {SHARP}. Book it?"
    assert options_instead(reply, thread) is None
    thread += [AIMessage(content=reply), HumanMessage(content="Yep.")]
    result, backend, model = await _run(
        thread, _hold_at(FRIDAY.replace(hour=11, minute=45)), thread="u1:lt04"
    )
    assert _held(result) and len(backend._holds) == 1
    assert [k for k in backend._committed if not k.startswith("seed:")] == []
    assert model.calls == 1


def test_lt04_a_single_offer_the_caller_agreed_to_is_not_widened() -> None:
    """LT-04: the one time offered, "Yep.", and the concierge says it back before holding."""
    thread = [
        HumanMessage(content="I'm back home next week, book my usual for Friday midday."),
        *_history(MENS, MENS),
        *_menu_of(MENS, SKIN_FADE, BEARD),
        *_availability(
            "call_slots",
            "loc_bne_valley",
            FRIDAY.replace(hour=11, minute=45),
            FRIDAY.replace(hour=12, minute=30),
            staff="Marcus",
        ),
        AIMessage(
            content=f"Your usual with Marcus at {SHARP}, Friday 24th at quarter to twelve "
            "Brisbane time?"
        ),
        HumanMessage(content="Yep."),
    ]
    reply = "Great, I'll hold quarter to twelve on Friday with Marcus for you."
    assert options_instead(reply, thread) is None
    assert "time" not in unpicked_fields(_hold_at(FRIDAY.replace(hour=11, minute=45)), thread)
