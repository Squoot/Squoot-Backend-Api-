"""A weekday alone picks the one time offered that day (golden round 5, fix list FX-16 guard half;
LT-02).

LT-02 round 5: the times read were one a day; the caller answered "Thursday." and the agent asked
again ("…one free time …: two in the afternoon. Want that one?"), an extra turn. In round 4 a model
that held after "Thursday." was refused: "Not held: the service and time in this proposal is not
one the caller picked". A caller who names only a weekday, when exactly one time was offered on
that day, has picked it. Two times that day, or a time not offered, is no pick. The readback and
the explicit yes still decide (ADR-0008).
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from concierge.brain.caller_pick import unpicked_fields

from .test_caller_pick_golden_triage import MONDAY, _availability, _hold_at
from .test_caller_picks import _held, _run

TUESDAY = MONDAY.replace(day=21)
THURSDAY = MONDAY.replace(day=23)


def _thread(answer: str, *thursdays: int) -> list[Any]:
    starts = [MONDAY.replace(hour=14), TUESDAY.replace(hour=9)]
    starts += [THURSDAY.replace(hour=h) for h in thursdays or (14,)]
    return [
        HumanMessage(content="Book a men's haircut next week."),
        *_availability("call_slots", "loc_bne_valley", *starts, staff="Marcus"),
        AIMessage(content="Monday at two, Tuesday at nine or Thursday at two. Which day suits?"),
        HumanMessage(content=answer),
    ]


@pytest.mark.parametrize("answer", ["Thursday.", "Thursday", "Thursday please.", "On Thursday."])
def test_lt02_a_weekday_alone_picks_the_one_time_that_day(answer: str) -> None:
    assert "time" not in unpicked_fields(_hold_at(THURSDAY.replace(hour=14)), _thread(answer))


def test_two_times_that_day_is_no_pick() -> None:
    thread = _thread("Thursday.", 14, 16)
    assert "time" in unpicked_fields(_hold_at(THURSDAY.replace(hour=14)), thread)


def test_a_time_not_offered_that_day_is_no_pick() -> None:
    assert "time" in unpicked_fields(_hold_at(THURSDAY.replace(hour=16)), _thread("Thursday."))


def test_a_weekday_with_more_words_is_not_read_as_a_pick() -> None:
    thread = _thread("Thursday, but is there anything later?")
    assert "time" in unpicked_fields(_hold_at(THURSDAY.replace(hour=14)), thread)


async def test_lt02_thursday_is_held_through_the_graph() -> None:
    thread = _thread("Thursday.")
    result, backend, model = await _run(
        thread, _hold_at(THURSDAY.replace(hour=14)), thread="u1:lt02"
    )
    assert _held(result) and len(backend._holds) == 1
    assert model.calls == 1
