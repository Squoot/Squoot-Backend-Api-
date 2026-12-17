"""A bare hour after a day is a time to ask first (golden run 2026-12-11, CR-08 and RE-02).

"Tuesday 11." (CR-08) and "Book with Marco Monday 3." (RE-02) were each answered with "What time
suits you?": ``ask_first._TIME`` read "at 11" or "11am" as a time but not an hour standing alone.
It now reads the same bare hour the caller-pick guard reads (``caller_pick.spoken_clock_times``),
with the same guards: a count, a price or a date is never a time.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import HumanMessage

from concierge.tools.ask_first import ASK_FIRST_PREFIX, missing_for_booking, names_a_time

from .test_ask_first_booking import _find, _result, _turn, one_time


@pytest.mark.parametrize(
    "said",
    [
        "Tuesday 11.",  # CR-08, verbatim
        "Book with Marco Monday 3.",  # RE-02, verbatim
        "Book the usual Monday 3.",  # CF-06
        "Monday 3",
        "11 is good, Tuesday.",
        "Fine, 9 Monday.",
    ],
)
def test_a_bare_hour_said_with_a_day_is_a_time(said: str) -> None:
    missing = missing_for_booking([HumanMessage(content=said)], what="Haircuts", area=None)
    assert "time" not in missing


@pytest.mark.parametrize(
    "said",
    [
        "A haircut for 2 people Tuesday.",
        "Tuesday, I need 2 haircuts.",
        "A haircut Tuesday, under $65.",
        "A haircut on the 3 Tuesday.",
        "A haircut Tuesday for 4.",
        "Tuesday, option 2.",
        "A haircut Tuesday the 21st.",
    ],
)
def test_a_count_a_price_or_a_date_is_still_no_time(said: str) -> None:
    # A day alone is enough to search now (golden round 5, FX-04), so this is read as the time
    # words directly: none of these says one.
    assert not names_a_time(said)


async def test_cr08_tuesday_11_searches_through_the_real_graph() -> None:
    """CR-08 rep1: "Tuesday 11." and the model searched with around 11:00 near the caller; the
    search ran instead of being refused with "What time suits you?"."""
    backend = one_time()
    result, model = await _turn(
        backend, [HumanMessage(content="Tuesday 11.")], [_find(around="11:00")], thread="u1:cr08"
    )
    answer = _result(result)
    assert not (isinstance(answer, str) and answer.startswith(ASK_FIRST_PREFIX))
    assert backend.searches, "the search ran"
    assert model.calls == 2
