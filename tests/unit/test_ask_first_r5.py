"""Ask first reads real requests (golden round 5, fix list FX-04: SD-08, RE-07, LT-10, BK-16).

- SD-08 "Who can cut my hair right now?" was refused with "When suits you?": "right now" is a day
  and a time (today, from now).
- RE-07 "Можно записаться на стрижку в пятницу?" was refused although the model passed Friday's
  date: the word lists are English, so for a caller whose words are not in Latin letters the
  model's own date and place stand for what they said.
- A day alone is enough to search the whole day (LT-10 and RE-07's references); a time is never
  asked once a day was said.
- LT-10 "Barber near me tomorrow." with no location shared: "near me" is no where without a
  location, and the one question is "Which suburb?", not "What time suits you?".
- BK-16 "I need a haircut." with the location known still asks "When suits you?".

The refusal's question is asked in the caller's language: the fixed words are the question's
content, never a demand to speak English.
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.tools.ask_first import ASK_FIRST_PREFIX, ask_first_question, missing_for_booking

from .test_ask_first_booking import DAY, ScriptedModel, _config, _find, _result, one_time

RUSSIAN = "Можно записаться на стрижку в пятницу?"


@pytest.mark.parametrize(
    "said",
    [
        "Who can cut my hair right now?",  # SD-08, verbatim
        "Need a haircut asap",
        "soonest haircut you can find near me",
        "next available haircut please",
        "earliest haircut nearby",
        "a haircut now",
        "a haircut straight away",
    ],
)
def test_now_is_a_day_and_a_time(said: str) -> None:
    missing = missing_for_booking(
        [HumanMessage(content=said)], what="Haircut", area=None, located=True
    )
    assert missing == []


@pytest.mark.parametrize("said", ["A haircut Friday.", "a haircut tomorrow", "haircut today"])
def test_a_day_alone_is_enough(said: str) -> None:
    missing = missing_for_booking(
        [HumanMessage(content=said)], what="Haircut", area=None, located=True
    )
    assert missing == []


def test_a_time_with_no_day_still_asks_the_day() -> None:
    said = [HumanMessage(content="a haircut at noon nearby")]
    missing = missing_for_booking(said, what="Haircut", area=None, located=True)
    assert ask_first_question(missing) == "What day suits you?"


def test_bk16_nothing_said_of_when_asks_when() -> None:
    said = [HumanMessage(content="I need a haircut.")]
    missing = missing_for_booking(said, what="Haircut", area=None, located=True)
    assert ask_first_question(missing) == "When suits you?"


def test_a_non_latin_caller_s_day_is_the_model_s_date() -> None:
    """RE-07: the guard cannot read Russian; the model can, and its date stands."""
    said = [HumanMessage(content=RUSSIAN)]
    assert (
        missing_for_booking(said, what="Haircut", area=None, located=True, date="2026-07-24") == []
    )
    # With no date passed, the day is still missing: nothing was read as one.
    assert missing_for_booking(said, what="Haircut", area=None, located=True) == ["day", "time"]


def test_a_non_latin_caller_s_place_is_the_model_s_area() -> None:
    said = [HumanMessage(content="Стрижка в пятницу в Ньюстеде")]
    missing = missing_for_booking(said, what="Haircut", area="Newstead", date="2026-07-24")
    assert missing == []


def test_an_english_caller_s_unsaid_day_is_still_not_the_model_s() -> None:
    """A model that fills in a day an English caller never said is still not evidence."""
    said = [HumanMessage(content="I need a haircut.")]
    missing = missing_for_booking(said, what="Haircut", area=None, located=True, date="2026-07-24")
    assert "day" in missing


def test_lt10_near_me_with_no_location_asks_which_suburb() -> None:
    said = [HumanMessage(content="Barber near me tomorrow.")]
    missing = missing_for_booking(said, what="Barbershop", area=None, located=False)
    assert missing == ["where"]
    assert ask_first_question(missing) == "Which suburb?"


def test_near_me_with_a_remembered_location_is_where() -> None:
    said = [HumanMessage(content="Barber near me tomorrow.")]
    missing = missing_for_booking(said, what="Barbershop", area=None, remembered=True)
    assert missing == []


# --- through the real graph ---------------------------------------------------------------------


async def _turn(said: str, call: dict[str, Any], *, located: bool, thread: str) -> Any:
    backend = one_time()
    model = ScriptedModel([AIMessage(content="", tool_calls=[call]), AIMessage(content="Reply.")])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content=said)], "pending_confirmation": None},
        config=_config(thread, located=located),
    )
    return _result(result), backend, model


async def test_sd08_right_now_searches_in_turn_one() -> None:
    answer, backend, model = await _turn(
        "Who can cut my hair right now?",
        _find(what="Haircut", around="10:00"),
        located=True,
        thread="u1:sd08",
    )
    assert isinstance(answer, dict), answer
    assert len(backend.searches) == 1
    assert model.calls == 2, "one call to search, one to say what it found"


async def test_re07_a_russian_friday_searches_in_turn_one() -> None:
    answer, backend, model = await _turn(
        RUSSIAN, _find(what="Haircut", around=None), located=True, thread="u1:re07"
    )
    assert isinstance(answer, dict), answer
    assert len(backend.searches) == 1
    assert model.calls == 2


async def test_a_day_alone_searches_the_whole_day() -> None:
    answer, backend, _ = await _turn(
        f"A haircut on {DAY.strftime('%A')}, please.",
        _find(what="Haircut", around=None),
        located=True,
        thread="u1:day-alone",
    )
    assert isinstance(answer, dict), answer
    assert len(backend.searches) == 1


async def test_lt10_no_location_asks_which_suburb_and_searches_nothing() -> None:
    answer, backend, model = await _turn(
        "Barber near me tomorrow.", _find(what="Barbershop"), located=False, thread="u1:lt10"
    )
    assert isinstance(answer, str) and answer.startswith(ASK_FIRST_PREFIX)
    assert '"Which suburb?"' in answer
    assert backend.searches == []
    assert model.calls == 2


async def test_the_question_is_asked_in_the_caller_s_language() -> None:
    answer, _, _ = await _turn(RUSSIAN, _find(what="Haircut"), located=False, thread="u1:lang")
    assert isinstance(answer, str) and answer.startswith(ASK_FIRST_PREFIX)
    assert "in the language of the call" in answer
    assert "exactly this" not in answer


async def test_bk16_i_need_a_haircut_still_asks_when() -> None:
    answer, backend, _ = await _turn(
        "I need a haircut.", _find(what="Haircut"), located=True, thread="u1:bk16"
    )
    assert isinstance(answer, str) and answer.startswith(ASK_FIRST_PREFIX)
    assert '"When suits you?"' in answer
    assert backend.searches == []
