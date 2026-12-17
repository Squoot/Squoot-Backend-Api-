"""Ask first, but never ask WHERE when the caller's device already says (golden run 2026-12-11).

BK-02, BK-16, CQ-08 and ME-06: the model passed ``near_me`` and the caller's location was known
(``LOCATION_CONFIG_KEY``), and the first ``find_openings`` was still refused with "Near you or
somewhere else?". The golden set's must-never: "ask where when location is known". A known
location answers WHERE (search near it); with none the question stays.

SD-12: "a barber in Paris". A city in a country Squoot does not cover is said to be not covered,
never answered with a request for a nearby suburb.

Driven through the real graph with a scripted model, as ``test_ask_first_booking.py`` is.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.brain.prompt_rules import rule_by_id
from concierge.tools import capabilities
from concierge.tools.ask_first import ASK_FIRST_PREFIX, missing_for_booking
from concierge.tools.backend import PlaceNotRecognized, StubBackend
from concierge.tools.principal import Principal

from .test_ask_first_booking import (
    WEEKDAY,
    ScriptedModel,
    _config,
    _find,
    _result,
    one_time,
)


async def _turn(said: list[Any], call: dict, *, located: bool, thread: str) -> tuple[Any, Any]:
    backend = one_time()
    model = ScriptedModel([AIMessage(content="", tool_calls=[call]), AIMessage(content="Reply.")])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)
    result = await graph.ainvoke(
        {"messages": said, "pending_confirmation": None},
        config=_config(thread, located=located),
    )
    return _result(result), backend


def test_a_known_location_answers_where() -> None:
    said = [HumanMessage(content=f"Book me a haircut this {WEEKDAY} at 3pm.")]
    assert missing_for_booking(said, what="Haircut", area=None, located=True) == []
    assert missing_for_booking(said, what="Haircut", area=None) == ["where"]


def test_a_known_location_answers_only_where() -> None:
    said = [HumanMessage(content="I need a haircut.")]
    assert missing_for_booking(said, what="Haircut", area=None, located=True) == ["day", "time"]


def test_a_place_the_caller_never_said_is_still_not_theirs() -> None:
    said = [HumanMessage(content=f"Book me a haircut this {WEEKDAY} at 3pm.")]
    assert missing_for_booking(said, what="Haircut", area="Paddington", located=True) == ["where"]


async def test_bk02_the_first_search_runs_near_a_known_location() -> None:
    """BK-02: "Book me a haircut this Monday at 3pm." with the caller's device located."""
    said = [HumanMessage(content=f"Book me a haircut this {WEEKDAY} at 3pm.")]
    answer, backend = await _turn(
        said, _find(around="15:00", what="Haircut"), located=True, thread="u1:bk02"
    )
    assert isinstance(answer, dict), answer
    assert len(backend.searches) == 1


async def test_me06_the_model_passing_no_near_me_still_searches_near_a_known_location() -> None:
    """ME-06's first turn, with the model leaving ``near_me`` out: the location is the where."""
    said = [HumanMessage(content=f"Book me a haircut {WEEKDAY} afternoon.")]
    call = _find(what="Haircut", near_me=False, around=None, from_time="12:00", to_time="17:00")
    answer, backend = await _turn(said, call, located=True, thread="u1:me06")
    assert isinstance(answer, dict), answer
    assert len(backend.searches) == 1


async def test_with_no_location_where_is_still_asked() -> None:
    said = [HumanMessage(content=f"Book me a haircut this {WEEKDAY} at 3pm.")]
    answer, backend = await _turn(
        said, _find(around="15:00", what="Haircut"), located=False, thread="u1:nowhere"
    )
    assert isinstance(answer, str) and answer.startswith(ASK_FIRST_PREFIX)
    assert '"Which suburb?"' in answer
    assert backend.searches == []


def test_the_prompt_says_a_known_location_is_the_where() -> None:
    text = rule_by_id("discovery.ask-first-then-real-openings").text
    assert "pass `near_me`" in text
    assert "never ask where" in text


# --- SD-12: a city in a country with no venues -----------------------------------------------


class _NoParis(StubBackend):
    """A backend that resolves the place before the country, as the golden world's does."""

    async def search_providers(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        raise PlaceNotRecognized(str(kwargs.get("area")))


async def test_sd12_a_city_in_an_uncovered_country_is_said_to_be_not_covered() -> None:
    backend = _NoParis()
    try:
        await capabilities.search_providers(
            Principal(user_id="u1"),
            backend,
            "",
            "Barbershops",
            None,
            None,
            area="Paris",
            country="FR",
        )
    except Exception as exc:  # noqa: BLE001 — the refusal is the answer
        text = str(exc)
    else:
        raise AssertionError("an uncovered country searches nothing")
    assert "is not one of the countries Squoot covers" in text
    assert "no bookable venues in FR yet" in text
    assert "nearby suburb" not in text


async def test_a_place_not_found_in_a_covered_country_still_asks_for_a_nearby_place() -> None:
    backend = _NoParis()
    try:
        await capabilities.search_providers(
            Principal(user_id="u1"),
            backend,
            "",
            "Barbershops",
            None,
            None,
            area="Narnia",
            country="AU",
        )
    except PlaceNotRecognized as exc:
        assert "ask the caller for a nearby suburb or city" in str(exc)
    else:
        raise AssertionError("an unknown place searches nothing")


def test_the_not_found_text_puts_the_other_country_first() -> None:
    text = str(PlaceNotRecognized("Paris"))
    assert text.index("another country") < text.index("ask the caller for a nearby suburb or city")
    assert "not covered" in text
