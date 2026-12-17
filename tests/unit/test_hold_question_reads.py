"""A question at an open hold may read before it is answered, flag off too (golden round 5, fix
list FX-10; PT-05).

PT-05 round 5, turn 2: "What are the next available days?" at Monday's readback got "I've only
checked Monday so far. I can look at other days…". With ``model_decides`` off the question went to
``_side_reply``, which holds no tools. Now a question (it ends in "?" or starts with a question
word) goes to ``_hold_question_reply`` whatever the flag: reads only, the hold kept open, a reply
claiming completion replaced. Anything else unclear still gets the short side reply.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.graph import build_graph
from concierge.config import get_settings
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal
from tests.unit._caller_picked import caller_picked
from tests.unit.test_conflict_check_calendar_events import ReadingModel, _call

BRISBANE = ZoneInfo("Australia/Brisbane")
NOW = datetime(2026, 7, 17, 0, 0, tzinfo=UTC)
MONDAY_3PM = datetime(2026, 7, 20, 15, 0, tzinfo=BRISBANE)
USER = Principal(user_id="u1")
HOLD = {
    "business_id": "biz_salon_1",
    "service": "Men's Haircut",
    "start_at": MONDAY_3PM.isoformat(),
    "location_id": "loc_bne_valley",
}
DAYS = {
    "business_id": "biz_salon_1",
    "service": "Men's Haircut",
    "location_id": "loc_bne_valley",
    "date_from": "2026-07-21",
    "date_to": "2026-07-22",
}
ANSWER = "Tuesday at eleven or Wednesday at three. Keep Monday at three, yes or no?"


@pytest.fixture(autouse=True)
def _flag_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CONCIERGE_MODEL_DECIDES", raising=False)
    get_settings.cache_clear()
    assert get_settings().model_decides is False


def _config(thread: str) -> dict[str, Any]:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread}}


async def _at_the_readback(model: ReadingModel, thread: str) -> tuple[Any, StubBackend]:
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)
    first = await graph.ainvoke(
        {
            "messages": [
                *caller_picked({"name": "hold_create_booking", "args": HOLD}),
                HumanMessage(content="Book it."),
            ],
            "pending_confirmation": None,
        },
        config=_config(thread),
    )
    assert first["__interrupt__"][0].value["type"] == "confirm_booking"
    return graph, backend


async def test_pt05_the_next_days_are_read_and_said_with_the_hold_kept_open() -> None:
    model = ReadingModel(
        [
            _call("hold_create_booking", "call_hold", **HOLD),
            _call("get_availability", "call_days", **DAYS),
            AIMessage(content=ANSWER),
        ]
    )
    graph, backend = await _at_the_readback(model, "u1:pt05")

    second = await graph.ainvoke(
        Command(resume="What are the next available days?"), config=_config("u1:pt05")
    )

    prompt = second["__interrupt__"][0].value
    assert prompt["type"] == "confirm_booking", "the hold is still open"
    assert "Tuesday" in prompt["assistant_reply"] and "eleven" in prompt["assistant_reply"]
    # The read ran inside confirm: its answer was in the model's next call.
    (last,) = model.seen[-1:]
    read = [m for m in last if isinstance(m, ToolMessage) and m.tool_call_id == "call_days"]
    assert read, "get_availability ran inside confirm"
    assert "2026-07-21" in str(read[0].content) or "Tuesday" in str(read[0].content)
    assert [k for k in backend._committed if not k.startswith("seed:")] == []
    # The hold, the read, the answer: a replay never called the model again.
    assert len(model.seen) == 3


async def test_a_garbled_answer_still_gets_the_short_check_and_no_reads() -> None:
    model = ReadingModel(
        [
            _call("hold_create_booking", "call_hold", **HOLD),
            AIMessage(content="Sorry, was that a yes?"),
        ]
    )
    graph, _backend = await _at_the_readback(model, "u1:pt05-garbled")

    second = await graph.ainvoke(
        Command(resume="mm the blue one"), config=_config("u1:pt05-garbled")
    )

    assert second["__interrupt__"][0].value["assistant_reply"] == "Sorry, was that a yes?"
    assert len(model.seen) == 2
    # The side reply's own note: no tools now.
    assert "you cannot look anything up now" in str(model.seen[-1][-1].content)


async def test_cf04_price_objection_routes_to_read_capable_hold_question_reply() -> None:
    cheaper_reply = (
        "QuickClips Express has a Men's Haircut for 35 Australian dollars. "
        "Keep Sharp and Co. at 65, yes or no?"
    )
    model = ReadingModel(
        [
            _call("hold_create_booking", "call_hold", **HOLD),
            _call(
                "get_service_pricing",
                "call_price",
                business_id="biz_salon_2",
                service="Men's Haircut",
            ),
            AIMessage(content=cheaper_reply),
        ]
    )
    graph, backend = await _at_the_readback(model, "u1:cf04")

    second = await graph.ainvoke(
        Command(resume="Yes, but not at that price."), config=_config("u1:cf04")
    )

    prompt = second["__interrupt__"][0].value
    assert prompt["type"] == "confirm_booking", "the hold is still open"
    assert "QuickClips" in prompt["assistant_reply"]
    (last,) = model.seen[-1:]
    read = [m for m in last if isinstance(m, ToolMessage) and m.tool_call_id == "call_price"]
    assert read, "get_service_pricing ran inside confirm"
    synthetic = str(model.seen[1][-1].content)
    assert "you cannot look anything up now" not in synthetic
    # FX-10 f/u: price/term objections direct the model to search for a cheaper/fitting
    # alternative with search_providers/find_openings and offer it, not re-ask yes or no.
    assert "search_providers" in synthetic and "find_openings" in synthetic, synthetic
    assert "cheaper" in synthetic and "offer" in synthetic, synthetic
    assert "ask them to confirm yes or no" not in synthetic, synthetic
    assert "Sorry, was that a yes?" not in synthetic, synthetic
    assert [k for k in backend._committed if not k.startswith("seed:")] == []
    assert len(model.seen) == 3


async def test_price_question_still_uses_question_branch_not_objection_branch() -> None:
    """Control: a pure price question ("How much does it cost?") still answers briefly and asks
    yes or no rather than treating the caller as rejecting the hold."""
    model = ReadingModel(
        [
            _call("hold_create_booking", "call_hold", **HOLD),
            AIMessage(content="It's 65 Australian dollars. Shall I book it?"),
        ]
    )
    graph, _backend = await _at_the_readback(model, "u1:price-q")

    await graph.ainvoke(Command(resume="How much does it cost?"), config=_config("u1:price-q"))

    synthetic = str(model.seen[1][-1].content)
    assert "answer it briefly" in synthetic and "ask them to confirm yes or no" in synthetic, (
        synthetic
    )


@pytest.mark.parametrize(
    "utterance",
    [
        "Yes, but not at that price.",
        "That's too expensive.",
        "Not for $65.",
        "Yes, but only if it's earlier.",
        "Yes, but not with Marcus.",
    ],
)
def test_objects_to_terms_matches_price_and_term_objections(utterance: str) -> None:
    from concierge.brain.graph import _objects_to_terms

    assert _objects_to_terms(utterance)


@pytest.mark.parametrize(
    "utterance",
    [
        "mm the blue one",
        "mmm sorry what was that",
        "wait a second",
        "yes hang on",
        "not sure",
    ],
)
def test_objects_to_terms_ignores_garbled_and_pause_replies(utterance: str) -> None:
    from concierge.brain.graph import _objects_to_terms

    assert not _objects_to_terms(utterance)
