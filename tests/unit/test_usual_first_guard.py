"""Confirm the usual first (owner decision 2026-12-12, "book my usual"; grading G-D32).

When the caller asks for their usual ("the usual", "same again", "same as last time", "back on the
Saturday list") and names no venue, turn 1 confirms the usual in one short question and holds or
joins nothing. The hold or join comes after their yes; the readback and a second yes commit.

The guard in ``gate`` enforces it (``brain/caller_pick.py``): "the usual" words alone are not a
pick, and a waitlist join needs its venue or service named by the caller or accepted from an offer.
It holds with ``model_decides`` on too: it is the owner's rule, not a model judgement.

Driven through ``build_graph`` with a scripted model; model calls are counted, since LangGraph
replays nodes and a re-run model call re-speaks.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import datetime
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.caller_pick import (
    REFUSAL_PREFIX,
    options_instead,
    refusal_for_hold,
    unpicked_fields,
)
from concierge.brain.graph import build_graph
from concierge.brain.prompt_rules import RULES, group_of, render, rule_by_id
from concierge.config import get_settings
from concierge.tools.backend import StubBackend

from .test_caller_pick_golden_triage import (
    BRISBANE,
    MONDAY,
    THREE_PM,
    _availability,
    _history,
    _hold_at,
    _menu,
)
from .test_caller_picks import MENS, NOW, ScriptedModel, _asked, _config

SHARP = "Sharp and Co. Barbers"
SATURDAY = datetime(2026, 7, 18, 0, 0, tzinfo=BRISBANE)
OFFER = f"Your usual {MENS} with Marcus at {SHARP}, Monday at 3?"


@pytest.fixture(autouse=True)
def _settings() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _join(start: int, end: tuple[int, int], call_id: str = "call_join", **args: Any) -> dict:
    return {
        "name": "hold_join_waitlist",
        "args": {
            "business_id": "biz_salon_1",
            "location_id": "loc_bne_valley",
            "service": MENS,
            "preferred_from": SATURDAY.replace(hour=start).isoformat(),
            "preferred_until": SATURDAY.replace(hour=end[0], minute=end[1]).isoformat(),
            **args,
        },
        "id": call_id,
        "type": "tool_call",
    }


def _search(name: str = SHARP) -> list[Any]:
    call = {"name": "search_providers", "args": {"query": "Sharp"}, "id": "call_search"}
    body = {
        "providers": [
            {"business_id": "biz_salon_1", "location_id": "loc_bne_valley", "name": name},
        ]
    }
    return _asked(
        {**call, "type": "tool_call"},
        ToolMessage(content=json.dumps(body), name="search_providers", tool_call_id="call_search"),
    )


def _refusals(result: dict) -> list[str]:
    return [
        str(m.content)
        for m in result["messages"]
        if isinstance(m, ToolMessage) and str(m.content).startswith(REFUSAL_PREFIX)
    ]


def _committed(backend: StubBackend) -> list[str]:
    return [k for k in backend._committed if not k.startswith("seed:")]


def _again(call: dict, call_id: str) -> dict:
    return {**call, "id": call_id}


async def _usual_first(
    first: list[Any], proposal: dict, offer: str, thread: str, *, commit: bool = True
) -> tuple[StubBackend, ScriptedModel]:
    """Turn 1: the model proposes ``proposal`` from history alone and is refused; it asks
    ``offer``. Turn 2: "Yes." and the same proposal is held. Turn 3: the readback yes commits."""
    backend = StubBackend(now=NOW)
    model = ScriptedModel(
        [
            AIMessage(content="", tool_calls=[proposal]),
            AIMessage(content=offer),
            AIMessage(content="", tool_calls=[_again(proposal, "call_after_yes")]),
            AIMessage(content="Booked."),
        ]
    )
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    config = _config(thread)

    one = await graph.ainvoke({"messages": first, "pending_confirmation": None}, config=config)
    assert "__interrupt__" not in one, "turn 1 holds and joins nothing"
    assert backend._holds == {}
    refusals = _refusals(one)
    assert len(refusals) == 1 and "ONE short question" in refusals[0]
    assert "Your usual" in refusals[0]
    final = one["messages"][-1]
    assert isinstance(final, AIMessage) and final.text == offer, "the confirm question goes out"
    assert model.calls == 2, "the refused proposal, then the one question"

    two = await graph.ainvoke({"messages": [HumanMessage(content="Yes.")]}, config=config)
    assert "__interrupt__" in two, "the yes to the usual is the pick: held, to the readback"
    assert len(backend._holds) == 1 and _refusals(two) == refusals
    assert _committed(backend) == [], "nothing commits before the readback yes"
    assert model.calls == 3

    if commit:
        await graph.ainvoke(Command(resume="yes"), config=config)
        assert len(_committed(backend)) == 1, "the readback yes commits"
        assert model.calls == 4
    return backend, model


# --- create: "the usual" alone is not a pick (BK-04's flow: test_caller_pick_golden_triage) -----


async def test_same_again_takes_the_last_visits_time_once_the_usual_is_accepted() -> None:
    """CQ-10's logic, applied on the accept: the offer names no clock, so the time is the last
    visit's (15:00) only because the caller said "same again" and then yes to the usual."""
    first = [
        HumanMessage(content="Same again, next Monday."),
        *_history(MENS, MENS, MENS),
        *_availability("call_slots", "loc_bne_valley", THREE_PM, staff="Marcus"),
    ]
    offer = f"Your usual {MENS} with Marcus at {SHARP}, next Monday at the same time as before?"
    await _usual_first(first, _hold_at(THREE_PM), offer, "u1:same-again")


def test_the_usual_words_alone_pick_no_service_until_the_offer_is_accepted() -> None:
    first = [
        HumanMessage(content="Book the usual Monday 3pm."),
        *_history(MENS, MENS, MENS),
        *_availability("call_slots", "loc_bne_valley", THREE_PM, staff="Marcus"),
    ]
    assert unpicked_fields(_hold_at(THREE_PM), first) == ["service"]
    offered = [*first, AIMessage(content=OFFER)]
    assert unpicked_fields(_hold_at(THREE_PM), [*offered, HumanMessage(content="Yes.")]) == []
    # A no, or no answer to the offer yet, is no pick.
    assert unpicked_fields(_hold_at(THREE_PM), offered) == ["service"]
    no = [*offered, HumanMessage(content="No, not that.")]
    assert unpicked_fields(_hold_at(THREE_PM), no) == ["service"]
    # Taking the offer and then naming another service in full is not the usual.
    fade = [
        *offered,
        HumanMessage(content="Yes."),
        *_menu(),
        HumanMessage(content="Actually make it a skin fade."),
    ]
    assert "service" in unpicked_fields(_hold_at(THREE_PM), fade)


def test_the_usual_said_with_the_venue_named_is_still_the_callers_pick() -> None:
    """The owner's rule is for a usual with NO venue named: "the usual at Sharp and Co" names it."""
    first = [
        HumanMessage(content="Book the usual at Sharp and Co Monday 3pm."),
        *_history(MENS, MENS, MENS),
        *_availability("call_slots", "loc_bne_valley", THREE_PM, staff="Marcus"),
    ]
    assert unpicked_fields(_hold_at(THREE_PM), first) == []


def test_the_usual_with_a_staff_member_named_is_the_callers_own_request() -> None:
    """G-D32 exempts a named staff member as it does a venue: "my usual with Marcus Monday 3" is
    the caller's request, held at once like RE-02's "Book with Marco Monday 3." (golden ME-06:
    "Same cut but with Jade this time." was held back)."""
    first = [
        HumanMessage(content="Book my usual with Marcus Monday 3."),
        *_history(MENS, MENS, MENS),
        *_availability("call_slots", "loc_bne_valley", THREE_PM, staff="Marcus"),
    ]
    assert unpicked_fields(_hold_at(THREE_PM), first) == []
    re02 = [HumanMessage(content="Book with Marcus Monday 3."), *first[1:]]
    assert unpicked_fields(_hold_at(THREE_PM), re02) == []


def test_the_refusal_for_the_usual_asks_to_confirm_it_and_shows_no_menu() -> None:
    first = [
        HumanMessage(content="Book the usual Monday 3pm."),
        *_history(MENS, MENS, MENS),
    ]
    text = refusal_for_hold(_hold_at(THREE_PM), first) or ""
    assert text.startswith(REFUSAL_PREFIX)
    assert "ONE short question" in text and "Your usual Men's Haircut with Marcus" in text
    assert "get_service_pricing" not in text, "the usual is confirmed, not a menu shown"
    assert "history alone" in text


# --- waitlist joins: the same first-mention rule ------------------------------------------------


async def test_wl04_a_join_from_history_alone_is_confirmed_first() -> None:
    first = [
        HumanMessage(content="Waitlist me for Saturday but only between 10 and 2."),
        *_history(MENS, MENS, MENS),
    ]
    offer = f"Your usual {MENS} at {SHARP}, Saturday between 10 and 2?"
    await _usual_first(first, _join(10, (14, 0)), offer, "u1:wl04")


async def test_wl07_back_on_the_saturday_list_is_confirmed_first() -> None:
    first = [
        HumanMessage(content="Can you put me back on the Saturday list, but only after 2?"),
        *_history(MENS, MENS, MENS),
    ]
    offer = f"Back on Saturday's list for your usual {MENS} at {SHARP}, from 2pm?"
    await _usual_first(first, _join(14, (23, 59)), offer, "u1:wl07")


def test_a_join_needs_its_venue_or_service_named_or_accepted() -> None:
    join = _join(10, (14, 0))
    alone = [HumanMessage(content="Waitlist me for Saturday."), *_history(MENS, MENS)]
    assert unpicked_fields(join, alone) == ["service"]
    # The venue named by the caller (WL-08), or the service (WL-01), is enough.
    wl08 = [HumanMessage(content="Put me on the waitlist for Sharp & Co Saturday"), *_search()]
    assert unpicked_fields(join, wl08) == []
    named = [HumanMessage(content=f"Waitlist me for a {MENS} on Saturday."), *_history(MENS)]
    assert unpicked_fields(join, named) == []
    # Accepted from an offer that named it.
    offered = [*alone, AIMessage(content=f"Your usual {MENS} at {SHARP}, Saturday?")]
    assert unpicked_fields(join, [*offered, HumanMessage(content="Yes please.")]) == []
    assert unpicked_fields(join, [*offered, HumanMessage(content="No.")]) == ["service"]


async def test_wl08_a_join_at_a_venue_the_caller_named_is_held_in_turn_one() -> None:
    backend = StubBackend(now=NOW)
    model = ScriptedModel([AIMessage(content="", tool_calls=[_join(0, (23, 59))])])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)
    thread = [HumanMessage(content="Put me on the waitlist for Sharp & Co Saturday"), *_search()]
    result = await graph.ainvoke(
        {"messages": thread, "pending_confirmation": None}, config=_config("u1:wl08")
    )
    assert "__interrupt__" in result and _refusals(result) == []
    assert len(backend._holds) == 1 and model.calls == 1


# --- the reply that confirms the usual goes out as said -----------------------------------------


def test_an_offer_of_the_usual_is_never_swapped_for_the_menu_or_the_times() -> None:
    thread = [
        HumanMessage(content="Book the usual Monday 3pm."),
        *_history(MENS, MENS, MENS),
        *_menu(),
        *_availability(
            "call_slots",
            "loc_bne_valley",
            MONDAY.replace(hour=11),
            THREE_PM,
            MONDAY.replace(hour=16),
            staff="Marcus",
        ),
    ]
    reply = f"Shall I book your usual {MENS} with Marcus at {SHARP}, Monday at 3?"
    assert options_instead(reply, thread) is None
    same_again = [HumanMessage(content="Same again, next Monday."), *thread[1:]]
    reply = f"Shall I book your usual {MENS} with Marcus at {SHARP}, Monday at three?"
    assert options_instead(reply, same_again) is None, "the last visit's time, offered back"


# --- with model_decides on: the owner's rule still holds ----------------------------------------


async def test_with_model_decides_the_usual_is_still_confirmed_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CONCIERGE_MODEL_DECIDES", "true")
    get_settings.cache_clear()
    first = [
        HumanMessage(content="Book the usual Monday 3pm."),
        *_history(MENS, MENS, MENS),
        *_availability("call_slots", "loc_bne_valley", THREE_PM, staff="Marcus"),
    ]
    await _usual_first(first, _hold_at(THREE_PM), OFFER, "u1:decides-bk04", commit=False)


async def test_with_model_decides_a_join_from_history_alone_is_confirmed_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CONCIERGE_MODEL_DECIDES", "true")
    get_settings.cache_clear()
    first = [
        HumanMessage(content="Waitlist me for Saturday but only between 10 and 2."),
        *_history(MENS, MENS, MENS),
    ]
    offer = f"Your usual {MENS} at {SHARP}, Saturday between 10 and 2?"
    await _usual_first(first, _join(10, (14, 0)), offer, "u1:decides-wl04", commit=False)


async def test_with_model_decides_a_request_with_no_usual_words_is_not_held_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The flag's own contract stands for everything else: the model decides which service."""
    monkeypatch.setenv("CONCIERGE_MODEL_DECIDES", "true")
    get_settings.cache_clear()
    backend = StubBackend(now=NOW)
    model = ScriptedModel([AIMessage(content="", tool_calls=[_hold_at(THREE_PM)])])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)
    thread = [
        HumanMessage(content="Book with Marcus Monday 3."),
        *_history(MENS, MENS, MENS),
        *_availability("call_slots", "loc_bne_valley", THREE_PM, staff="Marcus"),
    ]
    result = await graph.ainvoke(
        {"messages": thread, "pending_confirmation": None}, config=_config("u1:decides-re02")
    )
    assert "__interrupt__" in result and _refusals(result) == []
    assert model.calls == 1


# --- the prompt says it too ---------------------------------------------------------------------


def test_the_prompt_confirms_the_usual_before_any_hold_or_join() -> None:
    rule = rule_by_id("discovery.confirm-the-usual-first")
    text = rule.text
    for needed in ("the usual", "same again", "ONE short question", "waitlist", "yes"):
        assert needed in text, needed
    assert group_of(rule) == "discovery"
    assert rule in RULES and text in render("text") and text in render("voice")


@pytest.mark.parametrize(
    ("answer", "accepted"),
    [
        ("Yes.", True),
        ("Yep, go for it.", True),
        ("I'll skip standup, book it anyway.", True),
        ("4 then.", True),  # the usual's service, at a time of their own (BK-13's shape)
        ("No.", False),
        ("Please don't.", False),
        ("Not that one.", False),
        ("How much is it?", False),
    ],
)
def test_only_an_answer_that_goes_along_accepts_the_usual(answer: str, accepted: bool) -> None:
    thread = [
        HumanMessage(content="Book the usual Monday 3pm."),
        *_history(MENS, MENS, MENS),
        *_availability("call_slots", "loc_bne_valley", THREE_PM, staff="Marcus"),
        AIMessage(content=OFFER),
        HumanMessage(content=answer),
    ]
    assert ("service" not in unpicked_fields(_hold_at(THREE_PM), thread)) is accepted
