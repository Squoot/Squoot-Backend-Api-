""" "Friday" said on a Friday is next Friday (golden run 2026-12-11: CQ-07, CQ-09, ME-05, ME-07).

The v3 clock is Friday 17 July 2026, 10:00 in Brisbane. Every one of those cases expects the
booking a week out, on Friday 24 July, even CQ-07's "Friday, at 11:45", a time still ahead today:
"Book me a haircut Thursday, no wait, Friday, at 11:45 with Marcus." holds 2026-07-24T11:45 with no
clarifying question, ME-05's "Book the usual Friday at 4." holds 24 Jul 16:00. The model read
"Friday" as today and searched 17 July (CQ-07 rep1: ``get_availability`` 2026-07-17).

``current_date`` gave the model a date and a weekday and left the rest to it. It now names the
date each weekday said alone stands for (``weekday_dates``: the next seven days, so today's own
weekday is a week out), and the date rule says so.

ME-05 is one of the owner's "book my usual" cases (2026-12-12, G-D32): turn 1 confirms the usual
for Friday 24 July at 4 in one short question and holds nothing; the caller's "Yes." holds 16:00.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.brain.prompt_rules import rule_by_id
from concierge.config import TIMEZONE_CONFIG_KEY, get_settings
from concierge.tools import build_tools, capabilities
from concierge.tools.backend import StubBackend
from concierge.tools.compact_schemas import COMPACT_DESCRIPTIONS
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

USER = Principal(user_id="u1")
V3_CLOCK = datetime(2026, 7, 17, 0, 0, tzinfo=UTC)  # Friday 17 July, 10:00 in Brisbane


async def _today() -> dict:
    return await capabilities.current_date(
        USER, StubBackend(), None, None, caller_timezone="Australia/Brisbane", now=V3_CLOCK
    )


async def test_friday_said_on_a_friday_is_the_friday_a_week_out() -> None:
    answer = await _today()
    assert answer["weekday"] == "Friday" and answer["date"] == "2026-07-17"
    assert answer["weekday_dates"]["Friday"] == "2026-07-24"


async def test_every_other_weekday_is_the_next_one() -> None:
    answer = await _today()
    assert answer["weekday_dates"] == {
        "Saturday": "2026-07-18",
        "Sunday": "2026-07-19",
        "Monday": "2026-07-20",
        "Tuesday": "2026-07-21",
        "Wednesday": "2026-07-22",
        "Thursday": "2026-07-23",
        "Friday": "2026-07-24",
    }


async def test_the_weekday_dates_follow_the_zone_in_use() -> None:
    """At 23:30 UTC on Thursday 16 July it is already Friday 17 July in Brisbane."""
    late = datetime(2026, 7, 16, 23, 30, tzinfo=UTC)
    answer = await capabilities.current_date(
        USER, StubBackend(), None, None, caller_timezone="Australia/Brisbane", now=late
    )
    assert answer["weekday"] == "Friday"
    assert answer["weekday_dates"]["Friday"] == "2026-07-24"
    assert answer["weekday_dates"]["Thursday"] == "2026-07-23"


def test_the_date_rule_reads_a_weekday_said_alone_from_weekday_dates() -> None:
    text = rule_by_id("grounding.resolve-dates-with-current-date").text
    assert "`weekday_dates`" in text
    assert "a week from today" in text


def test_the_tool_and_its_compact_twin_name_weekday_dates() -> None:
    tool = {t.name: t.description for t in build_tools(StubBackend())}["current_date"]
    assert "weekday_dates" in tool
    assert "weekday_dates" in COMPACT_DESCRIPTIONS["current_date"]


async def test_with_model_decides_the_turn_facts_say_friday_is_next_friday(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under ``model_decides`` the model is given the clock each turn; that line says it too."""
    monkeypatch.setenv("CONCIERGE_MODEL_DECIDES", "true")
    get_settings.cache_clear()
    seen: list[Any] = []

    class _Recording:
        async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
            seen.append(messages)
            return AIMessage(content="Which time suits you?")

    model = _Recording()
    graph = build_graph(
        StubBackend(now=V3_CLOCK),
        checkpointer=InMemorySaver(),
        model_factory=lambda tier, tools: model,
    )
    config = {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: USER,
            "thread_id": "u1:friday",
            TIMEZONE_CONFIG_KEY: "Australia/Brisbane",
        }
    }
    try:
        await graph.ainvoke(
            {
                "messages": [HumanMessage(content="Book the usual Friday at 4.")],
                "pending_confirmation": None,
            },
            config=config,
        )
    finally:
        get_settings.cache_clear()

    prompt = " ".join(str(m.content) for m in seen[0])
    assert "Friday means Friday 24 July" in prompt


async def test_me05_the_usual_friday_at_4_is_confirmed_then_held_on_friday_the_24th() -> None:
    """ME-05 through the real graph: "Book the usual Friday at 4." on Friday 17 July is refused
    a hold from history alone in turn 1 (one question, Friday the 24th at 4); "Yes." holds
    24 Jul 16:00; the readback yes commits."""
    from .test_caller_pick_golden_triage import BRISBANE, _availability, _history, _hold_at
    from .test_caller_picks import MENS
    from .test_usual_first_guard import _usual_first

    four = datetime(2026, 7, 24, 16, 0, tzinfo=BRISBANE)
    thread = [
        HumanMessage(content="Book the usual Friday at 4."),
        *_history(MENS, MENS, MENS),
        *_availability("call_slots", "loc_bne_valley", four, staff="Marcus"),
    ]
    offer = f"Your usual {MENS} with Marcus at Sharp and Co. Barbers, Friday the 24th at 4?"
    backend, model = await _usual_first(thread, _hold_at(four), offer, "u1:me05")
    assert model.calls == 4
    (booking,) = [b for k, b in backend._committed.items() if not k.startswith("seed:")]
    assert booking.start_at == four
