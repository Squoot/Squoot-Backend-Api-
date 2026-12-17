"""The venue's time-zone label is said with every time given there (owner decision 2026-12-12,
LT-03 / G-D44, reversing FX-09).

When the venue's clock differs from where the caller is, the label ("Brisbane time", "London
time") appears at every stage of the booking:
- the offer-turn tool answer (``get_availability`` / ``find_openings``),
- every readback (never stripped after an offer or an earlier readback),
- the after-commit confirmation (``confirm_hold``'s tool answer, with no "Say no time zone").

When the venue and caller share a clock, the label appears at none of them.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.graph import _committed_content, build_graph
from concierge.config import TIMEZONE_CONFIG_KEY
from concierge.evals.run import pinned_clock
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal
from tests.unit._caller_picked import caller_picked
from tests.unit.test_conflict_check_calendar_events import ReadingModel, _call

BRISBANE = ZoneInfo("Australia/Brisbane")
NOW = datetime(2026, 7, 17, 0, 0, tzinfo=UTC)
MONDAY_3PM = datetime(2026, 7, 20, 15, 0, tzinfo=BRISBANE)
TUESDAY_3PM = datetime(2026, 7, 21, 15, 0, tzinfo=BRISBANE)
USER = Principal(user_id="u1")
HOLD = {
    "business_id": "biz_salon_1",
    "service": "Men's Haircut",
    "start_at": MONDAY_3PM.isoformat(),
    "location_id": "loc_bne_valley",
}
LABEL = "Brisbane time"


def _config(thread: str, *, caller_tz: str = "Europe/London") -> dict[str, Any]:
    return {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: USER,
            "thread_id": thread,
            TIMEZONE_CONFIG_KEY: caller_tz,
        }
    }


def _tool_messages(messages: list[Any], name: str) -> list[ToolMessage]:
    return [m for m in messages if isinstance(m, ToolMessage) and m.name == name]


async def test_offer_readback_and_confirmation_all_carry_venue_zone_label() -> None:
    """London caller booking a Brisbane venue: "Brisbane time" appears in the offer-turn
    ``get_availability`` answer, in the readback (even though the offer already said it), and
    in the after-commit ``confirm_hold`` answer."""
    model = ReadingModel(
        [
            # Turn 1: look up availability, then offer the time with the zone label.
            _call(
                "get_availability",
                "call_avail",
                business_id="biz_salon_1",
                service="Men's Haircut",
                date_from="2026-07-20",
                date_to="2026-07-20",
                location_id="loc_bne_valley",
            ),
            AIMessage(content=f"Sharp and Co has Monday at three, {LABEL}. Book it?"),
            # Turn 2: hold the chosen slot.
            _call("hold_create_booking", "call_hold", **HOLD),
            # Turn 3: confirm after commit.
            AIMessage(content=f"Booked: Men's Haircut at Sharp and Co, Monday at 3pm {LABEL}."),
        ]
    )
    graph = build_graph(
        StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=lambda t, x: model
    )
    cfg = _config("u1:zone-every-time-full")

    # Turn 1 (offer): availability tool answer carries the venue's zone label.
    offer_turn = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="Can I get a Men's Haircut at Sharp and Co on Monday the 20th?"
                )
            ],
            "pending_confirmation": None,
        },
        config=cfg,
    )
    (avail,) = _tool_messages(offer_turn["messages"], "get_availability")
    avail_payload = json.loads(str(avail.content))
    assert LABEL in avail_payload.get("time_zone_note", ""), avail_payload
    assert len(model.seen) == 2

    # Turn 2 (readback): keeps ", Brisbane time" even though the offer already said it.
    readback_turn = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Book Monday at 3pm.")],
            "pending_confirmation": None,
        },
        config=cfg,
    )
    summary = readback_turn["__interrupt__"][0].value["summary"]
    assert summary.startswith("Shall I book a Men's Haircut"), summary
    assert f", {LABEL}" in summary, summary
    assert len(model.seen) == 3

    # Turn 3 (confirmation): commit answer carries the label and never forbids saying it.
    done = await graph.ainvoke(Command(resume="Yes."), config=cfg)
    (committed,) = _tool_messages(done["messages"], "confirm_hold")
    text = str(committed.content)
    assert f", {LABEL}" in text, text
    assert f'Say "{LABEL}" with the time.' in text, text
    assert "Say no time zone" not in text, text
    assert len(model.seen) == 4


async def test_find_openings_offer_turn_carries_venue_zone_label() -> None:
    """Offer turn via ``find_openings`` carries the venue's zone label when clocks differ."""
    model = ReadingModel(
        [
            _call(
                "find_openings",
                "call_openings",
                what="Barbershops",
                date=MONDAY_3PM.date().isoformat(),
                around="15:00",
                area="Fortitude Valley",
                any_service=True,
            ),
            AIMessage(content=f"Sharp and Co has Monday at three, {LABEL}. Book it?"),
        ]
    )
    graph = build_graph(
        StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=lambda t, x: model
    )
    with pinned_clock(NOW):
        turn = await graph.ainvoke(
            {
                "messages": [
                    HumanMessage(content="Find me any haircut in Fortitude Valley Monday around 3.")
                ],
                "pending_confirmation": None,
            },
            config=_config("u1:zone-find-openings"),
        )
    (found,) = _tool_messages(turn["messages"], "find_openings")
    payload = json.loads(str(found.content))
    assert LABEL in payload.get("time_zone_note", ""), payload
    assert len(model.seen) == 2


async def test_second_readback_at_same_clock_time_still_carries_zone_label() -> None:
    """Switching from Monday 3pm to Tuesday 3pm keeps ", Brisbane time" in BOTH readbacks and
    in the confirmation after commit (reverses FX-09's same-clock suppression)."""
    model = ReadingModel(
        [
            _call("hold_create_booking", "call_hold_1", **HOLD),
            _call(
                "hold_create_booking",
                "call_hold_2",
                **{**HOLD, "start_at": TUESDAY_3PM.isoformat()},
            ),
            AIMessage(content=f"Booked for Tuesday at 3pm {LABEL}."),
        ]
    )
    graph = build_graph(
        StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=lambda t, x: model
    )
    cfg = _config("u1:zone-second-readback")

    first = await graph.ainvoke(
        {
            "messages": [
                *caller_picked({"name": "hold_create_booking", "args": HOLD}),
                AIMessage(content=f"Marcus is free Monday at three, {LABEL}. Book it?"),
                HumanMessage(content="Yep, book it."),
            ],
            "pending_confirmation": None,
        },
        config=cfg,
    )
    assert f", {LABEL}" in first["__interrupt__"][0].value["summary"]
    assert len(model.seen) == 1

    second = await graph.ainvoke(
        Command(resume="Actually make it Tuesday at three."),
        config=cfg,
    )
    again = second["__interrupt__"][0].value["summary"]
    assert "Tuesday" in again and f", {LABEL}" in again, again
    assert len(model.seen) == 2

    done = await graph.ainvoke(Command(resume="Yes."), config=cfg)
    committed = _tool_messages(done["messages"], "confirm_hold")[-1]
    assert f", {LABEL}" in str(committed.content)
    assert "Say no time zone" not in str(committed.content)
    assert len(model.seen) == 3


async def test_same_zone_caller_gets_no_zone_label_at_any_stage() -> None:
    """Control: a Brisbane caller booking a Brisbane venue gets no zone label in the offer tool
    answer, the readback or the confirmation."""
    model = ReadingModel(
        [
            _call(
                "get_availability",
                "call_avail",
                business_id="biz_salon_1",
                service="Men's Haircut",
                date_from="2026-07-20",
                date_to="2026-07-20",
                location_id="loc_bne_valley",
            ),
            AIMessage(content="Sharp and Co has Monday at three. Book it?"),
            _call("hold_create_booking", "call_hold", **HOLD),
            AIMessage(content="Booked: Men's Haircut at Sharp and Co, Monday at 3pm."),
        ]
    )
    graph = build_graph(
        StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=lambda t, x: model
    )
    cfg = _config("u1:zone-same-clock", caller_tz="Australia/Brisbane")

    offer_turn = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="Can I get a Men's Haircut at Sharp and Co on Monday the 20th?"
                )
            ],
            "pending_confirmation": None,
        },
        config=cfg,
    )
    (avail,) = _tool_messages(offer_turn["messages"], "get_availability")
    avail_payload = json.loads(str(avail.content))
    assert "time_zone_note" not in avail_payload
    assert LABEL not in str(avail.content)
    assert len(model.seen) == 2

    readback_turn = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Book Monday at 3pm.")],
            "pending_confirmation": None,
        },
        config=cfg,
    )
    assert LABEL not in readback_turn["__interrupt__"][0].value["summary"]
    assert len(model.seen) == 3

    done = await graph.ainvoke(Command(resume="Yes."), config=cfg)
    (committed,) = _tool_messages(done["messages"], "confirm_hold")
    assert LABEL not in str(committed.content)
    assert len(model.seen) == 4


def test_committed_content_carries_zone_label_for_all_timed_actions() -> None:
    """Create, reschedule, cancel and same-day waitlist commits include the venue's zone label
    only when the caller's clock differs."""
    london = "Europe/London"
    record = {
        "status": "confirmed",
        "service": "Men's Cut",
        "business_name": "Mayfair Cuts",
        "start_at": "2026-07-28T14:00:00+01:00",
        "timezone": london,
    }
    for action in ("create", "reschedule", "cancel"):
        cross = _committed_content(action, record, caller_timezone="Australia/Brisbane")
        assert ", London time" in cross and 'Say "London time" with the time.' in cross, cross
        same = _committed_content(action, record, caller_timezone=london)
        assert "London time" not in same, same
        unknown = _committed_content(action, record)
        assert "London time" not in unknown, unknown

    waitlist_record = {
        "service": "Men's Cut",
        "business_name": "Mayfair Cuts",
        "preferred_from": "2026-07-28T10:00:00+01:00",
        "preferred_until": "2026-07-28T14:00:00+01:00",
        "timezone": london,
    }
    wl_cross = _committed_content(
        "join_waitlist", waitlist_record, caller_timezone="Australia/Brisbane"
    )
    assert ", London time" in wl_cross and 'Say "London time" with the time.' in wl_cross
    wl_same = _committed_content("join_waitlist", waitlist_record, caller_timezone=london)
    assert "London time" not in wl_same
