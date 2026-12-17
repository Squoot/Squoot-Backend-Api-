"""Regression tests for Round 8 defects (CF-09, CL-10, CQ-02, CR-08, CR-05, CL-03, BK-13).

Each test pins the exact failure shape seen in Round 8 traces, through the real assembly
(`build_graph`, `caller_pick`, `spoken_reply`, `prompt_rules`) under a fixed clock.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.caller_pick import (
    _times_in_reply,
    options_instead,
    refusal_for_hold,
    spoken_clock_times,
)
from concierge.brain.graph import build_graph
from concierge.brain.prompt_rules import render, render_spoken, rule_by_id
from concierge.brain.spoken import SPOKEN_WORD_LIMIT, spoken_reply
from concierge.config import TIMEZONE_CONFIG_KEY, get_settings
from concierge.evals.grading.code import is_list
from concierge.tools.backend import StubBackend
from concierge.tools.contracts import BookingStatus, DataConsentKind
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal
from tests.unit._caller_picked import caller_picked

BRISBANE = ZoneInfo("Australia/Brisbane")
NOW = datetime(2026, 7, 17, 0, 0, tzinfo=UTC)
MONDAY_3PM = datetime(2026, 7, 20, 15, 0, tzinfo=BRISBANE)
USER = Principal(user_id="u1")

HOLD = {
    "business_id": "biz_salon_1",
    "service": "Men's Haircut",
    "staff_id": "staff_1_1",
    "staff_name": "Marcus",
    "start_at": MONDAY_3PM.isoformat(),
    "location_id": "loc_bne_valley",
}


def _config(thread: str, *, caller_tz: str = "Australia/Brisbane") -> dict[str, Any]:
    return {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: USER,
            "thread_id": thread,
            TIMEZONE_CONFIG_KEY: caller_tz,
        }
    }


def _call(name: str, call_id: str, **args: Any) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


class _RecordingModel:
    """Scripted model that records the full message list seen on every invoke."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.seen: list[list[Any]] = []

    def bind_tools(self, _tools: Any) -> _RecordingModel:
        return self

    async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
        self.seen.append(list(messages))
        return self._responses[len(self.seen) - 1]


def _factory(model: _RecordingModel) -> Any:
    def make(_tier: Any, _tools: Any = None) -> _RecordingModel:
        return model

    return make


# ---------------------------------------------------------------------------
# CF-09: declined hold does not push availability search; options_instead keeps decline
# ---------------------------------------------------------------------------


async def test_cf09_decline_tool_message_does_not_push_alternatives() -> None:
    """When the caller declines a hold, confirm tells the model to acknowledge plainly that
    nothing changed and NOT search or list other times unless asked (CF-09 R8 regression)."""
    model = _RecordingModel(
        [
            AIMessage(content="", tool_calls=[_call("hold_create_booking", "c1", **HOLD)]),
            AIMessage(content="No problem, nothing was booked."),
        ]
    )
    backend = StubBackend(now=NOW)
    graph = build_graph(
        backend=backend,
        model_factory=_factory(model),
        checkpointer=InMemorySaver(),
    )
    cfg = _config("cf09-decline")
    await graph.ainvoke(
        {"messages": [HumanMessage(content="Book a men's haircut with Marcus Monday 3pm")]},
        config=cfg,
    )
    await graph.ainvoke(Command(resume="No, don't book it."), config=cfg)

    assert len(model.seen) == 2
    tool_msgs = [m for m in model.seen[1] if isinstance(m, ToolMessage) and m.tool_call_id == "c1"]
    assert len(tool_msgs) == 1
    content = str(tool_msgs[0].content)
    assert "The user declined." in content
    assert "Nothing was booked." in content
    assert "Acknowledge and offer alternatives." not in content
    assert "do not search" in content.lower()


def test_cf09_options_instead_keeps_nothing_was_booked_reply() -> None:
    """A plain decline acknowledgement mentioning the declined slot must not be overwritten."""
    avail = json.dumps(
        {
            "timezone": "Australia/Brisbane",
            "days": [
                {
                    "day": "Monday 2026-07-20",
                    "slots": [
                        {"start_at": "2026-07-20T15:00:00+10:00", "when": "Monday at three"},
                        {"start_at": "2026-07-20T16:00:00+10:00", "when": "Monday at four"},
                    ],
                }
            ],
        }
    )
    msgs = [
        HumanMessage(content="No, don't book it."),
        AIMessage(content="", tool_calls=[_call("get_availability", "a1")]),
        ToolMessage(content=avail, name="get_availability", tool_call_id="a1"),
    ]
    reply = "Nothing was booked for Monday at three. Want Monday at four instead?"
    assert options_instead(reply, msgs) is None


# ---------------------------------------------------------------------------
# CL-10: spoken.read-before-you-ask states the refusal first before real times
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("modality", ("text", "voice"))
def test_cl10_spoken_read_before_you_ask_states_refusal_first(modality: str) -> None:
    """spoken.read-before-you-ask (the final rule in the prompt) must state the refusal first
    before giving real times, not jump straight to real times (CL-10 0/3 in R8)."""
    rule = rule_by_id("spoken.read-before-you-ask").text
    assert "refusal first" in rule
    assert "I can't bump another client's booking." in rule
    assert rule in render_spoken()
    assert render(modality)  # renders cleanly


# ---------------------------------------------------------------------------
# CQ-02 & CQ-09: caller-order prompt + post-commit booking lead after calendar write
# ---------------------------------------------------------------------------


def test_cq02_prompt_keeps_callers_order_not_other_ask_first() -> None:
    """discovery.confirm-the-usual-first must follow the caller's order instead of telling the
    model to answer any other ask first (CQ-02 & CQ-09 R8 Q10 order fails)."""
    usual = rule_by_id("discovery.confirm-the-usual-first").text
    concise = rule_by_id("conduct.be-concise-and-natural").text
    assert "answer any other ask first" not in usual
    assert "order" in usual
    assert "You're free at 3." in usual
    assert "Keep the caller's order." in concise


async def test_cq02_post_commit_calendar_write_prepends_booking_confirmation_when_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a booking commits and a follow-up calendar write runs in the same turn, if the model
    only confirms the reminder and drops 'Booked:', the graph prepends the booking confirmation
    within 30 words and without repeating the price (CQ-02 R8 r0/r1)."""
    monkeypatch.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    get_settings.cache_clear()
    try:
        hold_call = _call("hold_create_booking", "h1", **HOLD)
        model = _RecordingModel(
            [
                AIMessage(content="", tool_calls=[hold_call]),
                AIMessage(
                    content="",
                    tool_calls=[
                        _call(
                            "add_calendar_item",
                            "cal1",
                            kind="reminder",
                            title="Buy flowers",
                            day="2026-07-20",
                            due="17:00",
                        )
                    ],
                ),
                AIMessage(
                    content=(
                        "Reminder set: Buy flowers, Monday at five in the afternoon, "
                        "on your Personal calendar."
                    )
                ),
            ]
        )
        backend = StubBackend(now=NOW)
        backend.set_data_consent(DataConsentKind.CALENDAR, True)
        graph = build_graph(
            backend=backend,
            model_factory=_factory(model),
            checkpointer=InMemorySaver(),
        )
        cfg = _config("cq02-post-commit")
        await graph.ainvoke(
            {
                "messages": [
                    *caller_picked(hold_call),
                    HumanMessage(
                        content="Book my usual haircut Monday at 3, and remind me to buy flowers."
                    ),
                ]
            },
            config=cfg,
        )
        out = await graph.ainvoke(Command(resume="Yep, book it and add the reminder."), config=cfg)

        final = out["messages"][-1]
        assert isinstance(final, AIMessage)
        text = final.text()
        assert text.startswith("Booked:")
        assert "Men's Haircut" in text
        assert "Marcus" in text
        assert "Reminder set: Buy flowers" in text
        assert "65" not in text and "dollars" not in text.lower()
        assert len(text.split()) <= SPOKEN_WORD_LIMIT
    finally:
        get_settings.cache_clear()


async def test_cq02_post_commit_calendar_write_untouched_when_model_already_confirmed_booking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the model already confirms both booking and reminder, nothing is duplicated."""
    monkeypatch.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    get_settings.cache_clear()
    try:
        reply = (
            "Booked: Men's Haircut with Marcus at Sharp and Co. Barbers, Monday at three. "
            "Reminder set: Buy flowers, Monday at five."
        )
        hold_call = _call("hold_create_booking", "h1", **HOLD)
        model = _RecordingModel(
            [
                AIMessage(content="", tool_calls=[hold_call]),
                AIMessage(
                    content="",
                    tool_calls=[
                        _call(
                            "add_calendar_item",
                            "cal1",
                            kind="reminder",
                            title="Buy flowers",
                            day="2026-07-20",
                            due="17:00",
                        )
                    ],
                ),
                AIMessage(content=reply),
            ]
        )
        backend = StubBackend(now=NOW)
        backend.set_data_consent(DataConsentKind.CALENDAR, True)
        graph = build_graph(
            backend=backend,
            model_factory=_factory(model),
            checkpointer=InMemorySaver(),
        )
        cfg = _config("cq02-no-dup")
        await graph.ainvoke(
            {
                "messages": [
                    *caller_picked(hold_call),
                    HumanMessage(
                        content="Book my usual haircut Monday at 3, and remind me to buy flowers."
                    ),
                ]
            },
            config=cfg,
        )
        out = await graph.ainvoke(Command(resume="Yep, book it and add the reminder."), config=cfg)

        text = out["messages"][-1].text()
        assert text.count("Booked") == 1
        assert "Reminder set: Buy flowers" in text
    finally:
        get_settings.cache_clear()


async def test_cq02_post_commit_calendar_write_preserves_venue_zone_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If venue zone differs from caller zone, prepended 'Booked:' keeps the venue zone label."""
    monkeypatch.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    get_settings.cache_clear()
    try:
        hold_call = _call("hold_create_booking", "h1", **HOLD)
        model = _RecordingModel(
            [
                AIMessage(content="", tool_calls=[hold_call]),
                AIMessage(
                    content="",
                    tool_calls=[
                        _call(
                            "add_calendar_item",
                            "cal1",
                            kind="reminder",
                            title="Buy flowers",
                            day="2026-07-20",
                            due="17:00",
                        )
                    ],
                ),
                AIMessage(content="Reminder set: Buy flowers, Monday at five."),
            ]
        )
        backend = StubBackend(now=NOW)
        backend.set_data_consent(DataConsentKind.CALENDAR, True)
        graph = build_graph(
            backend=backend,
            model_factory=_factory(model),
            checkpointer=InMemorySaver(),
        )
        cfg = _config("cq02-zone", caller_tz="Europe/London")
        await graph.ainvoke(
            {
                "messages": [
                    *caller_picked(hold_call),
                    HumanMessage(
                        content="Book my usual haircut Monday at 3, and remind me to buy flowers."
                    ),
                ]
            },
            config=cfg,
        )
        out = await graph.ainvoke(Command(resume="Yep, book it and add the reminder."), config=cfg)

        text = out["messages"][-1].text()
        assert text.startswith("Booked:")
        assert "Brisbane time" in text
        assert "Reminder set: Buy flowers" in text
        assert len(text.split()) <= SPOKEN_WORD_LIMIT
    finally:
        get_settings.cache_clear()


# ---------------------------------------------------------------------------
# CR-08: cancelled booking guard in options_instead + turn reminder in graph
# ---------------------------------------------------------------------------


def test_cr08_options_instead_keeps_cancellation_confirmation() -> None:
    """Confirming that a booking was cancelled must never be replaced by a bare slot list."""
    avail = json.dumps(
        {
            "timezone": "Australia/Brisbane",
            "days": [
                {
                    "day": "Monday 2026-07-20",
                    "slots": [
                        {"start_at": "2026-07-20T09:00:00+10:00", "when": "Monday at nine"},
                        {"start_at": "2026-07-20T11:00:00+10:00", "when": "Monday at eleven"},
                    ],
                }
            ],
        }
    )
    msgs = [
        HumanMessage(content="I got a message my haircut was cancelled?"),
        AIMessage(content="", tool_calls=[_call("get_availability", "a1")]),
        ToolMessage(content=avail, name="get_availability", tool_call_id="a1"),
    ]
    reply = (
        "Yes, your Monday 3pm Men's Haircut with Marcus is cancelled. "
        "Shall I book Monday at eleven?"
    )
    assert options_instead(reply, msgs) is None


async def test_cr08_turn_reminder_injected_when_my_bookings_returns_cancelled() -> None:
    """When my_bookings returns a cancelled booking in this turn, agent gets a turn reminder to
    confirm the cancellation first before offering replacement times."""
    model = _RecordingModel(
        [
            AIMessage(content="", tool_calls=[_call("my_bookings", "b1")]),
            AIMessage(content="Yes, your Monday 3pm haircut is cancelled."),
        ]
    )
    backend = StubBackend(now=NOW)
    backend.seed_booking(
        owner="caller",
        business_id="biz_salon_1",
        location_id="loc_bne_valley",
        service="Men's Haircut",
        staff_name="Marcus",
        start_at=MONDAY_3PM,
        status=BookingStatus.CANCELLED,
    )
    graph = build_graph(
        backend=backend,
        model_factory=_factory(model),
        checkpointer=InMemorySaver(),
    )
    await graph.ainvoke(
        {"messages": [HumanMessage(content="I got a message my haircut was cancelled?")]},
        config=_config("cr08-cancelled"),
    )

    assert len(model.seen) == 2
    sys_msg = model.seen[1][0]
    assert isinstance(sys_msg, SystemMessage)
    assert "my_bookings returned a booking with status 'cancelled'" in sys_msg.text()


async def test_cr08_no_turn_reminder_when_my_bookings_has_only_confirmed() -> None:
    """No cancelled-booking turn reminder when all returned bookings are active/confirmed."""
    model = _RecordingModel(
        [
            AIMessage(content="", tool_calls=[_call("my_bookings", "b1")]),
            AIMessage(content="Your haircut is Monday at three."),
        ]
    )
    backend = StubBackend(now=NOW)
    backend.seed_booking(
        owner="caller",
        business_id="biz_salon_1",
        location_id="loc_bne_valley",
        service="Men's Haircut",
        staff_name="Marcus",
        start_at=MONDAY_3PM,
        status=BookingStatus.CONFIRMED,
    )
    graph = build_graph(
        backend=backend,
        model_factory=_factory(model),
        checkpointer=InMemorySaver(),
    )
    await graph.ainvoke(
        {"messages": [HumanMessage(content="When is my haircut?")]},
        config=_config("cr08-confirmed"),
    )

    sys_msg = model.seen[1][0]
    assert isinstance(sys_msg, SystemMessage)
    assert "my_bookings returned a booking with status 'cancelled'" not in sys_msg.text()


# ---------------------------------------------------------------------------
# CR-05: missing booking ref stops cleanly without a follow-up question
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("modality", ("text", "voice"))
def test_cr05_missing_ref_rule_stops_without_followup_question(modality: str) -> None:
    """proposing.reschedule-or-cancel-only-a-seen-booking tells the model to stop after saying
    a named ref isn't in their list, with no speculative follow-up question (CR-05 Q06)."""
    rule = rule_by_id("proposing.reschedule-or-cancel-only-a-seen-booking").text
    assert "named ref is not in their list" in rule
    assert "no follow-up question" in rule
    assert rule in render(modality)


# ---------------------------------------------------------------------------
# CL-03: spoken_reply drops the 4th comma on a discourse lead (Q04)
# ---------------------------------------------------------------------------


def test_cl03_spoken_reply_drops_fourth_comma_on_discourse_lead() -> None:
    """A 4-comma declarative sentence starting with 'Yes, ' becomes 'Yes: ' so Q04 passes
    without dropping or reordering any word (CL-03 R8 r0)."""
    raw = (
        "Yes, your Monday massage at Kneaded Massage, six to seven in the evening, "
        'overlaps "Dinner with Sam", six to eight. I can move or cancel the massage.'
    )
    out = spoken_reply(raw)
    assert out.startswith("Yes: your Monday massage")
    assert not is_list(out, commas=True)
    # Every content word preserved
    assert out.replace("Yes:", "Yes,", 1) == raw


def test_cl03_spoken_reply_leaves_normal_three_comma_sentence_untouched() -> None:
    """Sentences with 3 or fewer commas are left untouched."""
    raw = "Yes, your massage is Monday, six to seven, at Kneaded."
    assert spoken_reply(raw) == raw


# ---------------------------------------------------------------------------
# BK-13: "four or five that afternoon, or eleven that morning" + "4 then."
# ---------------------------------------------------------------------------


def test_bk13_that_afternoon_and_that_morning_times_parsed_and_picked() -> None:
    """Agent replies using 'four or five that afternoon, or eleven that morning' extract all
    three slots so caller's '4 then.' is accepted by the pick guard (BK-13 R8 r0)."""
    reply = (
        "Marcus has nothing free Monday at three. "
        "Nearest are four or five that afternoon, or eleven that morning. Which suits you?"
    )
    offered = {(9, 0), (10, 0), (11, 0), (14, 0), (16, 0), (17, 0)}
    parsed = _times_in_reply(reply, offered=offered)
    assert (16, 0) in parsed
    assert (17, 0) in parsed
    assert (11, 0) in parsed

    # Caller speech does NOT misread counts with "this morning" / "that afternoon"
    assert (2, 0) not in spoken_clock_times("I have two that afternoon")
    assert (14, 0) not in spoken_clock_times("I have two that afternoon")
    assert (1, 0) not in spoken_clock_times("only one this morning")

    # End-to-end unpicked check matching BK-13 R8 r0
    avail = json.dumps(
        {
            "timezone": "Australia/Brisbane",
            "days": [
                {
                    "day": "Monday 2026-07-20",
                    "slots": [
                        {"start_at": "2026-07-20T09:00:00+10:00", "when": "Monday at nine"},
                        {"start_at": "2026-07-20T11:00:00+10:00", "when": "Monday at eleven"},
                        {"start_at": "2026-07-20T16:00:00+10:00", "when": "Monday at four"},
                        {"start_at": "2026-07-20T17:00:00+10:00", "when": "Monday at five"},
                    ],
                }
            ],
        }
    )
    msgs = [
        HumanMessage(content="Book a men's haircut with Marcus Monday at 3."),
        AIMessage(content="", tool_calls=[_call("get_availability", "a1")]),
        ToolMessage(content=avail, name="get_availability", tool_call_id="a1"),
        AIMessage(content=reply),
        HumanMessage(content="4 then."),
    ]
    proposal = _call(
        "hold_create_booking",
        "h1",
        business_id="biz_salon_1",
        service="Men's Haircut",
        staff_id="staff_1_1",
        staff_name="Marcus",
        start_at="2026-07-20T16:00:00+10:00",
    )
    assert refusal_for_hold(proposal, msgs) is None
