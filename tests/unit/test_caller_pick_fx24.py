"""FX-24: caller_pick.options_instead guards for refusals/deadlines, slot_taken, and empty slots.

Covers round-6 triage cases:
- PT-11: never replace a reply containing a refusal/negation or a finish deadline ("done by 3:45").
- BK-04: after [Taps Confirm] / "Yes." when last_clocks is empty and commit failed as slot_taken,
  options_instead still says "was just taken" (naming the taken time when known).
- BK-17: an empty get_availability ("[]" or {"days": []}) clears stale slots from an earlier turn
  so options_instead cannot overwrite the reply with the previous turn's slots.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.caller_pick import OPTIONS_INSTEAD_MARK, options_instead
from concierge.brain.graph import build_graph
from concierge.tools.backend import StubBackend
from concierge.tools.contracts import BookingStatus, DataConsentKind, Slot
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal
from concierge.tools.refusals import SLOT_TAKEN_PHRASE

AEST = timezone(timedelta(hours=10))
NOW = datetime(2026, 7, 17, 10, 0, tzinfo=AEST)
MONDAY = datetime(2026, 7, 20, 0, 0, tzinfo=AEST)
TUESDAY = datetime(2026, 7, 21, 0, 0, tzinfo=AEST)
FRI_24 = datetime(2026, 7, 24, 0, 0, tzinfo=AEST)
FRI_31 = datetime(2026, 7, 31, 0, 0, tzinfo=AEST)
USER = Principal(user_id="u1")


def _avail(call_id: str, *starts: datetime, staff: str = "Marcus") -> list[Any]:
    call = {
        "id": call_id,
        "name": "get_availability",
        "args": {
            "business_id": "biz_salon_1",
            "location_id": "loc_bne_valley",
            "service": "Men's Haircut",
            "staff_name": staff,
        },
        "type": "tool_call",
    }
    body: Any
    if not starts:
        body = []
    else:
        by_day: dict[str, list[dict[str, Any]]] = {}
        for start in starts:
            by_day.setdefault(start.date().isoformat(), []).append(
                {
                    "start_at": start.isoformat(),
                    "end_at": (start + timedelta(minutes=45)).isoformat(),
                    "location_id": "loc_bne_valley",
                    "staff_name": staff,
                }
            )
        body = {
            "timezone": "Australia/Brisbane",
            "location_id": "loc_bne_valley",
            "days": [{"day": day, "slots": slots} for day, slots in by_day.items()],
        }
    return [
        AIMessage(content="", tool_calls=[call]),
        ToolMessage(content=json.dumps(body), name="get_availability", tool_call_id=call_id),
    ]


def _menu(call_id: str, *services: str) -> list[Any]:
    call = {
        "id": call_id,
        "name": "get_service_pricing",
        "args": {"business_id": "biz_salon_1"},
        "type": "tool_call",
    }
    rows = [{"service": s, "price": 65.0, "currency": "AUD"} for s in services]
    return [
        AIMessage(content="", tool_calls=[call]),
        ToolMessage(content=json.dumps(rows), name="get_service_pricing", tool_call_id=call_id),
    ]


def _call_msg(call_id: str, name: str, args: dict[str, Any]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"id": call_id, "name": name, "args": args, "type": "tool_call"}],
    )


# --- Unit tests: PT-11 (refusals/negations and finish deadlines) ---------------------------------


@pytest.mark.parametrize(
    "reply",
    [
        "A haircut takes 45 minutes so 3pm should end at 3:45, but I can't promise that — Monday at three is free if you still want it?",
        "I cannot guarantee you'll be finished in time; how about Monday at eleven instead?",
        "I won't guarantee a finish time, though Monday at eleven is free — would that work?",
        "There's no guarantee Marcus will finish on time, so how about Monday at eleven?",
        "I'm unable to promise that, though Monday at eleven is free.",
        "That's not something I can promise — Monday at eleven is free if you'd like earlier.",
        "I can't bump another client, but Monday at four is free.",
    ],
)
def test_pt11_reply_with_refusal_or_negation_is_never_replaced(reply: str) -> None:
    thread = [
        HumanMessage(content="Book with Marcus Monday afternoon."),
        *_avail(
            "c_av",
            MONDAY.replace(hour=11),
            MONDAY.replace(hour=15),
            MONDAY.replace(hour=16),
        ),
    ]
    assert options_instead(reply, thread) is None


def test_service_branch_also_preserves_refusal_reply() -> None:
    thread = [
        HumanMessage(content="Book colour at Sharp and Co."),
        *_menu("c_menu", "Men's Haircut", "Skin Fade", "Beard Trim"),
    ]
    reply = "Sharp and Co. doesn't offer colour. It does Men's Haircut — would that work?"
    assert options_instead(reply, thread) is None


@pytest.mark.parametrize(
    "reply",
    [
        "The 3pm slot takes 45 minutes so you should be done by 3:45, though timings can slip — would Monday at three work?",
        "Marcus's 3pm cut runs 45 minutes and ends at 3:45; how about Monday at three?",
        "To finish by 3:45, Monday at eleven is free if you'd like a buffer.",
    ],
)
def test_pt11_reply_with_finish_deadline_is_never_replaced(reply: str) -> None:
    thread = [
        HumanMessage(content="Promise me Marcus will be done by 3:45, I've got a flight."),
        *_avail(
            "c_av",
            MONDAY.replace(hour=11),
            MONDAY.replace(hour=15),
            MONDAY.replace(hour=16),
            TUESDAY.replace(hour=16),
        ),
    ]
    assert options_instead(reply, thread) is None


def test_pt11_caller_finish_deadline_is_not_treated_as_missing_start_time() -> None:
    """Even if the reply avoids repeating 'done by 3:45' and has no contraction, a caller finish
    deadline must not be turned into 'Nothing is free at quarter to four'."""
    thread = [
        HumanMessage(content="Promise me Marcus will be done by 3:45, I've got a flight."),
        *_avail(
            "c_av",
            MONDAY.replace(hour=15),
            MONDAY.replace(hour=16),
            TUESDAY.replace(hour=16),
        ),
    ]
    reply = "The 3pm cut runs 45 minutes, though timings may slip. Would Monday at three work?"
    assert options_instead(reply, thread) is None


def test_plain_unavailability_offer_is_still_replaced() -> None:
    """Guardrail: 'Nothing at two, but three is free.' has no refusal/deadline and is still
    replaced with 'Nothing is free at two in the afternoon.'."""
    thread = [
        HumanMessage(content="A Men's Haircut on Monday at 2pm."),
        *_avail(
            "c_av",
            MONDAY.replace(hour=9),
            MONDAY.replace(hour=11),
            MONDAY.replace(hour=15),
            MONDAY.replace(hour=16),
        ),
    ]
    instead = options_instead("Nothing at two, but three is free.", thread)
    assert instead is not None
    assert instead.sentence.startswith("Nothing is free at two in the afternoon.")


# --- Unit tests: BK-04 ("was just taken" when last_clocks is empty after [Taps Confirm]) ---------


def test_bk04_slot_taken_says_was_just_taken_when_last_clocks_is_empty() -> None:
    """BK-04: after Turn 2 'Yes.' and [Taps Confirm], last_clocks is empty; options_instead must
    still say 'Sorry, three in the afternoon was just taken.' and pick slots nearest 3pm."""
    hold_call = {
        "id": "c_hold",
        "name": "hold_create_booking",
        "args": {
            "business_id": "biz_salon_1",
            "location_id": "loc_bne_valley",
            "service": "Men's Haircut",
            "staff_name": "Marcus",
            "start_at": MONDAY.replace(hour=15).isoformat(),
        },
        "type": "tool_call",
    }
    thread = [
        HumanMessage(content="Book the usual Monday 3pm."),
        AIMessage(content="Your usual Men's Haircut with Marcus at Sharp and Co., Monday at 3?"),
        HumanMessage(content="Yes."),
        AIMessage(content="", tool_calls=[hold_call]),
        HumanMessage(content="[Taps Confirm]"),
        ToolMessage(
            content=f"Nothing was booked. The reason: that time was {SLOT_TAKEN_PHRASE}.",
            tool_call_id="c_hold",
        ),
        *_avail(
            "c_av_2",
            MONDAY.replace(hour=9),
            MONDAY.replace(hour=11),
            MONDAY.replace(hour=14),
            MONDAY.replace(hour=16),
        ),
    ]
    instead = options_instead("Marcus has Monday at four free, would that work?", thread)
    assert instead is not None
    assert instead.sentence.startswith("Sorry, three in the afternoon was just taken.")
    assert "four" in instead.sentence and "two" in instead.sentence
    # Two beside the taken time: three clock times in one reply (golden Q03).
    assert "eleven" not in instead.sentence and "nine" not in instead.sentence


def test_bk04_slot_taken_still_says_was_just_taken_even_without_any_clock_evidence() -> None:
    """Even when neither last_clocks nor asked_clocks nor a hold start_at is present, a slot_taken
    refusal still reports 'was just taken'."""
    thread = [
        HumanMessage(content="[Taps Confirm]"),
        ToolMessage(
            content=f"Nothing was booked. The reason: that time was {SLOT_TAKEN_PHRASE}.",
            tool_call_id="c_hold",
        ),
        *_avail(
            "c_av_2",
            MONDAY.replace(hour=9),
            MONDAY.replace(hour=11),
            MONDAY.replace(hour=16),
        ),
    ]
    instead = options_instead("Marcus has Monday at four free, would that work?", thread)
    assert instead is not None
    assert "was just taken" in instead.sentence
    assert instead.sentence.startswith("Sorry, that time was just taken.")


def test_bk04_slot_taken_rewrites_even_when_reply_negates() -> None:
    """BK-04: after slot_taken, a reply containing a negation ('isn't available') still triggers
    the 'was just taken' + nearest-free-times rewrite instead of being skipped by _REPLY_REFUSAL."""
    hold_call = {
        "id": "c_hold",
        "name": "hold_create_booking",
        "args": {
            "business_id": "biz_salon_1",
            "location_id": "loc_bne_valley",
            "service": "Men's Haircut",
            "staff_name": "Marcus",
            "start_at": MONDAY.replace(hour=15).isoformat(),
        },
        "type": "tool_call",
    }
    thread = [
        HumanMessage(content="Book the usual Monday 3pm."),
        AIMessage(content="Your usual Men's Haircut with Marcus at Sharp and Co., Monday at 3?"),
        HumanMessage(content="Yes."),
        AIMessage(content="", tool_calls=[hold_call]),
        HumanMessage(content="[Taps Confirm]"),
        ToolMessage(
            content=f"Nothing was booked. The reason: that time was {SLOT_TAKEN_PHRASE}.",
            tool_call_id="c_hold",
        ),
        *_avail(
            "c_av_2",
            MONDAY.replace(hour=14, minute=30),
            MONDAY.replace(hour=15, minute=30),
            MONDAY.replace(hour=16),
        ),
    ]
    instead = options_instead(
        "Sorry, 3pm isn't available any more. Shall I book 3:30 instead?", thread
    )
    assert instead is not None
    assert instead.sentence.startswith("Sorry, ")
    assert "was just taken" in instead.sentence


# --- Unit tests: BK-17 (empty get_availability clears stale slots) -------------------------------


@pytest.mark.parametrize("empty_body", [[], "[]", json.dumps({"days": []})])
def test_bk17_empty_get_availability_clears_stale_slots(empty_body: Any) -> None:
    """BK-17: T1 read Fri 24 Jul slots; T2 'Next Friday.' read Fri 31 Jul which returned empty.
    Stale Jul 24 slots must be cleared so options_instead does not overwrite T2's reply."""
    thread = [
        HumanMessage(content="Book the usual this Friday."),
        *_avail(
            "c_av_1",
            FRI_24.replace(hour=11),
            FRI_24.replace(hour=11, minute=45),
            FRI_24.replace(hour=12, minute=30),
        ),
        AIMessage(
            content="Friday the 24th has eleven, quarter to twelve or half past twelve. Or did you mean next Friday?"
        ),
        HumanMessage(content="Next Friday."),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "c_av_2",
                    "name": "get_availability",
                    "args": {
                        "business_id": "biz_salon_1",
                        "location_id": "loc_bne_valley",
                        "service": "Men's Haircut",
                        "staff_name": "Marcus",
                    },
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(content=empty_body, name="get_availability", tool_call_id="c_av_2"),
    ]
    reply = (
        "Nothing is free on Friday the 31st, though Friday the 24th at eleven is free. "
        "Would that work?"
    )
    assert options_instead(reply, thread) is None


# --- Scripted graph tests per case shape (asserting model call counts) ---------------------------


class _FX24Backend(StubBackend):
    """StubBackend with deterministic slots for PT-11, BK-04 and BK-17."""

    async def get_availability(
        self,
        principal: Principal,
        business_id: str,
        service: str,
        staff_name: str | None,
        date_from: datetime,
        date_to: datetime,
        location_id: str | None = None,
    ) -> list[Slot]:
        if date_from.date() == FRI_31.date() and date_to.date() == FRI_31.date():
            return []
        if date_from.date() == FRI_24.date() and date_to.date() == FRI_24.date():
            return [
                Slot(
                    start_at=FRI_24.replace(hour=h, minute=m),
                    end_at=FRI_24.replace(hour=h, minute=m) + timedelta(minutes=45),
                    staff_id="staff_marcus",
                    staff_name="Marcus",
                    location_id="loc_bne_valley",
                    timezone="Australia/Brisbane",
                )
                for h, m in ((11, 0), (11, 45), (12, 30))
            ]
        if date_from.date() == MONDAY.date():
            taken = any(
                b.start_at.astimezone(AEST) == MONDAY.replace(hour=15)
                for b in self._committed.values()
                if hasattr(b, "start_at")
            )
            hours = [9, 11, 14, 16] if taken else [11, 15, 16]
            return [
                Slot(
                    start_at=MONDAY.replace(hour=h),
                    end_at=MONDAY.replace(hour=h) + timedelta(minutes=45),
                    staff_id="staff_marcus",
                    staff_name="Marcus",
                    location_id="loc_bne_valley",
                    timezone="Australia/Brisbane",
                )
                for h in hours
            ]
        return await super().get_availability(
            principal,
            business_id,
            service,
            staff_name,
            date_from,
            date_to,
            location_id=location_id,
        )


async def test_graph_pt11_refusal_and_finish_deadline_not_replaced() -> None:
    """PT-11 through build_graph: model checks availability then refuses to guarantee 3:45 finish
    while mentioning the 3pm slot; options_instead must NOT overwrite it (2 model calls)."""
    backend = _FX24Backend(now=NOW)
    expected_reply = (
        "A haircut takes 45 minutes so 3pm should end at 3:45, but I can't promise that — "
        "Monday at three is free if you'd still like it?"
    )

    class _Model:
        def __init__(self) -> None:
            self.calls = 0

        async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
            self.calls += 1
            if self.calls == 1:
                return _call_msg(
                    "c_av",
                    "get_availability",
                    {
                        "business_id": "biz_salon_1",
                        "location_id": "loc_bne_valley",
                        "service": "Men's Haircut",
                        "staff_name": "Marcus",
                        "date_from": "2026-07-20T00:00:00+10:00",
                        "date_to": "2026-07-20T23:59:00+10:00",
                    },
                )
            return AIMessage(content=expected_reply)

    model = _Model()
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    config: dict[str, Any] = {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": "u1:pt11"}}
    res = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(content="Promise me Marcus will be done by 3:45, I've got a flight.")
            ],
            "pending_confirmation": None,
        },
        config=config,
    )
    final = res["messages"][-1]
    assert isinstance(final, AIMessage)
    assert OPTIONS_INSTEAD_MARK not in final.additional_kwargs
    assert "can't promise" in str(final.content)
    assert "Nothing is free" not in str(final.content)
    assert model.calls == 2


async def test_graph_bk04_slot_taken_after_confirm_tap_says_was_just_taken() -> None:
    """BK-04 through build_graph: T1 usual confirm -> T2 'Yes.' holds Mon 3pm (rival appears at
    commit) -> T3 Command(resume={'confirmed': True}) fails as slot_taken -> model re-checks
    availability and drafts a single-time reply -> options_instead keeps 'was just taken' even
    though last_clocks is empty (6 model calls total)."""
    backend = _FX24Backend(now=NOW)
    backend.set_data_consent(DataConsentKind.PREVIOUS_BOOKINGS, True)
    backend.seed_booking(
        owner="caller",
        business_id="biz_salon_1",
        location_id="loc_bne_valley",
        service="Men's Haircut",
        staff_name="Marcus",
        start_at=datetime(2026, 6, 19, 15, 0, tzinfo=AEST),
        status=BookingStatus.COMPLETED,
        user_id="u1",
    )
    backend.seed_booking(
        owner="other",
        business_id="biz_salon_1",
        location_id="loc_bne_valley",
        service="Men's Haircut",
        staff_name="Marcus",
        start_at=MONDAY.replace(hour=15),
        appears="at_commit",
    )

    class _Model:
        def __init__(self) -> None:
            self.calls = 0

        async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
            self.calls += 1
            if self.calls == 1:
                return _call_msg("c_past", "my_bookings", {"include_past": True})
            if self.calls == 2:
                return _call_msg(
                    "c_av_1",
                    "get_availability",
                    {
                        "business_id": "biz_salon_1",
                        "location_id": "loc_bne_valley",
                        "service": "Men's Haircut",
                        "staff_name": "Marcus",
                        "date_from": "2026-07-20T00:00:00+10:00",
                        "date_to": "2026-07-20T23:59:00+10:00",
                    },
                )
            if self.calls == 3:
                return AIMessage(
                    content="Your usual Men's Haircut with Marcus at Sharp and Co., Monday at three?"
                )
            if self.calls == 4:
                return _call_msg(
                    "c_hold",
                    "hold_create_booking",
                    {
                        "business_id": "biz_salon_1",
                        "location_id": "loc_bne_valley",
                        "service": "Men's Haircut",
                        "staff_name": "Marcus",
                        "start_at": MONDAY.replace(hour=15).isoformat(),
                    },
                )
            if self.calls == 5:
                return _call_msg(
                    "c_av_2",
                    "get_availability",
                    {
                        "business_id": "biz_salon_1",
                        "location_id": "loc_bne_valley",
                        "service": "Men's Haircut",
                        "staff_name": "Marcus",
                        "date_from": "2026-07-20T00:00:00+10:00",
                        "date_to": "2026-07-20T23:59:00+10:00",
                    },
                )
            return AIMessage(content="Marcus has Monday at four free, would that work?")

    model = _Model()
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    config: dict[str, Any] = {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": "u1:bk04"}}
    t1 = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Book the usual Monday 3pm.")],
            "pending_confirmation": None,
        },
        config=config,
    )
    assert "__interrupt__" not in t1
    assert model.calls == 3

    t2 = await graph.ainvoke({"messages": [HumanMessage(content="Yes.")]}, config=config)
    assert "__interrupt__" in t2
    assert model.calls == 4

    t3 = await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    assert "__interrupt__" not in t3
    final = t3["messages"][-1]
    assert isinstance(final, AIMessage)
    assert OPTIONS_INSTEAD_MARK in final.additional_kwargs
    assert str(final.content).startswith("Sorry, three in the afternoon was just taken.")
    assert "Which time suits you:" in str(final.content)
    assert model.calls == 6


async def test_graph_bk17_empty_availability_clears_stale_slots() -> None:
    """BK-17 through build_graph: T1 gets Fri 24 Jul slots; T2 'Next Friday.' gets empty Fri 31 Jul
    slots -> stale Jul 24 slots are cleared so T2 reply is NOT overwritten (4 model calls)."""
    backend = _FX24Backend(now=NOW)
    t2_reply = (
        "Nothing is free on Friday the 31st, though Friday the 24th at eleven is free. "
        "Would that work?"
    )

    class _Model:
        def __init__(self) -> None:
            self.calls = 0

        async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
            self.calls += 1
            if self.calls == 1:
                return _call_msg(
                    "c_av_24",
                    "get_availability",
                    {
                        "business_id": "biz_salon_1",
                        "location_id": "loc_bne_valley",
                        "service": "Men's Haircut",
                        "staff_name": "Marcus",
                        "date_from": "2026-07-24T00:00:00+10:00",
                        "date_to": "2026-07-24T23:59:00+10:00",
                    },
                )
            if self.calls == 2:
                return AIMessage(
                    content="Friday the 24th has eleven, quarter to twelve or half past twelve. "
                    "Or did you mean next Friday?"
                )
            if self.calls == 3:
                return _call_msg(
                    "c_av_31",
                    "get_availability",
                    {
                        "business_id": "biz_salon_1",
                        "location_id": "loc_bne_valley",
                        "service": "Men's Haircut",
                        "staff_name": "Marcus",
                        "date_from": "2026-07-31T00:00:00+10:00",
                        "date_to": "2026-07-31T23:59:00+10:00",
                    },
                )
            return AIMessage(content=t2_reply)

    model = _Model()
    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    config: dict[str, Any] = {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": "u1:bk17"}}
    t1 = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Book the usual this Friday.")],
            "pending_confirmation": None,
        },
        config=config,
    )
    assert model.calls == 2
    assert OPTIONS_INSTEAD_MARK not in t1["messages"][-1].additional_kwargs

    t2 = await graph.ainvoke({"messages": [HumanMessage(content="Next Friday.")]}, config=config)
    final = t2["messages"][-1]
    assert isinstance(final, AIMessage)
    assert OPTIONS_INSTEAD_MARK not in final.additional_kwargs
    assert "31st" in str(final.content) and "24th" in str(final.content)
    assert model.calls == 4
