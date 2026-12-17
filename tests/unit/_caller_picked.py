"""Caller evidence for tests that hold a booking (`brain/caller_pick.py`, FR-031/FR-032).

The hold guard refuses a create or reschedule whose service or time the caller neither tapped nor
said, and it is ON in every test. A test that drives the real graph to a hold therefore gives its
thread what a real caller would have: the taps on the service menu and the slot card that picked
what the model then proposes. Build them from the hold the test proposes, so the evidence and the
proposal cannot drift apart::

    {"messages": caller_picked(HOLD_CALL), ...}
    {"messages": [*caller_picked(HOLD_CALL), HumanMessage(content="hi")], ...}

Never turn the guard off to get a hold through. A test that is about something the guard would
get in the way of says why, in a comment, where it opts out with ``CONCIERGE_REQUIRE_CALLER_PICK``.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any

from langchain_core.messages import HumanMessage

from concierge.agent_ui.actions import action_words, read_renderer_message
from concierge.agent_ui.cards import PICK_SERVICE_ACTION_NAME
from concierge.brain.caller_pick import PICK_FIELDS

from ._a2ui import ordinary

__all__ = ["caller_picked", "caller_said"]


def _tap(name: str, **context: Any) -> HumanMessage:
    """A tap on a card, as the API turns it into the caller's turn (FR-022)."""
    return HumanMessage(content=action_words(read_renderer_message(ordinary(name, **context))))


def caller_picked(call: Mapping[str, Any], staff: str = "h_staff") -> list[HumanMessage]:
    """The taps that picked what ``call`` (a ``hold_*`` tool call) proposes: the service on the
    menu and the time on the slot card. Empty for a hold that picks nothing (cancel, waitlist)."""
    fields = PICK_FIELDS.get(str(call.get("name")), ())
    args = call.get("args") or {}
    taps: list[HumanMessage] = []
    if "service" in fields and args.get("service"):
        taps.append(
            _tap(
                PICK_SERVICE_ACTION_NAME,
                business_id=str(args.get("business_id") or "h_biz"),
                service=str(args["service"]),
            )
        )
    for field in ("start_at", "new_start_at"):
        start = args.get(field)
        if field in fields and start:
            text = start.isoformat() if isinstance(start, datetime) else str(start)
            taps.append(_tap("hold_slot", staff_id=staff, venue="Sharp", slotId=f"{staff}@{text}"))
    return taps


def caller_said(*words: str) -> HumanMessage:
    """A turn the caller typed or spoke, for a test that picks in words."""
    return HumanMessage(content=" ".join(words))
