"""Skills on demand: which rule groups a turn's prompt carries (concierge-agent-parity FR-011).

Behind ``prompt_skills_enabled`` (default off). The core rules always render
(``prompt_rules.render_skills``); this module picks the optional groups from the conversation's
STATE and the caller's modality, never from what the model says it will do next:

- ``discovery``: no hold is pending.
- ``proposing``: a hold is pending, or a read that comes before a proposal (availability, pricing,
  openings, the caller's bookings, a schedule check) or a ``hold_*`` call has been answered in the
  thread. The graph rebuilds the prompt on every agent pass, so the pass after such a read already
  carries these rules before any hold is proposed.
- ``after_commit``: the system reported a commit in this thread (``confirm``'s ``confirm_hold``
  answer).
- ``calendar``: a calendar tool was answered in the thread, or the caller spoke of their calendar.
- ``voice_register``: the modality is voice.

Signals are sticky over the thread's (trimmed) history: once loaded, a group stays for the rest of
the thread. Loading more than needed costs tokens, never safety. Structural enforcement (gate, hold
catalog, confirm) does not read any of this (FR-012).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from concierge.brain.prompt_rules import SKILL_GROUPS
from concierge.config import get_settings

#: Reads a proposal is built on, and the proposals themselves (a refused or released hold still
#: means the caller is choosing). Literal names, so this module never imports the tool catalog;
#: ``tests/unit/test_prompt_skills.py`` checks each one is a real tool.
PROPOSING_TOOLS = frozenset(
    {
        "get_availability",
        "find_openings",
        "get_service_pricing",
        "my_bookings",
        "check_schedule_conflicts",
        "hold_create_booking",
        "hold_reschedule_booking",
        "hold_cancel_booking",
        "hold_join_waitlist",
    }
)

#: Calendar reads and writes (writes are ``concierge.tools.CALENDAR_WRITE_TOOLS``).
CALENDAR_TOOLS = frozenset(
    {
        "my_calendar",
        "find_calendar_items",
        "add_calendar_item",
        "change_calendar_item",
        "mark_calendar_item_done",
        "remove_calendar_item",
    }
)

#: The name ``confirm`` gives the answer to a hold it committed, and only to that.
COMMITTED_TOOL_NAME = "confirm_hold"

_CALENDAR_WORDS = re.compile(
    r"\b(calendar|diary|reminders?|remind me|to-?dos?|tasks?|events?)\b", re.IGNORECASE
)


def _answered_tools(messages: Sequence[Any]) -> set[str]:
    """Names of the tool calls that have an answer in ``messages``: a call counts once the system
    answered it, so a call the model only asked for is not yet state."""
    asked: dict[str, str] = {}
    answered: set[str] = set()
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                if call.get("id"):
                    asked[str(call["id"])] = str(call.get("name"))
        elif isinstance(message, ToolMessage):
            name = asked.get(message.tool_call_id)
            if name:
                answered.add(name)
    return answered


def _committed(messages: Sequence[Any]) -> bool:
    return any(
        isinstance(m, ToolMessage) and m.name == COMMITTED_TOOL_NAME and m.status != "error"
        for m in messages
    )


def _speaks_of_calendar(messages: Sequence[Any]) -> bool:
    return any(
        isinstance(m, HumanMessage) and _CALENDAR_WORDS.search(str(m.text)) is not None
        for m in messages
    )


def skill_groups(
    messages: Sequence[Any], pending: Mapping[str, Any] | None, modality: str
) -> tuple[str, ...]:
    """The optional rule groups for a turn in this state, in ``SKILL_GROUPS`` order."""
    answered = _answered_tools(messages)
    wanted = set()
    if not pending:
        wanted.add("discovery")
    if pending or answered & PROPOSING_TOOLS:
        wanted.add("proposing")
    if _committed(messages):
        wanted.add("after_commit")
    if answered & CALENDAR_TOOLS or _speaks_of_calendar(messages):
        wanted.add("calendar")
    if modality == "voice":
        wanted.add("voice_register")
    return tuple(g for g in SKILL_GROUPS if g in wanted)


def turn_groups(state: Mapping[str, Any], modality: str) -> tuple[str, ...] | None:
    """``skill_groups`` for a graph state, or ``None`` with the flag off: the whole prompt."""
    if not get_settings().prompt_skills_enabled:
        return None
    return skill_groups(state.get("messages") or (), state.get("pending_confirmation"), modality)
