"""A schedule clash is spoken once per call and shown as a card (owner decision 2026-12-12,
golden CL-05).

A hold that meets a clash (a busy calendar event over the slot, a drive too tight to the booking
next to it) carries each one as a note (``Hold.clashes``, built in code from the schedule check):
its spoken sentence, which leads the readback, and the facts its card shows. The gate reads the
notes against what this call already said and showed:

- a clash already said leaves its sentence out of the readback. "Said" is a readback that carried
  it, or, for a calendar event, the agent's own words naming it after a schedule check reported it
  (CL-05's reference: the check in turn 1, the hold in turn 2). The caller's words never count;
- a clash already shown sends no second card.

What was said and shown is kept in the thread's own messages, not in a new graph-state key
(``ConciergeState`` is pinned, INV-001): the answer to a hold's tool call (``confirm``'s, or the
gate's own refusal) carries a record under ``response_metadata[CLASH_RECORD_KEY]``, which no model
is ever sent. It holds hashed marks of each clash's key (kind, title, time), never a title or an id.
A record trimmed out of a long history is forgotten, and the clash may be said once more.

The first mention stays. Nothing here decides anything about consent: the readback is still the
question the caller says yes to, and always-confirm is untouched.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from concierge.brain.spoken import reply_text

__all__ = [
    "CLASH_CARDS_KEY",
    "CLASH_RECORD_KEY",
    "FREE_INSTEAD_KEY",
    "Told",
    "stamp",
    "told",
    "unwarned_events",
]

CLASH_CARDS_KEY = "clash_cards"
"""The gate's interrupt key for the clash notes whose card goes out with this readback. Read by the
API, which sends the cards, and never put on the ``confirm`` event."""

CLASH_RECORD_KEY = "clashes_told"
"""The ``response_metadata`` key of a hold's tool answer that records the clashes its readback said
(``spoken``) and showed (``shown``), as hashed marks."""

FREE_INSTEAD_KEY = "clash_free_instead"
"""The ``response_metadata`` key of the gate's answer to a hold over a calendar clash not yet heard
(golden round 5, FX-06): the other free starts it offered, as ISO strings. The caller-pick checks
read them as times a tool returned; no model is sent it."""

_CHECK_TOOL = "check_schedule_conflicts"
# Words of a title too common to say it was named ("the team at Sharp and Co").
_COMMON = frozenset({"with", "your", "from", "this", "that", "event", "time", "call"})


class Told:
    """What the gate does with a hold's clash notes: the readback to speak, the notes to show as
    cards, and the record (empty when the hold met no clash) its tool answer carries."""

    def __init__(self, summary: str, cards: list[dict[str, Any]], record: dict[str, Any]) -> None:
        self.summary = summary
        self.cards = cards
        self.record = record


def _mark(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _recorded(messages: Sequence[Any]) -> tuple[set[str], set[str]]:
    """The marks of the clashes this thread already said and showed."""
    spoken: set[str] = set()
    shown: set[str] = set()
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        record = (message.response_metadata or {}).get(CLASH_RECORD_KEY)
        if isinstance(record, Mapping):
            spoken.update(str(m) for m in record.get("spoken") or [])
            shown.update(str(m) for m in record.get("shown") or [])
    return spoken, shown


def stamp(messages: Sequence[Any], tool_call_id: str, record: Mapping[str, Any]) -> None:
    """Put ``record`` on the answer to ``tool_call_id`` among ``messages`` (in place)."""
    if not record or not tool_call_id:
        return
    for message in messages:
        if isinstance(message, ToolMessage) and message.tool_call_id == tool_call_id:
            message.response_metadata = {**message.response_metadata, CLASH_RECORD_KEY: record}


def _words(title: str) -> list[str]:
    words = [w for w in re.findall(r"[\w']+", title.casefold()) if len(w) >= 4]
    return [w for w in words if w not in _COMMON] or ([title.casefold()] if title else [])


def _named_by_agent(title: str, messages: Sequence[Any]) -> bool:
    """Whether the agent's own words named the calendar event ``title`` after a schedule check
    reported it, anywhere in the thread so far (the hold's own step included)."""
    if not title.strip():
        return False
    reported = False
    words = _words(title)
    for message in messages:
        if isinstance(message, ToolMessage) and message.name == _CHECK_TOOL:
            reported = reported or title.casefold() in str(message.content).casefold()
        elif reported and isinstance(message, AIMessage):
            said = reply_text(message.content).casefold()
            if any(re.search(rf"(?<![\w']){re.escape(w)}(?![\w'])", said) for w in words):
                return True
    return False


def told(
    summary: str,
    notes: Sequence[Mapping[str, Any]],
    messages: Sequence[Any],
    *,
    heard_events: bool = False,
) -> Told:
    """The readback and cards for a hold's ``notes`` (``ClashNote`` in JSON form), given what the
    thread's ``messages`` already said and showed. With no notes nothing changes and nothing is
    recorded. ``heard_events``: the hold came with ``clash_ok`` (the caller heard its calendar
    clash and still chose the time), so every calendar clash sentence is left out too."""
    usable = [n for n in notes if isinstance(n, Mapping) and n.get("key")]
    if not usable:
        return Told(summary, [], {})
    spoken, shown = _recorded(messages)
    for note in usable:
        sentence = str(note.get("sentence") or "")
        said = _mark(str(note["key"])) in spoken or (
            note.get("kind") == "calendar_event"
            and (heard_events or _named_by_agent(str(note.get("title") or ""), messages))
        )
        if sentence and said:
            summary = summary.replace(f"{sentence} ", "", 1)
    cards = [dict(n) for n in usable if _mark(str(n["key"])) not in shown]
    record = {
        "spoken": sorted({_mark(str(n["key"])) for n in usable if n.get("sentence")}),
        "shown": sorted({_mark(str(n["key"])) for n in usable}),
    }
    return Told(summary, cards, record)


def unwarned_events(
    notes: Sequence[Mapping[str, Any]], messages: Sequence[Any]
) -> list[Mapping[str, Any]]:
    """The calendar-event clashes among a hold's ``notes`` the caller has not heard before their
    latest words (golden round 5, FX-06; owner decision on CL-01, CL-07): a calendar clash is
    warned of, with its time and other times, before any readback asks to book over it.

    Heard is what :func:`told` counts as said (an earlier answer that recorded it, or the agent's
    own words naming it after a schedule check), but only in the thread BEFORE the caller's latest
    message: a clash first said in this very turn has not yet had the caller's answer. A clash the
    caller heard and then chose anyway ("book it anyway", "three is fine") is held as usual, its
    sentence left out of the readback."""
    events = [
        n
        for n in notes
        if isinstance(n, Mapping) and n.get("key") and n.get("kind") == "calendar_event"
    ]
    if not events:
        return []
    latest = max(
        (i for i, m in enumerate(messages) if getattr(m, "type", None) == "human"), default=0
    )
    earlier = list(messages[:latest])
    spoken, _ = _recorded(earlier)
    return [
        n
        for n in events
        if _mark(str(n["key"])) not in spoken
        and not _named_by_agent(str(n.get("title") or ""), earlier)
    ]
