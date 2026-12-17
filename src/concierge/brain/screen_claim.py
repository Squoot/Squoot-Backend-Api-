"""A reply that says options are on the caller's screen goes out with them (dev chat 66016a6d).

On 2026-12-02 the concierge said "The services are back on your screen" and sent no card, then
"I've put the options back on your screen" beside a times card when the caller needed the
services. The caller answered "I can not see any cards". The words claimed a card that was not sent.

:func:`card_for_reply` reads a final reply before it goes out. When the reply says options are on
the screen and this turn put up no card of the kind it names (services, times or places), it names
the thread's latest result of that kind. The API sends that result's card beside the words
(``api._events_for_update``, :data:`CARD_FOR_REPLY_MARK`). When the thread holds no such result,
there is no card to send, so the sentences that claim one are taken out of the reply. A reply that
was nothing but the claim becomes a plain question.

This checks the words against the cards, not what the caller meant. It adds no model call and
decides nothing about the booking.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage

from concierge.tools.last_options import SHOW_LAST_OPTIONS, option_kind

__all__ = ["CARD_FOR_REPLY_MARK", "CardForReply", "card_for_reply"]

CARD_FOR_REPLY_MARK = "concierge_card_for_reply"
"""``additional_kwargs`` key on a reply that says options are on the screen. Its value is
``{"tool": <name>, "tool_call_id": <id>, "kind": <kind>}`` for the result whose card goes out with
the reply, or ``{"kind": <kind>}`` alone when there was no card to send and the claim was taken
out. The API streams the reply's own text and draws that card unless this turn already drew it."""

_CLAIM = re.compile(
    r"\b(?:on|onto|to|up\s+on)\s+(?:your\s+|the\s+)?screen\b|\bon[\s-]screen\b", re.IGNORECASE
)
"""Words that say something is on the caller's screen."""

_KIND_WORDS = (
    ("service", re.compile(r"\bservices?\b|\bmenu\b|\btreatments?\b", re.IGNORECASE)),
    ("time", re.compile(r"\btimes?\b|\bslots?\b|\bavailability\b", re.IGNORECASE)),
    (
        "place",
        re.compile(
            r"\bplaces?\b|\bvenues?\b|\bsalons?\b|\bshops?\b|\bbarbers?\b|\bresults?\b",
            re.IGNORECASE,
        ),
    ),
)

_SENTENCE = re.compile(r"[^.!?\n]+(?:[.!?]+|$)")

_QUESTION = {
    "service": "Which service would you like?",
    "time": "Which time would you like?",
    "place": "Which place would you like?",
}


@dataclass(frozen=True)
class CardForReply:
    """What goes out with a reply that says options are on the screen."""

    kind: str | None
    """``"service"``, ``"time"``, ``"place"``, or ``None`` when the reply named no one kind."""
    tool: str | None
    """The result whose card goes out, or ``None`` when there is none to send."""
    tool_call_id: str | None
    text: str
    """The reply as it goes out: unchanged with a card, without the claim when there is none."""


def _kind_of(message: Any, by_id: dict[str, ToolMessage]) -> tuple[str | None, ToolMessage | None]:
    """The option card a tool result put up and the result it was built from: a
    ``show_last_options`` result is the result it showed again."""
    if not isinstance(message, ToolMessage):
        return None, None
    if message.name == SHOW_LAST_OPTIONS:
        artifact = getattr(message, "artifact", None)
        source = (
            by_id.get(str(artifact.get("tool_call_id"))) if isinstance(artifact, dict) else None
        )
        return (option_kind(source), source) if source is not None else (None, None)
    return option_kind(message), message


def _claimed_kind(reply: str) -> tuple[bool, str | None]:
    """Whether ``reply`` says options are on the screen, and of which kind (``None``: no kind
    named, or more than one)."""
    claims = [s for s in _SENTENCE.findall(reply) if _CLAIM.search(s)]
    if not claims:
        return False, None
    said = " ".join(claims)
    kinds = [kind for kind, words in _KIND_WORDS if words.search(said)]
    return True, kinds[0] if len(kinds) == 1 else None


def _without_claim(reply: str, kind: str | None) -> str:
    kept = [s.strip() for s in _SENTENCE.findall(reply) if s.strip() and not _CLAIM.search(s)]
    text = " ".join(kept).strip()
    return text or _QUESTION.get(kind or "", "What would you like to do?")


def card_for_reply(reply: str, messages: Iterable[AnyMessage]) -> CardForReply | None:
    """What goes out with ``reply``, a final reply written from ``messages``, when it says options
    are on the screen and this turn drew no card of that kind. ``None`` when the reply makes no
    such claim, or when the card it points at is already going out this turn."""
    claims, kind = _claimed_kind(reply)
    if not claims:
        return None
    history = list(messages)
    by_id = {
        str(m.tool_call_id): m for m in history if isinstance(m, ToolMessage) and m.tool_call_id
    }
    last_human = max((i for i, m in enumerate(history) if isinstance(m, HumanMessage)), default=-1)
    drawn = {_kind_of(m, by_id)[0] for m in history[last_human + 1 :]} - {None}
    if (kind is None and drawn) or kind in drawn:
        return None
    for message in reversed(history):
        found, source = _kind_of(message, by_id)
        if found is None or source is None or (kind is not None and found != kind):
            continue
        return CardForReply(
            kind=found,
            tool=str(source.name),
            tool_call_id=str(source.tool_call_id),
            text=reply,
        )
    return CardForReply(kind=kind, tool=None, tool_call_id=None, text=_without_claim(reply, kind))
