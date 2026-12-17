"""Model-judged consent at an open hold, and the hard checks code keeps (#286, ``model_decides``).

With ``model_decides`` on, ``confirm`` no longer reads the caller's answer with word lists
(``classify_confirmation``, ``carries_new_request``). It asks the model for a structured verdict
on that one hold — :class:`ConsentVerdict`, given through the one tool :data:`VERDICT_TOOL_NAME`
— and code commits only when every hard check below holds (:func:`commit_blocker` is ``None``):

- the verdict is ``yes``;
- its ``hold_id`` is the live hold's (an opaque reference, :func:`hold_reference`, never the
  backend's id: INV-003);
- its ``quote`` is in the caller's own words this turn (a delegated or paraphrased answer is never
  the caller's words, so it never commits);
- no stop word (:data:`STOP_WORDS`, or any "n't") is in those words, whatever the model said;
- the verdict came from the deep tier, not the timeout fallback.

Everything fails towards "nothing written": a failed check is an unclear answer, which asks
again with the hold kept, and the unclear cap still releases it. The commit itself still runs only
in ``confirm`` after an ``interrupt`` (ADR-0008): no tool here commits, and the model's catalog in
this call holds nothing but the verdict.

Nothing here logs the caller's words, the quote or the reason (INV-004): callers log the verdict
and the name of the check that blocked it.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, ValidationError

__all__ = [
    "HEARD_KEY",
    "STOP_WORDS",
    "VERDICT_TOOL",
    "VERDICT_TOOL_NAME",
    "ConsentVerdict",
    "Verdict",
    "commit_blocker",
    "has_stop_word",
    "hold_reference",
    "judge_messages",
    "quote_in_words",
    "verdict_of",
]

HEARD_KEY = "heard"
"""On a gate answer, the API's facts about whether the caller heard the question it answers:
``{"interrupted": bool, "played_ms": int | None, "total_ms": int | None, "readback_unheard":
bool}``. Facts for the model to weigh, never a rule here."""


class Verdict(StrEnum):
    YES = "yes"
    NO = "no"
    CHANGE = "change"
    QUESTION = "question"
    UNCLEAR = "unclear"


class ConsentVerdict(BaseModel):
    """What the caller's answer to the held proposal means."""

    hold_id: str = Field(description="The hold_id of the proposal the answer is about, as given.")
    verdict: Literal["yes", "no", "change", "question", "unclear"] = Field(
        description=(
            "yes: they agree to exactly this proposal now. no: they decline it. change: they want "
            "something different (another time, day, service, venue, price). question: they ask "
            "something before deciding. unclear: none of these can be told."
        )
    )
    quote: str = Field(
        description="The exact words from the caller's answer this turn that carry the verdict."
    )
    reason: str = Field(description="One short sentence: why this verdict.")


VERDICT_TOOL_NAME = "consent_verdict"


def _never_run(**_: Any) -> str:  # pragma: no cover - the tool is only ever bound, never run
    return ""


VERDICT_TOOL = StructuredTool.from_function(
    func=_never_run,
    name=VERDICT_TOOL_NAME,
    description=(
        "Record what the caller's answer means for the proposal on hold. Call it exactly once."
    ),
    args_schema=ConsentVerdict,
)
"""The judge call's whole catalog: one tool that records a verdict. It is never run; ``confirm``
reads its arguments and checks them."""

STOP_WORDS = frozenset({"no", "nope", "nah", "not", "don't", "dont", "wait", "stop", "but"})
"""Words that block a commit whatever the model said (the tripwire)."""
_STOP_PHRASES = ("hang on", "hold on")
_APOSTROPHES = str.maketrans(dict.fromkeys("’‘‛ʼ′`´＇", "'"))


def _words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]", " ", text.translate(_APOSTROPHES).lower()).split()


def has_stop_word(text: str) -> bool:
    """Whether ``text`` says a stop word: one of :data:`STOP_WORDS` as a whole word, any word
    ending in "n't", or "hang on"/"hold on"."""
    words = _words(text)
    if any(word in STOP_WORDS or word.endswith("n't") for word in words):
        return True
    joined = f" {' '.join(words)} "
    return any(f" {phrase} " in joined for phrase in _STOP_PHRASES)


def quote_in_words(quote: str, words: str) -> bool:
    """Whether ``quote`` is a non-empty run of the caller's ``words``, case, punctuation and
    apostrophe marks aside."""
    said = " ".join(_words(quote))
    return bool(said) and f" {said} " in f" {' '.join(_words(words))} "


def hold_reference(hold_id: str) -> str:
    """The opaque reference the judge sees for a hold: derived from its id, never the id."""
    return "hold_" + hashlib.sha256(hold_id.encode()).hexdigest()[:10]


def verdict_of(response: Any) -> ConsentVerdict | None:
    """The verdict the judge's reply records, or ``None`` when it recorded none that fits."""
    if not isinstance(response, AIMessage):
        return None
    for call in response.tool_calls:
        if call.get("name") != VERDICT_TOOL_NAME:
            continue
        try:
            return ConsentVerdict.model_validate(call.get("args") or {})
        except ValidationError:
            return None
    return None


def commit_blocker(
    verdict: ConsentVerdict,
    *,
    hold_ref: str,
    words: str,
    own_words: bool,
    fallback: bool,
) -> str | None:
    """The hard check a ``yes`` verdict fails, by name, or ``None`` when it may commit.

    ``words`` are the caller's answer this turn; ``own_words`` is false for a delegated answer
    (the voice agent's wording, or any answer it passed on), which is never consent.
    ``fallback`` says the verdict came from the fast tier after the deep tier timed out."""
    if verdict.verdict != Verdict.YES.value:
        return "not_yes"
    if fallback:
        return "fallback_tier"
    if verdict.hold_id.strip() != hold_ref:
        return "hold_mismatch"
    if not own_words:
        return "delegated"
    if not quote_in_words(verdict.quote, words):
        return "quote_not_said"
    if has_stop_word(words):
        return "stop_word"
    return None


_JUDGE_SYSTEM = (
    "You judge one thing: what a caller's answer means for a booking proposal that is on hold, "
    "waiting for their yes or no. Nothing has been booked or changed yet. Read the caller's "
    "words as a person would, through speech-to-text errors and filler. A yes that also says "
    'to act ("yes, go ahead and move it", "it was a yes") is yes. A yes with a condition, a '
    'correction or a doubt ("yes, but not at that price", "yes, but Tuesday") is change or '
    "question, never yes. The heard facts say how much of the question reached them: if they "
    "cut it off early and their answer could be about something else, say unclear. Call "
    f"{VERDICT_TOOL_NAME} exactly once, with the hold_id as given and a quote copied exactly "
    "from the caller's words this turn. Say nothing else."
)


def _recent(messages: Sequence[Any], limit: int = 8) -> list[dict[str, str]]:
    """The last few spoken or typed lines of the conversation, oldest first: no tool results."""
    lines: list[dict[str, str]] = []
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            who = "caller"
        elif isinstance(message, AIMessage) and not message.tool_calls:
            who = "concierge"
        else:
            continue
        text = str(message.text).strip()
        if text:
            lines.append({who: text})
        if len(lines) >= limit:
            break
    return list(reversed(lines))


def judge_messages(
    *,
    hold_ref: str,
    action: str,
    summary: str,
    readback: str,
    words: str,
    heard: Mapping[str, Any] | None,
    history: Sequence[Any],
) -> list[BaseMessage]:
    """The judge call's messages: its own short system prompt and the facts as one JSON block."""
    facts = {
        "hold_id": hold_ref,
        "action": action,
        "proposal": summary,
        "last_thing_said_to_the_caller": readback,
        "heard": dict(heard) if isinstance(heard, Mapping) else None,
        "conversation_so_far": _recent(history),
        "caller_words_this_turn": words,
    }
    return [
        SystemMessage(content=_JUDGE_SYSTEM),
        HumanMessage(content=json.dumps(facts, ensure_ascii=False)),
    ]
