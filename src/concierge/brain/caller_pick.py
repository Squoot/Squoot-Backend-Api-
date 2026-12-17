"""The caller picks the service and the time; the concierge never does (`voice-gateway-relay-only`
FR-031, FR-032).

A ``hold_create_booking`` or ``hold_reschedule_booking`` proposal is checked here before the gate
holds it. Its start time must be one the caller picked on a card or said in their own words, and
a create's service must be one they picked or named. Otherwise :func:`refusal_for_hold` returns the
same-turn recovery sentence that sends the model back to show the options. The check changes what
may be HELD; consent to a hold is still taken in ``confirm`` (ADR-0008).

What counts as the caller's choice, read from the thread's human turns only:

- **A tap.** A tap reaches the brain as the fixed sentence of ``action_words`` (FR-022), so the
  tap on a SlotPicker (``hold_slot``, its ``slotId`` is ``<staff>@<start>``) and on a service menu
  (``pick_service``) are read back from those words. A SlotPicker read for one service names it
  and its venue in the Hold's context, so its tap is the caller's pick of that service at that
  venue as well as of the time.
- **Words.** A turn the caller typed or spoke. A bracketed note (the voice agent's paraphrase of a
  delegated turn, a tap's sentence) is not the caller's words and names nothing. A bare hour
  ("4 then.", "Tuesday 11.") names the one time offered on the hold's day that it fits, read when
  the hold is checked, so a time read after the caller said the hour counts too.
- **Their usual, once they accept it** (owner decision 2026-12-12, "book my usual", grading
  G-D32). "The usual", "same again", "same as last time" with NO venue named are not a pick: the
  service, staff and venue come from history alone, so the first mention is confirmed in one
  short question and nothing is held or joined until the caller goes along with it. The service of
  their history (``my_bookings`` with ``include_past``, or the memory card, when it shows one
  service, at a venue they had it at) is theirs once they go along with the concierge's reply to
  that request, with a yes or a pick from it ("Yes.", "4 then."), never a no; "same again" is then
  the last visit's time too. A service or time tapped on a card is theirs as always. A plain yes to the concierge offering their usual by name counts with no usual words said
  (D13). "The usual at Sharp and Co" names the venue and is their pick as before. A waitlist join
  needs its venue or service named by the caller or accepted from an offer in the same way.

It is deliberately a strict, local check on evidence the thread already holds: it adds no model
call and no field to any tool. Two limits, both fail-closed (a false refusal shows the options
again, a false pass would let the concierge pick): evidence the history trim dropped is gone, and
a model that sends a venue's time in another UTC offset than the caller's clock words reads as a
different time.

The same evidence also reads the concierge's own WORDS (FR-031): :func:`options_instead` checks a
final reply before the caller hears it. A reply that proposes one service or one time, out of
several that fit, which the caller neither tapped nor said, is not sent; :class:`OptionsInstead`
carries the fixed line (the options as a choice) and the tool result whose card the app draws.
A reply that lists several options as a choice is not a proposal and passes, as does a read-back
of a hold (it passed the hold guard) and a thread with only one option.

Nothing here logs what the caller said (INV-004): :func:`refusal_for_hold` returns prose for the
model and the caller of it logs which of service and time failed, never a value.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage

from concierge.agent_ui.actions import TAP_WORDS_PREFIX, parse_action_words
from concierge.agent_ui.cards import (
    HOLD_SLOT_ACTION_NAME,
    PICK_SERVICE_ACTION_NAME,
    providers_of,
)
from concierge.brain.clashes import FREE_INSTEAD_KEY
from concierge.tools.ask_first import BARE_HOUR as _BARE_HOUR
from concierge.tools.ask_first import DELEGATES_SERVICE
from concierge.tools.backend import _readback_time, _spoken_time
from concierge.tools.refusals import SLOT_TAKEN_PHRASE

if TYPE_CHECKING:
    from concierge.brain.caller_memory import Usual

__all__ = [
    "FIXED_REPLY_MARK",
    "NOT_OFFERED_PREFIX",
    "OPTIONS_INSTEAD_MARK",
    "PICK_FIELDS",
    "REFUSAL_PREFIX",
    "OptionsInstead",
    "history_usual",
    "named_services",
    "options_instead",
    "refusal_for_hold",
    "refusal_question",
    "refused_this_turn",
    "repeats_refused_proposal",
    "spoken_clock_times",
    "time_not_offered_refusal",
    "unpicked_fields",
    "usual_first_unconfirmed",
    "usual_offer_accepted",
]

PICK_FIELDS = {
    "hold_create_booking": ("start_at", "service"),
    "hold_reschedule_booking": ("new_start_at",),
    "hold_join_waitlist": ("service",),
}
"""For each hold tool that proposes a choice: the arguments that must be the caller's. A cancel
chooses nothing the caller has not already chosen (a booking they named). A waitlist join's window
is the one they gave, but its venue and service may come from history alone ("Waitlist me for
Saturday", golden WL-04): one of them must be named by the caller or accepted from an offer
(G-D32), and a join that fails it is refused for its ``service``."""

_BRACKETED = re.compile(r"\[.*?\]", re.DOTALL)

_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}
_MINUTE_WORDS = {
    "fifteen": 15,
    "twenty": 20,
    "twenty five": 25,
    "thirty": 30,
    "thirty five": 35,
    "forty": 40,
    "forty five": 45,
    "fifty": 50,
    "fifty five": 55,
}
_HOUR = r"(?P<h>\d{1,2}|" + "|".join(_NUMBER_WORDS) + r")"
_NOT_A_CLOCK = (
    r"(?!\s*(?:[:.]\d|st\b|nd\b|rd\b|th\b|%|days?\b|weeks?\b|months?\b|years?\b|people\b|"
)
_NOT_A_CLOCK += r"kids?\b|minutes?\b|hours?\b|mins?\b))"

_NUMERIC_CLOCK = re.compile(
    r"(?<![\d:.])(?P<h>\d{1,2})(?:[:.](?P<m>\d{2}))?\s*(?P<ap>a\.?m\.?|p\.?m\.?)(?![a-z])",
    re.IGNORECASE,
)
_WORD_CLOCK = re.compile(
    r"\b(?P<h>" + "|".join(_NUMBER_WORDS) + r")\s*(?P<ap>a\.?m\.?|p\.?m\.?)(?![a-z])",
    re.IGNORECASE,
)
_COLON_CLOCK = re.compile(r"(?<![\d:.])(?P<h>\d{1,2}):(?P<m>\d{2})(?![\d:])")
# "10.30", "4.30": a dotted clock, only on a five-minute mark and never a price or a percentage.
_DOT_CLOCK = re.compile(
    r"(?<![\d:.$\u00a3\u20ac])(?P<h>\d{1,2})\.(?P<m>[0-5][05])(?![\d])"
    r"(?!\s*(?:%|dollars?\b|bucks\b|aud\b|usd\b|gbp\b|eur\b|k\b))",
)
_AFTER_PREPOSITION = re.compile(
    r"\b(?:at|around|about|by|after|before|from|until|till)\s+" + _HOUR + r"\b" + _NOT_A_CLOCK,
    re.IGNORECASE,
)
_O_CLOCK = re.compile(_HOUR + r"\s+o'?\s?clock\b", re.IGNORECASE)
_PAST_TO = re.compile(
    r"\b(?P<kind>half|quarter)(?:\s+(?P<dir>past|to))?\s+" + _HOUR + r"\b",
    re.IGNORECASE,
)
_HOUR_AND_MINUTES = re.compile(
    r"\b"
    + _HOUR
    + r"[\s-]+(?P<m>"
    + "|".join(sorted((w.replace(" ", r"[\s-]") for w in _MINUTE_WORDS), key=len, reverse=True))
    + r")\b",
    re.IGNORECASE,
)
_MINUTES_PAST_TO = re.compile(
    r"\b(?P<mm>twenty(?:[\s-]five)?|fifteen|ten|five|\d{1,2})\s+(?P<dir>past|to)\s+"
    + _HOUR
    + r"\b",
    re.IGNORECASE,
)
_MINUTES_BY_WORD = {"five": 5, "ten": 10, "fifteen": 15, "twenty": 20, "twenty five": 25}
_DAY_PART = re.compile(
    # Not the hour of "half past nine in the morning" or "quarter to nine ...": that is not 9:00.
    r"(?<!past\s)(?<!to\s)(?<!half\s)(?<!quarter\s)"
    + _HOUR
    + r"\s+in\s+the\s+(?P<part>morning|afternoon|evening)\b",
    re.IGNORECASE,
)
_HOUR_THEN_DAY = re.compile(
    _HOUR + r"\s+(?:on|tomorrow|today|tonight)\b" + _NOT_A_CLOCK, re.IGNORECASE
)
_HOUR_THAT_DAY_PART = re.compile(
    # Agent replies only ("five that afternoon", "eleven that morning", BK-13): never read from
    # caller speech, where "two that afternoon" or "one this morning" can be a count.
    r"(?<!past\s)(?<!to\s)(?<!half\s)(?<!quarter\s)"
    + _HOUR
    + r"\s+(?:that|this)\s+(?P<part>morning|afternoon|evening)\b",
    re.IGNORECASE,
)
_NOON = re.compile(r"\b(?:noon|midday)\b", re.IGNORECASE)
_MIDNIGHT = re.compile(r"\bmidnight\b", re.IGNORECASE)

_AGREES = re.compile(
    r"^\W*(?:yes|yeah|yep|yup|sure|ok|okay|please|perfect|great|lovely|book\s+it|do\s+it"
    r"|go\s+ahead|sounds\s+good|that\s+works|that'?s\s+(?:fine|great|perfect|good))\b",
    re.IGNORECASE,
)
"""A yes to the one option just put to the caller: the opening words agree."""

_THAT_ONE = re.compile(
    r"^\W*(?:(?:yes|yeah|yep|yup|ok|okay|sure)\W+)?"
    r"(?:that\s+one|that\s+time|that\s+works|that'?s\s+the\s+one|great|good|lovely|brilliant"
    r"|cool|nice|perfect|excellent|awesome)"
    r"(?:\W+(?:please|thanks|thank\s+you|then|mate))?\W*$",
    re.IGNORECASE,
)
"""Agreement with the one option just offered that the gate's plain yes does not read: "That
one.", "Great.", "Good." (ME-06, BK-10). Nothing else in the words."""

_EARLIER_OR_LATER = re.compile(
    r"^\W*(?:(?:ok|okay|um|uh|er|yeah|so)\W+)?(?:"
    r"whichever(?:'?s|\s+is)?\s+(?:the\s+)?(?P<a>earlier|earliest|sooner|soonest|later|latest)"
    r"|(?:the\s+)?(?P<b>earlier|earliest|later|latest)(?:\s+one)?"
    r")(?:\W+(?:one|please|thanks|then))?\W*$",
    re.IGNORECASE,
)
"""The caller leaving the choice of time to its order: "Whichever's earlier." (CQ-14)."""

_JUST_THE = re.compile(
    r"^\W*(?:(?:no|nah|ok|okay|yeah|yes)\W+)?(?:just|only)\s+(?:the\s+|a\s+|my\s+)?"
    r"(?P<what>[a-z][a-z' -]*?)(?:\s+(?:please|thanks|then|only))?\W*$",
    re.IGNORECASE,
)
"""The caller taking one service of an offer that put several at one time: "Just the cut."."""

_STOP_TOKENS = frozenset({"and", "the", "for", "with", "you", "your", "can", "all"})
_TOKEN = re.compile(r"[a-z0-9]+")


def _hour(raw: str) -> int | None:
    value = int(raw) if raw.isdigit() else _NUMBER_WORDS.get(raw.lower())
    return value if value is not None and 0 <= value <= 24 else None


def _both_halves(hour: int, minute: int) -> set[tuple[int, int]]:
    """The clock times a spoken ``hour:minute`` with no am or pm can mean."""
    if hour == 0 or hour == 24:
        return {(0, minute)}
    if hour > 12:
        return {(hour, minute)}
    return {(hour % 12, minute), (hour % 12 + 12, minute)}


def _bare_hour_fit(hour: int, offered: Iterable[tuple[int, int]]) -> set[tuple[int, int]]:
    """The one offered clock time a bare ``hour`` fits, its am or pm read off the offers, or
    nothing when none or several fit ("ten" with ten and half past ten both free names neither)."""
    fits = {c for c in offered if c[0] == hour or (hour <= 12 and c[0] % 12 == hour % 12)}
    return fits if len(fits) == 1 else set()


def spoken_clock_times(
    text: str, *, offered: Iterable[tuple[int, int]] | None = None
) -> set[tuple[int, int]]:
    """The ``(hour, minute)`` clock times in ``text``, 24-hour, with both readings of one said
    without am or pm. Empty when it names none: a count ("3 kids"), a date ("the 21st") or a day
    part ("in the afternoon") is not a clock time.

    ``offered`` is the clock times on offer for the day in question. With it, words that name no
    clock time otherwise may name one with a bare hour ("11 is good.", "4 then.", "Tuesday 11."):
    the one offered time that fits that hour, am or pm read off the offers (golden run
    2026-12-11, 50 holds refused). Only an hour standing as a time does: at the end of the words
    or before "then", "is", "works", a day and the like, never a count ("2 people"), a price
    ("$65", "12 dollars") or a date ("the 20th")."""
    found = _clock_times(text)
    if found or offered is None:
        return found
    offers = set(offered)
    for match in _BARE_HOUR.finditer(text):
        spoken = _hour(match["h"])
        if spoken is not None and 1 <= spoken <= 12:
            found |= _bare_hour_fit(spoken, offers)
    return found


def _clock_times(text: str) -> set[tuple[int, int]]:
    return _clock_times_with_spans(text)[0]


def _clock_times_with_spans(text: str) -> tuple[set[tuple[int, int]], list[tuple[int, int]]]:
    found: set[tuple[int, int]] = set()
    spans: list[tuple[int, int]] = []
    for match in _NUMERIC_CLOCK.finditer(text):
        hour, minute = int(match["h"]), int(match["m"] or 0)
        if not (1 <= hour <= 12 and minute < 60):
            continue
        pm = match["ap"].lower().startswith("p")
        found.add((hour % 12 + (12 if pm else 0), minute))
        spans.append(match.span())
    for match in _WORD_CLOCK.finditer(text):
        spoken = _hour(match["h"])
        if spoken is not None and 1 <= spoken <= 12:
            found.add((spoken % 12 + (12 if match["ap"].lower().startswith("p") else 0), 0))
            spans.append(match.span())
    for match in _COLON_CLOCK.finditer(text):
        hour, minute = int(match["h"]), int(match["m"])
        if hour <= 24 and minute < 60:
            found |= _both_halves(hour, minute)
            spans.append(match.span())
    for match in _DOT_CLOCK.finditer(text):
        hour, minute = int(match["h"]), int(match["m"])
        if 1 <= hour <= 12:
            found |= _both_halves(hour, minute)
            spans.append(match.span())
    for match in _MINUTES_PAST_TO.finditer(text):
        spoken = _hour(match["h"])
        raw = re.sub(r"[\s-]+", " ", match["mm"].lower())
        minutes = int(raw) if raw.isdigit() else _MINUTES_BY_WORD[raw]
        if spoken is None or not (1 <= spoken <= 12 and 1 <= minutes <= 59):
            continue
        if match["dir"].lower() == "past":
            found |= _both_halves(spoken, minutes)
        else:
            found |= _both_halves((spoken - 1) or 12, 60 - minutes)
        spans.append(match.span())
    for match in _AFTER_PREPOSITION.finditer(text):
        spoken = _hour(match["h"])
        if spoken is not None and 1 <= spoken <= 12:
            found |= _both_halves(spoken, 0)
            spans.append(match.span())
    for match in _O_CLOCK.finditer(text):
        spoken = _hour(match["h"])
        if spoken is not None and 1 <= spoken <= 12:
            found |= _both_halves(spoken, 0)
            spans.append(match.span())
    for match in _PAST_TO.finditer(text):
        spoken = _hour(match["h"])
        if spoken is None or not 1 <= spoken <= 12:
            continue
        kind, direction = match["kind"].lower(), (match["dir"] or "past").lower()
        if kind == "half":
            # "half past two" and the British "half two" are both 2:30.
            found |= _both_halves(spoken, 30)
        elif direction == "past":
            found |= _both_halves(spoken, 15)
        else:
            found |= _both_halves((spoken - 1) or 12, 45)
        spans.append(match.span())
    for match in _HOUR_AND_MINUTES.finditer(text):
        spoken = _hour(match["h"])
        spoken_minute = _MINUTE_WORDS.get(re.sub(r"[\s-]+", " ", match["m"].lower()))
        if spoken is not None and spoken_minute is not None and 1 <= spoken <= 12:
            found |= _both_halves(spoken, spoken_minute)
            spans.append(match.span())
    for match in _DAY_PART.finditer(text):
        spoken = _hour(match["h"])
        if spoken is not None and 1 <= spoken <= 12:
            found.add((spoken % 12 + (0 if match["part"].lower() == "morning" else 12), 0))
            spans.append(match.span())
    for match in _NOON.finditer(text):
        found.add((12, 0))
        spans.append(match.span())
    for match in _MIDNIGHT.finditer(text):
        found.add((0, 0))
        spans.append(match.span())
    return found, spans


_LIST_HOUR_END = (
    r"(?="
    r"\s*(?:[,;?!)–—]|\.(?!\d)|$)"
    r"|\s+-"
    r"|\s+(?:or|and|for|with|if|then|too|also|instead|please|suits?|free|open|available|next|this|that)\b"
    r")"
)
_LIST_SEP = r"(?:\s*,\s*(?:(?:or|and)\s+)?|\s+(?:or|and)\s+)"
_OPTIONAL_DAY_PART = re.compile(
    r"\s+(?:in\s+the|that|this)\s+(?:morning|afternoon|evening)\b",
    re.IGNORECASE,
)
_LIST_HOUR_AFTER = re.compile(
    _LIST_SEP + _HOUR + r"\b" + _LIST_HOUR_END,
    re.IGNORECASE,
)
_LIST_HOUR_BEFORE = re.compile(
    r"(?<![\d:.$£€])\b" + _HOUR + r"\b" + _LIST_SEP + r"$",
    re.IGNORECASE,
)
_BARE_HOUR_TOKEN = re.compile(r"\b" + _HOUR + r"\b", re.IGNORECASE)
_BARE_HOUR_LIST = re.compile(
    r"(?<![\d:.$£€])\b"
    + _HOUR
    + r"\b"
    + r"(?:"
    + _LIST_SEP
    + r"(?:\d{1,2}|"
    + "|".join(_NUMBER_WORDS)
    + r")\b)+"
    + _LIST_HOUR_END
    + r"(?!"
    + _LIST_SEP
    + r"(?:\d{1,2}|"
    + "|".join(_NUMBER_WORDS)
    + r")\b)",
    re.IGNORECASE,
)
_PREV_WORD = re.compile(r"([a-z]+)\s+$", re.IGNORECASE)
_THERE_ARE = re.compile(r"\bthere\s+are\s+$", re.IGNORECASE)
_NOT_BEFORE_LIST_HOUR = frozenset(
    {
        "a",
        "about",
        "after",
        "an",
        "another",
        "any",
        "around",
        "before",
        "best",
        "better",
        "booking",
        "choice",
        "cost",
        "costs",
        "day",
        "different",
        "each",
        "earlier",
        "earliest",
        "every",
        "extra",
        "find",
        "first",
        "floor",
        "found",
        "get",
        "good",
        "got",
        "had",
        "half",
        "has",
        "have",
        "her",
        "here",
        "his",
        "in",
        "is",
        "item",
        "just",
        "last",
        "later",
        "latest",
        "left",
        "level",
        "minus",
        "month",
        "more",
        "my",
        "need",
        "new",
        "next",
        "no",
        "not",
        "number",
        "old",
        "only",
        "option",
        "other",
        "our",
        "over",
        "page",
        "past",
        "plus",
        "quarter",
        "right",
        "room",
        "s",
        "same",
        "saw",
        "second",
        "see",
        "service",
        "slot",
        "spot",
        "step",
        "suite",
        "take",
        "takes",
        "that",
        "the",
        "their",
        "there",
        "these",
        "third",
        "this",
        "those",
        "to",
        "under",
        "unit",
        "usual",
        "ve",
        "want",
        "was",
        "week",
        "were",
        "what",
        "which",
        "within",
        "wrong",
        "year",
        "your",
    }
)


def _blocked_before_list_hour(text: str, pos: int) -> bool:
    prefix = text[:pos]
    if _THERE_ARE.search(prefix):
        return True
    prev = _PREV_WORD.search(prefix)
    return prev is not None and prev.group(1).lower() in _NOT_BEFORE_LIST_HOUR


def _listed_bare_hours(
    text: str, spans: list[tuple[int, int]], offers: set[tuple[int, int]]
) -> set[tuple[int, int]]:
    """Bare hour words in a time list ("Half past twelve, one, or three?", "Monday at nine,
    eleven or three") read against ``offers``; counts and pronouns ("one slot", "that one") are
    ignored."""
    if not offers:
        return set()
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    def _overlaps(start: int, end: int) -> bool:
        return any(start < me and end > ms for ms, me in merged)

    found: set[tuple[int, int]] = set()
    for ms, me in merged:
        pos = me
        if dp := _OPTIONAL_DAY_PART.match(text, pos):
            pos = dp.end()
        while match := _LIST_HOUR_AFTER.match(text, pos):
            h_start, h_end = match.start("h"), match.end("h")
            if _overlaps(h_start, h_end):
                break
            spoken = _hour(match["h"])
            if spoken is not None and 1 <= spoken <= 12:
                found |= _both_halves(spoken, 0) & offers
            pos = h_end

        pos = ms
        while match := _LIST_HOUR_BEFORE.search(text, 0, pos):
            h_start, h_end = match.start("h"), match.end("h")
            if _overlaps(h_start, h_end) or _blocked_before_list_hour(text, h_start):
                break
            spoken = _hour(match["h"])
            if spoken is not None and 1 <= spoken <= 12:
                found |= _both_halves(spoken, 0) & offers
            pos = h_start

    for list_match in _BARE_HOUR_LIST.finditer(text):
        start, end = list_match.span()
        if _overlaps(start, end) or _blocked_before_list_hour(text, start):
            continue
        matched: set[tuple[int, int]] = set()
        hours_matched = 0
        for tok in _BARE_HOUR_TOKEN.finditer(list_match.group(0)):
            spoken = _hour(tok["h"])
            if spoken is None or not (1 <= spoken <= 12):
                continue
            hits = _both_halves(spoken, 0) & offers
            if hits:
                matched |= hits
                hours_matched += 1
        if hours_matched >= 2:
            found |= matched
    return found


def _times_in_reply(
    text: str, *, offered: Iterable[tuple[int, int]] | None = None
) -> set[tuple[int, int]]:
    """The clock times a REPLY names. Everything a caller can say, and also an hour followed by a
    day ("nine on Wednesday"): a reply names a time that way and a caller's "one on Friday" is a
    count, so it is read only here, never as the caller's pick. When ``offered`` is given, bare
    hours inside a time list ("Half past twelve, one, or three?") also count when they match a
    read slot."""
    found, spans = _clock_times_with_spans(text)
    for match in _HOUR_THEN_DAY.finditer(text):
        spoken = _hour(match["h"])
        if spoken is not None and 1 <= spoken <= 12:
            found |= _both_halves(spoken, 0)
            spans.append(match.span())
    for match in _HOUR_THAT_DAY_PART.finditer(text):
        spoken = _hour(match["h"])
        if spoken is not None and 1 <= spoken <= 12:
            found.add((spoken % 12 + (0 if match["part"].lower() == "morning" else 12), 0))
            spans.append(match.span())
    for match in _HOUR_THEN_VERB.finditer(text):
        spoken = _hour(match["h"])
        if spoken is not None and 1 <= spoken <= 12:
            found |= _both_halves(spoken, 0)
            spans.append(match.span())
    if offered is not None:
        found |= _listed_bare_hours(text, spans, set(offered))
    return found


def _tokens(text: str) -> set[str]:
    """Lower-case words, a trailing plural s dropped, so "haircuts" is "haircut"."""
    out = set()
    for token in _TOKEN.findall(text.lower()):
        out.add(token[:-1] if len(token) > 3 and token.endswith("s") else token)
    return out


def _significant(service: str) -> set[str]:
    return {t for t in _tokens(service) if len(t) >= 3 and t not in _STOP_TOKENS}


_BUNDLE = re.compile(r"[&+]|\b(?:and|with|plus)\b", re.IGNORECASE)


def _names_service_alone(service: str, spoken: str) -> bool:
    """Whether ``spoken`` names ``service`` with no menu to read it against: every significant word
    of the service is said, or the service is a single thing (no ``&``/``and``/``with``) whose
    unsaid words only come before the said ones, as a modifier does ("Men's Haircut")."""
    significant = _significant(service)
    if not significant:
        return False
    said = _tokens(spoken)
    if significant <= said:
        return True
    if _BUNDLE.search(service):
        return False
    ordered = [t for t in _ordered_tokens(service) if t in significant]
    first = next((i for i, t in enumerate(ordered) if t in said), None)
    return first is not None and all(t in said for t in ordered[first:])


def _ordered_tokens(text: str) -> list[str]:
    return [
        token[:-1] if len(token) > 3 and token.endswith("s") else token
        for token in _TOKEN.findall(text.lower())
    ]


def named_services(text: str, menu: Iterable[str]) -> set[str]:
    """The services of ``menu`` that ``text`` names: those sharing a whole word with it. A word
    shared by several services ("haircut") names all of them, which is the caller not yet having
    chosen between them (:func:`unpicked_fields` reads that)."""
    spoken = _tokens(text)
    return {service for service in menu if _significant(service) & spoken}


def _text_of(message: HumanMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and isinstance(block.get("text"), str):
            parts.append(block["text"])
    return "\n".join(parts)


def _instant(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.strip())
    except ValueError:
        return None


def _same_instant(a: datetime, b: datetime) -> bool:
    if (a.tzinfo is None) != (b.tzinfo is None):
        # One side has no offset: compare the wall clock, the only thing both carry.
        return a.replace(tzinfo=None) == b.replace(tzinfo=None)
    return a == b


_WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "tues": 1,
    "wednesday": 2,
    "weds": 2,
    "thursday": 3,
    "thurs": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}
_WEEKDAY_WORD = re.compile(r"\b(" + "|".join(_WEEKDAYS) + r")s?\b", re.IGNORECASE)
_SAME_TIME = re.compile(r"\b(?:same|usual)\s+(?:time|hour|slot)\b", re.IGNORECASE)
_CAN_DO_AT_SAME_TIME = re.compile(
    r"\bcan (?:do|fit)\b[^.?!]*\bat the same (?:time|slot)\b", re.IGNORECASE
)
# The words besides a weekday that still leave it a weekday alone ("On Thursday, please.").
_WEEKDAY_ALONE_FILLER = frozenset(
    {"on", "then", "please", "this", "next", "ok", "okay", "yes", "yeah", "yep", "sure", "the"}
)
_USUAL = re.compile(
    r"(?<!than\s)\busual\b(?!\s+(?:time|hour|slot|day|days|price|prices|rate|way)\b)"
    r"|\bsame\s+(?:as\s+)?(?:last\s+time|before|always|again)\b"
    r"|\bsame\s+(?:cut|service|thing|treatment|one)\b"
    r"|\bwhat\s+i\s+(?:had|got|did|booked|normally\s+get|always\s+get)(?:\s+last\s+time|\s+before)?\b",
    re.IGNORECASE,
)
"""The caller asking for their usual: "the usual", "my usual place", "same as last time", "what I
had last time". Never "the usual time" (that is a time, read by ``_SAME_TIME``)."""
_SAME_AGAIN = re.compile(
    r"\bsame\s+(?:again|as\s+(?:last\s+time|before|always|usual))\b", re.IGNORECASE
)
"""The whole booking again, its time included: "same again", "same as before", "same as last
time" (golden CQ-10, 2026-12-11: "Same again, four weeks from my last one." was refused its
time). Read as the same time only when the same words name no clock time of their own, and only
once the caller has accepted the usual put back to them (G-D32): never on the first mention."""
_NEGATION = re.compile(
    r"^\W*(?:no|nah|nope|not|don'?t|never|cancel|forget|wait|hang\s+on|hold\s+on|actually)\b",
    re.IGNORECASE,
)
_GOES_ALONG = re.compile(
    r"\b(?:yes|yeah|yep|yup|sure|ok|okay|please|perfect|great|lovely|good|fine|correct|exactly"
    r"|brilliant|book\s+it|do\s+it|go\s+ahead|go\s+for\s+it|sounds\s+good|that\s+works"
    r"|that\s+one|that'?s\s+(?:it|right)|mm+[\s-]?hm+|uh[\s-]?huh)\b",
    re.IGNORECASE,
)
"""A yes anywhere in an answer ("I'll skip standup, book it anyway.", golden CL-05)."""
_DEMURS = re.compile(r"\b(?:no|nope|nah|not|don'?t|doesn'?t|won'?t|never)\b", re.IGNORECASE)
"""A no anywhere in an answer that is not a plain yes: "Please don't." is not going along."""
_CAVEAT = re.compile(
    r"\b(?:but|however|except|though|although|instead|actually|unless|other\s+than"
    r"|rather|prefer|earlier|later|different|change|move|switch|another)\b|\?",
    re.IGNORECASE,
)
"""A qualification, pivot, or question in an answer ("Yes, but...", "Yeah, how much?"): not a
plain go-along with a single offered time."""
_SPOKEN_DAY_PART = re.compile(r"\b(morning|afternoon|evening)\b", re.IGNORECASE)
_GENERIC_VENUE_WORDS = frozenset(
    {
        "barber",
        "barbers",
        "barbershop",
        "salon",
        "studio",
        "spa",
        "clinic",
        "dental",
        "hair",
        "beauty",
        "nails",
        "lounge",
        "cuts",
        "co",
    }
)
"""Words of a venue's name that name a kind of place, not the place: "Sharp and Co. Barbers" is
named by "Sharp", never by "barbers"."""
_NEAR_NAME_PREFIX = 4
"""How many leading letters a heard name must share with a staff member's to be them ("Marco" is
the ASR's "Marcus", golden RE-02), its length within two of theirs."""
_NOT_VISITED = ("cancel", "no_show", "no-show", "noshow")
"""``my_bookings`` statuses that are not a visit the caller chose to make again."""

_BARE_NUMBER = re.compile(
    r"(?<![\d:.$-])(?<!the\s)(?<!those\s)(?<!these\s)(?<!other\s)(?<!another\s)(?<!next\s)"
    r"(?<!last\s)(?<!first\s)\b(?P<n>\d{1,2}|"
    + "|".join(w for w in _NUMBER_WORDS if w != "one")
    + r")\b(?!\s+of\b)"
    + _NOT_A_CLOCK,
    re.IGNORECASE,
)
_ONLY_ONE = re.compile(r"^\W*(?:at\s+)?one(?:\s+please|\s+thanks)?\W*$", re.IGNORECASE)
_BARE_MINUTE = re.compile(
    r"(?<![\d:.$-])\b(?P<n>fifteen|thirty|forty[\s-]five|15|30|45)\b" + _NOT_A_CLOCK,
    re.IGNORECASE,
)
_MINUTE_VALUE = {"fifteen": 15, "thirty": 30, "forty five": 45}

_ORDINALS = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3}
_ORDINAL = re.compile(
    r"\b(?P<o>" + "|".join([*_ORDINALS, "last"]) + r")\b"
    r"(?=\s+(?:one|option|choice|slot|please|thanks|thank|works|is\s+fine|sounds)\b|\W*$)",
    re.IGNORECASE,
)


def _staff_tokens(staff: str) -> set[str]:
    """A staff member's name as words that may name them: each word of three letters or more."""
    return {t for t in _plain(staff).split() if len(t) >= 3}


def _names_staff(token: str, names: set[str]) -> bool:
    """Whether one heard word names a staff member whose name has ``names``: the same word, or
    the ASR's near miss of it ("Marco" for "Marcus")."""
    for name in names:
        if token == name:
            return True
        if (
            len(token) >= _NEAR_NAME_PREFIX
            and token[:_NEAR_NAME_PREFIX] == name[:_NEAR_NAME_PREFIX]
            and abs(len(token) - len(name)) <= 2
        ):
            return True
    return False


def _plain(text: str) -> str:
    """Words only: lower case, "&" as "and", apostrophes and punctuation gone, spaces collapsed."""
    folded = text.casefold().replace("&", " and ").replace("'", "").replace("\u2019", "")
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", folded).split())


def _agrees_plainly(words: str) -> bool:
    """Whether ``words`` are a plain yes and nothing else: the gate's own reading of one
    (``graph.is_plain_yes``: "Yes.", "Yep, go for it.", "Book it.") or "That one." / "Great."."""
    # Imported here: the graph imports this module.
    from concierge.brain.graph import is_plain_yes

    return bool(is_plain_yes(words) or _THAT_ONE.match(words))


def _venue_head(name: str) -> str:
    """The word that names a venue when a caller says it: the first word of its name that is not a
    kind of place ("sharp" of "Sharp and Co. Barbers"), else the whole plain name."""
    plain = _plain(name)
    words = [
        t
        for t in plain.split()
        if len(t) >= 3 and t not in _STOP_TOKENS and t not in _GENERIC_VENUE_WORDS
    ]
    return words[0] if words else plain


def _says(text: str, phrase: str) -> bool:
    """Whether ``phrase`` (plain words) is said as whole words in ``text``."""
    return bool(phrase) and f" {phrase} " in f" {_plain(text)} "


def _goes_along(spoken: str) -> bool:
    """Whether the caller's answer goes along with what was just put to them: a yes in it, or a
    pick from it (a time, a day, "the earlier one", "just the cut"), and no leading no."""
    if _agrees_plainly(spoken):
        return True
    if _NEGATION.match(spoken) or _DEMURS.search(spoken):
        return False
    if _GOES_ALONG.search(spoken):
        return True
    return bool(
        spoken_clock_times(spoken)
        or _BARE_NUMBER.search(spoken)
        or _WEEKDAY_WORD.search(spoken)
        or _EARLIER_OR_LATER.match(spoken)
        or _ORDINAL.search(spoken)
        or _JUST_THE.match(spoken)
    )


def _day_part_conflicts(spoken: str, start: datetime) -> bool:
    for match in _SPOKEN_DAY_PART.finditer(spoken):
        part = match.group(1).lower()
        if part == "morning" and start.hour >= 12:
            return True
        if part == "afternoon" and not (12 <= start.hour < 18):
            return True
        if part == "evening" and start.hour < 17:
            return True
    return False


def _plain_go_along(spoken: str, start: datetime, *, said_when: bool) -> bool:
    """Whether ``spoken`` goes along with a single-time usual offer without qualifying,
    asking a question, or naming another time or day ("Yeah the usual, Friday, like I said.",
    CQ-14; never "Yes, but...")."""
    if (
        said_when
        or _BARE_NUMBER.search(spoken)
        or _SAME_TIME.search(spoken)
        or _CAVEAT.search(spoken)
    ):
        return False
    if not (_goes_along(spoken) and _GOES_ALONG.search(spoken)):
        return False
    days = {_WEEKDAYS[m[1].lower()] for m in _WEEKDAY_WORD.finditer(spoken)}
    if days and not days <= {start.weekday()}:
        return False
    return not _day_part_conflicts(spoken, start)


def _services_meant(what: str, services: Iterable[str]) -> set[str]:
    """The services of ``services`` that the caller's ``what`` ("cut", "the haircut") names:
    each of its words is a word of the service, or the end of one ("cut" in "haircut")."""
    said = {t for t in _tokens(what) if len(t) >= 3 and t not in _STOP_TOKENS}
    if not said:
        return set()
    meant = set()
    for service in services:
        words = _tokens(service)
        if all(any(w == t or w.endswith(t) for w in words) for t in said):
            meant.add(service)
    return meant


@dataclass(frozen=True)
class _Slot:
    """One free time a ``get_availability`` result offered."""

    start: datetime
    when: str
    """How the result says it aloud ("nine in the morning"), or empty."""


def _clock(moment: datetime) -> tuple[int, int]:
    return (moment.hour, moment.minute)


class _Evidence:
    """What the caller has picked or said, read from a thread's messages."""

    def __init__(self, messages: Iterable[AnyMessage], usual: Usual | None = None) -> None:
        self.tapped_times: list[datetime] = []
        self.tapped_services: set[str] = set()
        self.tapped_at: dict[str, set[str]] = {}
        """Services picked by tapping Hold on a time card that named one, by the venue handle the
        card named ("" when it named none)."""
        self._business_of_location: dict[str, str] = {}
        """Each location handle a tool result (or a card built from one) paired with its venue."""
        self._businesses: set[str] = set()
        """The venue handles tool results returned or answered for."""
        self._venue_names: set[str] = set()
        """The venue names results returned, plain, so the caller's words naming a venue are not
        read as naming a service."""
        self.venue_name_of: dict[str, str] = {}
        """Each venue handle a result named, to its plain name (:func:`usual_offer_accepted`)."""
        self.spoken_clocks: set[tuple[int, int]] = set()
        self.words: list[str] = []
        self.last_clocks: set[tuple[int, int]] = set()
        """The clock times in the caller's latest words alone (what they just asked for)."""
        self.weekdays: set[int] = set()
        """The days named in the latest words that name any."""
        self.last_days: set[int] = set()
        """The days named in the caller's latest words alone, none when they named no day."""
        self.same_time = False
        self.menu: list[str] = []
        self.menus: dict[str, list[str]] = {}
        """Each menu read, by the business the model asked about ("" when that is not known)."""
        self._search_menus: dict[str, list[str]] = {}
        """Matched services returned by ``search_providers`` per venue handle (FX-23): a 1-service
        venue needs no separate ``get_service_pricing`` read for its sole service to be known."""
        self.menu_call_id = ""
        self.slots: list[_Slot] = []
        self.slots_call_id = ""
        self._availability_scope: tuple[str, str, str] | None = None
        """Business, location and service of the latest single-service availability read."""
        self._previous_time_offer: tuple[tuple[str, str, str], datetime] | None = None
        """The sole concrete time named in the assistant reply before the last caller turn."""
        self.booking_clocks: dict[str, set[tuple[int, int]]] = {}
        self.booking_starts: list[datetime] = []
        """The start of each booking the caller has and has not had yet (not cancelled, not
        completed), as ``my_bookings`` gave it (:meth:`reports_own_booking`)."""
        self.hold_since_caller_spoke = False
        self.humans = 0
        """How many caller turns (words or taps) the thread holds."""
        self.menu_read_at = -1
        self.slots_read_at = -1
        self.menu_tool = "get_service_pricing"
        self.slots_tool = "get_availability"
        """Which result the menu and the slots in play came from: their card is that result's."""
        self.delegated = False
        """The caller left the kind of service to the concierge ("any haircut", "I don't mind")."""
        self.standard: dict[str, set[str]] = {}
        """Per business handle, the services ``find_openings`` picked as the standard (cheapest
        matching) one because the caller delegated (`concierge-ask-first-booking` FR-005)."""
        self.accepted: list[tuple[str, str, datetime]] = []
        """Sole offers (business, service, start) the caller said yes to."""
        self._sole_offer: tuple[str, str, datetime] | None = None
        self.agreed_starts: list[datetime] = []
        """Times the caller took when the concierge's last reply put one to them ("Book it?" and
        "Great."), or took by order ("whichever's earlier")."""
        self.agreed_services: set[tuple[str, str]] = set()
        """(venue handle or "", plain service) the caller took from the reply before their words."""
        self.agreed_replies: list[str] = []
        """A reply naming one service, with no menu to read it against, that the caller said yes
        to: the service it names is read off it when a hold is checked."""
        self.asked_clocks: set[tuple[int, int]] = set()
        """The clock times in the caller's latest words that named any ("around midday")."""
        self._reply: str | None = None
        """The concierge's last reply (its words, no tool call) since the caller last spoke."""
        self._menu_business = ""
        self._last_list = ""
        self._business_of_call: dict[str, str] = {}
        self._service_of_call: dict[str, str] = {}
        """The ``service`` argument of each ``get_availability`` call, by tool_call_id."""
        self.offered_starts: list[datetime] = []
        """Every start time an availability or openings result returned, in any day and venue."""
        self._offered_slots: list[tuple[str, str, datetime, int]] = []
        """(venue handle, service, start, humans-at-read) for each offered slot (FX-23 / FX-16)."""
        self._bare_words: list[str] = []
        """The caller's words that named no clock time as they were said: a bare hour in them is
        read against the times on offer when a hold is checked (:meth:`_bare_hour_picks`)."""
        self._past_calls: set[str] = set()
        self.history: list[tuple[str, str, str]] = []
        """The caller's own bookings a ``my_bookings`` read with ``include_past`` returned, each
        as (venue handle, venue name, service) as the result gave them; cancelled ones left out."""
        self.usual_said_at = -1
        """Which of ``words`` last asked for the caller's usual, or -1."""
        self.usual_asks: list[int] = []
        """Each of ``words`` that asked for the caller's usual, in order."""
        self._same_again_at = -1
        """Which of ``words`` last asked for the same again with no clock time of its own."""
        self._answers: list[tuple[int, str, str]] = []
        """(index in ``words``, the concierge's reply just before, the caller's words) for each
        turn of the caller's own words that answered a reply: read for an accepted offer."""
        self.history_staff: list[tuple[str, str]] = []
        """(staff name, service) of each visit in ``history`` that names its staff member."""
        self.card_usual = usual
        for message in messages:
            if isinstance(message, HumanMessage):
                self.humans += 1
                self._human(_text_of(message))
                self._reply = None
                self.hold_since_caller_spoke = False
            elif isinstance(message, AIMessage):
                if not message.tool_calls and str(message.text).strip():
                    self._reply = str(message.text)
                for call in message.tool_calls:
                    args = call.get("args") or {}
                    business = args.get("business_id")
                    if call.get("id") and isinstance(business, str):
                        self._business_of_call[str(call["id"])] = business
                    if call.get("id") and call.get("name") == "get_availability":
                        service = args.get("service")
                        if isinstance(service, str) and service.strip():
                            self._service_of_call[str(call["id"])] = service.strip()
                    if call.get("name") == "my_bookings" and args.get("include_past"):
                        self._past_calls.add(str(call.get("id")))
            elif isinstance(message, ToolMessage):
                if message.name == "search_providers":
                    self._venues(message)
                elif message.name == "get_service_pricing":
                    self._menu(message)
                elif message.name == "get_availability":
                    self._slots(message)
                elif message.name == "find_openings":
                    self._openings(message)
                elif message.name == "my_bookings":
                    self._bookings(message)
                elif str(message.name).startswith("hold_") or message.name == "confirm_hold":
                    self.hold_since_caller_spoke = True

    def reports_own_booking(self, reply: str) -> bool:
        """Whether ``reply`` names the time of a booking the caller already has, on its day when
        it names a day: "your Monday 3pm with Marcus stays as it is" (golden CR-09) reports their
        booking, and chooses nothing for them."""
        clocks = _times_in_reply(reply)
        days = {_WEEKDAYS[m[1].lower()] for m in _WEEKDAY_WORD.finditer(reply)}
        return any(
            _clock(start) in clocks and (not days or start.weekday() in days)
            for start in self.booking_starts
        )

    def read_recently(self, kind: str) -> bool:
        """True when the ``menu`` or ``slots`` the thread holds were read this turn or the one
        before it: an offer to book is checked against options the caller has just been shown."""
        at = self.menu_read_at if kind == "menu" else self.slots_read_at
        return at >= 0 and at >= self.humans - 1

    def _human(self, text: str) -> None:
        if self._reply is None or text.startswith(TAP_WORDS_PREFIX):
            self._previous_time_offer = None
        if text.startswith(TAP_WORDS_PREFIX):
            tap = parse_action_words(text)
            if tap is None:
                return  # a tap sentence we cannot read names nothing
            name, context = tap
            if name == HOLD_SLOT_ACTION_NAME:
                slot_id = context.get("slotId")
                start = _instant(slot_id.partition("@")[2]) if isinstance(slot_id, str) else None
                if start is not None:
                    self.tapped_times.append(start)
                business = context.get("business_id")
                business = business.strip() if isinstance(business, str) else ""
                self._link(business, context.get("location_id"))
                service = context.get("service")
                if start is not None and isinstance(service, str) and service.strip():
                    # The times were read for this service: the Hold is the pick of both.
                    self.tapped_at.setdefault(business, set()).add(_plain(service))
            elif name == PICK_SERVICE_ACTION_NAME:
                service = context.get("service")
                if isinstance(service, str) and service.strip():
                    self.tapped_services.add(_plain(service))
            return
        spoken = _BRACKETED.sub(" ", text)
        self.words.append(spoken)
        if self._reply is not None:
            self._answers.append((len(self.words) - 1, self._reply, spoken))
        if DELEGATES_SERVICE.search(spoken):
            self.delegated = True
        offer, self._sole_offer = self._sole_offer, None
        if offer is not None and _AGREES.match(spoken):
            # A yes to the one bookable option put to them is their pick of it (FR-007).
            self.accepted.append(offer)
        if _USUAL.search(spoken):
            self.usual_said_at = len(self.words) - 1
            self.usual_asks.append(self.usual_said_at)
        clocks = spoken_clock_times(spoken)
        if not clocks:
            self._bare_words.append(spoken)
        clocks |= self._by_offered_slot(spoken, clocks)
        self.spoken_clocks |= clocks
        self.last_clocks = clocks
        if clocks:
            self.asked_clocks = clocks
        if self._reply is not None:
            self._answer_to_reply(spoken, self._reply, said_when=bool(clocks))
        named_days = {_WEEKDAYS[m[1].lower()] for m in _WEEKDAY_WORD.finditer(spoken)}
        self.last_days = named_days
        if named_days:
            self.weekdays = named_days
        if _SAME_TIME.search(spoken):
            self.same_time = True
        elif _SAME_AGAIN.search(spoken) and not clocks:
            # The last visit's time, but only once the usual is accepted (:meth:`picked_time`).
            self._same_again_at = len(self.words) - 1
        self._by_position(spoken)

    def _slots_named(self, reply: str) -> list[_Slot]:
        """The free times in play that ``reply`` names, by clock or by how the result says it,
        narrowed to the days it names when it names any."""
        clocks = _times_in_reply(reply, offered={_clock(slot.start) for slot in self.slots})
        said = reply.casefold()
        named = [
            slot
            for slot in self.slots
            if _clock(slot.start) in clocks or (slot.when and slot.when.casefold() in said)
        ]
        days = {_WEEKDAYS[m[1].lower()] for m in _WEEKDAY_WORD.finditer(reply)}
        if days:
            named = [slot for slot in named if slot.start.weekday() in days]
        return named

    def _service_pool(self) -> list[str]:
        """The menu in play, or all services returned by search_providers when no menu was read."""
        if self.menu:
            return self.menu
        return list(
            dict.fromkeys(
                service for services in self._search_menus.values() for service in services
            )
        )

    def _services_named(self, reply: str) -> set[str]:
        """The services of the menu in play that ``reply`` names, in full or by a word of theirs
        ("the haircut"); a venue's name names none of them."""
        pool = self._service_pool()
        if not pool:
            return set()
        return named_services(self._without_venue_names(reply), pool)

    def _answer_to_reply(self, spoken: str, reply: str, *, said_when: bool) -> None:
        """Read the caller's words as an answer to the reply just before them (golden run
        2026-12-11): a plain yes to ONE option offered takes it; "just the cut" takes that one
        of the services offered with one time; "whichever's earlier" takes that time of those
        offered. A reply that names two venues offers no one option."""
        previous, self._previous_time_offer = self._previous_time_offer, None
        plain_reply = f" {_plain(reply)} "
        if sum(f" {name} " in plain_reply for name in self._venue_names) >= 2:
            return
        named = self._slots_named(reply)
        starts = list(dict.fromkeys(slot.start for slot in named))
        services = self._services_named(reply)
        scope = self._availability_scope
        if scope and self.slots_read_at == self.humans - 1:
            if len(starts) == 1:
                self._previous_time_offer = (scope, starts[0])
            elif not starts and previous is not None and _CAN_DO_AT_SAME_TIME.search(reply):
                prior_scope, prior_start = previous
                if (
                    scope[:2] == prior_scope[:2]
                    and scope[2] != prior_scope[2]
                    and _names_service_alone(scope[2], reply)
                    and any(_same_instant(slot.start, prior_start) for slot in self.slots)
                ):
                    # An offer for the changed service can refer to one earlier time only when
                    # the new service is confirmed free there, at the same location.
                    starts = [prior_start]
        order = _EARLIER_OR_LATER.match(spoken)
        if order is not None:
            pool = starts if len(starts) >= 2 else [slot.start for slot in self.slots]
            if pool:
                later = (order["a"] or order["b"]).lower() in {"later", "latest"}
                self.agreed_starts.append(max(pool) if later else min(pool))
            return
        just = _JUST_THE.match(spoken)
        if just is not None:
            pool_services = services or set(self._service_pool())
            taken = _services_meant(just["what"], pool_services)
            if len(taken) > 1:
                # "Just the cut or both?" can echo the haircut already described without
                # offering every menu item with "cut" in its name.
                label = just["what"]
                description = re.sub(
                    rf"\b(?:just|only)\s+the\s+{re.escape(label)}\s*,?\s+or\s+(?:both|add)\b",
                    " ",
                    reply,
                    flags=re.IGNORECASE,
                )
                described = taken & self._services_named(description)
                if len(described) == 1 and not any(
                    _plain(service) == _plain(label) for service in taken - described
                ):
                    taken = described
            if len(taken) == 1:
                self.agreed_services.add((self._menu_business, _plain(next(iter(taken)))))
                if len(starts) == 1 and not said_when and not _WEEKDAY_WORD.search(spoken):
                    self.agreed_starts.append(starts[0])
            return
        agrees = _agrees_plainly(spoken) or (
            len(starts) == 1
            and self._is_usual_offer(reply)
            and _plain_go_along(spoken, starts[0], said_when=said_when)
        )
        if not agrees:
            return
        if len(starts) == 1:
            self.agreed_starts.append(starts[0])
        if len(starts) <= 1:
            if len(services) == 1:
                self.agreed_services.add((self._menu_business, _plain(next(iter(services)))))
            elif not services and not self.menu and not _OR.search(plain_reply):
                self.agreed_replies.append(reply)

    def _is_usual_offer(self, reply: str) -> bool:
        """Whether ``reply`` puts the caller's one usual back to them with no choice between
        options."""
        found = self.usual()
        if found is None or _OR.search(_plain(reply)):
            return False
        service, _, venues = found
        if any(ask < len(self.words) - 1 for ask in self.usual_asks):
            return self._one_option(reply, service)
        return self._offers_by_name(reply, service, venues)

    def _by_offered_slot(self, spoken: str, clocks: set[tuple[int, int]]) -> set[tuple[int, int]]:
        """A bare "ten", "10", "thirty" read against the times just offered: it names a time only
        when exactly one offered time fits, and only when nothing else in the words is a clock."""
        if clocks or not self.slots:
            return set()
        offered = {_clock(slot.start) for slot in self.slots}
        found: set[tuple[int, int]] = set()
        numbers = {m["n"] for m in _BARE_NUMBER.finditer(spoken)}
        if _ONLY_ONE.match(spoken):
            numbers.add("one")
        hours = {_hour(n) for n in numbers if n.isdigit() or n.lower() in _NUMBER_WORDS}
        for hour in sorted(h for h in hours if h is not None and 1 <= h <= 24):
            fits = {c for c in offered if c[0] == hour or (hour <= 12 and c[0] % 12 == hour % 12)}
            if len(fits) == 1:
                found |= fits
        if not hours:
            for match in _BARE_MINUTE.finditer(spoken):
                minute = (
                    int(match["n"])
                    if match["n"].isdigit()
                    else _MINUTE_VALUE[re.sub(r"[\s-]+", " ", match["n"].lower())]
                )
                fits = {c for c in offered if c[1] == minute}
                if len(fits) == 1:
                    found |= fits
        return found

    def _by_position(self, spoken: str) -> None:
        """ "The first one", "the last one": a place in the list the caller was last shown."""
        match = _ORDINAL.search(spoken)
        if match is None:
            return
        word = match["o"].lower()
        if self._last_list == "menu" and self.menu:
            shown = self.menu[:_CHOICES_SHOWN]
            picks = [self.menu[-1], shown[-1]] if word == "last" else shown[_ORDINALS[word] :][:1]
            self.tapped_services |= {_plain(name) for name in picks}
        elif self._last_list == "slots" and self.slots:
            shown_slots = self.slots[:_CHOICES_SHOWN]
            chosen = (
                [self.slots[-1], shown_slots[-1]]
                if word == "last"
                else self.slots[_ORDINALS[word] :][:1]
            )
            self.spoken_clocks |= {_clock(slot.start) for slot in chosen}
            self.last_clocks |= {_clock(slot.start) for slot in chosen}

    def _link(self, business: object, location: object) -> None:
        """Pair a location handle with the venue it belongs to, as a result returned them."""
        if isinstance(business, str) and business.strip():
            self._businesses.add(business.strip())
            if isinstance(location, str) and location.strip():
                self._business_of_location.setdefault(location.strip(), business.strip())

    def _name(self, business: object, name: object) -> None:
        if isinstance(business, str) and business.strip() and isinstance(name, str):
            if plain := _plain(name):
                self.venue_name_of.setdefault(business.strip(), plain)

    def _venues(self, message: ToolMessage) -> None:
        """A search's venues: each row's venue handle, its location's, and any matched services."""
        try:
            body = json.loads(message.content) if isinstance(message.content, str) else None
        except ValueError:
            return
        for row in providers_of(body):
            business = row.get("business_id")
            self._link(business, row.get("location_id"))
            self._venue_names.add(_plain(str(row["name"])))
            self._name(business, row["name"])
            if isinstance(business, str) and business.strip():
                key = business.strip()
                services = row.get("matching_services")
                if isinstance(services, list):
                    bucket = self._search_menus.setdefault(key, [])
                    for item in services:
                        if isinstance(item, str) and item.strip():
                            name = item.strip()
                            if all(_plain(existing) != _plain(name) for existing in bucket):
                                bucket.append(name)

    def _menu(self, message: ToolMessage) -> None:
        try:
            rows = json.loads(message.content) if isinstance(message.content, str) else None
        except ValueError:
            return
        if not isinstance(rows, list):
            return
        names = [
            r["service"].strip()
            for r in rows
            if isinstance(r, dict) and isinstance(r.get("service"), str) and r["service"].strip()
        ]
        if names:
            self.menu = names  # the latest menu read is the one in play
            business = self._business_of_call.get(message.tool_call_id, "")
            self.menus[business] = names
            self._menu_business = business
            self._link(business, None)
            self.menu_call_id = message.tool_call_id
            self.menu_read_at = self.humans
            self.menu_tool = "get_service_pricing"
            self._last_list = "menu"

    def _clear_slots(self) -> None:
        """Clear the slots in play when an empty availability read supersedes them (FX-24, BK-17).
        ``offered_starts`` is kept so any slot already offered earlier remains pickable."""
        self.slots = []
        self.slots_call_id = ""
        self._availability_scope = None
        self.slots_read_at = -1
        if self._last_list == "slots":
            self._last_list = ""

    def _slots(self, message: ToolMessage) -> None:
        if message.content == []:
            # LangChain stores a tool's empty list return directly on ``content`` (FX-24, BK-17).
            self._clear_slots()
            return
        try:
            body = json.loads(message.content) if isinstance(message.content, str) else None
        except ValueError:
            return
        if body == []:
            self._clear_slots()
            return
        if not isinstance(body, dict):
            return
        business = self._business_of_call.get(message.tool_call_id)
        service = self._service_of_call.get(message.tool_call_id, "")
        if not service and isinstance(body.get("service"), str):
            service = body["service"].strip()
        self._link(business, body.get("location_id"))
        found: dict[datetime, _Slot] = {}
        for day in body.get("days") or []:
            for slot in (day.get("slots") or []) if isinstance(day, dict) else []:
                start = _instant(slot.get("start_at")) if isinstance(slot, dict) else None
                if isinstance(slot, dict):
                    self._link(business, slot.get("location_id"))
                if start is not None:
                    when = slot.get("when")
                    found.setdefault(start, _Slot(start, when if isinstance(when, str) else ""))
        self.offered_starts.extend(found)
        for start in found:
            self._offered_slots.append((business or "", service, start, self.humans))
        if found:
            self.slots = list(found.values())  # the latest availability read is the one in play
            self.slots_call_id = message.tool_call_id
            self.slots_read_at = self.humans
            self.slots_tool = "get_availability"
            location = str(body.get("location_id") or "")
            self._availability_scope = (
                (business, location, service) if business and location and service else None
            )
            self._last_list = "slots"
        else:
            self._clear_slots()

    def _openings(self, message: ToolMessage) -> None:
        """A ``find_openings`` result (`concierge-ask-first-booking`): its free services are the
        menu in play for each venue, its free times the slots, and a delegated pick's standard
        service is recorded as the caller's."""
        try:
            body = json.loads(message.content) if isinstance(message.content, str) else None
        except ValueError:
            return
        if not isinstance(body, dict):
            return
        found: dict[datetime, _Slot] = {}
        names: list[str] = []
        sole: tuple[str, str, datetime] | None = None
        for venue in body.get("openings") or []:
            if not isinstance(venue, dict):
                continue
            business = str(venue.get("business_id") or "")
            self._link(business, venue.get("location_id"))
            if isinstance(venue.get("name"), str) and _plain(venue["name"]):
                self._venue_names.add(_plain(venue["name"]))
                self._name(business, venue["name"])
            services = [e for e in venue.get("services") or [] if isinstance(e, dict)]
            menu = [
                str(e["service"]).strip() for e in services if isinstance(e.get("service"), str)
            ]
            if menu:
                self.menus[business] = menu
                names = menu
            for entry in services:
                service = str(entry.get("service") or "").strip()
                if entry.get("standard_for_caller") is True and service:
                    self.standard.setdefault(business, set()).add(_plain(service))
                for slot in entry.get("slots") or []:
                    start = _instant(slot.get("start_at")) if isinstance(slot, dict) else None
                    if start is None:
                        continue
                    when = slot.get("when")
                    found.setdefault(start, _Slot(start, when if isinstance(when, str) else ""))
                    self._offered_slots.append((business, service, start, self.humans))
                    sole = (business, service, start)
        self.offered_starts.extend(found)
        self._sole_offer = sole if body.get("offer") == "one_time" else None
        if names:
            self.menu = names
            self._menu_business = ""
            self.menu_call_id = message.tool_call_id
            self.menu_read_at = self.humans
            self.menu_tool = "find_openings"
        if found:
            self.slots = list(found.values())
            self.slots_call_id = message.tool_call_id
            self.slots_read_at = self.humans
            self.slots_tool = "find_openings"
            self._availability_scope = None
            self._last_list = "slots"

    def _bookings(self, message: ToolMessage) -> None:
        """The wall-clock time of each booking the caller has, for "the same time"."""
        try:
            rows = json.loads(message.content) if isinstance(message.content, str) else None
        except ValueError:
            return
        past = message.tool_call_id in self._past_calls
        if isinstance(rows, dict):
            # History withheld for want of consent (ME-02): the upcoming rows only, never visits.
            rows, past = rows.get("bookings"), False
        for row in rows if isinstance(rows, list) else []:
            if isinstance(row, dict):
                self._name(row.get("business_id"), row.get("business_name"))
                service, status = row.get("service"), str(row.get("status") or "").casefold()
                if past and isinstance(service, str) and service.strip():
                    if not any(word in status for word in _NOT_VISITED):
                        self.history.append(
                            (
                                str(row.get("business_id") or ""),
                                str(row.get("business_name") or ""),
                                service.strip(),
                            )
                        )
                        staff = row.get("staff_name")
                        if isinstance(staff, str) and staff.strip():
                            self.history_staff.append((staff.strip(), service.strip()))
            start = _instant(row.get("start_at")) if isinstance(row, dict) else None
            if start is not None:
                status = str(row.get("status") or "").casefold()
                if not any(word in status for word in (*_NOT_VISITED, "complet")):
                    self.booking_starts.append(start)
                ref = row.get("ref")
                self.booking_clocks.setdefault(ref if isinstance(ref, str) else "", set()).add(
                    _clock(start)
                )

    def _day_fits(self, start: datetime) -> bool:
        """Whether the day of ``start`` is the caller's. A day named in the latest words wins. With
        none named there, the caller is answering what was offered, so the day is one the latest
        availability read showed (a "10 then" to "Wednesday I have nine, ten or two" is Wednesday's
        ten even though they first asked about Tuesday). With no read, the day they last named."""
        if self.last_days:
            return start.weekday() in self.last_days
        if self.slots:
            return start.date() in {slot.start.date() for slot in self.slots}
        return not self.weekdays or start.weekday() in self.weekdays

    def picked_time(
        self, start: datetime, *, booking_ref: str | None = None, check_day: bool = False
    ) -> bool:
        if any(_same_instant(start, tapped) for tapped in self.tapped_times):
            return True
        if any(_same_instant(start, accepted) for _, _, accepted in self.accepted):
            return True
        if any(_same_instant(start, agreed) for agreed in self.agreed_starts):
            return True
        if check_day and not self._day_fits(start):
            return False  # the hour fits but the day is not one the caller named or was offered
        if _clock(start) in self.spoken_clocks:
            return True
        if self._bare_hour_picks(start):
            return True
        if self._weekday_alone_picks(start):
            return True
        if self.same_time or self._same_again_accepted():
            theirs = self.booking_clocks.get(booking_ref or "")
            known = theirs if theirs is not None else set().union(*self.booking_clocks.values())
            return _clock(start) in known
        return False

    def _same_again_accepted(self) -> bool:
        """Whether the caller asked for the same again and has since accepted their usual put back
        to them: only then is "same again" the last visit's time too (CQ-10, G-D32)."""
        if self._same_again_at < 0:
            return False
        found = self.usual()
        return found is not None and self._accepted_at(found[0], found[2]) > self._same_again_at

    def same_again_offer(self, start: datetime) -> bool:
        """Whether ``start`` is at the time of a visit of theirs and they asked for the same again:
        putting that time back to them is confirming the usual, never choosing for them."""
        if self._same_again_at < 0 or not self.booking_clocks:
            return False
        return _clock(start) in set().union(*self.booking_clocks.values())

    def _weekday_alone(self) -> int | None:
        """The weekday (0..6) when the caller's latest words name only a weekday ("Thursday.",
        "On Thursday.", "Thursday please."), else ``None``."""
        if not self.words or len(self.last_days) != 1 or self.last_clocks:
            return None
        latest = self.words[-1]
        rest = [
            w
            for w in re.findall(r"[a-z']+", _WEEKDAY_WORD.sub(" ", latest).casefold())
            if w not in _WEEKDAY_ALONE_FILLER
        ]
        return next(iter(self.last_days)) if not rest else None

    def _weekday_alone_picks(self, start: datetime) -> bool:
        """Whether the caller's latest words name only a weekday ("Thursday.") and ``start`` is
        the one time offered on that weekday: their pick of it (golden round 5, FX-16, LT-02). Two
        times offered that day, or a time not offered, is no pick."""
        day = self._weekday_alone()
        if day is None:
            return False
        that_day: list[datetime] = []
        for offered in self.offered_starts:
            if offered.astimezone(start.tzinfo).weekday() != day:
                continue
            if not any(_same_instant(offered, seen) for seen in that_day):
                that_day.append(offered)
        return len(that_day) == 1 and _same_instant(start, that_day[0])

    def _weekday_alone_service(
        self, service: str, wanted: str, business_id: str | None, menu: list[str]
    ) -> bool:
        """Whether a weekday-only pick ("Thursday.") accepts the single service offered on that
        weekday (golden round 6, FX-23, completing FX-16 / LT-02)."""
        day = self._weekday_alone()
        if day is None:
            return False
        prior = [entry for entry in self._offered_slots if entry[3] < self.humans]
        that_day: list[datetime] = []
        for _, _, offered, _ in prior:
            if offered.weekday() != day:
                continue
            if not any(_same_instant(offered, seen) for seen in that_day):
                that_day.append(offered)
        if len(that_day) != 1:
            return False
        on_day = [(biz, svc) for biz, svc, st, _ in prior if _same_instant(st, that_day[0])]
        venues = {self._venue_key(biz) for biz, _ in on_day if biz}
        if len(venues) > 1 or (business_id is not None and venues and venues != {business_id}):
            return False
        services = {_plain(svc) for _, svc in on_day if svc}
        if services != {wanted}:
            return False
        known_menu = menu or (self._search_menus.get(business_id) if business_id else None) or []
        if len(known_menu) >= 2:
            if not self._answers or self._answers[-1][0] != len(self.words) - 1:
                return False
            reply = self._answers[-1][1]
            return self._one_option(reply, wanted) and (
                _says(reply, wanted) or _names_service_alone(service, reply)
            )
        return True

    def _bare_hour_picks(self, start: datetime) -> bool:
        """Whether a bare hour the caller said ("4 then.", "Tuesday 11.") names ``start``: it is a
        time a result offered, and of the times offered on its day it is the one that hour fits.
        Read when the hold is checked, so an hour said before the model read the times counts
        once a read offers them (golden run 2026-12-11, BK-13, CQ-08)."""
        if not self._bare_words or not any(
            _same_instant(start, offered) for offered in self.offered_starts
        ):
            return False
        day = {
            _clock(offered)
            for offered in self.offered_starts
            if offered.astimezone(start.tzinfo).date() == start.date()
        }
        return any(
            _clock(start) in spoken_clock_times(words, offered=day) for words in self._bare_words
        )

    def usual(self) -> tuple[str, set[str], set[str]] | None:
        """The caller's one usual service, and the venue handles and plain venue names they had
        it at: the memory card's when one was given, else the history this conversation read, and
        only when that history shows ONE service. ``None`` when nothing says which."""
        if self.card_usual is not None:
            service = _plain(self.card_usual.service)
            return (service, set(), {_plain(self.card_usual.venue)}) if service else None
        services = {_plain(service) for _, _, service in self.history}
        if len(services) != 1:
            return None
        (service,) = services
        return (
            service,
            {business for business, _, _ in self.history if business},
            {_plain(name) for _, name, _ in self.history if _plain(name)},
        )

    def _all_menus(self) -> list[str]:
        return list(dict.fromkeys([*self.menu, *(s for m in self.menus.values() for s in m)]))

    def _one_option(self, reply: str, service: str) -> bool:
        """Whether ``reply`` names no service of a menu read other than ``service``: a choice of
        services ("Men's Haircut, Skin Fade or Beard Trim?") is not an offer of one."""
        return not any(_plain(s) != service for s in _named_in(reply, self._all_menus()))

    def _offers_by_name(self, reply: str, service: str, venues: set[str]) -> bool:
        """Whether ``reply`` offers this one service by name, at the venue(s) named, and nothing
        else: no other service or venue and no "or" (D13's offer of the usual)."""
        if not _says(reply, service) or _OR.search(_plain(reply)):
            return False
        if venues and not any(_says(reply, venue) for venue in venues):
            return False
        if any(_says(reply, name) for name in self._venue_names - venues):
            return False
        return self._one_option(reply, service)

    def _accepted_at(
        self, service: str, venues: set[str], *, after: int = -1, only: bool = True
    ) -> int:
        """The latest of ``words`` (after index ``after``) that accepted what the concierge put to
        the caller, or -1.

        Once they have asked for their usual, any reply they answered by going along with it (a
        yes, or a pick from it: "4 then.", golden BK-13; "I'll skip standup, book it anyway.",
        CL-05) is the usual confirmed: the hold is no longer on the first mention, and what the
        one question names is the prompt's to say (``discovery.confirm-the-usual-first``). With
        ``only``, a reply that put a choice of services counts for none of them. With no usual
        asked for, only a plain yes to the service offered by name at its venue counts (D13)."""
        for index, reply, spoken in reversed(self._answers):
            if index <= after:
                break
            if any(ask < index for ask in self.usual_asks):
                if (not only or self._one_option(reply, service)) and _goes_along(spoken):
                    return index
            elif self._offers_by_name(reply, service, venues) and _agrees_plainly(spoken):
                return index
        return -1

    def _venue_said(self, names: Iterable[str]) -> bool:
        """Whether the caller's own words name any of these venues ("Sharp & Co")."""
        heads = {_venue_head(name) for name in names if name}
        return any(_says(words, head) for words in self.words for head in heads)

    def is_usual(self, service: str) -> bool:
        """Whether ``service`` is the caller's one usual (the card's, or their history's)."""
        found = self.usual()
        return found is not None and found[0] == _plain(service)

    def usual_first_unconfirmed(
        self,
        service: str | None,
        business_id: str | None,
        location_id: str | None = None,
        start: datetime | None = None,
        staff: str | None = None,
    ) -> bool:
        """Whether a create hold would be made from history alone on the caller's first mention
        of their usual (owner decision 2026-12-12, G-D32): they asked for it ("the usual", "same
        again"), named no venue and not the hold's staff member, tapped neither its service nor
        its time on a card, and have not since gone along with a reply of the concierge's. Needs
        no history read: it reads only the caller's words and taps and the replies they answered.

        A staff member the caller named is their own request, as a venue is (G-D32 leaves RE-02
        and CQ-07 as they are; golden ME-06 "Same cut but with Jade this time." was held back)."""
        if not self.usual_asks:
            return False
        if self.staff_said(staff):
            return False
        key = self._venue_key(business_id, location_id)
        wanted = _plain(service) if isinstance(service, str) else ""
        if wanted and (
            wanted in self.tapped_services
            or self._tapped_with_time(wanted, key, self._menu_in_play(key))
        ):
            return False  # picked on a card the caller was shown, not from history alone
        if start is not None and any(_same_instant(start, t) for t in self.tapped_times):
            return False
        venue = self.venue_name_of.get(key) if key else None
        found = self.usual()
        venues = ({venue} if venue else set()) | (found[2] if found is not None else set())
        if self._venue_said(venues):
            return False  # "the usual at Sharp and Co": the venue is theirs, not history's
        return self._accepted_at(wanted, venues, after=self.usual_asks[0], only=False) < 0

    def join_is_theirs(
        self, service: str | None, business_id: str | None, location_id: str | None = None
    ) -> bool:
        """Whether a waitlist join's venue or service is the caller's (G-D32): named by them,
        picked, or accepted from a reply that put it to them. A join from history alone ("Waitlist
        me for Saturday", golden WL-04; "back on the Saturday list", WL-07) is not."""
        if (
            isinstance(service, str)
            and service.strip()
            and self.picked_service(service, business_id, location_id)
        ):
            return True
        key = self._venue_key(business_id, location_id)
        venue = self.venue_name_of.get(key) if key else None
        if venue and self._venue_said({venue}):
            return True
        wanted = _plain(service) if isinstance(service, str) else ""
        head = _venue_head(venue) if venue else ""
        others = {_venue_head(name) for name in self._venue_names} - {head}
        for _, reply, spoken in self._answers:
            if any(_says(reply, other) for other in others):
                continue  # a reply naming another venue put no one venue to them
            if any(_plain(s) != wanted for s in _named_in(reply, self._all_menus())):
                continue  # nor did one naming another service
            if (_says(reply, wanted) or _says(reply, head)) and _goes_along(spoken):
                return True
        return False

    def staff_said(self, staff: str | None) -> bool:
        """Whether the caller's own words name this staff member ("with Jade", the ASR's "Marco"
        for "Marcus")."""
        names = _staff_tokens(staff) if staff else set()
        if not names:
            return False
        return any(
            _names_staff(token, names)
            for words in self.words
            for token in self._without_venue_names(words).split()
        )

    def _usual_picked(self, wanted: str, business_id: str | None, staff: str | None = None) -> bool:
        """Whether ``wanted`` is the caller's usual, at a venue they had it at, and theirs: they
        went along with a reply that put that usual to them (G-D32, D13), or asked for it naming
        the venue ("the usual at Sharp and Co") or the hold's staff member ("my usual with
        Marcus", "same cut but with Jade"); with no service named in full since. "The usual" said
        alone, with no venue or staff member, is never the pick: it is confirmed first."""
        found = self.usual()
        if found is None or found[0] != wanted:
            return False
        service, businesses, venues = found
        if business_id is not None and business_id not in businesses:
            if self.venue_name_of.get(business_id) not in venues:
                return False
        if self.usual_said_at >= 0 and (self._venue_said(venues) or self.staff_said(staff)):
            since = self.usual_said_at
        else:
            since = self._accepted_at(service, venues)
            if since < 0:
                return False
        menu = self._menu_in_play(business_id)
        for words in self.words[since:]:
            said = _tokens(self._without_venue_names(words))
            for other in menu:
                named = _significant(other)
                if _plain(other) != service and named and named <= said:
                    return False  # "the usual ... actually make it a skin fade"
        return True

    def _usual_with_staff(self, wanted: str, staff: str | None, business_id: str | None) -> bool:
        """Whether ``wanted`` is picked by the caller naming the staff member, a day and a time
        and no service ("Book with Marco Monday 3.", golden RE-02), when that staff member's usual
        with them is ``wanted`` and nothing else: the memory card's usual with them, else every
        visit with them in the history this conversation read. Never a time, never a venue the
        usual is not at, and never a name that is merely like theirs.

        Kept beside the usual-first rule (G-D32) because the caller made a request of their own
        here: a person, a day and a time, and no "usual". The golden set leaves RE-02 and CQ-07
        as they are (borderline, not "book my usual"). Words that ask for the usual or the same
        again ("my usual with Marcus Monday 3") are never read here: with the hold's staff member
        named they are the caller's usual picked (``_usual_picked``), and without one the usual
        is confirmed first."""
        if not staff or not self.words:
            return False
        if _USUAL.search(self.words[-1]):
            return False
        names = _staff_tokens(staff)
        if not names:
            return False
        if self.card_usual is not None:
            card = self.card_usual
            if not card.staff or _plain(card.staff) != _plain(staff):
                return False
            if _plain(card.service) != wanted:
                return False
            if business_id is not None and self.venue_name_of.get(business_id) not in (
                None,
                _plain(card.venue),
            ):
                return False
        else:
            theirs = {
                _plain(service)
                for name, service in self.history_staff
                if _plain(name) == _plain(staff)
            }
            if theirs != {wanted}:
                return False
        words = self.words[-1]
        heard = self._without_venue_names(words).split()
        if not any(_names_staff(token, names) for token in heard):
            return False
        if not _WEEKDAY_WORD.search(words):
            return False
        if not (spoken_clock_times(words) or _BARE_NUMBER.search(words)):
            return False
        menu = self._menu_in_play(business_id) or [wanted]
        return not named_services(self._without_venue_names(words), menu)

    def _venue_key(self, business_id: str | None, location_id: str | None = None) -> str | None:
        """The venue handle a hold is for, as the thread's results know it.

        A hold whose ``business_id`` is a venue a result returned is for that venue. One whose
        ``business_id`` is not (the model sent the location's handle as the venue, or a value no
        result gave) is for the venue a result paired with that location: a location belongs to
        one venue, so this never reads one venue's menu or taps for another's. With no such
        pairing it stays as sent, and matches nothing it should not."""
        if business_id is None:
            return None
        if business_id in self._businesses or business_id in self.menus:
            return business_id
        linked = self._business_of_location.get(business_id)
        if linked is None and location_id:
            linked = self._business_of_location.get(location_id)
        return linked or business_id

    def _menu_in_play(self, business_id: str | None) -> list[str]:
        if business_id is None:
            return self.menu
        if menu := self.menus.get(business_id):
            return menu
        search = self._search_menus.get(business_id)
        if search and len(search) == 1:
            return search
        return self.menus.get("") or []

    def _tapped_with_time(self, wanted: str, business: str | None, menu: list[str]) -> bool:
        """Whether a Hold tap on a time card read for a service picked ``wanted`` at this venue:
        the same name, or a name that names only that service of the venue's menu."""
        entry = next((name for name in menu if _plain(name) == wanted), None)
        for venue, names in self.tapped_at.items():
            if business is not None and venue and self._venue_key(venue) != business:
                continue  # a tap on another venue's times picks nothing here
            for name in names:
                if name == wanted or (entry is not None and named_services(name, menu) == {entry}):
                    return True
        return False

    def picked_service(
        self,
        service: str,
        business_id: str | None = None,
        location_id: str | None = None,
        staff_name: str | None = None,
    ) -> bool:
        wanted = _plain(service)
        business_id = self._venue_key(business_id, location_id)
        if wanted in self.tapped_services:
            return True
        menu = self._menu_in_play(business_id)
        if self._tapped_with_time(wanted, business_id, menu):
            return True
        if any(
            _plain(offered) == wanted and (business_id is None or business_id == business)
            for business, offered, _ in self.accepted
        ):
            return True
        if any(
            name == wanted
            and (business_id is None or not venue or self._venue_key(venue) == business_id)
            for venue, name in self.agreed_services
        ):
            return True  # a yes to the one service just offered (golden run 2026-12-11)
        if not menu and any(_names_service_alone(service, reply) for reply in self.agreed_replies):
            return True
        if self.delegated and any(
            wanted in services
            for business, services in self.standard.items()
            if business_id is None or business_id == business
        ):
            # "Any haircut": the caller left the kind to the concierge, and this is the standard
            # one the booking search picked for them (`concierge-ask-first-booking` FR-006).
            return True
        if len(menu) == 1 and _plain(menu[0]) == wanted:
            return True  # a menu of one: nothing to choose between
        if self._weekday_alone_service(service, wanted, business_id, menu):
            return True
        if self._usual_picked(wanted, business_id, staff_name):
            # "The usual", and this conversation read their history: one service, this venue.
            return True
        if self._usual_with_staff(wanted, staff_name, business_id):
            # "Marcus, Monday at 3": the one service they have with Marcus (golden RE-02).
            return True
        spoken = " ".join(self._without_venue_names(words) for words in self.words)
        if not menu:
            # No menu of this venue to read against: the caller's choice is the whole name, or the
            # name's head said alone ("haircut" for "Men's Haircut"). Never a name with more after
            # the words said, or a bundle: "haircut" is not "Haircut & Beard Trim".
            return _names_service_alone(service, spoken)
        entry = next((name for name in menu if _plain(name) == wanted), None)
        if entry is None:
            if business_id is not None and business_id not in self.menus and "" not in self.menus:
                # Only a search_providers matching_services hint was seen, not a full menu read.
                return _names_service_alone(service, spoken)
            return False  # not a service of the venue the hold is for
        candidates = named_services(spoken, menu)
        if entry not in candidates:
            return False
        if _significant(entry) <= _tokens(spoken):
            return True  # said in full: "haircut and beard trim"
        return len(candidates) == 1  # a word that fits several is not yet a choice

    def _without_venue_names(self, words: str) -> str:
        """``words`` with every venue name a result returned taken out: a venue's name names
        none of its services ("Happy pets in Liverpool" is not "Pet Grooming", dev chat
        66016a6d). Only the whole name goes; a service said on its own is kept."""
        plain = f" {_plain(words)} "
        for name in self._venue_names:
            plain = plain.replace(f" {name} ", " ")
        return plain.strip()


def _hold_args(
    args: Mapping[str, Any],
) -> tuple[str | None, str | None, str | None, str | None]:
    """A hold's service, venue handle, location handle and staff member, each a string or None."""

    def text(value: object) -> str | None:
        return value if isinstance(value, str) else None

    return (
        text(args.get("service")),
        text(args.get("business_id")),
        text(args.get("location_id")),
        text(args.get("staff_name") or args.get("staff")),
    )


def usual_first_unconfirmed(
    call: Mapping[str, Any], messages: Iterable[AnyMessage], usual: Usual | None = None
) -> bool:
    """Whether a hold or waitlist join would be made from history alone on the caller's first
    mention of their usual (owner decision 2026-12-12, "book my usual", G-D32).

    The one caller-pick rule kept with ``model_decides`` on: it is the owner's rule, not a reading
    of which option the caller meant. A create is held back when the caller asked for their usual
    ("the usual", "same again") naming no venue and has not yet gone along with a reply that put
    it to them; a join, when its venue or service is neither named by the caller nor accepted
    from an offer. ``usual`` is the memory card's, when the card was on for the turn."""
    name = str(call.get("name"))
    if name not in ("hold_create_booking", "hold_join_waitlist"):
        return False
    service, business, location, staff = _hold_args(call.get("args") or {})
    evidence = _Evidence(messages, usual)
    if name == "hold_join_waitlist":
        return not evidence.join_is_theirs(service, business, location)
    start = _instant((call.get("args") or {}).get("start_at"))
    return evidence.usual_first_unconfirmed(service, business, location, start, staff)


def unpicked_fields(
    call: Mapping[str, Any], messages: Iterable[AnyMessage], usual: Usual | None = None
) -> list[str]:
    """Which of a hold proposal's choices the caller did not make: a subset of ``["service",
    "time"]``, empty when the proposal is the caller's (or is not one that chooses).

    ``usual`` is the memory card's usual when the card was on for the turn; without it the
    caller's usual is read from a ``my_bookings`` history read in the thread, if any."""
    name = str(call.get("name"))
    fields = PICK_FIELDS.get(name)
    if not fields:
        return []
    args = call.get("args") or {}
    evidence = _Evidence(messages, usual)
    service, business, location, staff = _hold_args(args)
    if name == "hold_join_waitlist":
        # Its window is the caller's; its venue or service must be theirs too (G-D32).
        return [] if evidence.join_is_theirs(service, business, location) else ["service"]
    missing: list[str] = []
    if "service" in fields and isinstance(service, str) and service.strip():
        if evidence.usual_first_unconfirmed(
            service, business, location, _instant(args.get("start_at")), staff
        ) or not evidence.picked_service(service, business, location, staff):
            missing.append("service")
    time_field = "start_at" if "start_at" in fields else "new_start_at"
    start = _instant(args.get(time_field))
    ref = args.get("booking_ref")
    # An unreadable time is the tool's to refuse, in its own words: nothing to compare here.
    if start is not None and not evidence.picked_time(
        start, booking_ref=ref if isinstance(ref, str) else None, check_day=True
    ):
        missing.append("time")
    return missing


_OR = re.compile(r"\bor\b")


def usual_offer_accepted(
    call: Mapping[str, Any],
    messages: Iterable[AnyMessage],
    usual: Usual,
    agrees: Callable[[str], bool],
) -> bool:
    """Whether a ``hold_create_booking``'s service is the caller's because they said a plain yes
    to the concierge offering their usual from the memory card (`concierge-agent-parity` D13).

    All of these, or ``False`` (the guard then reads the thread as it always has):

    - the hold's service is the card's usual service, at a venue a result in the thread names by
      the card's venue name;
    - the concierge's reply just before the caller's latest turn named that service and that venue,
      and named no other venue or service of the menu in play and no "or" (a choice is not an
      offer of the usual);
    - the caller's latest turn is their own words (never a tap or a bracketed note) and ``agrees``
      reads it as a plain yes, which names nothing else.

    It picks the service only. A time is never picked here, and the readback and the explicit yes
    in ``confirm`` stay the consent (ADR-0008). The caller of this checks that the card was on for
    the turn; ``usual`` is what it named."""
    if call.get("name") != "hold_create_booking":
        return False
    args = call.get("args") or {}
    service, business, location = (
        args.get("service"),
        args.get("business_id"),
        args.get("location_id"),
    )
    wanted, venue = _plain(usual.service), _plain(usual.venue)
    if not wanted or not venue or not isinstance(service, str) or _plain(service) != wanted:
        return False
    thread = list(messages)
    latest = next(
        (i for i in range(len(thread) - 1, -1, -1) if isinstance(thread[i], HumanMessage)), None
    )
    human = thread[latest] if latest is not None else None
    if latest is None or not isinstance(human, HumanMessage):
        return False
    text = _text_of(human)
    if text.startswith(TAP_WORDS_PREFIX):
        return False
    words = _BRACKETED.sub(" ", text).strip()
    if not words or not agrees(words):
        return False
    reply = next((m for m in reversed(thread[:latest]) if isinstance(m, AIMessage)), None)
    if reply is None or reply.tool_calls or reply.additional_kwargs.get(OPTIONS_INSTEAD_MARK):
        return False
    said = f" {_plain(str(reply.text))} "
    if f" {wanted} " not in said or f" {venue} " not in said or _OR.search(said):
        return False
    evidence = _Evidence(thread)
    if any(f" {name} " in said for name in evidence._venue_names - {venue}):
        return False
    key = evidence._venue_key(
        business if isinstance(business, str) else None,
        location if isinstance(location, str) else None,
    )
    if key is None or evidence.venue_name_of.get(key) != venue:
        return False
    menu = evidence._menu_in_play(key)
    return not any(f" {_plain(name)} " in said for name in menu if _plain(name) != wanted)


def history_usual(messages: Iterable[AnyMessage]) -> Usual | None:
    """The caller's usual as the history this conversation read shows it (``my_bookings`` with
    ``include_past``), for :func:`usual_offer_accepted` without the memory card: ``None`` unless
    every visit read is one service at one venue."""
    evidence = _Evidence(messages)
    if evidence.usual() is None:
        return None
    venues = {name.strip() for _, name, _ in evidence.history if name.strip()}
    if len(venues) != 1:
        return None
    from concierge.brain.caller_memory import Usual

    return Usual(
        service=evidence.history[0][2],
        venue=next(iter(venues)),
        location=None,
        staff=None,
        count=len(evidence.history),
    )


REFUSAL_PREFIX = "Not held: the "
"""How :func:`refusal_for_hold` begins; :func:`repeats_refused_proposal` finds it in a thread."""


def refusal_for_hold(
    call: Mapping[str, Any],
    messages: Iterable[AnyMessage],
    missing: list[str] | None = None,
) -> str | None:
    """The same-turn recovery sentence for a hold the caller did not choose, or ``None`` when the
    hold may go ahead (it is the caller's pick, or not a proposal that chooses). ``missing`` is
    the gate's own reading when it has one, else :func:`unpicked_fields` is read here."""
    thread = list(messages)
    if missing is None:
        missing = unpicked_fields(call, thread)
    if not missing:
        return None
    both = " and ".join(missing)
    tool = str(call.get("name"))
    if tool == "hold_join_waitlist":
        return (
            f"{REFUSAL_PREFIX}service and venue of this waitlist join come from the caller's "
            "history alone: they named neither and have not said yes to them. Confirm first: ask "
            "ONE short question naming the service and the venue, with the day and window they "
            'gave ("Your usual Men\'s Haircut at Sharp and Co, Saturday between 10 and 2?"), and '
            "wait for their answer. Read no availability and offer no times: it is a waitlist, "
            "not a booking. Propose the join again, with that window, only once they have said "
            "yes."
        )
    if "service" in missing and usual_first_unconfirmed(call, thread):
        return (
            f"{REFUSAL_PREFIX}{both} in this proposal comes from the caller's history alone: they "
            "asked for their usual and have not said yes to it yet. Never propose a hold on the "
            "first mention of their usual. Confirm it first, in ONE short question that carries "
            "what you can find: if you have not, read `get_availability` for the usual at its "
            "venue on their day and `check_schedule_conflicts` for the time they gave. Name the "
            "service, the staff member and the venue with the real free time (\"Your usual Men's "
            "Haircut with Marcus at Sharp and Co? He's free at 3.\"), any clash or tight gap, "
            "the exact date when their day could mean two, and the answer to anything else they "
            "asked. Do not show a menu or list options. Propose the hold again only once they "
            "have said yes."
        )
    return (
        f"{REFUSAL_PREFIX}{both} in this proposal is not one the caller picked on a card or named "
        "themselves. The caller chooses, you do not. Show them the options instead: "
        + (
            "call get_service_pricing for the venue so the services come up as a card, and "
            "get_availability for the times. "
            if "service" in missing
            else "call get_availability so the free times come up as a card. "
        )
        + "Then ask ONE short question that names the one option they most likely mean, such "
        'as their usual or the one they described ("Your usual Men\'s Haircut?", "Eleven on '
        'Tuesday?"), and wait for their answer. Never say "pick from your screen", never '
        "list every option aloud, and never hold a time or service they have not said yes to. "
        + (
            "Propose the hold again once they have said yes to it or picked."
            if tool == "hold_create_booking"
            else "Propose the new time only once they have picked or said it."
        )
    )


FIXED_REPLY_MARK = "concierge_fixed_reply"
"""On an ``AIMessage`` the brain wrote itself to end a turn (no model call after it): the API
streams its text, and the graph routes it to ``END``."""


def refusal_question(missing: Iterable[str]) -> str:
    """The one question the brain asks, in its own words, when the model keeps proposing a hold
    the caller did not pick: what the caller has to choose, and nothing the model chose."""
    return f"Which {' and '.join(missing)} would you like?"


def refused_this_turn(messages: Iterable[AnyMessage]) -> bool:
    """Whether a hold proposal was already refused since the caller last spoke: the model gets one
    refusal per turn, and a second proposal in the same turn ends it (#273)."""
    refused = False
    for message in messages:
        if isinstance(message, HumanMessage):
            refused = False
        elif isinstance(message, ToolMessage) and str(message.content).startswith(REFUSAL_PREFIX):
            refused = True
    return refused


def _same_proposal(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    if a.get("name") != b.get("name"):
        return False
    x, y = a.get("args") or {}, b.get("args") or {}
    for field in ("business_id", "booking_ref"):
        if x.get(field) != y.get(field):
            return False
    if _plain(str(x.get("service") or "")) != _plain(str(y.get("service") or "")):
        return False
    for field in ("start_at", "new_start_at"):
        mine, theirs = _instant(x.get(field)), _instant(y.get(field))
        if (mine is None) != (theirs is None) or (
            mine is not None and theirs is not None and not _same_instant(mine, theirs)
        ):
            return False
    return True


def repeats_refused_proposal(call: Mapping[str, Any], messages: Iterable[AnyMessage]) -> bool:
    """True when the last hold the thread saw was this very proposal, refused for not being the
    caller's pick. A guard that refuses the same proposal twice in a row is a loop the caller
    cannot leave (a pick it failed to read, said another way): the repeat goes through, to the
    readback and the explicit yes in ``confirm``, which stay the consent (ADR-0008).

    Only once the caller has spoken since the refusal: the model re-proposing in the same pass has
    heard nothing new, so that is not a pick said another way and is refused again."""
    calls: dict[str, Mapping[str, Any]] = {}
    last: tuple[Mapping[str, Any], bool] | None = None
    spoke_since = False
    for message in messages:
        if isinstance(message, HumanMessage):
            spoke_since = True
        elif isinstance(message, AIMessage):
            for proposed in message.tool_calls:
                calls[str(proposed.get("id"))] = proposed
        elif isinstance(message, ToolMessage):
            earlier = calls.get(message.tool_call_id)
            if earlier is not None and str(earlier.get("name")).startswith("hold_"):
                last = (earlier, str(message.content).startswith(REFUSAL_PREFIX))
                spoke_since = False
    return last is not None and last[1] and spoke_since and _same_proposal(last[0], call)


OPTIONS_INSTEAD_MARK = "concierge_options_instead"
"""``additional_kwargs`` key on a reply the brain wrote in place of the model's proposal. Its value
is ``{"tool": <name>, "tool_call_id": <id>}`` of the result whose card (the service menu, the
SlotPicker) the app is shown with the line; the API reads it to send that card and to drop the
model's own words (`api/__init__.py`)."""

_CHOICES_SHOWN = 3
"""How many options the line names; the card carries them all. A spoken list stays short."""

_CHOICES_BESIDE_A_GONE_TIME = 2
"""How many free times the line names when it also names the time that is gone ("Sorry, three
was just taken. Which time suits you: Monday at two or four?"): three clock times in one reply,
the owner's limit (golden Q03, BK-04: "3pm was just taken … 4pm, 5pm or 11am?" was four)."""


@dataclass(frozen=True)
class OptionsInstead:
    """What goes out in place of a reply that proposed a service or time the caller never picked."""

    kind: str
    """``"service"`` or ``"time"``: which choice the reply made for the caller."""
    tool: str
    """The result whose card shows the options: ``get_service_pricing`` or ``get_availability``."""
    tool_call_id: str
    sentence: str
    """The brain's own line: the options as a choice, ending in a question."""


_OFFER_TO_BOOK = re.compile(
    r"\bhow about\b|\bwhat about\b|\bfor you\b|\bgo(?:ing)? with\b|\bi suggest\b|\bi recommend\b"
    r"|\b(?:book|booking|booked|reserve|reserving|schedule|hold|holding)\s+you\b"
    r"|\b(?:i'?ll|i will|i'?m going to|i can|i could|i would|i'd|let me|let'?s|shall i|should i"
    r"|want me to|like me to)\b.{0,25}\b(?:book|hold|reserve|schedule|pencil|lock|go with|do|take"
    r"|fit|put)\b"
    r"|\b(?:would|does|will)\b.{0,40}\bwork\b|\bworks? (?:for you|well)\b|\bsounds? (?:good|great)\b"
    r"|\b(?:is|are)\s+(?:free|available|open|good|fine)\b|\bit is\W*(?:what|which|and\b|$)",
    re.IGNORECASE,
)
"""A reply that puts one service or time to the caller as the plan. A reply that only reports
(opening hours, an address, a booking they have, the cheapest, the earliest) is not one: it
names a number or a service without choosing it for them."""

_REPLY_REFUSAL = re.compile(
    r"[\w']*n['’]t\b"
    r"|\b(?:not|cannot|never|unable)\b"
    r"|\bno\s+(?:guarantee|promise|way)\b"
    r"|\bnothing\s+(?:was\s+)?(?:booked|moved|cancel(?:led|ed)|changed|added)\b",
    re.IGNORECASE,
)
"""A refusal or negation in a reply (FX-24, PT-11, CF-09): replacing such a reply with a canned
list drops what the concierge said it could not do, could not promise, or did not book."""

_CANCELLED_REPORT = re.compile(
    r"\b(?:is|was|has\s+been)\s+cancel(?:led|ed)\b",
    re.IGNORECASE,
)
"""A reply confirming a booking was cancelled (CR-08): replacing it with a bare slot list drops
the cancellation confirmation the caller asked for."""

_CLOSED_OR_HOURS = re.compile(
    r"\bclosed\b"
    r"|\b(?:fully\s+booked|booked\s+out|sold\s+out)\b"
    r"|\bopening\s+hours\b"
    r"|\bhours\s+(?:are|run)\b"
    r"|\bopen\s+(?:from\s+)?(?:\d{1,2}(?:[:.]\d{2})?(?:\s*[ap]\.?m\.?)?|"
    + "|".join(_NUMBER_WORDS)
    + r")\s*(?:to|until|til|till|–|—|-)\s*"
    r"(?:\d{1,2}(?:[:.]\d{2})?(?:\s*[ap]\.?m\.?)?|" + "|".join(_NUMBER_WORDS) + r")\b",
    re.IGNORECASE,
)
"""A reply stating a day is closed/fully booked or giving opening hours (FX-24, BK-14, PT-04):
replacing it with a bare slot list drops the closed/hours answer the caller asked for."""

_FINISH_DEADLINE = re.compile(
    r"\b(?:done|finish(?:ed|ing|es)?|end(?:ed|ing|s)?|out|over|back|wrap(?:ped)?\s+up)"
    r"\s+(?:by|before|at|around)\s+"
    r"(?:\d{1,2}(?:[:.]\d{2})?(?:\s*[ap]\.?m\.?)?|half|quarter|noon|midday|"
    + "|".join(_NUMBER_WORDS)
    + r")\b",
    re.IGNORECASE,
)
"""A finish deadline ("done by 3:45", "end at 3:45", FX-24, PT-11): not a requested start time,
so ``options_instead`` must never treat it as an unavailable start time or wipe the reply."""

_HOUR_THEN_VERB = re.compile(
    _HOUR + r"\s+(?:is|are|works?|would|looks?|sounds?)\b" + _NOT_A_CLOCK, re.IGNORECASE
)


def _named_in(reply: str, menu: Iterable[str]) -> list[str]:
    """The services of ``menu`` that ``reply`` names in full. A service whose name sits inside
    another named service's ("Haircut" within "Haircut & Beard Trim") is not counted twice."""
    padded = f" {_plain(reply)} "
    named = [s for s in dict.fromkeys(menu) if _plain(s) and f" {_plain(s)} " in padded]
    return [
        s for s in named if not any(o != s and f" {_plain(s)} " in f" {_plain(o)} " for o in named)
    ]


def _list_of(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " or " + items[-1]


def _times_of(slots: list[_Slot]) -> str:
    """The offered times with each day said once: "Monday at three, four or five", "Monday at
    nine and eleven or Tuesday at two" (golden CL-07: "Monday at three in the afternoon, Monday at
    four in the afternoon or ..." was 31 words). Inside business hours a time needs no part of
    the day."""
    days: dict[date, list[str]] = {}
    for slot in slots:
        days.setdefault(slot.start.date(), []).append(_readback_time(slot.start))
    if len(days) == 1:
        ((day, times),) = days.items()
        return f"{day:%A} at {_list_of(times)}"
    return _list_of([f"{day:%A} at {' and '.join(times)}" for day, times in days.items()])


def _nearest_slots(
    slots: list[_Slot], wanted: set[tuple[int, int]], most: int = _CHOICES_SHOWN
) -> list[_Slot]:
    """The offered times, the ones nearest what the caller asked for first (the first few as the
    result lists them when they asked for none), then put back in day order: at most ``most``."""
    if not wanted:
        return slots[:most]

    def gap(slot: _Slot) -> int:
        minute = slot.start.hour * 60 + slot.start.minute
        return min(abs(minute - (h * 60 + m)) for h, m in wanted)

    nearest = sorted(slots, key=gap)[:most]
    return sorted(nearest, key=lambda slot: slot.start)


def _previous_reply_kind(messages: Iterable[AnyMessage]) -> str | None:
    """The kind of the options line the thread's last final reply was, or ``None`` if it was the
    model's own words."""
    last: AIMessage | None = None
    for message in messages:
        if isinstance(message, AIMessage) and not message.tool_calls:
            last = message
    mark = last.additional_kwargs.get(OPTIONS_INSTEAD_MARK) if last is not None else None
    if not isinstance(mark, dict):
        return None
    if mark.get("kind") in {"service", "time"}:
        return str(mark["kind"])
    return "service" if mark.get("tool") == "get_service_pricing" else "time"


def options_instead(
    reply: str, messages: Iterable[AnyMessage], usual: Usual | None = None
) -> OptionsInstead | None:
    """The options to send in place of ``reply``, or ``None`` when ``reply`` may go out.

    ``reply`` is a model turn's final text and ``messages`` the thread it was written from.
    It is replaced when it OFFERS TO BOOK (it puts one choice to the caller as the plan, not a
    report of hours, an address or a booking they have) and makes the caller's choice for them
    (FR-031): it names exactly one service of a menu that offers several, or exactly one free time
    of several, and the caller has neither tapped nor said it. Only options the caller was just
    shown (read this turn or the turn before) count. The service is settled before the time.
    Naming several options is offering a choice and passes; so does a read-back of a hold made
    this turn (it passed the hold guard), a time that is none of the free times, a thread with one
    option, and the same replacement twice in a row (the caller has the options; do not loop).
    So does a reply that puts the caller's usual back to them (``usual`` is the memory card's when
    it was on): their usual service, or after "same again" a time of a visit of theirs. That is
    the one short question the owner asks for before any hold (G-D32), not a choice made for them.
    So does a reply naming the time of a booking the caller already has ("your Monday 3pm stays
    as it is", golden CR-09): it reports their booking.
    """
    evidence = _Evidence(messages, usual)
    slot_taken, taken_start = _taken_slot_since_caller_spoke(messages)
    if (
        evidence.hold_since_caller_spoke
        or not reply.strip()
        or (not slot_taken and not _OFFER_TO_BOOK.search(reply))
        or (not slot_taken and _REPLY_REFUSAL.search(reply))
        or (not slot_taken and _CANCELLED_REPORT.search(reply))
        or _CLOSED_OR_HOURS.search(reply)
        or _FINISH_DEADLINE.search(reply)
        or (evidence.words and _FINISH_DEADLINE.search(evidence.words[-1]))
    ):
        return None
    again = _previous_reply_kind(messages)

    menu = list(dict.fromkeys(evidence.menu))
    if len(menu) >= 2 and again != "service" and evidence.read_recently("menu"):
        named = _named_in(reply, menu)
        if (
            len(named) == 1
            and not evidence.picked_service(named[0])
            and not evidence.is_usual(named[0])
        ):
            offered = menu[:_CHOICES_SHOWN]
            return OptionsInstead(
                kind="service",
                tool=evidence.menu_tool,
                tool_call_id=evidence.menu_call_id,
                sentence=f"Which service would you like: {_list_of(offered)}?",
            )

    if (
        len({slot.start for slot in evidence.slots}) >= 2
        and again != "time"
        and evidence.read_recently("slots")
    ):
        free = {_clock(slot.start) for slot in evidence.slots}
        clocks = _times_in_reply(reply, offered=free)
        said = reply.casefold()
        named_slots = [
            slot
            for slot in evidence.slots
            if _clock(slot.start) in clocks or (slot.when and slot.when.casefold() in said)
        ]
        distinct_times = {_clock(slot.start) for slot in named_slots}
        # After a commit refused as taken, a reply naming more free times than fit beside the
        # gone one goes over three clock times (golden Q03, BK-04): the line goes out instead.
        too_many_beside_taken = slot_taken and len(distinct_times) > _CHOICES_BESIDE_A_GONE_TIME
        if too_many_beside_taken or (
            len(distinct_times) == 1
            and not any(
                evidence.picked_time(s.start) or evidence.same_again_offer(s.start)
                for s in named_slots
            )
            and not evidence.reports_own_booking(reply)
            and not _nearest_asked(next(iter(distinct_times)), evidence.asked_clocks, free)
        ):
            asked = evidence.last_clocks
            if slot_taken:
                # The commit was just refused because someone took the time: say that even when
                # ``last_clocks`` is empty after a Confirm tap or "Yes." (FX-24, BK-04).
                target = (
                    {_clock(taken_start)}
                    if taken_start is not None
                    else (asked or evidence.asked_clocks)
                )
                offered_slots = _nearest_slots(evidence.slots, target, _CHOICES_BESIDE_A_GONE_TIME)
                sentence = f"Which time suits you: {_times_of(offered_slots)}?"
                if taken_start is not None:
                    label = _spoken_time(taken_start)
                    sentence = f"Sorry, {label} was just taken. {sentence}"
                elif target and not target & free:
                    first = evidence.slots[0].start
                    nearest = min(
                        target,
                        key=lambda c: min(
                            abs((c[0] * 60 + c[1]) - (f[0] * 60 + f[1])) for f in free
                        ),
                    )
                    label = _spoken_time(first.replace(hour=nearest[0], minute=nearest[1]))
                    sentence = f"Sorry, {label} was just taken. {sentence}"
                else:
                    sentence = f"Sorry, that time was just taken. {sentence}"
            else:
                gone = bool(asked and not asked & free)
                offered_slots = _nearest_slots(
                    evidence.slots, asked, _CHOICES_BESIDE_A_GONE_TIME if gone else _CHOICES_SHOWN
                )
                sentence = f"Which time suits you: {_times_of(offered_slots)}?"
                if gone:
                    # What they asked for is not free: say so, so the list is not a silent swap.
                    first = evidence.slots[0].start
                    nearest = min(
                        asked,
                        key=lambda c: min(
                            abs((c[0] * 60 + c[1]) - (f[0] * 60 + f[1])) for f in free
                        ),
                    )
                    label = _spoken_time(first.replace(hour=nearest[0], minute=nearest[1]))
                    sentence = f"Nothing is free at {label}. {sentence}"
            return OptionsInstead(
                kind="time",
                tool=evidence.slots_tool,
                tool_call_id=evidence.slots_call_id,
                sentence=sentence,
            )
    return None


_NEAREST_WITHIN_MINUTES = 30


def _nearest_asked(
    named: tuple[int, int], asked: set[tuple[int, int]], free: set[tuple[int, int]]
) -> bool:
    """Whether ``named`` is THE free time nearest the time the caller asked for, when that time
    itself is not free ("around midday": quarter to twelve, of 11:45, 12:30 and 13:00). Putting
    that one to them answers what they asked; it is not choosing for them (BK-10, LT-04). Never
    when two free times are as near, or the nearest is more than half an hour off: "nothing at
    two, but three is free" is a real alternative, and the caller picks it."""
    if not asked or not free or asked & free:
        return False

    def gap(clock: tuple[int, int]) -> int:
        minute = clock[0] * 60 + clock[1]
        return min(abs(minute - (h * 60 + m)) for h, m in asked)

    best = min(gap(clock) for clock in free)
    nearest = [clock for clock in free if gap(clock) == best]
    return nearest == [named] and best <= _NEAREST_WITHIN_MINUTES


def _taken_slot_since_caller_spoke(
    messages: Iterable[AnyMessage],
) -> tuple[bool, datetime | None]:
    """Whether a commit was refused as taken since the caller's latest words or tap, and the held
    start time that was taken when the thread holds that proposal (FX-24, BK-04)."""
    hold_starts: dict[str, datetime] = {}
    last_hold: datetime | None = None
    taken = False
    taken_start: datetime | None = None
    for message in messages:
        if isinstance(message, HumanMessage):
            taken = False
            taken_start = None
        elif isinstance(message, AIMessage):
            for call in message.tool_calls:
                if call.get("name") in ("hold_create_booking", "hold_reschedule_booking"):
                    args = call.get("args") or {}
                    start = _instant(args.get("start_at") or args.get("new_start_at"))
                    if start is not None:
                        last_hold = start
                        if call.get("id"):
                            hold_starts[str(call["id"])] = start
        elif isinstance(message, ToolMessage) and SLOT_TAKEN_PHRASE in str(message.content):
            taken = True
            taken_start = hold_starts.get(message.tool_call_id) or last_hold
    return taken, taken_start


NOT_OFFERED_PREFIX = "Not held: that time"
"""How :func:`time_not_offered_refusal` begins."""


def _offered_starts(messages: Iterable[AnyMessage]) -> list[datetime]:
    """Every start time a ``get_availability`` or ``find_openings`` result in the thread returned,
    in any day and venue: the times a tool, not the model, said are free."""
    starts: list[datetime] = []
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        # The other free times the gate offered beside a calendar clash (golden round 5, FX-06):
        # read off the availability in code, never written by the model.
        for raw in (message.response_metadata or {}).get(FREE_INSTEAD_KEY) or []:
            start = _instant(raw)
            if start is not None:
                starts.append(start)
        if message.name not in ("get_availability", "find_openings"):
            continue
        try:
            body = json.loads(message.content) if isinstance(message.content, str) else None
        except ValueError:
            continue
        if not isinstance(body, dict):
            continue
        slot_lists: list[Any] = [
            day.get("slots") for day in body.get("days") or [] if isinstance(day, dict)
        ]
        for venue in body.get("openings") or []:
            for entry in (venue.get("services") or []) if isinstance(venue, dict) else []:
                if isinstance(entry, dict):
                    slot_lists.append(entry.get("slots"))
        for near in body.get("nearest") or []:
            if isinstance(near, dict):
                slot_lists.append([near])
                slot_lists.append(near.get("slots"))
        for slots in slot_lists:
            for slot in slots or []:
                start = _instant(slot.get("start_at")) if isinstance(slot, dict) else None
                if start is not None:
                    starts.append(start)
    return starts


def time_not_offered_refusal(call: Mapping[str, Any], messages: Iterable[AnyMessage]) -> str | None:
    """The same-turn recovery sentence for a create or reschedule hold whose start time no tool
    result in the thread returned, or ``None`` when it may go ahead (#286).

    The one intent check kept when the model decides (``model_decides``): which time the caller
    meant is the model's call, but a time is only ever one a tool said is free, never one the
    model made up. A hold that chooses no time (cancel, waitlist) is not checked."""
    fields = PICK_FIELDS.get(str(call.get("name")))
    if not fields or not {"start_at", "new_start_at"} & set(fields):
        return None
    time_field = "start_at" if "start_at" in fields else "new_start_at"
    start = _instant((call.get("args") or {}).get(time_field))
    if start is None:
        return None  # an unreadable time is the tool's to refuse, in its own words
    if any(_same_instant(start, offered) for offered in _offered_starts(messages)):
        return None
    return (
        f"{NOT_OFFERED_PREFIX} is not one a tool result returned, so nothing was held. Call "
        "get_availability (or find_openings) for the day the caller wants, then hold one of the "
        "times it returns, unchanged."
    )
