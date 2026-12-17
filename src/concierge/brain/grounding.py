"""Reply grounding check: every clock time and price a reply states must come from a tool result or
the caller's own words.

Prototype (agent-parity research, 2026-12-11). Anthropic's agent loop is "gather context, take
action, **verify work**, repeat", and the loop-engineering write-ups on Grok Bot clones name the
verifier as the piece none of them ship. This concierge already verifies its *writes* structurally
(a hold is read back, a commit needs a yes). Its *words* are verified only by the prompt
("What you may assert"), and the incidents on record are exactly words: a time or a price no tool
returned, said with confidence (#289 gate side question, FR-031 picks).

This module is the deterministic half: it extracts the clock times and money amounts a reply
states and checks each against the evidence of the thread (tool results and caller messages). It
prefers precision to recall: anything it cannot read unambiguously is not a claim. What it flags
the agent node gives the model one chance to correct (``graph.agent``), so a false alarm costs a
second model call, never a wrong reply.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from itertools import combinations_with_replacement
from typing import TYPE_CHECKING, Any

from langchain_core.messages import HumanMessage, ToolMessage

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from datetime import datetime

_ONES = {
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
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70}
_TENS |= {"eighty": 80, "ninety": 90}
_HOUR_WORD = "|".join(k for k, v in _ONES.items() if v <= 12)
_TENS_ALT = "|".join(_TENS)
_UNITS_ALT = "|".join(k for k, v in _ONES.items() if v < 10)
_ONES_ALT = "|".join(_ONES)
_NUM_WORD = rf"(?:(?:{_TENS_ALT})(?:[- ](?:{_UNITS_ALT}))?|{_ONES_ALT}|zero|oh)"


def _words_to_int(text: str) -> int | None:
    """ "forty-five" -> 45, "seven" -> 7, "one hundred and twenty" -> 120; else ``None``."""
    total, current, seen = 0, 0, False
    for word in re.split(r"[\s-]+", text.lower().strip()):
        if word in ("and", ""):
            continue
        if word in _ONES:
            current += _ONES[word]
        elif word in _TENS:
            current += _TENS[word]
        elif word == "hundred":
            current = max(current, 1) * 100
        elif word in ("zero", "oh"):
            pass
        elif word.isdigit():
            current += int(word)
        else:
            return None
        seen = True
    return total + current if seen else None


@dataclass(frozen=True)
class Claim:
    kind: str  # "time" | "price"
    text: str  # as written in the reply
    values: frozenset[float]  # minutes-of-day candidates for a time; the amount for a price


# --- times -----------------------------------------------------------------------------------

_MERIDIEM = r"(?P<mer>a\.?m\.?|p\.?m\.?)(?![a-z])"
_DIGIT_CLOCK = re.compile(
    r"(?<![\d.:])(?P<h>[01]?\d|2[0-3])(?:[:.](?P<m>[0-5]\d))?\s*(?:" + _MERIDIEM + r")?(?![\d:])",
    re.I,
)
_PART = r"(?P<part>in the morning|in the afternoon|in the evening|at night|tonight)"
_SPOKEN = re.compile(
    rf"\b(?:(?P<rel>half past|quarter past|quarter to)\s+(?P<rh>{_HOUR_WORD})"
    rf"|(?P<h>{_HOUR_WORD})(?:\s+(?P<m>oh[- ](?:{_UNITS_ALT})|{_NUM_WORD}))?)"
    rf"(?P<oclock>\s+o['’]clock)?\b(?:\s+{_PART})?",
    re.I,
)
# With no part of day, an hour word is a time only with a spoken minute ("three thirty", "ten
# fifteen", "two oh five"), never a bare count ("three people") or a lone digit ("three four").
_MINUTE_WORD = re.compile(
    rf"oh[- ](?:{_UNITS_ALT})|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen"
    rf"|eighteen|nineteen|(?:twenty|thirty|forty|fifty)(?:[- ](?:{_UNITS_ALT}))?",
    re.I,
)
_NAMED = re.compile(r"\b(midday|noon|midnight)\b", re.I)


def _with_part(hour12: int, minute: int, part: str) -> int:
    part = part.lower()
    pm = part in ("in the afternoon", "in the evening", "at night", "tonight")
    hour = hour12 % 12 + (12 if pm else 0)
    return hour * 60 + minute


def _times(text: str, *, evidence: bool) -> list[Claim]:
    """Clock times in ``text``. A reply's bare "at 3" is ambiguous and skipped; evidence keeps both
    readings of a bare hour so it never fails to support a claim it plausibly made."""
    found: list[Claim] = []
    spans: list[tuple[int, int]] = []
    for m in _SPOKEN.finditer(text):
        part = m.group("part")
        if not part:
            minute_word = m.group("m")
            if not (
                m.group("rel")
                or m.group("oclock")
                or (minute_word and _MINUTE_WORD.fullmatch(minute_word))
            ):
                continue  # a bare number word is a count, not a time
            if _NOT_A_CLOCK_AFTER.match(text, m.end()):
                continue  # a price or a duration
        if m.group("rel"):
            hour12 = _ONES[m.group("rh").lower()]
            rel = m.group("rel").lower()
            if rel == "quarter to":
                hour12, minute = (hour12 - 1) or 12, 45
            else:
                minute = 30 if rel == "half past" else 15
        else:
            hour12 = _ONES[m.group("h").lower()]
            said = _words_to_int(m.group("m")) if m.group("m") else 0
            if said is None or said > 59:
                continue
            minute = said
        if part:
            values = {_with_part(hour12, minute, part)}
        else:
            # "half past three" is either half of the day, read both ways in a claim and in
            # evidence alike, exactly as a bare "3:30" is.
            values = {(hour12 % 12) * 60 + minute, (hour12 % 12 + 12) * 60 + minute}
        found.append(Claim("time", m.group(0), frozenset(float(v) for v in values)))
        spans.append(m.span())
    for m in _NAMED.finditer(text):
        value = 0 if m.group(1).lower() == "midnight" else 12 * 60
        found.append(Claim("time", m.group(0), frozenset({value})))
        spans.append(m.span())
    for m in _DIGIT_CLOCK.finditer(text):
        if any(a <= m.start() < b for a, b in spans):
            continue
        hour, minute, mer = int(m.group("h")), int(m.group("m") or 0), m.group("mer")
        if mer:
            if not 1 <= hour <= 12:
                continue
            pm = mer.lower().startswith("p")
            values = {(hour % 12 + (12 if pm else 0)) * 60 + minute}
        elif m.group("m") is not None:
            if not evidence and ":" not in m.group(0):
                continue  # "3.50" in a reply is likelier money than a clock
            # "3:30" with no meridiem is either half of the day: both readings, in a claim and in
            # evidence alike, so the check never fails a reply over an ambiguity it cannot read.
            values = {hour * 60 + minute}
            if 1 <= hour <= 12:
                values.add((hour % 12 + 12) * 60 + minute)
        else:
            continue  # a bare number is not a time
        text = m.group(0).strip()
        if re.search(r"\d\s*[ap]m\.$", text, re.I):
            text = text[:-1]  # "4pm." ends a sentence; "4 p.m." keeps its own dots
        found.append(Claim("time", text, frozenset(float(v) for v in values)))
    return found


# The whole instant, seconds and UTC offset included, so the "+10:00" of an offset is never read
# as a clock time of its own.
_ISO_TIME = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ](\d{2}):(\d{2})(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?"
)


def _evidence_times(text: str) -> set[float]:
    out = {float(int(h) * 60 + int(m)) for h, m in _ISO_TIME.findall(text)}
    for claim in _times(_ISO_TIME.sub(" ", text), evidence=True):
        out |= set(claim.values)
    return out


# --- prices ----------------------------------------------------------------------------------

_CURRENCY_WORDS = (
    r"(?:australian |us |u\.s\. |new zealand |canadian |hong kong |singapore )?"
    r"(?:dollars?|pounds?|euros?|dirhams?|rupees?|riyals?|francs?|yen|bucks|quid)"
    r"|aud|usd|gbp|eur|aed|nzd|cad|sgd|inr|sar|chf"
)
# A spoken hour and minute is not a clock when a unit follows: "two fifty dollars" is a price,
# "three thirty-minute slots" a count.
_NOT_A_CLOCK_AFTER = re.compile(rf"[\s-]*(?:{_CURRENCY_WORDS}|minutes?|mins?|hours?|hrs?)\b", re.I)
# A comma followed by exactly three digits groups thousands ("1,200"); by one or two it is a decimal
# comma ("€45,50").
_THOUSANDS = r"\d{1,3}(?:,\d{3}(?!\d))+(?:\.\d{1,2})?"
_CODES = "aed|aud|usd|gbp|eur|nzd|cad|sgd|inr|sar|chf"
_SYMBOL_PRICE = re.compile(
    rf"(?:[$£€]|\b(?:{_CODES})\s?|a\$|us\$)\s?({_THOUSANDS}|\d+(?:[.,]\d{{1,2}})?)", re.I
)
_WORD_PRICE = re.compile(
    rf"\b({_THOUSANDS}|\d+(?:\.\d{{1,2}})?"
    rf"|(?:{_NUM_WORD})(?:\s+hundred)?(?:\s+and)?(?:[\s-]+{_NUM_WORD})*)"
    rf"\s+(?:{_CURRENCY_WORDS})\b",
    re.I,
)


def _amount(raw: str) -> float:
    """ "1,200.50" -> 1200.5, "45,50" -> 45.5, "45" -> 45."""
    if re.fullmatch(_THOUSANDS, raw):
        return float(raw.replace(",", ""))
    return float(raw.replace(",", "."))


def _prices(text: str) -> list[Claim]:
    found: list[Claim] = []
    spans: list[tuple[int, int]] = []
    for m in _SYMBOL_PRICE.finditer(text):
        found.append(Claim("price", m.group(0), frozenset({_amount(m.group(1))})))
        spans.append(m.span())
    for m in _WORD_PRICE.finditer(text):
        if any(a <= m.start() < b for a, b in spans):
            continue
        raw = m.group(1)
        value = _amount(raw) if re.fullmatch(r"[\d,]+(?:\.\d+)?", raw) else _words_to_int(raw)
        if value is None:
            continue
        found.append(Claim("price", m.group(0), frozenset({float(value)})))
    return found


_NUMBER = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3}(?!\d))+|\d+)(?:\.\d+)?")
# A tool result's number is money only under a key that names money: a slot's minute ("15") or a
# duration ("30") must never "support" a price, alone or in a sum.
_PRICE_KEY = re.compile(r"price|total|amount|cost|deposit|fee|due|charge|balance", re.I)


def _caller_numbers(text: str) -> set[float]:
    """Every number a caller said: they may name a budget or a price they were quoted elsewhere."""
    out = {float(n.replace(",", "")) for n in _NUMBER.findall(text)}
    for claim in _prices(text):
        out |= set(claim.values)
    return out


def _money_in(node: Any, *, under_price_key: bool = False) -> set[float]:
    out: set[float] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            out |= _money_in(value, under_price_key=bool(_PRICE_KEY.search(str(key))))
    elif isinstance(node, list):
        for item in node:
            out |= _money_in(item, under_price_key=under_price_key)
    elif isinstance(node, bool):
        pass
    elif isinstance(node, (int, float)):
        if under_price_key:
            out.add(float(node))
    elif isinstance(node, str):
        for claim in _prices(node):
            out |= set(claim.values)
    return out


def _tool_money(text: str) -> set[float]:
    """Money a tool result states: numbers under a money key, and currency-marked amounts in text."""
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    if isinstance(parsed, (dict, list)):
        return _money_in(parsed)
    return {v for claim in _prices(text) for v in claim.values}


# --- the check -------------------------------------------------------------------------------


def _content(message: Any) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    try:
        return json.dumps(content, default=str)
    except (TypeError, ValueError):
        return str(content)


def evidence_text(messages: Iterable[Any]) -> str:
    """What a reply may lean on: every tool result and every caller message in the thread."""
    return "\n".join(_content(m) for m in messages if isinstance(m, (ToolMessage, HumanMessage)))


def evidence_money(messages: Iterable[Any]) -> set[float]:
    """Amounts a reply may state: money in tool results, and any number the caller said."""
    out: set[float] = set()
    for message in messages:
        if isinstance(message, ToolMessage):
            out |= _tool_money(_content(message))
        elif isinstance(message, HumanMessage):
            out |= _caller_numbers(_content(message))
    return out


def stated_claims(reply: str) -> list[Claim]:
    """Every clock time and price ``reply`` states, supported or not."""
    return _times(reply, evidence=False) + _prices(reply)


def ungrounded_claims(
    reply: str, messages: Sequence[Any], extra_evidence: Sequence[str] = ()
) -> list[Claim]:
    """The clock times and prices ``reply`` states that nothing in ``messages`` supports.

    A price is supported by an amount a tool returned or the caller said, or by the sum of two of
    them, the same one twice included (two services, or the same service for two people), or by
    the sum of three quoted prices (a tool's or ``extra_evidence``'s), repeats included. Each
    three-way total is one pair-sum lookup per amount, so the cost stays bounded by the same
    200-amount cap as the pairs. A time is supported by any reading of a time in the evidence.

    ``extra_evidence`` is trusted system facts read as a tool result would be (a JSON object's
    money keys, ISO instants, currency-marked amounts): e.g. a tapped suggestion's re-checked time
    and price (concierge-agent-parity T2.15). Only the system writes it, never the model.
    """
    claims = stated_claims(reply)
    if not claims:
        return []
    times = _evidence_times("\n".join([evidence_text(messages), *extra_evidence]))
    numbers = evidence_money(messages)
    quoted = {v for m in messages if isinstance(m, ToolMessage) for v in _tool_money(_content(m))}
    for text in extra_evidence:
        numbers |= _tool_money(text)
        quoted |= _tool_money(text)
    small = sorted(n for n in numbers if n < 10_000)[:200]
    sums = {round(a + b, 2) for a, b in combinations_with_replacement(small, 2)}
    supported = {round(n, 2) for n in numbers} | sums
    # A third amount only from quoted prices: any number a caller said (a date's "10") would make
    # three of them add up to almost anything.
    quoted_small = [n for n in small if n in quoted]
    quoted_sums = {round(a + b, 2) for a, b in combinations_with_replacement(quoted_small, 2)}
    out: list[Claim] = []
    for claim in claims:
        if claim.kind == "time":
            if not claim.values & times:
                out.append(claim)
        elif not any(
            round(v, 2) in supported or any(round(v - a, 2) in quoted_sums for a in quoted_small)
            for v in claim.values
        ):
            out.append(claim)
    return out


def unbound_claims(
    reply: str, *, instants: Iterable[datetime], prices: Iterable[float]
) -> list[Claim]:
    """The clock times and prices ``reply`` states that are not the ones it is about.

    Stricter than :func:`ungrounded_claims`, which accepts any time or price the evidence holds: a
    background suggestion's message must name ITS option, so each stated time must be a wall-clock
    reading of one of ``instants`` (pass the option's start in every zone it may be read in) and
    each stated price one of ``prices``. A claim's own readings count as for any claim: "3:30"
    with no meridiem matches 03:30 or 15:30 (concierge-agent-parity FR-026).
    """
    minutes = {float(at.hour * 60 + at.minute) for at in instants}
    amounts = {round(p, 2) for p in prices}
    out: list[Claim] = []
    for claim in stated_claims(reply):
        if claim.kind == "time":
            if not claim.values & minutes:
                out.append(claim)
        elif not {round(v, 2) for v in claim.values} & amounts:
            out.append(claim)
    return out


def correction_note(claims: Sequence[Claim]) -> str:
    """The note the model gets with its one chance to correct a draft (never shown to the caller)."""
    listed = ", ".join(f'"{c.text}"' for c in claims)
    return (
        "Check before you answer: your draft reply stated "
        f"{listed}, and no tool result or caller message this conversation contains it. "
        "Answer again. Say only times and prices a tool returned; if you need one you do not have, "
        "call the tool that gives it, or say you will check, instead of stating it."
    )
