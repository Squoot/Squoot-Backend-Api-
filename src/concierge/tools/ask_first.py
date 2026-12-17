"""Ask first: what, when and where, from the caller's own words (`concierge-ask-first-booking`
FR-001, FR-002).

Dev call 2026-12-01 (``9364835e``): "Just need to book the haircut for tomorrow" was answered with
a venue the brain had picked, without asking where or at what time. A booking search needs three
things from the caller — WHAT (a service or type), WHEN (a day; a rough time only when they gave
one) and WHERE (near them, or a place they named) — and this reads which of them the caller has
said, so the search is refused until they have, with the one question that asks for only the
missing parts.

Golden round 5 (fix list FX-04): a day alone is WHEN (the whole day is searched); "now", "asap",
"soonest" and "next available" are today from now; "near me" is no where unless the caller's
location is known; and a caller whose words are not in Latin letters (RE-07, Russian) is read
through the model's own date and place, since these word lists are English.

Read from the thread's human turns only (a tap's sentence and a bracketed note are not the
caller's words), handed to the tool out-of-band by the graph's ``gate`` — never through the model.
A model that fills in a day, a time or "near me" the caller never said is not evidence.

Deliberately lenient where a strict read would trap the caller: once the brain has asked and the
caller has answered, the search goes ahead whatever they said ("whenever", "the usual place"), so
the question is asked once, never in a loop. Nothing here logs what the caller said (INV-004).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any, Protocol

__all__ = [
    "ASK_FIRST_MAX_WORDS",
    "ASK_FIRST_PREFIX",
    "BARE_HOUR",
    "CALLER_USUAL_CONFIG_KEY",
    "DELEGATES_SERVICE",
    "ask_first_question",
    "delegates_service",
    "missing_for_booking",
    "names_a_time",
    "usual_question",
    "with_caller_usual",
]

ASK_FIRST_PREFIX = "Not searched: ask first."
"""How a refusal for a missing what/when/where begins; also how a thread shows it was asked."""

_BRACKETED = re.compile(r"\[.*?\]", re.DOTALL)
_DAY = re.compile(
    r"\b(?:today|tonight|tomorrow|tmrw|tomoz|day after|this (?:week|weekend)|next (?:week|weekend)"
    r"|weekend|(?:mon|tues|tue|wednes|wed|thurs|thu|fri|satur|sat|sun)(?:day)?s?"
    r"|jan(?:uary)?|feb(?:ruary)?|march|apr(?:il)?|june?|july?|aug(?:ust)?"
    r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
    r"|\d{1,2}(?:st|nd|rd|th)|\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2})\b",
    re.IGNORECASE,
)
_TIME = re.compile(
    r"\b(?:morning|afternoon|evening|tonight|midday|mid-day|noon|lunch(?:time)?|arvo"
    r"|after work|before work|first thing|early|late|any ?time|whenever|all day|any hour"
    r"|o'?clock|half past|quarter (?:past|to)|\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)"
    r"|\d{1,2}[:.]\d{2}|(?:at|around|about|after|before|by|from|till|until)\s+"
    r"(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve))\b",
    re.IGNORECASE,
)
# A bare hour standing as a time ("11 is good.", "4 then.", "Fine, 9 Monday.", "Tuesday 11."):
# 1-12, never "one" (a pronoun far more often), never after a word that makes it a count, a
# position or a date ("the 3", "option 2", "for 4", "of us"), and only where a time ends the
# words or goes on with a word that says so. The caller-pick guard reads it only against offered
# times (``caller_pick.spoken_clock_times``); here it is a time the caller said (CR-08, RE-02).
BARE_HOUR = re.compile(
    r"(?<![\d:.$\u00a3\u20ac#-])"
    r"(?<!the\s)(?<!option\s)(?<!number\s)(?<!no\s)(?<!for\s)(?<!of\s)(?<!table\s)"
    r"(?<!room\s)(?<!step\s)(?<!aged\s)(?<!age\s)(?<!i'm\s)(?<!im\s)(?<!am\s)(?<!x\s)"
    r"\b(?P<h>\d{1,2}|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b"
    r"(?=\s*(?:[.!?,;]|$|then\b|is\b|works?\b|would\b|sounds?\b|suits?\b|please\b|thanks\b"
    r"|instead\b|ok\b|okay\b|ish\b|(?:on\s+)?(?:mon|tues?|wed(?:nes)?|thur?s?|fri|sat(?:ur)?|sun)"
    r"(?:day)?\b|tomorrow\b|today\b|tonight\b))",
    re.IGNORECASE,
)
# "Right now", "asap", "soonest", "next available": today, from now (golden SD-08). A day and a time.
_NOW = re.compile(
    r"\b(?:right now|now|asap|a\.s\.a\.p|as soon as possible|soonest|next available"
    r"|earliest|straight away|right away)\b",
    re.IGNORECASE,
)
_LETTER = re.compile(r"[^\W\d_]")
_LATIN = re.compile(r"[a-zA-Z\u00c0-\u024f]")
_NEAR = re.compile(
    r"\b(?:near (?:me|here|by|home|work|where i am)|nearby|close (?:to (?:me|here|home|work)|by)"
    r"|closest|nearest|around (?:me|here)|local(?:ly)?|my area|where i am|anywhere|wherever"
    r"|in (?:the )?(?:city|cbd|town)"
    # Dev call B (2 Dec 2026): "near my location", "my current location", "where I'm at". Not
    # "my location is Paddington" / "my location's ...": that names a place, read via ``area``.
    r"|my (?:current )?location(?!\s+is\b|'s\b)|where i'?m at"
    r"|(?:near|close to|around) my (?:place|house|home|work|office))\b",
    re.IGNORECASE,
)


DELEGATES_SERVICE = re.compile(
    r"\bany\s+(?!time\b|times\b|day\b|days\b|where\b|place\b|one\b|of\b|more\b|other\b)"
    r"(?:(?:kind|type|sort)\s+of\s+|old\s+)?[a-z]+"
    r"|\bwhatever(?:'s|\s+is)?\s+(?:cheapest|standard|normal|basic|usual|easiest)\b"
    r"|\b(?:i\s+)?don'?t\s+mind\s+(?:which|what)\b|\bdoesn'?t\s+matter\s+(?:which|what)\b"
    r"|\bup\s+to\s+you\b|\byou\s+(?:choose|pick|decide)\b"
    r"|\b(?:the\s+)?(?:standard|regular|normal|basic)\s+(?:one|cut|haircut|service)\b",
    re.IGNORECASE,
)
"""The caller leaving the KIND of service to the concierge ("any haircut", "you pick", "just a
standard cut"). Never "any time" or "any day": those leave a time open, not the service."""


def _caller_words(messages: Iterable[Any]) -> tuple[list[str], bool]:
    """The caller's own words, oldest first, and whether the brain has already asked (an ask-first
    refusal) and the caller spoken since."""
    # Imported here: ``agent_ui.actions`` imports the tools package, which imports this module.
    from concierge.agent_ui.actions import TAP_WORDS_PREFIX

    words: list[str] = []
    asked = False
    answered = False
    for message in messages:
        kind = getattr(message, "type", None)
        content = getattr(message, "content", None)
        if kind == "human":
            text = content if isinstance(content, str) else _text_of(content)
            if asked:
                answered = True
            if text.startswith(TAP_WORDS_PREFIX):
                continue
            words.append(_BRACKETED.sub(" ", text))
        elif kind == "tool" and str(content).startswith(ASK_FIRST_PREFIX):
            asked = True
            answered = False
    return words, answered


def _text_of(content: Any) -> str:
    if isinstance(content, list):
        return " ".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in content
        )
    return str(content or "")


def _names_place(words: str, area: str | None) -> bool:
    if area is None or not area.strip():
        return False
    place = [t for t in re.findall(r"[a-z0-9]+", area.casefold()) if len(t) > 2]
    said = set(re.findall(r"[a-z0-9]+", words.casefold()))
    return bool(place) and place[0] in said


def _not_latin(words: str) -> bool:
    """Whether most of the letters the caller said are not Latin ones (Cyrillic, Greek, CJK…):
    words these English lists cannot read."""
    letters = _LETTER.findall(words)
    if not letters:
        return False
    return sum(1 for ch in letters if _LATIN.match(ch)) * 2 < len(letters)


def names_a_time(text: str) -> bool:
    """Whether ``text`` says a time of day ("at 3pm", "morning", "Tuesday 11."), "now" included."""
    return bool(_TIME.search(text) or BARE_HOUR.search(text) or _NOW.search(text))


def missing_for_booking(
    messages: Iterable[Any],
    *,
    what: str | None,
    area: str | None,
    located: bool = False,
    remembered: bool = False,
    date: str | None = None,
) -> list[str]:
    """Which of ``"what"``, ``"day"``, ``"time"`` and ``"where"`` the caller has not said, in that
    order; empty when the search may run (they said all of it, or were already asked once).

    ``what``, ``area`` and ``date`` are the model's arguments: ``what`` only has to be given (the
    model maps the caller's words to a category name), while a named ``area`` must be a place the
    caller said. ``near the caller`` must be in their words ("near me", "nearby", "anywhere") AND
    their position known (``located``: the device shares it, or ``remembered``: a last-known
    one), or ``located`` alone: the caller's device says where they are, so with no place named
    the search is near them and where is never asked (golden run 2026-12-11, "ask where when
    location is known"). "Near me" with no position known is no where: the question is "Which
    suburb?" (golden LT-10). A place the model names that the caller never said is still not
    theirs.

    WHEN is a day (golden round 5, FX-04): a day alone searches the whole day, so ``"time"`` is
    missing only with the day ("When suits you?"); a time said with no day still asks the day.
    "Now", "asap", "soonest" are today from now. A caller whose words are mostly not in Latin
    letters cannot be read by these lists, so the model's ``date`` is their day and its ``area``
    their place (golden RE-07); an English caller's unsaid day is still not the model's to fill.
    """
    words, answered = _caller_words(messages)
    if answered:
        return []
    said = " ".join(words)
    foreign = _not_latin(said)
    missing: list[str] = []
    if not (what and what.strip()):
        missing.append("what")
    has_day = bool(_DAY.search(said) or _NOW.search(said))
    if foreign and date and date.strip():
        has_day = True
    if not has_day:
        missing.append("day")
        if not names_a_time(said):
            missing.append("time")
    near = (_NEAR.search(said) and (located or remembered)) or (
        located and not (area and area.strip())
    )
    named = _names_place(said, area) or (foreign and bool(area and area.strip()))
    if not (near or named):
        missing.append("where")
    return missing


ASK_FIRST_MAX_WORDS = 8
"""The longest first question, in words (golden BK-16 and SD-04: "one question of at most eight
words"; the references are "When suits you?" and "Which area, and when?")."""

_ALONE = {
    ("what",): "What would you like booked?",
    ("day",): "What day suits you?",
    ("time",): "What time suits you?",
    ("when",): "When suits you?",
    ("where",): "Which suburb?",
}
_SHORT = {
    "what": "what service",
    "where": "which area",
    "when": "when",
    "day": "which day",
    "time": "what time",
}


def ask_first_question(missing: list[str]) -> str:
    """The one short question, at most :data:`ASK_FIRST_MAX_WORDS` words, that asks for only what
    is missing (FR-001): ``["day", "time"]`` → "When suits you?", ``["day", "time", "where"]`` →
    "Which area, and when?". "Where" is never in it when the caller's location is known: that
    location is the where (``missing_for_booking``'s ``located``)."""
    asked: list[str] = []
    if "what" in missing:
        asked.append("what")
    if "where" in missing:
        asked.append("where")
    if "day" in missing and "time" in missing:
        asked.append("when")
    elif "day" in missing:
        asked.append("day")
    elif "time" in missing:
        asked.append("time")
    if not asked:
        return ""
    if len(asked) == 1:
        return _ALONE[(asked[0],)]
    parts = [_SHORT[part] for part in asked]
    sentence = ", ".join(parts[:-1]) + ", and " + parts[-1] + "?"
    return sentence[0].upper() + sentence[1:]


def delegates_service(messages: Iterable[Any]) -> bool:
    """Whether the caller, in their own words, left the KIND of service to the concierge ("any
    haircut", "you pick") — `concierge-ask-first-booking` FR-005: the standard one is then picked
    for them and no menu is shown, whatever the model passed."""
    words, _ = _caller_words(messages)
    return any(DELEGATES_SERVICE.search(text) for text in words)


# --- The caller's usual, when they named no service (golden RE-12) -------------------------------

CALLER_USUAL_CONFIG_KEY = "concierge_caller_usual"
"""Key under which the graph's ``gate`` hands ``find_openings`` the usual the caller's memory card
names (``brain/caller_memory.py::Usual``), out-of-band like the thread's messages: only with
previous-bookings consent and the card on, never from the model."""


class UsualLike(Protocol):
    """What :func:`usual_question` reads of the card's usual: names a person says, no identifier."""

    @property
    def service(self) -> str: ...

    @property
    def venue(self) -> str: ...

    @property
    def staff(self) -> str | None: ...


def with_caller_usual(config: Any, usual: UsualLike | None) -> Any:
    """``config`` with the card's ``usual`` added out-of-band for ``find_openings``; unchanged
    when there is none."""
    if usual is None:
        return config
    configurable = {**((config or {}).get("configurable") or {})}
    configurable[CALLER_USUAL_CONFIG_KEY] = usual
    return {**(config or {}), "configurable": configurable}


_USUAL_WHEN = {"when": ", and when?", "day": ", and which day?", "time": ", and what time?"}


def usual_question(missing: list[str], usual: UsualLike | None) -> str | None:
    """The one question that puts the caller's usual to them when they named no service, or
    ``None`` when the usual does not answer it (they did name one, or there is no usual).

    Golden RE-12 ("[abusive language] just book the stupid thing."), history consent on: every
    run asked "What service, and when?" over a card naming their usual Men's Haircut with Marcus
    at Sharp and Co. Barbers, asking for what the history already holds (Q07). The usual answers
    WHAT and WHERE (its venue); only the day or time the caller did not say is still asked, in
    the same one question: "Your usual Men's Haircut with Marcus at Sharp and Co. Barbers, and
    when?". The usual is put to them, never picked for them (G-D32): nothing is searched or held
    until they accept it."""
    if usual is None or "what" not in missing or not str(usual.service or "").strip():
        return None
    offer = f"Your usual {usual.service.strip()}"
    if usual.staff and usual.staff.strip():
        offer += f" with {usual.staff.strip()}"
    if usual.venue and usual.venue.strip():
        offer += f" at {usual.venue.strip()}"
    elif "where" in missing:
        return None  # a usual with no venue does not say where
    when = (
        "when"
        if "day" in missing and "time" in missing
        else next((part for part in ("day", "time") if part in missing), None)
    )
    return offer + (_USUAL_WHEN[when] if when else "?")
