"""Spoken replies: a reply shaped to be heard, in code (``spoken_replies_enabled``, default off).

The k=20 real-model reliability runs of 2026-12-11 heard replies a person would never say aloud:
markdown bold (``**60 Australian dollars**``), bullet lists of four or more times ("- 9:00 am"),
and a "Shall I book it?" asked in prose before any hold existed, so the caller's yes landed on
nothing and the readback asked them a second time. The owner's rules for every reply are: at most
30 words, one question, at most three options, no lists or markdown read aloud, times and prices
said the way a person says them, and act at once when the request holds enough to act.

Two deterministic pieces live here; the prompt rules that ask for the rest are
``prompt_rules.SPOKEN_RULES``:

- :func:`spoken_reply` rewrites a final reply's text: markdown emphasis, code ticks and headings
  are taken out, a bullet or numbered list becomes one sentence ("9am, 11am and 1pm."), a whole
  hour loses its ":00" ("9:00 am" is "9am") and a whole price its cents ("$65.00" is "$65"). It
  never drops a word of content, never reorders, and never calls a model.
- :func:`asks_to_book_in_prose` recognises a reply that offers, in the model's own words, to book
  or change something ("Shall I book it?", "Want me to move it?"). The agent node gives such a
  reply one corrective pass (``PROSE_ASK_NOTE``): the proposal is the ``hold_*`` call, and the
  system asks the question.

- :func:`trim_spoken` is the length safety net (golden run 2026-12-11: 89 replies over 30 words,
  mostly refusals and chit-chat). An over-long reply loses an extra question, a pure offer, and
  filler, last first, and nothing else: never its first sentence or its last question, never a
  time, a day, a price or a name a tool result gave (:func:`known_names`). The second golden run
  (``646efcf69e55``) showed why "fact" must be narrow: when "one", "three" and every capital
  counted, it changed none of 72 long replies. It runs on the agent's final reply, after a commit
  too, and on the gate's side replies; never on a readback, which is the backend's own words.
- :func:`one_draft` and :func:`reply_text` keep a reply that came as two drafts of itself (CA-05:
  "…to 2:30pm.Tomorrow you have…") to its last draft, and never glue text blocks without a space.

All of them apply in both modalities when the flag is on. The voice line (the Go gateway) sends
``X-Modality: voice`` to the same ``/v1/chat``; the eval harness, which is what the owner's
voice-agent golden set is measured through, drives the graph with no modality, which reads as
text; and on the text channel a list of times is already on the caller's screen as a card, so a
list in the words repeats it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from typing import Any, Final

from langchain_core.messages import ToolMessage

SPOKEN_MARK: Final = "concierge_spoken"
"""``additional_kwargs`` key on a reply :func:`spoken_reply` changed. The API reads it to send the
spoken words in place of the ones the model streamed (``api._options_instead_words``)."""

PROSE_ASK_MARK: Final = "concierge_prose_ask"
"""``additional_kwargs`` key on a reply that went through the prose-ask corrective pass:
``{"corrected": bool}``. Read by the eval harness and the trace; never sent to the caller."""

PROSE_ASK_NOTE: Final = (
    "Your draft asked the caller in your own words whether to book or change something. Asking "
    "without a hold proposes nothing: their yes would land on nothing and they would be asked "
    "twice. If the caller has named or picked the service and the time, and a tool result says "
    "that time is free, call the `hold_*` tool now with those details and say nothing about "
    "confirming: the system asks. If something is still missing, ask only for that, in one short "
    "question, without offering to book."
)

# A list item: a dash, star or bullet, or "1." / "1)", then the item's words.
_LIST_ITEM = re.compile(r"^\s*(?:[-*•–]|\d{1,2}[.)])\s+(.*\S)\s*$")
_HEADING = re.compile(r"^\s*#{1,6}\s+")
# An item's own trailing punctuation goes before it is joined; an abbreviation's dot stays.
_TRAILING = re.compile(r"[\s,;:]+$")
_ABBREVIATION = re.compile(r"\b(?:Co|Dr|St|Mr|Mrs|Ms|Ltd|Inc|Jr|Sr|Ave|Rd)\.$")
_BOLD = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*|__(?=\S)(.+?)(?<=\S)__")
_ITALIC = re.compile(
    r"(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])|(?<!\w)_(?=\S)([^_\n]+?)(?<=\S)_(?!\w)"
)
_CODE = re.compile(r"`([^`\n]*)`")
# "9:00 am", "9:00AM", "3 pm" -> "9am", "3pm"; "9:30 AM" -> "9:30am". A digit must lead.
_CLOCK = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s?([ap])m\b", re.IGNORECASE)
_WHOLE_PRICE = re.compile(r"(\$\s?\d[\d,]*)\.00\b")
_SPACES = re.compile(r"[ \t]+")
_DISCOURSE_LEAD = re.compile(r"^(Yes|No|Sorry|Sure|Okay|Ok),\s+")
# A 24-hour clock time, 13:00 to 23:59, with no am or pm after it and not part of a longer
# number or a time with seconds (golden RE-07, Q05: a reply in Russian said "в 15:00").
_TWENTY_FOUR_HOUR = re.compile(
    r"(?<![\d:])(1[3-9]|2[0-3]):([0-5]\d)(?![\d:])(?!\s?[ap]\.?m\b)", re.I
)
_CYRILLIC = re.compile(r"[а-яё]", re.IGNORECASE)
# Letters only Ukrainian (and Belarusian) write: their afternoon words are not Russian ones.
_NOT_RUSSIAN = re.compile(r"[іїєґў]", re.IGNORECASE)
# A time, then a comma, then a bare price ("at 11am, 65,"): the comma joins one choice's facts.
_CHOICE_TIME = r"(?:\d{1,2}(?::\d{2})?\s?[ap]m|noon|midday)"
_TIME_COMMA_PRICE = re.compile(
    rf"\b(?P<time>{_CHOICE_TIME}),\s+(?P<price>[$£€]?\d+(?:\.\d{{2}})?)"
    r"(?!\d|[:.]\d|\s?[ap]m\b|\s+(?:minutes?|mins?|km|kilomet|hours?|people|reviews?)\b)",
    re.IGNORECASE,
)
_LOWEST_BARE_PRICE = 13
"""A bare number below this beside a time may be an hour ("at 3pm, 4 or 5"), never joined."""


def _twelve_hour(match: re.Match[str], text: str) -> str:
    """One 24-hour time said on a 12-hour clock: "3pm", "3:30pm"; in Russian "3 дня", "8 вечера",
    "час дня", the way it is said there, so a reply in the caller's language keeps it."""
    hour, minutes = int(match[1]) - 12, match[2]
    said = str(hour) if minutes == "00" else f"{hour}:{minutes}"
    if _CYRILLIC.search(text) and not _NOT_RUSSIAN.search(text):
        if hour == 1 and minutes == "00":
            said = "час"
        return f"{said} {'дня' if hour < 5 else 'вечера'}"
    return f"{said}pm"


def _join_time_and_price(text: str) -> str:
    """In a sentence of 4+ commas (Q04's list check) choosing among priced options, "at 11am, 65"
    becomes "at 11am for 65": the comma joined one choice's time and price, and with it three
    choices read as a list (golden BK-03: "Sharp and Co. Barbers at 11am, 65, QuickClips Express
    at 11am, 35, or Newstead Barber Lounge at noon, 55 Australian dollars."). Only where at least
    two choices have that shape; every word stays, in order."""

    def joined(sentence: str) -> str:
        if sentence.count(",") < 4:
            return sentence
        pairs = [m for m in _TIME_COMMA_PRICE.finditer(sentence) if _is_price(m["price"])]
        if len(pairs) < 2:
            return sentence
        out, at = [], 0
        for m in pairs:
            out.append(sentence[at : m.start()])
            out.append(f"{m['time']} for {m['price']}")
            at = m.end()
        out.append(sentence[at:])
        return "".join(out)

    sentences = _sentences(text)
    said = [joined(sentence) for sentence in sentences]
    return " ".join(said) if said != sentences else text


def _is_price(token: str) -> bool:
    return token[0] in "$£€" or float(token) >= _LOWEST_BARE_PRICE


def _soften_four_comma_lead(text: str) -> str:
    """Turn an opening discourse comma ('Yes, ...') into a colon ('Yes: ...') ONLY when that
    sentence has 4+ commas (Q04's list check, golden CL-03). Preserves every word unchanged."""
    sentences = _sentences(text)
    changed = False
    out: list[str] = []
    for sentence in sentences:
        if sentence.count(",") >= 4 and _DISCOURSE_LEAD.match(sentence):
            sentence = _DISCOURSE_LEAD.sub(r"\1: ", sentence, count=1)
            changed = True
        out.append(sentence)
    return " ".join(out) if changed else text


def _item(words: str) -> str:
    words = _TRAILING.sub("", words.strip())
    if words.endswith(".") and not _ABBREVIATION.search(words):
        words = words[:-1]
    return words


def _one_sentence(items: list[str]) -> str:
    joined = items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
    return joined if joined.endswith((".", "!", "?")) else joined + "."


def _clock(match: re.Match[str]) -> str:
    hour, minutes, meridiem = match[1], match[2], match[3].lower()
    said = hour if minutes in (None, "00") else f"{hour}:{minutes}"
    return f"{said}{meridiem}m"


def spoken_reply(text: str) -> str:
    """``text`` as one spoken paragraph: no markdown, lists as one sentence, plain clock times.

    Deterministic and content-preserving: every word of every item survives, in order."""
    parts: list[str] = []
    items: list[str] = []
    for line in text.splitlines():
        listed = _LIST_ITEM.match(line)
        if listed:
            items.append(_item(listed[1]))
            continue
        if items:
            parts.append(_one_sentence(items))
            items = []
        line = _HEADING.sub("", line).strip()
        if line:
            parts.append(line)
    if items:
        parts.append(_one_sentence(items))
    said = " ".join(parts)
    said = _BOLD.sub(lambda m: m[1] or m[2], said)
    said = _ITALIC.sub(lambda m: m[1] or m[2], said)
    said = _CODE.sub(r"\1", said)
    said = _CLOCK.sub(_clock, said)
    said = _TWENTY_FOUR_HOUR.sub(lambda m: _twelve_hour(m, said), said)
    said = _WHOLE_PRICE.sub(r"\1", said)
    said = _SPACES.sub(" ", said).strip()
    return _soften_four_comma_lead(_join_time_and_price(said))


_OFFER_VERBS = (
    r"(?:go ahead|book|lock|reserve|confirm|grab|secure|hold|move|reschedule|cancel|put|"
    r"pencil|get you|add\b[^?.!]*\bwait(?:ing)?\s*list)"
)
_PROSE_ASK = re.compile(
    rf"\b(?:shall|should|can|may) i {_OFFER_VERBS}\b"
    rf"|\b(?:want|like) me to {_OFFER_VERBS}\b"
    r"|\b(?:book|lock|pencil) (?:it|that|this|you) in\b",
    re.IGNORECASE,
)


# The caller's usual put back to them: "your usual …", "the same as last time", "like last time".
_USUAL_FIRST = re.compile(
    r"\b(?:your|the)\s+usual\b|\bsame\s+as\s+(?:last\s+time|before|usual)\b"
    r"|\blike\s+last\s+time\b",
    re.IGNORECASE,
)


def asks_to_book_in_prose(text: str) -> bool:
    """Whether a reply asks, in the model's own words, to book or change something.

    Only a question counts, and only one that offers the action itself ("Shall I book it?",
    "Would you like me to move it?"); a question about which option ("Which time would you
    like?", "Would you like the morning or the afternoon?") is the caller's pick and is left
    alone. So is the usual-first confirm ("Back on Saturday's list for your usual Men's Haircut
    with Marcus, after 2?"): the owner wants that question asked (G-D32), and a hold before the
    caller accepts their usual is refused anyway (golden round 5, FX-21, WL-07: the corrective pass
    turned it into a statement)."""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if (
            sentence.rstrip().endswith("?")
            and _PROSE_ASK.search(sentence)
            and not _USUAL_FIRST.search(sentence)
        ):
            return True
    return False


SPOKEN_WORD_LIMIT: Final = 30
"""The owner's longest reply, in words."""

_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
_NUMBER_WORD = (
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen"
    r"|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy"
    r"|eighty|ninety|hundred|thousand|half|quarter)"
)
# What a caller may need to hear again: a digit or a currency sign, a day or a month, a part of the
# day, or a number word that a time or price word sits next to ("three in the afternoon", "sixty-
# five dollars", "at three", "half past twelve"). A bare "one" or "three" ("the three that came
# up", "your next one") is not one (golden run 2026-12-11: they kept every filler sentence).
_TIME_OR_PRICE = re.compile(
    r"\d|[$\u00a3\u20ac]"
    r"|\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday"
    r"|january|february|march|april|june|july|august|september|october|november|december"
    r"|today|tonight|tomorrow|yesterday|midday|noon|midnight|morning|afternoon|evening"
    r"|o'clock|o\u2019clock)\b"
    rf"|\b(?:an?|{_NUMBER_WORD}(?:-{_NUMBER_WORD})?)\s+(?:australian\s+|us\s+)?"
    r"(?:dollars?|bucks|pounds?|euros?|cents?|minutes?|mins?|hours?|km|kilometres?|kilometers?"
    r"|metres?|meters?|miles?|stars?|[ap]\.?m\b)"
    rf"|\b(?:at|from|until|till|past|to|after|before|by|around|about|between)\s+"
    rf"{_NUMBER_WORD}(?:-{_NUMBER_WORD})?\b(?!\s+(?:of|more|other|thing|place|venue|day)\b)"
    r"|\bthe\s+(?:twenty-|thirty-)?(?:first|second|third|fourth|fifth|sixth|seventh|eighth"
    r"|ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth"
    r"|eighteenth|nineteenth|twentieth|thirtieth)\b",
    re.IGNORECASE,
)
# A sentence that may report a write ("booked", "I've set the reminder"): in a turn that held or
# committed something, never dropped.
_REPORT = re.compile(
    r"\b(?:booked|confirmed|cancell?ed|moved|rescheduled|waitlist|wait list|added|removed"
    r"|deleted|saved|updated|set|reminder|all set|done"
    # What happens after a waitlist join (golden W01): "You'll get a notification if a spot opens."
    r"|notif\w*|let you know|spot opens)\b",
    re.IGNORECASE,
)
# A pure offer or courtesy: it adds nothing the caller asked for ("I can help you book your next
# one if you like.", "Those are the three that came up.", "Happy to help with anything else.").
_OFFER = re.compile(
    r"^(?:i can (?:also |still |always )?(?:help|look|check|search|find|book|try|show|do|get|"
    r"put|add|see)|i'?d be happy|i'?m happy|happy to|glad to|let me know|just let me know"
    r"|feel free|if you(?:'d)? (?:like|want|prefer)|those are|that's (?:all|everything)"
    r"|hope (?:that|this)|no worries|sure thing|of course)\b"
    r"|\bif you(?:'d| would)? (?:like|want|prefer)\.?$|\bif you'?d rather\.?$",
    re.IGNORECASE,
)
# A question an offer before it is the subject of: "Which would you like?", "Want that?".
_ASKS_ABOUT_WHAT_CAME_BEFORE = re.compile(r"^which\b|\bthat\?$", re.IGNORECASE)
_NAME_KEYS = frozenset(
    {
        "name",
        "business_name",
        "business",
        "venue",
        "staff",
        "staff_name",
        "service",
        "services",
        "matching_services",
        "title",
        "area",
        "location_name",
    }
)
_NAME_TOKEN = re.compile(r"[A-Z][\w'\u2019&.-]*")
_TOKEN_EDGE = "\"'(),;:!?\u2014\u2013-"


def _sentences(text: str) -> list[str]:
    """``text`` split into sentences; a break after an abbreviation's dot ("Sharp and Co.
    Barbers") is not one."""
    out: list[str] = []
    for piece in _SENTENCE_BREAK.split(text.strip()):
        if out and _ABBREVIATION.search(out[-1]):
            out[-1] = f"{out[-1]} {piece}"
        else:
            out.append(piece)
    return out


def _bare(token: str) -> str:
    token = token.strip(_TOKEN_EDGE)
    for suffix in ("'s", "\u2019s"):
        token = token.removesuffix(suffix)
    return token.rstrip(".")


def _names_in(value: Any, key: str | None, out: set[str]) -> None:
    if isinstance(value, Mapping):
        for k, v in value.items():
            _names_in(v, str(k), out)
    elif isinstance(value, list):
        for item in value:
            _names_in(item, key, out)
    elif isinstance(value, str) and key in _NAME_KEYS:
        out.update(t for t in (_bare(m) for m in _NAME_TOKEN.findall(value)) if len(t) > 1)


def known_names(messages: Iterable[Any]) -> frozenset[str]:
    """The capitalised words of every name a tool result in ``messages`` gave: a venue, a staff
    member, a service, an area or a calendar item's title ("Sharp", "Marcus", "Haircut").

    Only these make a capitalised word a fact for :func:`trim_spoken`: a capital at the start of a
    sentence, or on a word the model chose, names nothing the caller needs. Only structured
    results count (a JSON object or list); the caller's own words and prose results do not."""
    out: set[str] = set()
    for message in messages:
        if not isinstance(message, ToolMessage) or not isinstance(message.content, str):
            continue
        try:
            parsed = json.loads(message.content)
        except ValueError:
            continue
        _names_in(parsed, None, out)
    return frozenset(out)


def _carries_a_fact(sentence: str, names: frozenset[str]) -> bool:
    """A time, a day, a price, a distance, or a name a tool result gave: the words a caller may
    need, which a trim never drops."""
    if _TIME_OR_PRICE.search(sentence):
        return True
    return any(_bare(word) in names for word in sentence.split())


def trim_spoken(
    text: str,
    limit: int = SPOKEN_WORD_LIMIT,
    *,
    names: frozenset[str] = frozenset(),
    wrote: bool = False,
) -> str:
    """``text`` cut toward ``limit`` words by dropping whole sentences, and nothing else.

    Dropped, in this order and each last first, until the reply fits: a question that is not the
    last one; a pure offer or courtesy ("I can help you book your next one if you like.") that
    says no time or price, even when it names the venue; any other sentence with no fact in it.
    Kept always: the first sentence (the answer or the refusal itself), the last question (the one
    that ends the turn), every sentence with a time, a day, a price or a name ``names`` holds
    (:func:`known_names`), when ``wrote`` (a hold or a commit was answered this turn) every
    sentence that may report it ("booked", "set the reminder"), and an offer
    the closing question asks about ("…or find another venue. Which would you like?"). So a reply
    can stay over the limit; it never loses a fact, never reorders, and never calls a model."""
    sentences = _sentences(text)
    total = sum(len(s.split()) for s in sentences)
    if total <= limit or len(sentences) < 2:
        return text
    questions = [i for i, s in enumerate(sentences) if s.rstrip().endswith("?")]
    last_question = questions[-1] if questions else None

    def kind(index: int) -> int | None:
        """The pass that may drop sentence ``index`` (0 first), or ``None`` when it stays."""
        sentence = sentences[index]
        if index == 0 or index == last_question or (wrote and _REPORT.search(sentence)):
            return None
        if index in questions:
            return None if _carries_a_fact(sentence, names) else 0
        if _OFFER.search(sentence.strip()):
            if _TIME_OR_PRICE.search(sentence):
                return None
            following = sentences[index + 1].strip() if index + 1 < len(sentences) else ""
            if following.endswith("?") and _ASKS_ABOUT_WHAT_CAME_BEFORE.search(following):
                return None
            return 1
        return None if _carries_a_fact(sentence, names) else 2

    kinds = [kind(i) for i in range(len(sentences))]
    keep = [True] * len(sentences)
    for wanted in (0, 1, 2):
        for index in range(len(sentences) - 1, 0, -1):
            if total <= limit:
                break
            if keep[index] and kinds[index] == wanted:
                keep[index] = False
                total -= len(sentences[index].split())
    if all(keep):
        return text
    return " ".join(s for s, kept in zip(sentences, keep, strict=True) if kept)


SHORTEN_MARK: Final = "concierge_shortened"
"""``additional_kwargs`` key on a reply the shorten pass asked a rewrite for: ``{"kept": bool,
"draft": str, "rewrite": str}``, whether the rewrite went out in place of the draft, and both
texts (the rewrite empty when the model gave none). The eval harness records it on the turn
(``TurnTrace.shortened``) so a triage can see what each rewrite did (golden SD-03).

Optional keys: ``"questions": True`` when the rewrite was asked for one question only
(:data:`ONE_QUESTION_NOTE`); ``"retry": {"kept", "rewrite"}`` when the first rewrite was itself
still over the limit and a second was asked (golden round 4: BK-06, CQ-12, CR-10); ``"dropped"``,
the bare extra questions :func:`one_question` dropped in code (then possibly with no rewrite)."""

SHORTEN_NOTE: Final = (
    "Rewrite the caller's reply below so it is 30 words or fewer, spoken, in plain sentences. "
    "Keep every time, price and name it says for what you keep, keep at most three options (the "
    "first ones) of an offer, keep its closing question, and add nothing it does not say: no new "
    "time, price, name or offer. When its closing question asks the caller to pick among the "
    'items it lists, keep every item, each said shortly. Keep every "not", "can\'t" or '
    '"won\'t" it says: never turn what it cannot do into a promise. No sentence of more than '
    "three commas. If you keep fewer options than it lists, make its count say so "
    '("Two of three barbers…") or drop the count. A refusal is one sentence plus one short '
    "question. Answer with the rewritten reply only."
)
"""The one corrective rewrite asked of a reply still over :data:`SPOKEN_WORD_LIMIT` words after
:func:`trim_spoken` (code record of 2026-12-11: 37 such replies, each an answer and a question the
net must keep). Its answer is kept only when :func:`shorter_reply_kept` says so."""

_FACT_WORD = re.compile(
    r"\d+(?:[:.]\d+)?"
    rf"|\b{_NUMBER_WORD}\b"
    r"|\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march"
    r"|april|june|july|august|september|october|november|december|today|tonight|tomorrow"
    r"|morning|afternoon|evening|midday|noon|midnight)\b"
    r"|\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth"
    r"|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|twentieth"
    r"|thirtieth)\b",
    re.IGNORECASE,
)


def _facts(text: str, names: frozenset[str]) -> set[str]:
    """The times, days, prices, numbers and tool-given names ``text`` says, folded."""
    found = {m.casefold() for m in _FACT_WORD.findall(text)}
    found |= {_bare(word).casefold() for word in text.split() if _bare(word) in names}
    return found


# A count of the options a reply lists: "three barbers", "Two of the three places", "4 nearby
# salons". ``n`` is the count said; ``m`` the whole, when it says "n of m".
_COUNT = re.compile(
    rf"\b(?P<n>{_NUMBER_WORD}|\d+)\s+(?:of\s+(?:the\s+)?(?P<m>{_NUMBER_WORD}|\d+)\s+)?"
    r"(?:[a-z]+\s+)?(?:barbers|barbershops|places|venues|salons|shops|spots|clinics|studios"
    r"|providers|businesses|options|results)\b",
    re.IGNORECASE,
)


def _counts(text: str) -> list[tuple[str, str | None]]:
    """Each count of options ``text`` says, as (count, whole or ``None``), folded."""
    return [
        (m["n"].casefold(), m["m"].casefold() if m["m"] else None) for m in _COUNT.finditer(text)
    ]


_VENUE_KEYS = frozenset({"name", "business_name"})


def _venues_in(value: Any, key: str | None, out: set[str]) -> None:
    if isinstance(value, Mapping):
        for k, v in value.items():
            _venues_in(v, str(k), out)
    elif isinstance(value, list):
        for item in value:
            _venues_in(item, key, out)
    elif isinstance(value, str) and key in _VENUE_KEYS and value.strip():
        out.add(value.strip())


def known_venues(messages: Iterable[Any]) -> frozenset[str]:
    """The full name of every venue a structured tool result in ``messages`` gave ("Sharp and Co.
    Barbers"): the options a reply may list, counted by :func:`shorter_reply_kept`."""
    out: set[str] = set()
    for message in messages:
        if not isinstance(message, ToolMessage) or not isinstance(message.content, str):
            continue
        try:
            parsed = json.loads(message.content)
        except ValueError:
            continue
        _venues_in(parsed, None, out)
    return frozenset(out)


def _plain_words(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.casefold().replace("&", " and ")).split())


def _options_said(text: str, names: frozenset[str], venues: frozenset[str]) -> set[str]:
    """What of the options ``text`` names: each venue by the first two words of its name ("sharp
    and", "quickclips express"), or with no venues known, each tool-given name word."""
    if not venues:
        return {_bare(word).casefold() for word in text.split() if _bare(word) in names}
    said = f" {_plain_words(text)} "
    heads = {" ".join(_plain_words(venue).split()[:2]) for venue in venues}
    return {head for head in heads if head and f" {head} " in said}


SHORTEN_REPORT_NOTE: Final = (
    "It reports something done: keep the words that say what was done or not done (booked, "
    "requested, cancelled, moved, on the waitlist, added, not) and its service, staff member, "
    "venue, day and time."
)
"""Added to :data:`SHORTEN_NOTE` when the reply reports a write (golden CQ-02: a 49-word report
the pass used to skip). Its rewrite is kept only under :func:`shorter_reply_kept`'s ``wrote``."""

# The words that say what a write did or did not do: a report's honesty. "Not", "never" and
# "n't" read as one word, "not".
_DONE = re.compile(
    r"\b(?:booked|confirmed|requested|cancell?ed|moved|rescheduled|waitlist|wait list|added"
    r"|removed|deleted|saved|updated|unknown|pending|declined|released)\b",
    re.IGNORECASE,
)
_NOT = re.compile(r"\b(?:not|never)\b|n['\u2019]t\b", re.IGNORECASE)
_PRICE_WORDS = re.compile(
    r"[$\u00a3\u20ac]\s?\d[\d,.]*"
    r"|\b[\w-]+\s+(?:australian\s+|us\s+)?(?:dollars?|bucks|pounds?|euros?)\b",
    re.IGNORECASE,
)
# A venue's kind of place, not the place: a report may say "Sharp and Co" for "Sharp and Co.
# Barbers".
_VENUE_KIND_WORDS = frozenset(
    {"co", "barbers", "barber", "barbershop", "lounge", "salon", "studio", "spa", "clinic"}
)
# A part of the day beside a clock time a report already says ("ten in the morning"): "ten" is the
# fact a rewrite keeps (golden WL-04: "Saturday between ten and two").
_PART_OF_DAY = frozenset({"morning", "afternoon", "evening"})


def _honesty(text: str) -> set[str]:
    """What ``text`` says was done or not done, folded: {"booked"}, {"cancelled", "not"}."""
    found = {
        m.casefold().replace("canceled", "cancelled").replace("wait list", "waitlist")
        for m in _DONE.findall(text)
    }
    if _NOT.search(text):
        found.add("not")
    return found


def _committed_facts(draft: str, names: frozenset[str]) -> set[str]:
    """The facts of the sentences of ``draft`` that say what was done (a service, staff member,
    venue, day and time), with no price and no venue-kind word: what a rewrite must keep."""
    facts: set[str] = set()
    for sentence in _sentences(draft):
        if _DONE.search(sentence):
            facts |= _facts(_PRICE_WORDS.sub(" ", sentence), names)
    return facts - _VENUE_KIND_WORDS - _PART_OF_DAY


_WEEKDAY = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.IGNORECASE
)
# A closing question that asks to pick one of the things the reply lists: "Which one?", "Which do
# you want to move?" (golden CA-03).
_WHICH = re.compile(r"^\s*(?:so\s+)?which\b", re.IGNORECASE)
# The most commas one sentence may carry before a rewrite is refused for adding them (golden CL-03,
# Q04's list rule).
_MOST_COMMAS = 3


# Refusal modals: keeping one keeps the refusal when a draft stacks two ("I can't give a ballpark
# ... and I won't guess", golden PT-02 r2). Factual negations ("doesn't", "isn't", "not") still
# survive on their own.
_REFUSAL_NEGATIONS = frozenset(
    {
        "can't",
        "cannot",
        "can not",
        "couldn't",
        "could not",
        "won't",
        "will not",
        "wouldn't",
        "would not",
    }
)


def _negations(text: str) -> list[str]:
    """The negating words ``text`` says, as said ("can't", "not"), folded."""
    return [
        re.sub(r"\s+", " ", word.casefold().replace("\u2019", "'"))
        for word in re.findall(
            r"\b(?:can\s*not|(?:could|will|would)\s+not)\b|[\w']*n['\u2019]t\b|\b(?:not|never)\b",
            text,
            re.IGNORECASE,
        )
    ]


def _commas(text: str) -> int:
    return max((sentence.count(",") for sentence in _sentences(text)), default=0)


def _pick_items(draft: str, names: frozenset[str]) -> set[str]:
    """What a rewrite must keep of ``draft`` when its closing question asks the caller to pick
    among the items it lists (golden round 5, FX-11; CA-03 "Tuesday, Wednesday or Friday"): the
    facts the question itself lists with "or", or, for a "which…?" over the reply's list, every
    weekday the reply names. Empty when the closing question picks nothing."""
    sentences = _sentences(draft)
    if not sentences or not sentences[-1].rstrip().endswith("?"):
        return set()
    question = sentences[-1]
    # A list joined by "or" inside the question, with an item on each side ("Tuesday, Wednesday
    # or Friday?"); never a leading "Or should I check Tuesday?". "One" is a pronoun here far more
    # often than an item ("or a new one?").
    parts = re.split(r"(?<=\S)\s+or\s+", question.strip(), maxsplit=0, flags=re.IGNORECASE)
    if len(parts) > 1:
        items = [_facts(part, names) - _PART_OF_DAY - {"one"} for part in parts]
        if items[-1] and items[-2]:
            return set().union(*items)
    if _WHICH.search(question):
        days = {day.casefold() for day in _WEEKDAY.findall(draft)}
        return days if len(days) > 1 else set()
    return set()


def rewrite_refused(
    draft: str,
    rewrite: str,
    names: frozenset[str],
    venues: frozenset[str] = frozenset(),
    *,
    wrote: bool = False,
    longest: int | None = None,
    one_question: bool = False,
) -> str | None:
    """Why the shorten pass's ``rewrite`` may not go out in place of ``draft``, in a few words the
    retry is told ("you dropped Friday"), or ``None`` when it may: :func:`shorter_reply_kept`."""
    rewrite = rewrite.strip()
    if not rewrite:
        return "you gave no rewrite"
    if longest is None and len(rewrite.split()) >= len(draft.split()):
        return f"it was not shorter than the reply's {len(draft.split())} words"
    if longest is not None and len(rewrite.split()) > longest:
        return f"it was over {longest} words"
    if one_question and questions_in(rewrite) > 1:
        return "it asked more than one question"
    if draft.rstrip().endswith("?") and not rewrite.endswith("?"):
        return "it dropped the closing question"
    # A negation the draft says is never lost (golden PT-11: "I can't promise it" was dropped and
    # the reply read as a promise), whether or not the reply reports a write. A stacked extra
    # refusal modal ("can't ... and I won't guess", golden PT-02 r2) may go when a refusal negation
    # is still kept.
    kept_negations = set(_negations(rewrite))
    kept_refusal = bool(kept_negations & _REFUSAL_NEGATIONS)
    lost = [
        word
        for word in dict.fromkeys(_negations(draft))
        if word not in kept_negations and not (kept_refusal and word in _REFUSAL_NEGATIONS)
    ]
    if lost:
        return f'you dropped "{lost[0]}": keep what the reply says is not so'
    # Every item of a pick stays (golden CA-03: Friday dropped from "Tuesday, Wednesday or Friday").
    missing = sorted(_pick_items(draft, names) - _facts(rewrite, names))
    if missing:
        return (
            f"you dropped {', '.join(missing)}: the question asks the caller to pick, so keep "
            "every item"
        )
    # A sentence pushed to a long list of commas (golden CL-03: a fourth comma, Q04).
    if _commas(rewrite) > max(_MOST_COMMAS, _commas(draft)):
        return "a sentence has four or more commas: split it or say less"
    drafted = _facts(draft, names)
    said = _facts(rewrite, names)
    counted = {n for n, _ in _counts(draft)}
    for n, whole in _counts(rewrite):
        if whole is not None and whole in counted:
            said.discard(n)  # "two of three": the part of a whole the draft counted
        elif (
            whole is None
            and n in counted
            and _options_said(rewrite, names, venues) < _options_said(draft, names, venues)
        ):
            return f'it still says "{n}" with fewer of the options'
    if wrote and _honesty(rewrite) != _honesty(draft):
        return "it changed what it says was done or not done"
    if wrote and not _committed_facts(draft, names) <= _facts(rewrite, names):
        lost_facts = sorted(_committed_facts(draft, names) - _facts(rewrite, names))
        return f"you dropped {', '.join(lost_facts)} from what was done"
    added = sorted(said - drafted)
    if added:
        return f"it says {', '.join(added)}, which the reply does not"
    return None


def shorter_reply_kept(
    draft: str,
    rewrite: str,
    names: frozenset[str],
    venues: frozenset[str] = frozenset(),
    *,
    wrote: bool = False,
    longest: int | None = None,
    one_question: bool = False,
) -> bool:
    """Whether the shorten pass's ``rewrite`` may go out in place of ``draft``: it is shorter, it
    says no time, day, price, number or tool-given name (:func:`known_names`) the draft did not,
    and when the draft ended on a question so does the rewrite. Anything else keeps the draft.

    A count of options must stay true (golden SD-03: "Three barbers have free time…" kept while
    the list was cut to two names). A rewrite that names fewer of the draft's names and still says
    the draft's count ("three barbers") is refused; one that says "two of three" (the whole the
    draft said) or drops the count is not, and its "two" is not a new number. ``venues``
    (:func:`known_venues`) are the options counted; with none, the tool-given name words are.

    With ``wrote`` (the reply reports a hold or a commit answered this turn, golden CQ-02), the
    rewrite must also say exactly what the draft says was done or not done (booked, requested,
    cancelled, not…) and keep every committed fact of the sentences that say it: service, staff
    member, venue, day and time (a price may go: the readback said it).

    ``longest``: the rewrite was asked for one question only (:data:`ONE_QUESTION_NOTE`) of a draft
    within the length limit, so it need not be shorter, only within ``longest`` words. With
    ``one_question``, a rewrite that still asks more than one question is refused.

    Golden round 5 (FX-11), whatever the reply reports: a rewrite that loses a negation the draft
    says ("can't", "won't", "not") is refused (PT-11); when the closing question asks the caller
    to pick among the items the reply lists, every item stays (CA-03); and a rewrite that pushes a
    sentence to four or more commas is refused (CL-03). :func:`rewrite_refused` says why."""
    return (
        rewrite_refused(
            draft,
            rewrite,
            names,
            venues,
            wrote=wrote,
            longest=longest,
            one_question=one_question,
        )
        is None
    )


def questions_in(text: str) -> int:
    """How many questions ``text`` asks: its question marks, as the owner's golden set counts
    them (Q02: one question per reply)."""
    return text.count("?")


ONE_QUESTION_NOTE: Final = (
    "Rewrite the caller's reply below so it asks ONE question only, as its last sentence, in 30 "
    "words or fewer, spoken. Say every other part as a statement, keep every time, price and "
    "name it says, and add nothing it does not say: no new time, price, name or offer. Make the "
    'one question a proposal a yes can answer ("Marcus is free Monday at three. Want that?"), '
    "or the pick between the times it offers. Answer with the rewritten reply only."
)
"""The one corrective rewrite asked of a reply that asks more than one question (golden round 4:
Q02 failures went from 1 to 12, mostly "Your usual with Marcus at Sharp and Co.? He's free at 3.
Which suits?"). Kept only under :func:`shorter_reply_kept` with ``one_question``."""

ONE_QUESTION_EXTRA: Final = (
    "It also asks more than one question: keep only one, as its last sentence, and say the rest "
    "as statements."
)
"""Added to :data:`SHORTEN_NOTE` when a reply is both too long and asks more than one question:
one rewrite answers both."""

# A closing question that carries nothing of its own: "Which suits?", "Book it?", "Want that?".
_BARE_QUESTION_WORDS: Final = 5


def one_question(text: str, names: frozenset[str] = frozenset()) -> tuple[str, list[str]]:
    """``text`` with its bare extra questions dropped, and the questions dropped.

    A reply asks one question (the owner's rule, Q02). Round 4's usual-first confirm often came
    out as two: "Your usual with Marcus at Sharp and Co.? He's free at 3. Which suits?". Here a
    question of at most five words that carries no fact (:func:`_carries_a_fact`: no time, day,
    price or tool-given name), and is not the reply's first sentence, is dropped, last first,
    while the reply still asks more than one. What is left says the same facts, and asks the
    question that carries them. Nothing else changes; no model is called. A reply whose extra
    questions all carry something is left for the rewrite (:data:`ONE_QUESTION_NOTE`)."""
    if questions_in(text) <= 1:
        return text, []
    sentences = _sentences(text)
    asked = questions_in(text)
    keep = [True] * len(sentences)
    dropped: list[str] = []
    for index in range(len(sentences) - 1, 0, -1):
        if asked <= 1:
            break
        sentence = sentences[index].strip()
        if (
            sentence.endswith("?")
            and questions_in(sentence) == 1
            and len(sentence.split()) <= _BARE_QUESTION_WORDS
            and not _carries_a_fact(sentence, names)
        ):
            keep[index] = False
            dropped.insert(0, sentence)
            asked -= 1
    if not dropped:
        return text, []
    return " ".join(s for s, kept in zip(sentences, keep, strict=True) if kept), dropped


# A draft glued to a second one with no space: "…to 2:30pm.Tomorrow you have…" (CA-05).
_GLUE = re.compile(r"[.!?](?=[A-Z])")
_SAME_OPENING = 4


def _opening(text: str) -> list[str]:
    return [w.strip(_TOKEN_EDGE).casefold() for w in text.split()[:_SAME_OPENING]]


def one_draft(text: str) -> str:
    """``text``, or its last draft when it is two drafts of one reply glued together.

    Golden run 2026-12-11 (CA-05): "Tomorrow you have a reminder … from 2:00 to 2:30pm.Tomorrow
    you have a reminder … from two to half past two in the afternoon." A sentence end with no space
    after it, followed by words that open the reply again (its first four), is a second draft; the
    later one is the one the model settled on. Anything else is left exactly as it is."""
    head = _opening(text)
    if len(head) < _SAME_OPENING:
        return text
    for match in reversed(list(_GLUE.finditer(text))):
        rest = text[match.end() :]
        if _opening(rest) == head:
            return rest.strip()
    return text


def reply_text(content: str | list[Any]) -> str:
    """A reply's words from its content, with text blocks never glued without a space.

    ``AIMessage.text`` joins a list of text blocks with nothing between them, so a provider that
    answers in two blocks (text, reasoning, text) reads "…2:30pm.Tomorrow you have…". Blocks are
    joined with a space here; when a later block opens the way an earlier one did it is a second
    draft of the same reply, and only the last such draft is kept."""
    if isinstance(content, str):
        return content
    texts = [
        block if isinstance(block, str) else str(block.get("text") or "")
        for block in content
        if isinstance(block, str) or (isinstance(block, Mapping) and block.get("type") == "text")
    ]
    texts = [t.strip() for t in texts if t and t.strip()]
    if len(texts) < 2:
        return texts[0] if texts else ""
    for index in range(len(texts) - 1, 0, -1):
        if any(_opening(texts[index]) == _opening(t) for t in texts[:index]):
            return " ".join(texts[index:])
    return " ".join(texts)
