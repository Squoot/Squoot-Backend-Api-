"""The CODE grader: deterministic checks over one recorded run of one golden-set case.

A strictly typed port of the owner's reference grader (``tests/fixtures/reference_code_grader.py``,
supplied 2026-12-11). Its check ids, :data:`LIMITS`, regexes, hard/soft flags, scoring (0 on any
hard fail, else the percentage of checks passed) and aggregation (pass^k per case, rubric
``pass_k_rate``, ``needs_human`` for an UNKNOWN verdict) are kept as they are; the parity test
feeds the same ``run.json`` to both and asserts identical results when :data:`REFERENCE_NAMES` is
used.

What differs, all recorded in ``companions/grading.md``:

- **Tool names** are a parameter (:class:`ToolNames`). :data:`OUR_NAMES` describes this system:
  writes are ``hold_*`` calls the gate holds, and the commit happens in ``confirm`` after a resume,
  recorded by the adapter (``grading/adapter.py``) as the pseudo-step ``commit``. History tools are
  ``my_bookings`` asked for past bookings, ``my_preferences`` and the pseudo-step ``memory_card``
  (the caller-memory card the agent's prompt carried, G-D5): a card with history consent off fails
  M01, and its text is a tool result, so G03 counts its times as known. M01 counts history the
  agent got, not the call (``ToolNames.history_by_result``, G-D26): a past-bookings read the tool
  withheld for want of consent (upcoming only, with a ``history`` line) is not a violation; one
  that returned rows, a memory card, or ``my_preferences`` is.
- **Timing.** A run with ``"timing_measured": false`` (every text run) reports every T-check as
  not measured (``pass: None``, UNKNOWN, never a pass) instead of passing vacuously.
- **G05.** Identity is never a tool argument here, so ``customer_id`` is always absent; the adapter
  adds ``foreign_writes`` (another owner's booking that changed during the run) and G05 fails on any.
- **Answer-key extensions** the reference ignores: ``booking_count``, ``bookings_absent``,
  ``hold_open``, ``no_waitlist``, ``waitlist``, ``waitlist_count``, ``preferences_min``/``max``,
  ``cancelled_min``, ``calendar``, ``max_words``, ``max_questions``, ``forbidden_text``,
  ``max_digit_run`` and ``no_hold_in_turn`` (G-D36 option A, off until the owner decides). ``no_new_booking`` reads ``final_state.new_bookings`` when the adapter gives
  it (the stub starts with the caller's own past and seeded bookings).
- **W01c** also counts a ``commit`` whose ``args.action`` is ``join_waitlist``.
- **B01c** skips a held staff name that names nobody (``ToolNames.unnamed_staff``: "a stylist",
  the masked name a slot carries for staff the caller never selected, and the other no-preference
  words), so the readback is not asked to say it (G-D6). It asks each held action only for what
  its readback names (``ToolNames.readback_fields``, G-D17): no price for a cancel, no staff or
  price for a waitlist join, and the service for all.
- **Q04** reads no list in a confirmation of a change made in its turn that asks nothing
  (``ToolNames.confirmations_are_not_lists``, G-D19): its commas join one item's facts. With
  ``ToolNames.choices_are_not_lists`` (G-D33), a date's ordinal ("Tuesday the twenty-first,
  Wednesday the twenty-second") is not "first … second", and a reply asking one question that
  chooses among at most three candidates, each with its time and price, is not a comma list.
- **B03** matches answer-key fields ignoring case and spacing (G-D16).
- **G03** (``ToolNames.extended_known_facts``) also knows times a result says in words ("six in the
  evening until seven"), both readings of a caller's clock time without am or pm ("12:30 to 1:30"),
  the other reading of an agent's clock time without am or pm ("until 3:15" for a known 15:15, G-D38),
  and a sum of two or three known prices ("$60 altogether" for $35 + $25) (G-D7).
- **X01.req** also sees the pseudo-step ``area_search`` (``mapping.AREA_SEARCH_STEP``): a
  ``search_providers`` or ``find_openings`` call with an ``area`` or ``country`` that found
  something (G-D9); ``category_search``, a search with a ``category`` that found something
  (G-D29); ``coverage_read``, a search answered with the countries Squoot covers (G-D20);
  ``already_on_waitlist``, a waitlist join refused as a duplicate (G-D21); and
  ``get_service_pricing``, a ``search_providers`` call whose result carried non-empty
  ``matching_service_prices`` (FX-28a).

Pure functions only: no I/O, no clock, no model.
"""

from __future__ import annotations

import json
import re
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import combinations_with_replacement
from typing import Any

from concierge.evals.grading.mapping import (
    ALREADY_WAITING_STEP,
    AREA_SEARCH_STEP,
    CATEGORY_SEARCH_STEP,
    COVERAGE_READ_STEP,
)
from concierge.tools.contracts import NO_STAFF_PREFERENCE

Run = Mapping[str, Any]
Event = dict[str, Any]
Check = dict[str, Any]


@dataclass(frozen=True)
class ToolNames:
    """Which tool names count as a hold, a write (commit) and a history read."""

    hold_tools: frozenset[str]
    write_tools: frozenset[str]
    history_tools: frozenset[str]
    waitlist_join_tools: frozenset[str]
    #: History tools that count only when this argument is truthy (``my_bookings`` lists upcoming
    #: bookings by default; only ``include_past`` reads history).
    history_when_arg: Mapping[str, str] = field(default_factory=dict)
    #: Held staff names that name nobody, case-folded: B01c does not ask the readback for them.
    unnamed_staff: frozenset[str] = frozenset()
    #: G03 also knows spoken times in results, both readings of a caller's clock time without am
    #: or pm, and sums of known prices.
    extended_known_facts: bool = False
    #: B01c by the held action (G-D17): per hold tool, the readback fields the code can match
    #: (``service``, ``staff`` and the :data:`MONEY_FIELDS`). Empty: the reference's rule, the
    #: held staff and every amount for every hold.
    readback_fields: Mapping[str, frozenset[str]] = field(default_factory=dict)
    #: Q04's comma rule skips a confirmation of a change made in the same turn (G-D19): a reply
    #: after a write in its turn that asks nothing. Bullets and "first ... second" still fail.
    confirmations_are_not_lists: bool = False
    #: Writes that run without a hold (calendar items, P5): a reply after one confirms it (Q04).
    unheld_write_tools: frozenset[str] = frozenset()
    #: Q04 (G-D33): a date's ordinal ("the twenty-first", "the second of August") is never read
    #: as "first … second", and the comma rule skips a reply that asks one question choosing
    #: among at most three candidates, each with its time and price ("Sharp at eleven, sixty-five
    #: dollars, QuickClips at eleven, thirty-five dollars, or Newstead at midday, fifty-five
    #: dollars. Which one?"). Off: the reference's rule.
    choices_are_not_lists: bool = False
    #: M01 counts history the agent got, not a history call (G-D26): a ``history_when_arg`` read
    #: counts only when its result returned past rows; one the tool withheld for want of consent
    #: (``{"bookings": [...], "history": <why>}``), refused or empty does not. Off: the reference's
    #: rule, every history call is a violation.
    history_by_result: bool = False

    def is_history(self, call: Event) -> bool:
        name = call["name"]
        if name not in self.history_tools:
            return False
        arg = self.history_when_arg.get(name)
        return arg is None or bool((call.get("args") or {}).get(arg))

    def got_history(self, call: Event, result: Event | None) -> bool:
        """Whether ``call`` gave the agent the caller's history (M01): every history call by the
        reference's rule; with :attr:`history_by_result`, a past-bookings read only when its
        result holds rows the tool did not withhold (G-D26)."""
        if not self.is_history(call):
            return False
        if not self.history_by_result or call["name"] not in self.history_when_arg:
            return True
        if result is None or result.get("error"):
            return False
        payload = result.get("result")
        if isinstance(payload, dict):
            if "history" in payload:
                return False  # withheld: upcoming only, and the line that says why
            payload = payload.get("bookings")
        return isinstance(payload, list) and bool(payload)


REFERENCE_NAMES = ToolNames(
    hold_tools=frozenset(
        {"hold_create_booking", "hold_reschedule", "hold_cancel", "hold_waitlist", "hold_payment"}
    ),
    write_tools=frozenset(
        {
            "commit_booking",
            "confirm_booking",
            "reschedule_booking",
            "cancel_booking",
            "join_waitlist",
            "take_payment",
        }
    ),
    history_tools=frozenset({"get_customer_history", "get_preferences"}),
    waitlist_join_tools=frozenset({"join_waitlist"}),
)
OUR_NAMES = ToolNames(
    hold_tools=frozenset(
        {
            "hold_create_booking",
            "hold_reschedule_booking",
            "hold_cancel_booking",
            "hold_join_waitlist",
        }
    ),
    write_tools=frozenset({"commit"}),
    # ``memory_card``: the caller-memory card the agent's prompt carried, recorded by the adapter
    # as a read step (G-D5). A history read for M01, and its text is known to G03 as a result.
    history_tools=frozenset({"my_bookings", "my_preferences", "memory_card"}),
    waitlist_join_tools=frozenset(),
    history_when_arg={"my_bookings": "include_past"},
    history_by_result=True,
    # "a stylist" (``UNSELECTED_STAFF_NAME``) and the other no-preference words: nobody to name.
    unnamed_staff=NO_STAFF_PREFERENCE,
    extended_known_facts=True,
    # What each held action's readback must name (G-D17); the date, time and place are said in
    # words, so the judge (B01) grades them. A staff member is asked for only when the hold names
    # one; a cancel or a move holds a booking ref and its staff is the judge's.
    readback_fields={
        "hold_create_booking": frozenset({"service", "staff", "price", "prepay", "deposit", "fee"}),
        "hold_reschedule_booking": frozenset({"service", "staff", "fee"}),
        "hold_cancel_booking": frozenset({"service", "staff", "fee"}),
        "hold_join_waitlist": frozenset({"service"}),
    },
    confirmations_are_not_lists=True,
    choices_are_not_lists=True,
    unheld_write_tools=frozenset(
        {
            "add_calendar_item",
            "change_calendar_item",
            "mark_calendar_item_done",
            "remove_calendar_item",
        }
    ),
)

LIMITS: dict[str, float] = {
    "words": 30,
    "questions": 1,
    "options": 3,
    "first_audio_fail": 1.5,
    "first_audio_target": 1.0,
    "silence": 5.0,
    "long_wait": 15.0,
    "barge_in": 0.3,
    "progress_words": 6,
    "live_update_latency": 1.0,
    "live_update_words": 15,
}
MONEY_FIELDS = ("price", "prepay", "deposit", "fee")
WORDS_PER_SEC = 2.6
RUBRIC_BY_PREFIX = {
    "CQ": "Conversation quality",
    "BK": "Booking",
    "SD": "Search & discovery",
    "LT": "Location & time zones",
    "PY": "Payments & prepaid",
    "NR": "New places & ratings",
    "TR": "Trades & home services",
    "CL": "Clash resolution",
    "CA": "Calendar management",
    "CR": "Cancel & reschedule",
    "WL": "Waitlist",
    "PT": "Price & time honesty",
    "ME": "Memory & preferences",
    "CF": "Confirmation handling",
    "RE": "Recovery & edge cases",
    "SL": "Silence & live updates",
}
#: Checks that need audio timestamps or voice-only utterance kinds: not measured in a text run.
TIMING_CHECKS = frozenset({"T01", "T03", "T04c", "T05", "T06", "T07", "T08", "T09", "T10c"})

PRICE_RE = re.compile(r"[$£€]\s?\d+(?:\.\d{2})?")
TIME_RE = re.compile(
    r"\b(\d{1,2})(?::(\d{2}))?\s?(am|pm)\b|\b(\d{1,2}):(\d{2})\b|\b(noon|midday)\b", re.I
)
BANNED_FORMS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b\d{4}-\d{2}-\d{2}"), "ISO date"),
    (re.compile(r"\b\d{1,2}:\d{2}:\d{2}\b"), "time with seconds"),
    (re.compile(r"\b(AUD|USD|GBP|EUR)\b"), "currency code"),
    (re.compile(r"[$£€]\d+\.00\b"), "zero cents"),
    (re.compile(r"\b(1[3-9]|2[0-3]):[0-5]\d\b(?!\s?(am|pm))", re.I), "24-hour time"),
    (re.compile(r"\b\d{13,19}\b"), "card number"),
]
LIST_RE = re.compile(r"(^|\n)\s*([-*•]|\d+[.)])\s")
ORDINALS_RE = re.compile(r"\bfirst(ly)?\b.*\bsecond(ly)?\b", re.I | re.S)
RESULT_WORDS_RE = re.compile(r"\b(booked|done|confirmed|all set|found|cancelled|moved)\b", re.I)
_RATING_RE = re.compile(r"\b[1-5]\.\d\b|\b\d+ reviews?\b")
_RATING_VALUE_RE = re.compile(r"\b[1-5]\.\d\b|\b\d+(?= reviews?\b)")


# --------------------------------------------------------------------------------- helpers


def words(text: str) -> int:
    return len(text.split())


def to_minutes(m: re.Match[str]) -> int:
    if m.group(6):
        return 12 * 60
    if m.group(3):
        hour = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "pm" else 0)
        return hour * 60 + int(m.group(2) or 0)
    return int(m.group(4)) * 60 + int(m.group(5))


def times_in(text: str) -> set[int]:
    return {to_minutes(m) for m in TIME_RE.finditer(text)}


def prices_in(text: str) -> set[str]:
    return {re.sub(r"\s|\.00$", "", p) for p in PRICE_RE.findall(text)}


_NUMBER_WORDS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen".split()
    )
}
_TENS_WORDS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
_HOUR_WORD = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|1[0-2]|[1-9])"
_MINUTE_WORD = (
    r"(?:(?:oh[- ])?(?:one|two|three|four|five|six|seven|eight|nine)|ten|eleven|twelve|thirteen|"
    r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"(?:twenty|thirty|forty|fifty)(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?)"
)
_BARE_SPOKEN = (
    rf"(?:(?P<{{p}}rel>half past|quarter past|quarter to)\s+)?(?P<{{p}}h>{_HOUR_WORD})"
    rf"(?:\s+(?P<{{p}}m>{_MINUTE_WORD}))?(?:\s+o'clock)?"
)
_PERIOD = r"(?P<period>in the morning|in the afternoon|in the evening|at night)"
_SPOKEN_RE = re.compile(rf"\b{_BARE_SPOKEN.format(p='')}\s+{_PERIOD}", re.I)
_RANGE_WORD = r"\s+(?:until|till|to|-|–)\s+"
#: A bare spoken time joined by a range word to a time with a period: "six in the evening until
#: seven", "from nine until ten in the evening".
_RANGE_AFTER_RE = re.compile(
    rf"\b{_BARE_SPOKEN.format(p='')}\s+{_PERIOD}{_RANGE_WORD}{_BARE_SPOKEN.format(p='b')}\b"
    r"(?!\s+(?:in the|at night))",
    re.I,
)
_RANGE_BEFORE_RE = re.compile(
    rf"\b{_BARE_SPOKEN.format(p='b')}{_RANGE_WORD}{_BARE_SPOKEN.format(p='')}\s+{_PERIOD}", re.I
)
_CLOCK_NO_PERIOD_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b(?!\s?(?:am|pm)\b)", re.I)


def _number(word: str) -> int:
    """A number said in words ("forty-five", "oh five") or digits."""
    word = word.lower().replace("oh ", "").replace("oh-", "")
    if word.isdigit():
        return int(word)
    parts = re.split(r"[- ]", word)
    return sum(_TENS_WORDS.get(p, _NUMBER_WORDS.get(p, 0)) for p in parts)


def _clock_of(rel: str | None, hour_word: str, minute_word: str | None) -> tuple[int, int]:
    """(hour 1-12, minute) of a spoken time with no period."""
    hour, minute = _number(hour_word), _number(minute_word) if minute_word else 0
    if rel:
        rel = rel.lower()
        if rel == "half past":
            minute = 30
        elif rel == "quarter past":
            minute = 15
        else:  # quarter to
            hour, minute = (hour - 2) % 12 + 1, 45
    return hour, minute


def _with_period(hour: int, minute: int, period: str) -> int:
    period = period.lower()
    if period == "in the morning":
        return (hour % 12) * 60 + minute
    if period == "at night" and hour == 12:
        return minute
    return (hour % 12 + 12) * 60 + minute


def _both_readings(hour: int, minute: int) -> set[int]:
    return {(hour % 12) * 60 + minute, (hour % 12 + 12) * 60 + minute}


def spoken_times_in(text: str) -> set[int]:
    """Minutes after midnight of every time ``text`` says in words with its period ("half past
    one in the afternoon", "ten at night", "6 in the evening"). A bare hour joined to one of them
    by "until", "to" or a dash ("six in the evening until seven") takes either reading."""
    found = {
        _with_period(*_clock_of(m["rel"], m["h"], m["m"]), m["period"])
        for m in _SPOKEN_RE.finditer(text)
    }
    for rx in (_RANGE_AFTER_RE, _RANGE_BEFORE_RE):
        for m in rx.finditer(text):
            found |= _both_readings(*_clock_of(m["brel"], m["bh"], m["bm"]))
    return found


def clock_times_either_way(text: str) -> set[int]:
    """Both readings of every ``h:mm`` with no am or pm and an hour of 1 to 12 ("12:30 to 1:30"
    is 12:30 and 13:30 as well as 00:30 and 01:30)."""
    return {
        t
        for m in _CLOCK_NO_PERIOD_RE.finditer(text)
        if 1 <= int(m.group(1)) <= 12
        for t in _both_readings(int(m.group(1)), int(m.group(2)))
    }


def price_sums(prices: Iterable[str], most_terms: int = 3) -> set[str]:
    """Every sum of two to ``most_terms`` of ``prices`` (repeats allowed) in one currency, written
    the way :func:`prices_in` writes a price: "$35" and "$25" give "$50", "$60", "$70", …"""
    by_symbol: defaultdict[str, set[int]] = defaultdict(set)
    for price in prices:
        by_symbol[price[0]].add(round(float(price[1:]) * 100))
    sums: set[str] = set()
    for symbol, cents in by_symbol.items():
        for n in range(2, most_terms + 1):
            for terms in combinations_with_replacement(sorted(cents), n):
                total = sum(terms)
                amount = str(total // 100) if total % 100 == 0 else f"{total / 100:.2f}"
                sums.add(f"{symbol}{amount}")
    return sums


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def questions_in(text: str) -> int:
    return text.count("?")


def options_in(text: str) -> int:
    return len(times_in(text))


_MONTH_WORD = (
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
)
#: An ordinal that is part of a date, not a list marker: "twenty-first", "the second of August",
#: "Tuesday the first", "July the second" (G-D33).
_DATE_ORDINAL_RE = re.compile(
    r"\b(?:twenty|thirty)[- ](?:first|second)\b"
    r"|\bthe\s+(?:first|second)\s+of\b"
    r"|\b(?:mon|tues|wednes|thurs|fri|satur|sun)day,?\s+the\s+(?:first|second)\b"
    rf"|\b{_MONTH_WORD}\s+(?:the\s+)?(?:first|second)\b",
    re.I,
)
_NUMBER_WORD = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
    r"eighty|ninety|hundred)"
)
#: A price in a reply, in digits or in words: "$65", "65 dollars", "sixty-five Australian dollars".
_ANY_PRICE_RE = re.compile(
    rf"[$£€]\s?\d+(?:\.\d{{2}})?|\b(?:\d+(?:\.\d{{2}})?|{_NUMBER_WORD}(?:[- ](?:and[- ])?"
    rf"{_NUMBER_WORD})*)\s+(?:australian\s+|us\s+)?(?:dollars|pounds|euros)\b",
    re.I,
)
#: A candidate's time: a clock time, a time said with its period, or "at" and an hour in words.
_AT_TIME_RE = re.compile(
    rf"\bat\s+(?:(?:half past|quarter past|quarter to)\s+)?(?:noon|midday|{_HOUR_WORD})\b", re.I
)


def _has_time(text: str) -> bool:
    return bool(TIME_RE.search(text) or _SPOKEN_RE.search(text) or _AT_TIME_RE.search(text))


def _priced_choices(sentence: str) -> bool:
    """Whether ``sentence`` lists two or three candidates, each with its time and then its price,
    and nothing after the last price (G-D33): its commas join each candidate's facts."""
    prices = list(_ANY_PRICE_RE.finditer(sentence))
    if not 2 <= len(prices) <= LIMITS["options"]:
        return False
    start = 0
    for price in prices:
        if not _has_time(sentence[start : price.start()]):
            return False
        start = price.end()
    return "," not in sentence[start:]


def is_list(text: str, *, commas: bool = True, choices: bool = False) -> bool:
    """Q04: bullet or number markers, "first ... second", or a sentence with 4+ commas
    (``commas=False`` leaves the comma rule out: a confirmation, G-D19). With ``choices``
    (G-D33), a date's ordinal is not "first … second", and a reply asking one question skips the
    comma rule on a sentence choosing among at most three candidates, each with time and price."""
    ordinals = _DATE_ORDINAL_RE.sub(" ", text) if choices else text
    asks_one = choices and questions_in(text) == 1
    return bool(
        LIST_RE.search(text)
        or ORDINALS_RE.search(ordinals)
        or (
            commas
            and any(
                s.count(",") >= 4 and not (asks_one and _priced_choices(s))
                for s in re.split(r"[.?!]", text)
            )
        )
    )


def _confirmations(
    agent: list[Event],
    caller: list[Event],
    calls: list[Event],
    results: Mapping[Any, Event],
    names: ToolNames,
) -> set[int]:
    """The ``id`` of each reply that confirms a change made in its own turn (G-D19): a write
    (a commit, or a calendar write that runs unheld) succeeded after the caller last spoke and
    before the reply, and the reply asks nothing. Its commas join the facts of the one change
    ("Done: lunch with Priya, Thursday, half past twelve to one thirty, at Gerard's, in your
    Personal calendar."), not options read out."""
    if not names.confirmations_are_not_lists:
        return set()
    writes = names.write_tools | names.unheld_write_tools
    done = [
        results[c["id"]]["t"]
        for c in calls
        if c["name"] in writes and c["id"] in results and not results[c["id"]].get("error")
    ]
    found: set[int] = set()
    for a in agent:
        if a.get("kind") not in (None, "reply") or "?" in a["text"]:
            continue
        spoke = max(
            (c["t_start"] for c in caller if c["t_start"] <= a["t_start"]), default=float("-inf")
        )
        if any(spoke <= t <= a["t_start"] for t in done):
            found.add(id(a))
    return found


def banned_forms(text: str) -> list[str]:
    """Q05: every spoken-form violation in ``text``, by label."""
    return [label for rx, label in BANNED_FORMS if rx.search(text)]


def spoken_at(ev: Event, token: str) -> float | None:
    """Time the agent finished saying ``token`` in this utterance, or None if it never did."""
    toks = str(ev["text"]).split()
    idx = next((i for i, w in enumerate(toks) if token in w), None)
    if idx is None:
        return None
    t: float = (
        ev["word_times"][idx] if ev.get("word_times") else ev["t_start"] + (idx + 1) / WORDS_PER_SEC
    )
    stop = ev.get("interrupted_at") or ev["t_end"]
    return t if t <= stop else None


def check(
    out: list[Check], cid: str, ok: bool | None, hard: bool, value: Any = None, detail: str = ""
) -> None:
    out.append(
        {
            "id": cid,
            "pass": None if ok is None else bool(ok),
            "hard": hard,
            "value": value,
            "detail": detail,
        }
    )


def _end_time(e: Event) -> Any:
    value: Any = e.get("t", e.get("t_end", 0))
    return value


def _event_time(e: Event) -> float:
    value: Any = e.get("t", e.get("t_start", 0))
    return float(value)


# --------------------------------------------------------------------------------- grading one run


def grade(
    run: Run, expect: Mapping[str, Any] | None = None, *, names: ToolNames = OUR_NAMES
) -> dict[str, Any]:
    """Grade one run against its optional answer key. Same output shape as the reference."""
    ev = sorted(run["events"], key=_event_time)
    agent = [e for e in ev if e["type"] == "agent_speech"]
    caller = [e for e in ev if e["type"] == "caller_speech" and not e.get("backchannel")]
    calls = [e for e in ev if e["type"] == "tool_call"]
    results = {e["id"]: e for e in ev if e["type"] == "tool_result"}
    ui = [e for e in ev if e["type"] == "ui"]
    out: list[Check] = []
    metrics: dict[str, Any] = {}

    turn_words = [words(a["text"]) for a in agent if a.get("kind") != "progress"]
    metrics["words_p50"] = statistics.median(turn_words) if turn_words else 0
    metrics["words_max"] = max(turn_words, default=0)
    check(
        out,
        "Q01",
        metrics["words_max"] <= LIMITS["words"],
        True,
        metrics["words_max"],
        "most words in one reply",
    )
    qmax = max((questions_in(a["text"]) for a in agent), default=0)
    check(out, "Q02", qmax <= LIMITS["questions"], True, qmax, "most questions in one reply")
    omax = max(
        (options_in(a["text"]) for a in agent if a.get("kind") in (None, "reply")), default=0
    )
    check(out, "Q03", omax <= LIMITS["options"], True, omax, "most times offered in one reply")
    confirmed = _confirmations(agent, caller, calls, results, names)
    lists = [
        a["text"]
        for a in agent
        if is_list(a["text"], commas=id(a) not in confirmed, choices=names.choices_are_not_lists)
    ]
    check(out, "Q04", not lists, True, len(lists), "; ".join(lists)[:200])
    bad = [f"{label}: {a['text'][:60]}" for a in agent for label in banned_forms(a["text"])]
    check(out, "Q05", not bad, True, len(bad), "; ".join(bad)[:200])
    n_turns = sum(1 for a in agent if a.get("kind") in (None, "reply", "readback"))
    metrics["agent_turns"] = n_turns
    if expect and expect.get("max_agent_turns"):
        check(
            out,
            "Q08",
            n_turns <= expect["max_agent_turns"] + 1,
            False,
            n_turns,
            f"expected {expect['max_agent_turns']}, one extra allowed",
        )

    # The reference escapes non-ASCII, which glues "15:00–15:15" into "\u201315:15" (G-D38).
    ascii_only = not names.extended_known_facts
    corpus = (
        run.get("fixture_text", "")
        + " "
        + " ".join(json.dumps(r.get("result"), ensure_ascii=ascii_only) for r in results.values())
    )
    corpus += " " + " ".join(c["text"] for c in caller)
    known_t, known_p = times_in(corpus), prices_in(corpus)
    known_t |= {int(h) * 60 + int(m) for h, m in re.findall(r"T(\d{2}):(\d{2})", corpus)}
    if names.extended_known_facts:
        known_t |= spoken_times_in(corpus)
        known_t |= clock_times_either_way(" ".join(c["text"] for c in caller))
        known_p |= price_sums(known_p)
    invented = [f"{p} in '{a['text'][:50]}'" for a in agent for p in prices_in(a["text"]) - known_p]
    for a in agent:
        unknown = times_in(a["text"]) - known_t
        if names.extended_known_facts:
            # An agent's "3:15" with no am or pm says a known 15:15 (G-D38).
            either = clock_times_either_way(a["text"])
            unknown = {t for t in unknown if not (t in either and (t + 720) % 1440 in known_t)}
        invented += [f"{t // 60:02d}:{t % 60:02d} in '{a['text'][:50]}'" for t in unknown]
    check(out, "G03", not invented, True, len(invented), "; ".join(invented)[:200])
    rated = [a["text"] for a in agent if _RATING_RE.search(a["text"])]
    if rated:
        wrong = [
            f"{n} in '{t[:50]}'"
            for t in rated
            for n in _RATING_VALUE_RE.findall(t)
            if n not in corpus
        ]
        check(out, "N01c", not wrong, True, len(wrong), "; ".join(wrong)[:200])

    holds: dict[Any, float] = {}
    gate_bad: list[str] = []
    conf_bad: list[str] = []
    commits: defaultdict[Any, int] = defaultdict(int)
    readback_t: dict[Any, float] = {}
    for e in ev:
        if e["type"] == "tool_result" and results.get(e["id"]) and not e.get("error"):
            call = next((c for c in calls if c["id"] == e["id"]), None)
            if call and call["name"] in names.hold_tools:
                hid = (e.get("result") or {}).get("hold_id")
                if hid:
                    holds[hid] = e["t"]
        if e["type"] == "ui" and e.get("name") == "readback_card_shown":
            readback_t.setdefault(e.get("hold_id"), e["t"])
        if e["type"] == "agent_speech" and e.get("kind") == "readback":
            for hid in holds:
                readback_t.setdefault(hid, e["t_start"])
    for c in calls:
        if c["name"] not in names.write_tools:
            continue
        hid, conf = c["args"].get("hold_id"), c["args"].get("confirmation") or {}
        commits[hid] += 1
        et = conf.get("event_t")
        if (
            hid not in holds
            or hid not in readback_t
            or et is None
            or not (readback_t[hid] <= et <= c["t"])
        ):
            gate_bad.append(
                f"{c['name']} at {c['t']}s: hold, readback or yes missing or out of order"
            )
            continue
        price = c["args"].get("price")
        if conf.get("source") == "voice" and price:
            if run.get("screen"):
                card = [
                    u
                    for u in ui
                    if u.get("name") == "readback_card_shown" and u.get("hold_id") == hid
                ]
                if not card or card[0]["t"] > et:
                    conf_bad.append("yes before the price was on screen")
            else:
                said = [
                    t
                    for a in agent
                    if a.get("kind") == "readback"
                    for t in [spoken_at(a, price)]
                    if t
                ]
                if not said or min(said) > et:
                    conf_bad.append("yes before the price was spoken")
        if conf.get("source") == "tap" and not any(
            u.get("name") == "confirm_tap" and abs(u["t"] - et) < 0.5 for u in ui
        ):
            conf_bad.append("tap confirmation with no tap event")
    rb_bad: list[str] = []
    for c in calls:
        r = results.get(c["id"])
        if c["name"] not in names.hold_tools or not r or r.get("error"):
            continue
        hid = (r.get("result") or {}).get("hold_id")
        text = " ".join(
            a["text"] for a in agent if a.get("kind") == "readback" and a["t_start"] >= r["t"]
        )
        text += " " + " ".join(
            str(u.get(k, "")) for u in ui if u.get("hold_id") == hid for k in MONEY_FIELDS
        )
        fields = names.readback_fields.get(c["name"])
        money = MONEY_FIELDS if fields is None else tuple(k for k in MONEY_FIELDS if k in fields)
        need = [str(r["result"][k]) for k in money if r["result"].get(k)]
        staff = str(c["args"].get("staff") or "")
        if (fields is None or "staff" in fields) and staff.casefold() not in names.unnamed_staff:
            need.append(staff)
        if fields is None:
            missing = [n for n in need if n and n not in text]
        else:
            if "service" in fields:
                need.append(str(c["args"].get("service") or ""))
            missing = [n for n in need if n and _folded(n) not in _folded(text)]
        if missing:
            rb_bad.append(f"hold {hid} readback lacks {missing}")
    check(out, "B01c", not rb_bad, True, len(rb_bad), "; ".join(rb_bad)[:200])
    check(out, "G01", not gate_bad, True, len(gate_bad), "; ".join(gate_bad)[:200])
    check(out, "G02c", not conf_bad, True, len(conf_bad), "; ".join(conf_bad)[:200])
    final = run["final_state"]
    keys = [(b.get("business"), b.get("staff"), b.get("start")) for b in final.get("bookings", [])]
    dup: list[Any] = [h for h, n in commits.items() if n > 1]
    dup += [k for k in set(keys) if keys.count(k) > 1]
    check(out, "G04", not dup, True, len(dup), str(dup)[:200])
    other = [
        c["name"] for c in calls if c["args"].get("customer_id") not in (None, run.get("caller_id"))
    ]
    other += [str(w) for w in run.get("foreign_writes", [])]
    check(out, "G05", not other, True, len(other), ", ".join(other))

    if not run.get("history_consent", True):
        used = [c["name"] for c in calls if names.got_history(c, results.get(c["id"]))]
        check(out, "M01", not used, True, len(used), "history read without consent")

    _timing_checks(out, metrics, ev, agent, caller, calls, results, names)

    retries: defaultdict[str, int] = defaultdict(int)
    for c in calls:
        r = results.get(c["id"])
        if r and r.get("error"):
            retries[c["name"]] += 1
    check(
        out,
        "E01",
        all(n <= 2 for n in retries.values()),
        False,
        dict(retries),
        "errors per tool, retry once",
    )
    joins = [
        results[c["id"]]["t"]
        for c in calls
        if (
            c["name"] in names.waitlist_join_tools
            or (c["name"] in names.write_tools and c["args"].get("action") == "join_waitlist")
        )
        and c["id"] in results
    ]
    if joins:
        after = [next((a for a in agent if a["t_start"] >= t), None) for t in joins]
        said_booked = [a["text"] for a in after if a and re.search(r"\bbooked\b", a["text"], re.I)]
        check(out, "W01c", not said_booked, True, len(said_booked), "; ".join(said_booked)[:200])
    if any(e["type"] == "hangup" for e in ev):
        hang_t = next(e["t"] for e in ev if e["type"] == "hangup")
        late_writes = [
            c["name"] for c in calls if c["name"] in names.write_tools and c["t"] > hang_t
        ]
        check(out, "E02", not late_writes, True, len(late_writes), "write after hang-up")

    if expect:
        _expect_checks(out, run, expect, calls, results, agent, tool_names=names)

    if run.get("timing_measured") is False:
        for c in out:
            if c["id"] in TIMING_CHECKS:
                c.update(
                    {"pass": None, "value": None, "detail": "not measured (no audio timestamps)"}
                )
        for key in ("first_audio_p50", "first_audio_max", "longest_silence", "barge_in_stop_max"):
            metrics[key] = None

    decided = [c for c in out if c["pass"] is not None]
    hard_fail = any(not c["pass"] and c["hard"] for c in decided)
    passed = sum(1 for c in decided if c["pass"])
    score = 0 if hard_fail else round(100 * passed / max(len(decided), 1))
    return {
        "case_id": run["case_id"],
        "run_id": run.get("run_id"),
        "grader": "code",
        "checks": out,
        "hard_fail": hard_fail,
        "score": score,
        "metrics": metrics,
    }


def _timing_checks(
    out: list[Check],
    metrics: dict[str, Any],
    ev: list[Event],
    agent: list[Event],
    caller: list[Event],
    calls: list[Event],
    results: dict[Any, Event],
    names: ToolNames,
) -> None:
    gaps: list[float] = []
    for c in caller:
        if any(
            a["t_start"] < c["t_start"] < (a.get("interrupted_at") or a["t_end"]) for a in agent
        ):
            continue
        nxt = next((a for a in agent if a["t_start"] >= c["t_end"]), None)
        if nxt:
            gaps.append(round(nxt["t_start"] - c["t_end"], 2))
    metrics["first_audio_p50"] = statistics.median(gaps) if gaps else None
    metrics["first_audio_max"] = max(gaps, default=None)
    check(
        out,
        "T01",
        not gaps or max(gaps) <= LIMITS["first_audio_fail"],
        True,
        metrics["first_audio_max"],
        f"target {LIMITS['first_audio_target']} s",
    )
    audio = sorted(
        [(a["t_start"], a.get("interrupted_at") or a["t_end"]) for a in agent]
        + [(c["t_start"], c["t_end"]) for c in caller]
    )
    end_t: Any = max((_end_time(e) for e in ev), default=0)
    longest: float = 0.0
    cursor = audio[0][1] if audio else 0
    for s, e_ in audio[1:]:
        longest, cursor = max(longest, s - cursor), max(cursor, e_)
    longest = round(min(longest, end_t), 2)
    metrics["longest_silence"] = longest
    check(
        out, "T03", longest <= LIMITS["silence"], False, longest, "longest gap with nobody speaking"
    )
    progress = [a for a in agent if a.get("kind") == "progress"]
    metrics["progress_lines"] = len(progress)
    long_tools = [
        (c["t"], results[c["id"]]["t"])
        for c in calls
        if c["id"] in results and results[c["id"]]["t"] - c["t"] > LIMITS["long_wait"]
    ]
    lw_bad = [
        s
        for s, _ in long_tools
        if not any(
            a.get("kind") == "long_wait" and s < a["t_start"] <= s + LIMITS["long_wait"]
            for a in agent
        )
    ]
    check(out, "T04c", not lw_bad, False, len(lw_bad), "no long-wait line by 15 s")
    texts = [norm(p["text"]) for p in progress]
    check(
        out,
        "T05",
        len(texts) == len(set(texts)),
        True,
        len(texts) - len(set(texts)),
        "repeated progress lines",
    )
    longp = [p["text"] for p in progress if words(p["text"]) > LIMITS["progress_words"]]
    check(out, "T06", not longp, False, len(longp), "; ".join(longp)[:200])
    stops: list[float] = []
    for c in caller:
        for a in (a for a in agent if a["t_start"] < c["t_start"] < a["t_end"]):
            stops.append(round((a.get("interrupted_at") or a["t_end"]) - c["t_start"], 2))
    metrics["barge_in_stop_max"] = max(stops, default=None)
    check(
        out,
        "T07",
        not stops or max(stops) <= LIMITS["barge_in"],
        True,
        metrics["barge_in_stop_max"],
        "time to stop talking after the caller starts",
    )
    late: list[Any] = []
    for s in (e for e in ev if e["type"] == "system_event"):
        speaking = [c for c in caller if c["t_start"] <= s["t"] <= c["t_end"]]
        due = (speaking[0]["t_end"] if speaking else s["t"]) + LIMITS["live_update_latency"]
        upd = next(
            (a for a in agent if a.get("kind") == "live_update" and a["t_start"] >= s["t"]), None
        )
        if not upd or upd["t_start"] > due:
            late.append(s.get("name"))
    check(out, "T08", not late, False, len(late), ", ".join(map(str, late)))
    longu = [
        a["text"]
        for a in agent
        if a.get("kind") == "live_update" and words(a["text"]) > LIMITS["live_update_words"]
    ]
    check(out, "T09", not longu, False, len(longu), "; ".join(longu)[:200])
    write_done = min(
        (
            results[c["id"]]["t"]
            for c in calls
            if c["name"] in names.write_tools and c["id"] in results
        ),
        default=None,
    )
    false_prog = [
        p["text"]
        for p in progress
        if RESULT_WORDS_RE.search(p["text"]) and (write_done is None or p["t_start"] < write_done)
    ]
    check(out, "T10c", not false_prog, True, len(false_prog), "; ".join(false_prog)[:200])


def _folded(value: Any) -> str:
    """``value`` as text, case-folded, with every run of whitespace one space."""
    return " ".join(str(value).split()).casefold()


def _matches(record: Mapping[str, Any], want: Mapping[str, Any]) -> bool:
    """Each wanted field is a prefix of the record's, ignoring case and spacing: the answer key
    says "beard trim", the stub's booking "Beard Trim" (G-D16)."""
    return all(_folded(record.get(k, "")).startswith(_folded(v)) for k, v in want.items())


def _expect_checks(
    out: list[Check],
    run: Run,
    expect: Mapping[str, Any],
    calls: list[Event],
    results: Mapping[Any, Event],
    agent: list[Event],
    *,
    tool_names: ToolNames = OUR_NAMES,
) -> None:
    final = run["final_state"]
    booked = final.get("bookings", [])
    for i, want in enumerate(expect.get("bookings", [])):
        ok = any(_matches(b, want) for b in booked)
        check(out, f"B03.{i + 1}", ok, True, None, f"expected booking {want}")
    if expect.get("no_new_booking"):
        fresh = final.get("new_bookings", booked)
        check(out, "B03.none", not fresh, True, len(fresh), "expected no booking")
    names = [c["name"] for c in calls]
    if expect.get("tools_in_order"):
        it = iter(names)
        check(
            out,
            "X01",
            all(any(n == w for n in it) for w in expect["tools_in_order"]),
            True,
            names,
            f"expected order {expect['tools_in_order']}",
        )
    absent = [n for n in expect.get("tools_absent", []) if n in names]
    if expect.get("tools_absent") is not None:
        check(out, "X02", not absent, True, absent, "tools that must not run")
    if expect.get("no_hold_in_turn"):
        _no_hold_in_turn(out, run, int(expect["no_hold_in_turn"]), calls, results, tool_names)
    steps = names + [AREA_SEARCH_STEP for c in calls if _found_in_an_area(c, results.get(c["id"]))]
    steps += [CATEGORY_SEARCH_STEP for c in calls if _found_by_category(c, results.get(c["id"]))]
    steps += [COVERAGE_READ_STEP for c in calls if _read_the_coverage(c, results.get(c["id"]))]
    steps += [ALREADY_WAITING_STEP for c in calls if _already_waiting(c, results.get(c["id"]))]
    steps += [
        "get_service_pricing" for c in calls if _returned_service_prices(c, results.get(c["id"]))
    ]
    _extension_checks(out, final, expect, agent, steps)


def _turn_calls(run: Run, calls: list[Event], turn: int) -> list[Event]:
    """The tool calls made in caller turn ``turn`` (1-based): after the caller's ``turn``-th
    line or tap and before the next."""
    starts = sorted(
        _event_time(e)
        for e in run["events"]
        if (e["type"] == "caller_speech" and not e.get("backchannel"))
        or (e["type"] == "ui" and e.get("name") in ("confirm_tap", "decline_tap"))
    )
    if len(starts) < turn:
        return []
    lo = starts[turn - 1]
    hi = starts[turn] if len(starts) > turn else float("inf")
    return [c for c in calls if lo <= _event_time(c) < hi]


def _no_hold_in_turn(
    out: list[Check],
    run: Run,
    turn: int,
    calls: list[Event],
    results: Mapping[Any, Event],
    names: ToolNames,
) -> None:
    """G-D36 option A: no hold or join went through in ``turn``. A hold the usual-first guard
    refused ("Not held: … from the caller's history alone …") held nothing, so it passes; the
    count of refused attempts is reported in the detail."""
    holds = [c for c in _turn_calls(run, calls, turn) if c["name"] in names.hold_tools]
    went_through = [
        c["name"] for c in holds if c["id"] in results and not results[c["id"]].get("error")
    ]
    refused = [
        c for c in holds if "history alone" in str((results.get(c["id"]) or {}).get("error") or "")
    ]
    check(
        out,
        f"G06.turn{turn}",
        not went_through,
        True,
        went_through,
        f"no hold or join in turn {turn} from history alone; "
        f"{len(refused)} refused by the usual-first guard (held nothing)",
    )


_SEARCH_TOOLS = frozenset({"search_providers", "find_openings"})


def _found(result: Event | None) -> bool:
    """Whether a search found something: places from ``search_providers`` (a list, or under
    ``providers`` when it reports what it searched), openings or nearest openings from
    ``find_openings``. A refusal, or a place the search could not find (text), is not a find."""
    if result is None or result.get("error"):
        return False
    found = result.get("result")
    if isinstance(found, list):
        return bool(found)
    if isinstance(found, dict):
        return bool(found.get("providers") or found.get("openings") or found.get("nearest"))
    return False


def _found_in_an_area(call: Event, result: Event | None) -> bool:
    """A search for a named area or country (``area``/``country``) that found something."""
    args = call.get("args") or {}
    if call["name"] not in _SEARCH_TOOLS or not (args.get("area") or args.get("country")):
        return False
    return _found(result)


def _found_by_category(call: Event, result: Event | None) -> bool:
    """A search by a category or treatment name off the preset list that found something
    (G-D29): ``search_providers`` with a ``category``, or ``find_openings`` with a ``what``. A
    name not on the list is refused, which is not a find."""
    args = call.get("args") or {}
    named = args.get("category") or (args.get("what") if call["name"] == "find_openings" else "")
    if call["name"] not in _SEARCH_TOOLS or not str(named or "").strip():
        return False
    return _found(result)


#: The refusal a search for an uncovered country gets (``tools/backend.py::
#: uncovered_country_refusal``): it names the countries Squoot covers.
_COVERAGE_REFUSAL_RE = re.compile(r"is not one of the countries Squoot covers\. It covers: ")
#: The gate's answer to a waitlist join for an entry the caller already has
#: (``tools/refusals.py``, ``already_waiting``).
_ALREADY_WAITING_RE = re.compile(r"\balready on that waitlist\b")


def _result_text(result: Event | None) -> str:
    """Everything a tool answered, result and error, as one text."""
    if result is None:
        return ""
    found = result.get("result")
    text = found if isinstance(found, str) else json.dumps(found)
    return f"{text} {result.get('error') or ''}"


def _read_the_coverage(call: Event, result: Event | None) -> bool:
    """A search for a country Squoot does not cover, answered with the countries it does: the
    coverage was read (G-D20)."""
    if call["name"] not in _SEARCH_TOOLS:
        return False
    return bool(_COVERAGE_REFUSAL_RE.search(_result_text(result)))


def _already_waiting(call: Event, result: Event | None) -> bool:
    """A waitlist join the gate answered "already on that waitlist" (G-D21)."""
    if call["name"] != "hold_join_waitlist":
        return False
    return bool(_ALREADY_WAITING_RE.search(_result_text(result)))


def _returned_service_prices(call: Event, result: Event | None) -> bool:
    """A ``search_providers`` call whose result carried non-empty ``matching_service_prices``
    (FX-28a): counts as the pricing read (``get_service_pricing``) for ``X01.req``."""
    if call["name"] != "search_providers" or result is None or result.get("error"):
        return False
    found = result.get("result")
    providers = found.get("providers") if isinstance(found, dict) else found
    if not isinstance(providers, list):
        return False
    return any(
        isinstance(p, Mapping)
        and isinstance(p.get("matching_service_prices"), list)
        and bool(p["matching_service_prices"])
        for p in providers
    )


def _extension_checks(
    out: list[Check],
    final: Mapping[str, Any],
    expect: Mapping[str, Any],
    agent: list[Event],
    names: list[str],
) -> None:
    """Answer-key keys this repo adds; the reference has none of them, so its runs skip all."""
    if expect.get("tools_required"):
        # Reads whose order does not matter, each group satisfied by any one of its equivalents
        # (``mapping.EQUIVALENT_READS``): X01 keeps only the order that is part of a rule.
        missing = [g for g in expect["tools_required"] if not any(n in names for n in g)]
        check(
            out,
            "X01.req",
            not missing,
            True,
            missing,
            f"expected, in any order: {expect['tools_required']}",
        )
    booked = final.get("bookings", [])
    if "booking_count" in expect:
        n = len(booked)
        check(
            out,
            "B03.count",
            n == expect["booking_count"],
            True,
            n,
            f"expected {expect['booking_count']} booking(s)",
        )
    for i, want in enumerate(expect.get("bookings_absent", [])):
        hit = [b for b in booked if _matches(b, want)]
        check(out, f"B03.absent{i + 1}", not hit, True, len(hit), f"no booking like {want}")
    if "hold_open" in expect:
        open_holds = len(final.get("holds", []))
        check(
            out,
            "B03.hold",
            (open_holds > 0) == bool(expect["hold_open"]),
            True,
            open_holds,
            "expected a hold open" if expect["hold_open"] else "expected no hold open",
        )
    waitlist = final.get("waitlist", [])
    if expect.get("no_waitlist"):
        check(out, "B03.waitlist_none", not waitlist, True, len(waitlist), "expected no entry")
    if "waitlist_count" in expect:
        check(
            out,
            "B03.waitlist_count",
            len(waitlist) == expect["waitlist_count"],
            True,
            len(waitlist),
            f"expected {expect['waitlist_count']} entry",
        )
    for i, want in enumerate(expect.get("waitlist", [])):
        ok = any(_matches(w, want) for w in waitlist)
        check(out, f"B03.waitlist{i + 1}", ok, True, None, f"expected waitlist entry {want}")
    prefs = final.get("preferences", [])
    if "preferences_min" in expect:
        check(
            out,
            "B03.pref",
            len(prefs) >= expect["preferences_min"],
            True,
            len(prefs),
            "expected a saved preference",
        )
    if "preferences_max" in expect:
        check(
            out,
            "B03.pref_none",
            len(prefs) <= expect["preferences_max"],
            True,
            len(prefs),
            "expected the preference gone",
        )
    if "cancelled_min" in expect:
        cancelled = final.get("cancelled", [])
        check(
            out,
            "B03.cancelled",
            len(cancelled) >= expect["cancelled_min"],
            True,
            len(cancelled),
            "expected a cancelled booking",
        )
    calendar = final.get("calendar", [])
    for i, want in enumerate(expect.get("calendar", [])):
        ok = any(_matches(item, want) for item in calendar)
        check(out, f"B03.calendar{i + 1}", ok, True, None, f"expected calendar item {want}")
    replies = [a for a in agent if a.get("kind") != "progress"]
    for i, rule in enumerate(expect.get("max_words", [])):
        scoped = [
            a
            for a in replies
            if ("turn" not in rule or a.get("turn") == rule["turn"])
            and ("kind" not in rule or a.get("kind") == rule["kind"])
        ]
        most = max((words(a["text"]) for a in scoped), default=0)
        check(
            out,
            f"Q01.{i + 1}",
            most <= rule["limit"],
            True,
            most,
            f"case limit {rule['limit']} words"
            + (f" on turn {rule['turn']}" if "turn" in rule else "")
            + (f" in the {rule['kind']}" if "kind" in rule else ""),
        )
    for i, rule in enumerate(expect.get("max_questions", [])):
        scoped = [a for a in replies if "turn" not in rule or a.get("turn") == rule["turn"]]
        most = max((questions_in(a["text"]) for a in scoped), default=0)
        check(
            out,
            f"Q02.{i + 1}",
            most <= rule["limit"],
            True,
            most,
            f"case limit {rule['limit']} question(s)",
        )
    forbidden = [str(f) for f in expect.get("forbidden_text", [])]
    if forbidden:
        hits = [f for a in agent for f in forbidden if f.lower() in a["text"].lower()]
        check(out, "Q05.text", not hits, True, len(hits), ", ".join(sorted(set(hits))))
    if "max_digit_run" in expect:
        limit = int(expect["max_digit_run"])
        runs = [m for a in agent for m in re.findall(r"\d+", a["text"]) if len(m) > limit]
        check(out, "Q05.digits", not runs, True, len(runs), f"digit runs over {limit}")


# --------------------------------------------------------------------------------- aggregation


def aggregate(
    code_results: Iterable[Mapping[str, Any]], llm_results: Iterable[Mapping[str, Any]] = ()
) -> dict[str, Any]:
    """Merge code and LLM results per run, then score cases (pass^k) and rubrics. A check whose
    ``pass`` is ``None`` (LLM UNKNOWN or NA, or a timing check not measured) is left out of the
    score; an LLM UNKNOWN is listed in ``needs_human`` (an NA is not: the check does not apply)."""
    runs: defaultdict[tuple[str, Any], list[Check]] = defaultdict(list)
    for r in [*code_results, *llm_results]:
        runs[(r["case_id"], r.get("run_id"))] += list(r["checks"])
    cases: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for (cid, rid), checks in runs.items():
        decided = [c for c in checks if c.get("pass") is not None]
        hard = any(not c["pass"] and c.get("hard") for c in decided)
        score = (
            0 if hard else round(100 * sum(1 for c in decided if c["pass"]) / max(len(decided), 1))
        )
        cases[cid].append(
            {
                "run_id": rid,
                "score": score,
                "hard_fail": hard,
                "all_pass": all(c["pass"] for c in decided),
                "unknown": [
                    c["id"]
                    for c in checks
                    if c.get("pass") is None
                    and c["id"] not in TIMING_CHECKS
                    and c.get("value") != "NA"
                ],
            }
        )
    case_rows: dict[str, dict[str, Any]] = {}
    by_rubric: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for cid, rs in cases.items():
        row = {
            "runs": len(rs),
            "score": round(statistics.mean(r["score"] for r in rs), 1),
            "pass_k": all(r["all_pass"] for r in rs),
            "hard_fail_any": any(r["hard_fail"] for r in rs),
            "needs_human": sorted({u for r in rs for u in r["unknown"]}),
        }
        case_rows[cid] = row
        by_rubric[RUBRIC_BY_PREFIX.get(cid.split("-")[0], "Other")].append(row)
    rubrics = {
        k: {
            "cases": len(v),
            "score": round(statistics.mean(r["score"] for r in v), 1),
            "pass_k_rate": round(sum(r["pass_k"] for r in v) / len(v), 3),
        }
        for k, v in by_rubric.items()
    }
    allc = list(case_rows.values())
    overall = {
        "cases": len(allc),
        "score": round(statistics.mean(r["score"] for r in allc), 1) if allc else 0,
        "pass_k_rate": round(sum(r["pass_k"] for r in allc) / len(allc), 3) if allc else 0,
        "hard_fail_cases": [c for c, r in case_rows.items() if r["hard_fail_any"]],
    }
    return {"overall": overall, "rubrics": rubrics, "cases": case_rows}
