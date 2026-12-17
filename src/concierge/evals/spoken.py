"""Spoken length per reply type: how many words each agent turn makes the caller listen to, by
what the turn has to do.

The Q09 judge check (tone and brevity) raised 35 of the 71 judge flags in the 2026-12-14 baseline.
Before it is tuned this says how long replies are, per job::

    uv run python -m concierge.evals spoken RECORD.json [--csv turns.csv]

**Counting.** A *turn* is one scripted caller input and the agent's answer to it, as ``--trace``
records it (``scenario_outcomes[i].traces.repetitions[j].turns[k]``, ``transcript.py``). What the
caller hears in a turn is its ``reply`` (the text as it went out, after the brain's own shortening)
or, when the turn ends on the confirm gate, the read-back in its ``confirm_interrupt`` gate event:
the backend's own summary, since the model's text in that turn is not spoken. A turn that says
nothing at all (a model error ended it) is left out and counted. Words are whitespace-separated
tokens (:func:`concierge.evals.grading.code.words`, the Q01 check's own count) and "over" is more
than that check's limit (:data:`WORD_LIMIT`, 30). Seconds are
``words / SPEECH_WORDS_PER_SECOND`` — an ESTIMATE. No audio was measured. (The code grader keeps
the owner's 2.6 words a second, ``code.WORDS_PER_SEC``, to order events that have no word
timestamps.)

**The six types.** One per turn, by the first rule that applies. A recorded fact decides wherever
the record has one (the gate's events, the tools' results, the brain's options line); only what is
left is read off the wording, and the wording rules read English.

1. ``readback`` — the turn ends with a held write awaiting the caller's yes. Read off
   ``turns[].gate[].event``: ``confirm_interrupt`` (the gate read the held write back; ``basis``
   ``readback``) or ``unclear`` (the answer was neither yes nor no and the same hold is still
   open; the model's re-ask is what was said; ``basis`` ``re-ask``).
2. ``completion`` — a change was made in this turn and the reply is the first one after it.
   ``gate[].event == "commit"`` (a held write committed after the yes; ``basis`` ``commit``), or a
   write that runs without the gate succeeded in this turn (``passes[].tool_calls[]`` whose
   ``name`` is a calendar or preference write and whose ``result`` is not empty and not the
   tool's refusal, which opens ``"Not <done>: …"``; ``basis`` ``unheld write``). The grader counts
   those writes as writes too (``code.ToolNames.unheld_write_tools``, G-D19).
3. ``offer`` — the caller is given something to pick or take. By fact: ``turns[].options_instead``
   is there when the brain sent its own options line in place of a draft that named one time or
   service out of several the caller never picked (``caller_pick.py``; ``basis`` ``options line``).
   By wording: the reply asks and says a time, by the grader's own time patterns (``basis``
   ``time``); or, failing rule 4, it asks in a turn where a search, an availability check or
   ``find_openings`` came back with options (``basis`` ``found options``). A reply that says no
   and then offers times is an ``offer``: the choice is what the caller has to act on.
4. ``refusal`` — the reply voices a negative (can't, not, no, nothing, unavailable, "can only",
   …; ``basis`` ``voiced negative``) — unless the gate says the caller has just declined a held
   write (``gate[].event == "released"`` whose ``detail`` opens "The user declined."): the reply
   then only acknowledges it and is ``other`` (``basis`` ``decline acknowledged``). A reply that
   says no and then names the nearest opening without asking anything ("Monday at 7am is
   unavailable. The closest opening is Monday at 9am.") is a ``refusal`` too: nothing is put to
   the caller to take.
5. ``question`` — the reply asks and none of the above (``basis`` ``asks``). A bare pick between
   names with no time ("Marcus or Jade?") lands here, and so does a follow-up that asks the
   caller to pick from what an earlier turn showed ("All three options are near your location.
   Which works for you?"): this turn's own results hold no options.
6. ``other`` — the rest: answers and statements that ask nothing (``basis`` ``statement``).

**Q09 cross-tab.** The judge grades Q09 once per repetition, so a FAIL is tied to turns by its
evidence: a turn is ``FAIL`` when a Q09 FAIL's evidence quotes it (each quoted fragment found in
what the turn said, compared as the judge's own evidence check compares), ``PASS`` when its
repetition was judged and no FAIL quotes it, and unlabelled when it was not judged. A type's Q09
FAIL rate is the share of its judged turns a FAIL quotes; every turn of a repetition whose Q09
failed is also counted, quoted or not. A FAIL that quotes no turn is counted and reported on its
own. Read off ``scenario_outcomes[].golden[].run_id == "rep-<n>"`` → ``judge.checks[]`` with
``id == "Q09"`` and ``pass``.

Nothing here calls a model or the network: it reads a finished record, and needs the turn
transcripts, so a record written without ``--trace`` has nothing to classify (the command says so
and exits 2). The run record's own pooled metrics are left as they were: adding these numbers to
them changes the bytes of every new record, untraced ones included, which the record format's
byte-for-byte regression test (``test_eval_trace_report.py``) fails on.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from concierge.evals.grading.code import LIMITS, _has_time, words
from concierge.evals.grading.mapping import HOLD_TOOLS, WRITE_TOOLS
from concierge.evals.metrics import percentile

if TYPE_CHECKING:
    from concierge.evals.records import RunRecord, ScenarioOutcome

#: Words a second a caller is assumed to hear. An ESTIMATE for want of measured audio: every
#: "seconds" figure here is ``words`` divided by it.
SPEECH_WORDS_PER_SECOND: Final = 2.5

#: The longest reply the Q01 check allows; a turn over it is "over".
WORD_LIMIT: Final = int(LIMITS["words"])

#: How many of the longest turns the report lists.
LONGEST_SHOWN: Final = 15

# Gate events (``transcript.py``) that carry a fact a type is read off.
_CONFIRM_INTERRUPT: Final = "confirm_interrupt"
_UNCLEAR: Final = "unclear"
_COMMIT: Final = "commit"
_RELEASED: Final = "released"
#: How ``confirm``'s answer opens when the caller declined the held write (``graph.py``).
_DECLINED: Final = "The user declined."

#: Reads whose non-empty result is a list of places or times the caller may choose among.
OPTION_READS: Final = frozenset({"search_providers", "get_availability", "find_openings"})
#: Writes that run without the gate (``mapping.WRITE_TOOLS`` less the ``hold_*`` tools).
UNHELD_WRITES: Final = frozenset(WRITE_TOOLS) - frozenset(HOLD_TOOLS)

# A calendar or preference write's refusal opens with what was not done: "Not saved:", "Not
# changed:", "Not deleted:", "Not forgotten:", "Not saved yet:".
_REFUSED_LEAD: Final = re.compile(r"^Not [a-z' ]+:", re.IGNORECASE)
# A transcript result gist that is a list ("3 result(s): …").
_LIST_GIST: Final = re.compile(r"^(\d+) result\(s\)")
# The list counts a gist of a JSON object opens with ("{days: 3} …", "{providers: 0} …").
_COUNTS_GIST: Final = re.compile(r"^\{([^{}]*)\}")
_COUNT: Final = re.compile(r":\s*(\d+)\b")
# A clock time said bare, the forms the grader's patterns leave out (they read "at half past
# twelve", "half past twelve in the afternoon" and "at three", not "Half past twelve or three?",
# "One or three Friday afternoon?" or "9, 10 or 11 on Monday morning?"): a relative hour, or two
# or more hours joined by "or", "and" or commas — in words, or in digits, where the list must be
# all twelve or under (so no two prices joined by "or", and no day numbers: "July 21, 22 and 24")
# — unless what follows says they are something else ("one or two days", "65, 55 or 35 Australian
# dollars", "9, 10 or 11 kilometres away").
_SPOKEN_HOUR: Final = "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
_BARE_TIME: Final = re.compile(
    rf"(?:\b(?:half past|quarter past|quarter to)\s+(?:{_SPOKEN_HOUR})\b"
    rf"|\b(?:{_SPOKEN_HOUR})\s*(?:,\s*(?:{_SPOKEN_HOUR})\s*)*(?:or|and)\s*(?:{_SPOKEN_HOUR})\b"
    r"|\b(?:1[0-2]|[1-9])\s*(?:,\s*(?:1[0-2]|[1-9])\s*)+(?:or|and)\s*(?:1[0-2]|[1-9])\b)"
    r"(?!\s*(?:of|more|other|percent|%|km|kilometres|kilometers|metres|miles|australian"
    r"|dollars?|pounds?|euros?|minutes?|min\b|hours?|days?|weeks?|months?|years?|times?|people"
    r"|person|things)\b)",
    re.IGNORECASE,
)
# A voiced negative. ``\w+n't`` reads every contraction (don't, doesn't, isn't, couldn't …).
_NEGATIVE: Final = re.compile(
    r"\b(?:not|never|no|nothing|nobody|no one|none|neither|nor|unavailable|unable"
    r"|cannot|can not|will not|would not|shall not|should not|must not)\b"
    r"|\b\w+n['’]t\b"
    r"|\b(?:can|could|will|would|may|must|do|does)\s+only\b|\bI only\b",
    re.IGNORECASE,
)
# "No," or "No." opening a reply answers a yes/no question ("No, I'm Squoot's AI assistant.");
# "no worries" is a courtesy. Neither voices a refusal, so neither is read as one.
_ANSWER_NO: Final = re.compile(r"^(?:no|nothing else)\b[,.!;:]\s*", re.IGNORECASE)
_COURTESY_NO: Final = re.compile(
    r"\bno (?:worries|problem|trouble|thank you|thanks)\b", re.IGNORECASE
)


class ReplyType(StrEnum):
    """What an agent turn has to do. The rule behind each is in the module docstring."""

    OFFER = "offer"
    READBACK = "readback"
    COMPLETION = "completion"
    REFUSAL = "refusal"
    QUESTION = "question"
    OTHER = "other"


#: The types in the order the report lists them.
REPLY_TYPES: Final[tuple[ReplyType, ...]] = (
    ReplyType.OFFER,
    ReplyType.READBACK,
    ReplyType.COMPLETION,
    ReplyType.REFUSAL,
    ReplyType.QUESTION,
    ReplyType.OTHER,
)

Q09_PASS: Final = "PASS"
Q09_FAIL: Final = "FAIL"


# --- classifying turns ----------------------------------------------------------------------------


@dataclass(frozen=True)
class SpokenTurn:
    """One agent turn that said something."""

    turn: int
    type: ReplyType
    #: Which rule gave it that type (the ``basis`` values of the module docstring).
    basis: str
    #: What the caller heard: the reply, the read-back, or both.
    text: str
    words: int
    case: str = ""
    repetition: int | None = None
    #: :data:`Q09_PASS` or :data:`Q09_FAIL` once :func:`analyse` has read the judge's verdicts;
    #: ``""`` for a turn of a repetition that was not judged, and before :func:`analyse`.
    q09: str = ""
    #: Whether any Q09 check failed on the repetition this turn is in.
    in_q09_fail_repetition: bool = False

    @property
    def seconds(self) -> float:
        """Estimated spoken seconds: :attr:`words` over :data:`SPEECH_WORDS_PER_SECOND`."""
        return self.words / SPEECH_WORDS_PER_SECOND

    @property
    def over_limit(self) -> bool:
        return self.words > WORD_LIMIT

    @property
    def label(self) -> str:
        """``case.rep``: how the report names a turn."""
        return self.case if self.repetition is None else f"{self.case}.{self.repetition}"


def _calls(turn: Mapping[str, Any]) -> list[tuple[str, str]]:
    """``(tool name, result gist)`` of every tool call the turn made, in order
    (``turns[].passes[].tool_calls[]``)."""
    return [
        (str(call.get("name")), str(call.get("result") or "").strip())
        for step in turn.get("passes") or []
        for call in step.get("tool_calls") or []
    ]


def _found_options(result: str) -> bool:
    """Whether a result gist of an option read lists at least one place or time: a list of one or
    more (``"2 result(s): …"``) or a JSON object one of whose lists is not empty (``{days: 3} …``).
    A refusal or a note is prose, and ``"0 result(s)"`` and ``{providers: 0}`` are empty."""
    listed = _LIST_GIST.match(result)
    if listed:
        return int(listed[1]) > 0
    counts = _COUNTS_GIST.match(result)
    if counts:
        return any(int(n) > 0 for n in _COUNT.findall(counts[1]))
    return False


def _says_a_time(reply: str) -> bool:
    """Whether ``reply`` says a clock time: by the grader's own patterns (``code._has_time``:
    ``3pm``, ``15:00``, ``noon``, "six in the evening", "at three") or said bare in a choice
    (:data:`_BARE_TIME`: "half past twelve or three?", "One or three Friday afternoon?",
    "9, 10 or 11 on Monday morning?")."""
    return bool(_has_time(reply) or _BARE_TIME.search(reply))


def _voices_negative(reply: str) -> bool:
    """Whether ``reply`` says something is not, cannot or will not be done."""
    said = _COURTESY_NO.sub(" ", _ANSWER_NO.sub("", reply.strip()))
    return bool(_NEGATIVE.search(said))


def classify_turn(turn: Mapping[str, Any]) -> SpokenTurn | None:
    """The type of one recorded turn, or ``None`` when it said nothing (a model error ended it:
    no ``reply`` and no read-back). The rules are the module docstring's."""
    gate = turn.get("gate") or []
    readback = next(
        (
            str(event.get("detail") or "")
            for event in gate
            if event.get("event") == _CONFIRM_INTERRUPT
        ),
        "",
    )
    reply = str(turn.get("reply") or "")
    text = " ".join(part for part in (readback, reply) if part)
    if not text:
        return None
    events = {str(event.get("event")) for event in gate}
    calls = _calls(turn)
    asks = "?" in reply
    # The brain's options line went out in place of the model's draft (``trace.TurnTrace``).
    replaced = isinstance(turn.get("options_instead"), dict)
    kind, basis = _classify(events, calls, reply, asks, replaced)
    if kind is ReplyType.REFUSAL and any(
        event.get("event") == _RELEASED and str(event.get("detail") or "").startswith(_DECLINED)
        for event in gate
    ):
        kind, basis = ReplyType.OTHER, "decline acknowledged"
    return SpokenTurn(
        turn=int(turn.get("turn") or 0), type=kind, basis=basis, text=text, words=words(text)
    )


def _classify(
    events: set[str],
    calls: list[tuple[str, str]],
    reply: str,
    asks: bool,
    replaced: bool,
) -> tuple[ReplyType, str]:
    """The first rule that applies, in the module docstring's order: the gate's facts, the tools'
    results, the options line, then the wording."""
    if _CONFIRM_INTERRUPT in events:
        return ReplyType.READBACK, "readback"
    if _UNCLEAR in events:
        return ReplyType.READBACK, "re-ask"
    if _COMMIT in events:
        return ReplyType.COMPLETION, "commit"
    if any(
        name in UNHELD_WRITES and result and not _REFUSED_LEAD.match(result)
        for name, result in calls
    ):
        return ReplyType.COMPLETION, "unheld write"
    if replaced:
        return ReplyType.OFFER, "options line"
    if asks and _says_a_time(reply):
        return ReplyType.OFFER, "time"
    if _voices_negative(reply):
        return ReplyType.REFUSAL, "voiced negative"
    if asks and any(name in OPTION_READS and _found_options(result) for name, result in calls):
        return ReplyType.OFFER, "found options"
    if asks:
        return ReplyType.QUESTION, "asks"
    return ReplyType.OTHER, "statement"


def spoken_turns(turns: Iterable[Mapping[str, Any]]) -> list[SpokenTurn]:
    """Every turn of ``turns`` (the record's turn shape) that said something, in order."""
    said = (classify_turn(turn) for turn in turns)
    return [s for s in said if s is not None]


def repetition_turns(repetition: Mapping[str, Any]) -> list[SpokenTurn]:
    """The spoken turns of one recorded repetition (``traces.repetitions[j]``)."""
    return spoken_turns(repetition.get("turns") or [])


# --- length per type -------------------------------------------------------------------------------


@dataclass(frozen=True)
class TypeStats:
    """The length of one reply type: how many turns, and their words and estimated seconds."""

    type: str
    n: int = 0
    words_median: float | None = None
    words_p90: float | None = None
    words_max: int | None = None
    seconds_median: float | None = None
    seconds_p90: float | None = None
    seconds_max: float | None = None
    over_limit: int = 0

    @property
    def over_share(self) -> float | None:
        """The share of the type's turns over :data:`WORD_LIMIT` words."""
        return self.over_limit / self.n if self.n else None


def stats_by_type(types: Sequence[str], counts: Sequence[int]) -> dict[str, TypeStats]:
    """Length per reply type over turns of ``counts`` words, each of the type at the same index
    of ``types``. Medians and p90s by linear interpolation between ranks, like the turn latency
    (``metrics.percentile``). Every type in :data:`REPLY_TYPES` gets an entry, empty ones too."""
    grouped: dict[str, list[int]] = {kind.value: [] for kind in REPLY_TYPES}
    for kind, count in zip(types, counts, strict=True):
        grouped.setdefault(kind, []).append(count)
    out: dict[str, TypeStats] = {}
    for kind, values in grouped.items():
        seconds = [v / SPEECH_WORDS_PER_SECOND for v in values]
        out[kind] = TypeStats(
            type=kind,
            n=len(values),
            words_median=percentile(values, 50),
            words_p90=percentile(values, 90),
            words_max=max(values, default=None),
            seconds_median=percentile(seconds, 50),
            seconds_p90=percentile(seconds, 90),
            seconds_max=max(seconds, default=None),
            over_limit=sum(1 for v in values if v > WORD_LIMIT),
        )
    return out


# --- the judge's Q09 verdicts beside the types ----------------------------------------------------


@dataclass(frozen=True)
class Q09Totals:
    """The judge's Q09 verdicts over a record."""

    repetitions: int = 0  # traced repetitions
    judged: int = 0  # … with a Q09 check
    fail_verdicts: int = 0  # Q09 checks that failed
    unattributed: int = 0  # … whose evidence quotes no turn
    quoted_turns: int = 0  # turns quoted by at least one FAIL


@dataclass(frozen=True)
class SpokenReport:
    """A record read by :func:`analyse`: every spoken turn with its type and Q09 label."""

    turns: list[SpokenTurn]
    agent_turns: int  # said something or not
    q09: Q09Totals

    @property
    def repetitions(self) -> int:
        return self.q09.repetitions

    @property
    def unsaid(self) -> int:
        return self.agent_turns - len(self.turns)


@dataclass(frozen=True)
class Q09ByType:
    """One reply type against the judge's Q09 verdicts."""

    type: str
    judged: int = 0  # turns of a judged repetition
    quoted: int = 0  # … quoted in the evidence of a Q09 FAIL
    in_fail_repetition: int = 0  # … in a repetition where a Q09 check failed
    words_median_quoted: float | None = None
    words_median_rest: float | None = None  # the judged turns no FAIL quotes
    over_limit_quoted: int = 0

    @property
    def rate(self) -> float | None:
        """The share of the type's judged turns a Q09 FAIL quotes."""
        return self.quoted / self.judged if self.judged else None


def _q09_checks(outcome: ScenarioOutcome, index: int) -> list[dict[str, Any]]:
    """The judge's Q09 checks on repetition ``index`` of a case: ``[]`` when it was not judged
    (no golden grade, or a run without ``--judge``)."""
    for grade in outcome.golden or []:
        judge = grade.get("judge")
        if grade.get("run_id") == f"rep-{index}" and isinstance(judge, dict):
            return [c for c in judge.get("checks") or [] if c.get("id") == "Q09"]
    return []


def quoted_by(check: Mapping[str, Any], turns: Sequence[SpokenTurn]) -> set[int]:
    """The indexes into ``turns`` of the turns a judged check's evidence quotes. Each fragment of
    :data:`~concierge.evals.grading.judge.FRAGMENT_MIN_WORDS` words or more is looked for in what
    a turn said, compared the way the judge's own evidence check compares a quote with the
    transcript (``judge.evidence_fragments``, ``judge._norm``). ``(absent)`` and a quote that
    matches no turn give an empty set."""
    from concierge.evals.grading.judge import FRAGMENT_MIN_WORDS, _norm, evidence_fragments

    fragments = evidence_fragments(str(check.get("evidence") or ""))
    checked = [f for f in fragments if len(f.split()) >= FRAGMENT_MIN_WORDS] or fragments
    said = [_norm(turn.text) for turn in turns]
    return {i for i, text in enumerate(said) if any(f in text for f in checked)}


def analyse(record: RunRecord) -> SpokenReport:
    """Classify every turn of a recorded run and read the judge's Q09 verdicts beside them."""
    turns: list[SpokenTurn] = []
    agent_turns = 0
    repetitions = judged = fail_verdicts = unattributed = quoted_turns = 0
    for outcome in record.scenario_outcomes:
        for repetition in (outcome.traces or {}).get("repetitions") or []:
            repetitions += 1
            index = int(repetition.get("repetition"))
            said = [
                replace(s, case=outcome.scenario_name, repetition=index)
                for s in repetition_turns(repetition)
            ]
            agent_turns += len(repetition.get("turns") or [])
            checks = _q09_checks(outcome, index)
            failed = [c for c in checks if c.get("pass") is False]
            quoted: set[int] = set()
            for check in failed:
                hit = quoted_by(check, said)
                quoted |= hit
                unattributed += not hit
            turns.extend(
                replace(
                    s,
                    q09="" if not checks else Q09_FAIL if i in quoted else Q09_PASS,
                    in_q09_fail_repetition=bool(failed),
                )
                for i, s in enumerate(said)
            )
            judged += bool(checks)
            fail_verdicts += len(failed)
            quoted_turns += len(quoted)
    return SpokenReport(
        turns=turns,
        agent_turns=agent_turns,
        q09=Q09Totals(repetitions, judged, fail_verdicts, unattributed, quoted_turns),
    )


def q09_by_type(report: SpokenReport) -> dict[str, Q09ByType]:
    """Each reply type against the judge's Q09 verdicts (``SpokenReport`` after :func:`analyse`)."""
    out: dict[str, Q09ByType] = {}
    for kind in REPLY_TYPES:
        mine = [t for t in report.turns if t.type is kind]
        judged = [t for t in mine if t.q09]
        quoted = [t for t in mine if t.q09 == Q09_FAIL]
        rest = [t for t in judged if t.q09 != Q09_FAIL]
        out[kind.value] = Q09ByType(
            type=kind.value,
            judged=len(judged),
            quoted=len(quoted),
            in_fail_repetition=sum(1 for t in judged if t.in_q09_fail_repetition),
            words_median_quoted=percentile([t.words for t in quoted], 50),
            words_median_rest=percentile([t.words for t in rest], 50),
            over_limit_quoted=sum(1 for t in quoted if t.over_limit),
        )
    return out


# --- the report -----------------------------------------------------------------------------------


def _num(value: float | int | None, width: int, digits: int = 1) -> str:
    """``value`` right-aligned in ``width``; an en dash for none."""
    return "–".rjust(width) if value is None else f"{value:.{digits}f}".rjust(width)


def _length_table(stats: Mapping[str, TypeStats]) -> list[str]:
    """The per-type table: n, words and estimated seconds (median, p90, max), and the share over
    the word limit."""
    head = (
        f"{'type':<12}{'n':>6}{'words: median':>14}{'p90':>7}{'max':>6}   "
        f"{f'over {WORD_LIMIT}':>12}{'sec: median':>13}{'p90':>7}{'max':>7}"
    )

    def row(name: str, s: TypeStats) -> str:
        over = "–" if s.over_share is None else f"{s.over_limit} ({s.over_share:.1%})"
        return (
            f"{name:<12}{s.n:>6}{_num(s.words_median, 14)}{_num(s.words_p90, 7)}"
            f"{_num(s.words_max, 6, 0)}   {over:>12}{_num(s.seconds_median, 13)}"
            f"{_num(s.seconds_p90, 7)}{_num(s.seconds_max, 7)}"
        )

    return [head, *(row(kind, stats[kind]) for kind in stats)]


def _rules_table(report: SpokenReport) -> list[str]:
    """Each type split by the rule that gave it (``SpokenTurn.basis``)."""
    lines: list[str] = []
    for kind in REPLY_TYPES:
        mine = [t for t in report.turns if t.type is kind]
        if not mine:
            continue
        parts = []
        for basis in dict.fromkeys(t.basis for t in mine):
            group = [t for t in mine if t.basis == basis]
            median = percentile([t.words for t in group], 50)
            assert median is not None  # the group is not empty: its basis came from it
            parts.append(f"{basis} {len(group)} (median {median:g} words)")
        lines.append(f"  {kind.value:<11} " + " · ".join(parts))
    return lines


def _q09_table(by_type: Mapping[str, Q09ByType]) -> list[str]:
    """Each type against the judge's Q09 verdicts (:func:`q09_by_type`): its turns of judged
    repetitions, those a FAIL quotes and the share they are, those in a repetition whose Q09
    failed quoted or not, the words of the quoted turns beside the rest, and the quoted turns over
    the word limit."""
    head = (
        f"{'type':<12}{'judged':>7}{'quoted in a FAIL':>18}{'rate':>8}"
        f"{'in a FAIL repetition':>22}{'words, median: quoted / rest':>30}{'over 30, quoted':>16}"
    )

    def row(name: str, q: Q09ByType) -> str:
        if q.rate is None:
            rate = in_fail = "–"
        else:
            rate = f"{q.rate:.1%}"
            in_fail = f"{q.in_fail_repetition} ({q.in_fail_repetition / q.judged:.1%})"
        quoted_words = "–" if q.words_median_quoted is None else f"{q.words_median_quoted:g}"
        rest_words = "–" if q.words_median_rest is None else f"{q.words_median_rest:g}"
        return (
            f"{name:<12}{q.judged:>7}{q.quoted:>18}{rate:>8}{in_fail:>22}"
            f"{f'{quoted_words} / {rest_words}':>30}{q.over_limit_quoted:>16}"
        )

    return [head, *(row(kind, q) for kind, q in by_type.items())]


def _cut(text: str, limit: int = 96) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def _longest_table(turns: Sequence[SpokenTurn]) -> list[str]:
    """The :data:`LONGEST_SHOWN` longest turns, most words first: words, estimated seconds, turn
    (``case.rep T<n>``), type and what was said."""

    def label(t: SpokenTurn) -> str:
        return f"{t.label} T{t.turn}" if t.repetition is not None else f"T{t.turn}"

    shown = sorted(turns, key=lambda t: (-t.words, t.case, t.repetition or 0, t.turn))
    shown = shown[:LONGEST_SHOWN]
    lines = [f"longest {len(shown)} turn(s):"]
    if not shown:
        return lines
    width = max(len("turn"), *(len(label(t)) for t in shown)) + 1
    lines.append(f"{'words':>6}{'sec':>7}  {'turn':<{width}}{'type':<11}text")
    lines.extend(
        f"{t.words:>6}{t.seconds:>7.1f}  {label(t):<{width}}{t.type.value:<11}{_cut(t.text)}"
        for t in shown
    )
    return lines


def format_report(record: RunRecord, report: SpokenReport) -> str:
    """The report as plain text: what was counted, length per type, each type by its rule, the
    judge's Q09 verdicts beside the types, and the longest turns."""
    lines = [
        f"spoken length: run {record.run_id} (started {record.started_at}), "
        f"{len(record.scenario_names)} case(s), {record.repetitions} repetition(s) each"
    ]
    if not report.repetitions:
        lines.append("no turn transcripts in this record: it was written without --trace.")
        return "\n".join(lines)
    lines.append(
        f"{report.repetitions} traced repetition(s), {report.agent_turns} agent turns: "
        f"{len(report.turns)} said something, {report.unsaid} said nothing (left out)"
    )
    lines.append(
        f"words: whitespace-separated tokens, as the Q01 check counts them; over = more than "
        f"{WORD_LIMIT}. sec: words / {SPEECH_WORDS_PER_SECOND:g}, an estimate, not measured audio."
    )
    lines.append("")
    stats = stats_by_type([t.type.value for t in report.turns], [t.words for t in report.turns])
    every = stats_by_type(["all"] * len(report.turns), [t.words for t in report.turns])["all"]
    lines.extend(_length_table({**stats, "all": every}))
    lines.append("")
    lines.append("by rule (which rule gave each type):")
    lines.extend(_rules_table(report) or ["  nothing said"])
    lines.append("")
    q = report.q09
    if q.judged:
        lines.append(
            f"Q09 (judge: tone and brevity): {q.judged} judged repetition(s); {q.fail_verdicts} "
            f"FAIL verdict(s), of which {q.fail_verdicts - q.unattributed} quote at least one turn "
            f"({q.quoted_turns} turns) and {q.unattributed} quote none."
        )
        lines.append(
            "A turn is FAIL when a Q09 FAIL's evidence quotes it, PASS when its repetition was "
            "judged and no FAIL quotes it; turns of an unjudged repetition are left out. rate = "
            "quoted in a FAIL over judged turns; in a FAIL repetition counts every turn of a "
            "repetition whose Q09 failed, quoted or not."
        )
        lines.extend(_q09_table(q09_by_type(report)))
    else:
        lines.append("No repetition of this record carries a Q09 verdict (run with --judge).")
    lines.append("")
    lines.extend(_longest_table(report.turns))
    return "\n".join(lines)


#: The columns of the CSV ``--csv`` writes: one row per spoken turn.
CSV_COLUMNS: Final = (
    "case",
    "rep",
    "turn",
    "type",
    "basis",
    "words",
    "seconds",
    "over_limit",
    "q09",
    "text",
)


def write_csv(turns: Sequence[SpokenTurn], path: Path) -> int:
    """Write ``turns`` to ``path`` as CSV, one row per turn (:data:`CSV_COLUMNS`). Returns how
    many were written."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_COLUMNS)
        for t in turns:
            writer.writerow(
                [
                    t.case,
                    t.repetition,
                    t.turn,
                    t.type.value,
                    t.basis,
                    t.words,
                    f"{t.seconds:.1f}",
                    int(t.over_limit),
                    t.q09,
                    t.text,
                ]
            )
    return len(turns)


def spoken_main(argv: list[str]) -> int:
    """``python -m concierge.evals spoken RECORD [--csv OUT]``. Exit 0 on a report, 2 on a record
    that cannot be read or that has no turn transcripts."""
    from concierge.evals.records import read_run_record

    parser = argparse.ArgumentParser(
        prog="python -m concierge.evals spoken",
        description=(
            "Spoken length per reply type (offer, readback, completion, refusal, question, other): "
            "a run record written with --trace, read without a model."
        ),
    )
    parser.add_argument("record", type=Path, metavar="RECORD", help="a run record JSON file")
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        metavar="OUT",
        help="also write one row per spoken turn to this file",
    )
    args = parser.parse_args(argv)
    try:
        record = read_run_record(args.record)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: cannot read the record: {exc}", file=sys.stderr)
        return 2
    report = analyse(record)
    print(format_report(record, report))
    if args.csv is not None:
        print(f"\ncsv: {args.csv} ({write_csv(report.turns, args.csv)} turns)")
    return 0 if report.repetitions else 2
