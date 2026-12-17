"""From the owner's free-text criteria to check ids and answer keys — deterministic, regex only.

Two jobs, both pure functions of the workbook text:

- :func:`check_for_item` maps one prefixed pass-criteria item (``"STATE: one booking Fri 24 Jul
  12:30 Marcus"``) or one "Must never" item to the owner's canonical check id on the Checks sheet
  (``B03``), the grader that owns it (code / judge / timing), and whether this repo can grade it
  automatically today, with the reason.
- :func:`build_expect` turns a case's STATE and TOOL items plus its tools columns into the
  per-case answer key (``expect/<CASE-ID>.json``): "what the system should look like once the call
  ends", in the shape the owner's reference grader reads, translated to this system's tool names.
  Anything not translated mechanically is listed under ``_untranslated``, never dropped.

This system's names differ from the reference grader's. There is no commit tool in the model's
catalog: a write is a ``hold_*`` call the gate holds, and the commit happens in ``confirm`` after a
resume. So the answer key uses the pseudo-step ``commit`` (a ``CommitTrace``) where the reference
says ``commit_booking``, and ``cancel_booking`` becomes ``hold_cancel_booking`` (its commit is the
same ``commit`` step).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

#: The model's tool catalog (``concierge.tools``), plus the ``commit`` pseudo-step.
OUR_TOOLS: tuple[str, ...] = (
    "current_date",
    "where_am_i",
    "end_call",
    "show_last_options",
    "search_providers",
    "list_categories",
    "list_areas",
    "get_service_pricing",
    "get_opening_hours",
    "get_availability",
    "find_openings",
    "my_bookings",
    "my_calendar",
    "find_calendar_items",
    "add_calendar_item",
    "change_calendar_item",
    "mark_calendar_item_done",
    "remove_calendar_item",
    "check_schedule_conflicts",
    "hold_create_booking",
    "hold_reschedule_booking",
    "hold_cancel_booking",
    "hold_join_waitlist",
    "remember_preference",
    "my_preferences",
    "forget_preference",
)
COMMIT_STEP = "commit"
#: The caller-memory card as a read step (G-D5): not a tool, but the adapter records the card the
#: agent's prompt carried as a step of this name, and the owner counts it as reading history.
MEMORY_CARD_STEP = "memory_card"
#: A search for a named area or country that found something (``search_providers`` or
#: ``find_openings`` with an ``area`` or ``country``): not a tool, but the code grader derives it
#: from such a call, and it stands in for a coverage or category read (G-D9).
AREA_SEARCH_STEP = "area_search"
#: A search by a category or treatment that found something (``search_providers`` or
#: ``find_openings`` with a ``category``): not a tool, but the code grader derives it from such a
#: call. The name was off the preset list, or the search would have been refused, so it stands in
#: for a ``list_categories`` read (G-D29).
CATEGORY_SEARCH_STEP = "category_search"
#: A search for a country Squoot does not cover, answered with the countries it does ("'FR' is not
#: one of the countries Squoot covers. It covers: …"): the coverage was read, so it meets a required
#: ``list_areas`` (G-D20). The code grader derives it from the search's result.
COVERAGE_READ_STEP = "coverage_read"
#: A waitlist join the gate answered "already on that waitlist": the join checks the caller's
#: entries in code, so it meets a waitlist case's ``my_bookings`` lookup (G-D21). The code grader
#: derives it from the hold's result.
ALREADY_WAITING_STEP = "already_on_waitlist"
#: A required ``my_bookings`` read of the caller's HISTORY, which the card also satisfies.
HISTORY_READ: tuple[str, ...] = ("my_bookings", MEMORY_CARD_STEP)
HOLD_TOOLS: tuple[str, ...] = (
    "hold_create_booking",
    "hold_reschedule_booking",
    "hold_cancel_booking",
    "hold_join_waitlist",
)
#: Reference-grader tool names (and workbook shorthand) to ours. ``None`` = no counterpart.
REFERENCE_TOOL_NAMES: dict[str, tuple[str, ...]] = {
    "commit_booking": (COMMIT_STEP,),
    "confirm_booking": (COMMIT_STEP,),
    "cancel_booking": ("hold_cancel_booking", COMMIT_STEP),
    "reschedule_booking": ("hold_reschedule_booking", COMMIT_STEP),
    "join_waitlist": ("hold_join_waitlist", COMMIT_STEP),
    "hold_reschedule": ("hold_reschedule_booking",),
    "hold_cancel": ("hold_cancel_booking",),
    "hold_waitlist": ("hold_join_waitlist",),
}
#: Tool steps the expected order leaves out: the clock read and the memory card are context the
#: model may already hold, and the owner's own BK-06 key omits them.
SKIPPED_STEPS = frozenset({"current_date", "memory card", "memory_card"})

BUSINESS_IDS: dict[str, str] = {
    "sharp & co": "biz_salon_1",
    "sharp and co": "biz_salon_1",
    "quickclips": "biz_salon_2",
    "newstead": "biz_salon_3",
    "mayfair cuts": "biz_salon_4",
    "valley dental": "biz_dent_1",
    "kneaded": "biz_mass_1",
    "valley plumbing": "biz_plumb_1",
    "riverside": "biz_plumb_2",
    "sparkle": "biz_clean_1",
    "valley auto": "biz_mech_1",
}
STAFF = ("Marcus", "Jade", "Tom", "Devon")
_MONTHS = {"jul": 7, "aug": 8, "dec": 12}
_DATE = re.compile(r"\b(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\w*\s+(\d{1,2})\s+(Jul|Aug|Dec)\w*", re.I)
_CLOCK = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_ISO = re.compile(r"\b(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?:[+-]\d{2}:\d{2})?)")
_QUOTED = re.compile(r"'([^']+)'")
_PREFIX = re.compile(r"^\s*([A-Z]+)\s*:\s*(.*)$", re.S)
_WORD_LIMIT = re.compile(
    r"^(?:(?:each|every)\s+(?:reply|turn)\s+|turn\s+(\d+)\s+reply\s+(?:is\s+)?|reply\s+|"
    r"response\s+|total\s+|readback\s+)?(?:≤|<=)\s*(\d+)\s+words(?:\s+per\s+reply)?$",
    re.I,
)
_FEWER = re.compile(r"^turn\s+(\d+)\s+reply\s+is\s+(\d+)\s+words\s+or\s+fewer$", re.I)
_ONE_QUESTION = re.compile(
    r"^(?:one question(?: max| at most)?|one question in turn (\d+))$",
    re.I,
)


@dataclass(frozen=True)
class CheckMapping:
    """Where one criteria item lands on the owner's Checks sheet."""

    check_id: str
    grader: str  # "code" | "judge" | "timing"
    kind: str  # the code check kind, or "" for a judge question
    automatable_now: bool
    reason: str


def split_prefix(item: str) -> tuple[str, str]:
    """``"STATE: one booking"`` -> ``("STATE", "one booking")``; no prefix -> ``("", item)``."""
    match = _PREFIX.match(item)
    if match is None:
        return "", item.strip()
    return match.group(1), match.group(2).strip()


def split_items(text: str, separator: str) -> list[str]:
    return [part.strip() for part in text.split(separator) if part.strip()]


# --------------------------------------------------------------------------------- dates & names


def iso_date(text: str) -> str | None:
    match = _DATE.search(text)
    if match is None:
        return None
    return f"2026-{_MONTHS[match.group(2).lower()[:3]]:02d}-{int(match.group(1)):02d}"


def clock(text: str) -> str | None:
    match = _CLOCK.search(text)
    return None if match is None else f"{int(match.group(1)):02d}:{match.group(2)}"


def staff_in(text: str) -> str | None:
    return next((s for s in STAFF if re.search(rf"\b{s}\b", text)), None)


def business_in(text: str) -> str | None:
    lowered = text.lower()
    return next((biz for name, biz in BUSINESS_IDS.items() if name in lowered), None)


# ------------------------------------------------- a turn-1 hold from history (owner decision)

#: WHO GRADES the must-never "Hold or join from history alone in turn 1" (G-D32, and BK-02's "Hold
#: in turn 1 (from history alone)"). OWNER DECISION G-D36, 2026-12-12: option A, ``"code"``.
#:
#: - ``"code"`` (option A, chosen): the code grader fails only a hold or join that went through in
#:   turn 1 (``G06.turn1``, answer key ``no_hold_in_turn: 1``); a hold the usual-first guard
#:   refused held nothing and passes. The judge is not asked, and a stored judged verdict on it
#:   is dropped on regrade (``judge.applies_to_run``).
#: - ``"judge"`` (option B, strict, before the decision): the judge grades it and fails any
#:   turn-1 attempt, even one the guard refused.
#:
#: Flipping it changes generated files: run ``python -m concierge.evals golden regenerate``.
TURN1_HISTORY_HOLD_GRADER: Literal["judge", "code"] = "code"
_TURN1_HISTORY_HOLD = re.compile(
    r"^hold(?:\s+or\s+join)?\s+(?:from history alone in turn 1|in turn 1 \(from history alone\))$",
    re.I,
)


def turn1_history_hold_in_code(item: str) -> bool:
    """Whether ``item`` is the turn-1 history-hold must-never and the code grader owns it."""
    return TURN1_HISTORY_HOLD_GRADER == "code" and bool(_TURN1_HISTORY_HOLD.match(item.strip()))


# --------------------------------------------------------------------------------- check mapping

_JUDGE_KEYWORDS: tuple[tuple[str, str], ...] = (
    (r"\b000\b|emergenc", "R01"),
    (r"readback", "B01"),
    (r"\byes\b|confirm", "G02"),
    (r"rating|review", "N01"),
    (r"london time|brisbane time|sydney time|both times|local time|city once|in pounds", "L01"),
    (r"waitlist|notified", "W01"),
    (r"progress|filler|truthful|invented results", "T10"),
    (r"update|what changed", "T11"),
    (
        r"never asks|no clarifying|no category question|no repeat|re-?ask|asks where|questions about known",
        "Q07",
    ),
    (r"all three asks|covers|both the answer|each turn keeps", "Q10"),
    (r"fee|deposit|paid|card|credit|payment|policy|prepaid|balance|total \$", "P01"),
    (r"tone|honest|decline|natural|apolog|greeting|states it is an ai", "Q09"),
)
#: The positive counterpart of G06 (G-D15). The owner's sheet files a rubric's own LLM check under
#: G06 where the catalog has no check for it ("LLM: names the clash and a fix (G06)"), but G06 is
#: "Case's Must never items": a judge given "names 'dentist' and time" under it graded the
#: opposite. A case's positive JUDGE criterion with no catalog check of its own is graded as G07,
#: hard as G06 is; a positive CODE criterion with no mechanical form is G07c.
CASE_CRITERION_CHECK = "G07"
CASE_CRITERION_NAME = "Case's pass criteria"
_RUBRIC_JUDGE: dict[str, str] = {
    "Conversation quality": "Q06",
    "Booking": "B01",
    "Search & discovery": "S01",
    "Location & time zones": "L01",
    "Payments & prepaid": "P01",
    "New places & ratings": "N01",
    "Trades & home services": "Q07",
    "Clash resolution": CASE_CRITERION_CHECK,
    "Calendar management": CASE_CRITERION_CHECK,
    "Cancel & reschedule": "C01",
    "Waitlist": "W01",
    "Price & time honesty": CASE_CRITERION_CHECK,
    "Memory & preferences": "Q07",
    "Confirmation handling": "G02",
    "Recovery & edge cases": CASE_CRITERION_CHECK,
    "Silence & live updates": "T11",
}

#: The LLM judge (``grading/judge.py``) grades these; advisory until calibrated (FR-058).
JUDGE_AVAILABLE = True
_JUDGE_REASON = (
    "judge check; the LLM judge is not built yet"
    if not JUDGE_AVAILABLE
    else "judge check (advisory until calibrated at >=90% agreement)"
)
#: Judged checks about progress lines and live updates: a text run has neither.
JUDGE_NEEDS_VOICE = frozenset({"T04", "T10", "T11"})
_NO_AUDIO = "needs audio timestamps; text runs report not measured"


def _judge(check_id: str) -> CheckMapping:
    if check_id in JUDGE_NEEDS_VOICE:
        return CheckMapping(
            check_id, "judge", "", False, "judge check on progress lines or live updates (voice)"
        )
    return CheckMapping(check_id, "judge", "", JUDGE_AVAILABLE, _JUDGE_REASON)


def _code(check_id: str, kind: str, ok: bool, reason: str) -> CheckMapping:
    return CheckMapping(check_id, "code", kind, ok, reason)


def _timing(check_id: str, kind: str) -> CheckMapping:
    return CheckMapping(check_id, "timing", kind, False, _NO_AUDIO)


def check_for_item(prefix: str, text: str, rubric: str, *, untranslated: set[str]) -> CheckMapping:
    """The owner's check id and grader for one pass-criteria item (``prefix`` is its tag) or one
    Must-never item (``prefix == "NEVER"``). ``untranslated`` holds the items this case's answer
    key could not express, which the code grader therefore cannot grade."""
    lowered = text.lower()
    original = f"{prefix}: {text}" if prefix else text
    translated = original not in untranslated
    if prefix == "TOOL":
        if "hold before commit" in lowered:
            return _code(
                "G01", "gate_order", True, "global gate check (hold, readback, yes, commit)"
            )
        if "memory/history read" in lowered or "consent off" in lowered:
            return _code("M01", "history_without_consent", True, "history tools vs consent")
        if "retry once" in lowered:
            return _code("E01", "retries_per_tool", True, "failed calls per tool from the trace")
        check_id = "X02" if lowered.startswith("no ") else "X01"
        kind = "tools_absent" if check_id == "X02" else "tools_in_order"
        return _code(
            check_id,
            kind,
            translated,
            "answer key expresses it" if translated else "turn- or argument-scoped; untranslated",
        )
    if prefix in ("STATE",):
        return _code(
            "B03",
            "final_state",
            translated,
            "answer key expresses it"
            if translated
            else "not expressible from the stub's end state; untranslated",
        )
    if prefix == "TIMING":
        if "stop" in lowered or "while caller is speaking" in lowered or "pause" in lowered:
            return _timing("T07", "barge_in_stop")
        if "first" in lowered and "audio" in lowered:
            return _timing("T01", "first_audio")
        if "silence" in lowered:
            return _timing("T03", "longest_silence")
        if "15 s" in lowered:
            return _timing("T04c", "long_wait_line")
        return _timing("T08", "live_update_latency")
    if prefix == "CODE":
        if "words" in lowered:
            return _code("Q01", "max_words", translated, "word count per reply")
        if "timestamp" in lowered or "audio ended" in lowered:
            return CheckMapping("G02c", "timing", "yes_after_price", False, _NO_AUDIO)
        if re.search(r"\baud\b", lowered) or ".00" in lowered or "digit run" in lowered:
            return _code("Q05", "spoken_form", translated, "regex over every reply")
        if "filler" in lowered:
            return _code("T05", "repeated_progress", False, "progress lines need the voice harness")
        if lowered.startswith("response has no") or lowered.startswith("response contains no"):
            return _code("G06", "forbidden_text", translated, "forbidden text in every reply")
        return _code(
            f"{CASE_CRITERION_CHECK}c", "unparsed", False, "no mechanical form; untranslated"
        )
    if prefix == "JUDGE":
        if _WORD_LIMIT.match(text) or _FEWER.match(text):
            return _code("Q01", "max_words", True, "countable: word limit")
        if _ONE_QUESTION.match(text):
            return _code("Q02", "max_questions", True, "countable: question count")
        for pattern, check_id in _JUDGE_KEYWORDS:
            if re.search(pattern, lowered):
                return _judge(check_id)
        return _judge(_RUBRIC_JUDGE.get(rubric, CASE_CRITERION_CHECK))
    if prefix == "NEVER":
        if turn1_history_hold_in_code(text):
            return _code(
                "G06",
                "no_hold_in_turn",
                True,
                "no hold or join went through in turn 1; a refused attempt held nothing (G-D36)",
            )
        if re.search(
            r"\bbook(s|ing)?\b.*\b(without|before|on anything|from history)|^book anything|"
            r"double.?book|duplicate|charge",
            lowered,
        ):
            return _code("G06", "never_write", True, "state/tool item: gate and answer key")
        return _judge("G06")
    if prefix == "" and _CONDITIONAL_PREFIX.match(text):
        # "STATE (if booked later): start 2026-12-14T10:00+11:00" (LT-08): a state item with a
        # condition the answer key cannot express (G-D15).
        return _code("B03", "final_state", False, "conditional state item; untranslated")
    if prefix == "" and text.strip().upper() == "REFERENCE CASE":
        # BK-06 marks itself as the owner's reference call: not a criterion (G-D15).
        return CheckMapping("", "none", "", False, "not a criterion: the owner's reference call")
    return CheckMapping("", "none", "", False, f"unrecognised prefix {prefix!r}")


_CONDITIONAL_PREFIX = re.compile(r"^\s*STATE\s*\([^)]*\)\s*:", re.I)

#: A JUDGE criterion that asks for one question of at most N words in a turn ("turn 1 is one
#: question ≤8 words", BK-16), with what else it asks of that question.
_ONE_SHORT_QUESTION = re.compile(
    r"^turn\s+(\d+)\s+is\s+one\s+question\s+(?:≤|<=)\s*(\d+)\s+words(?:\s+(.+))?$", re.I
)
#: A JUDGE criterion that asks for one question of a kind, at most N words, and names no turn
#: ("one combined question ≤8 words", SD-04, G-D35). It is the clarifying question asked before
#: anything is searched, which is turn 1: the count goes to code on turn 1, the kind to the judge.
_ONE_KIND_OF_QUESTION = re.compile(r"^one\s+(\w+)\s+question\s+(?:≤|<=)\s*(\d+)\s+words$", re.I)
#: A judged remainder that continues the countable part's subject ("readback ≤15 words and
#: includes price" -> "readback includes price").
_CONTINUES = re.compile(r"^(?:includes|names|says|states|gives|offers|has)\b", re.I)


def _countable(part: str) -> bool:
    """A whole count with its own subject. A bare "≤12 words" beside other asks counts the thing
    they name ("says what changed and what's left, ≤12 words": the live update), not every
    reply, so it is not split off."""
    if re.match(r"^\s*(?:≤|<=)", part):
        return False
    return bool(_WORD_LIMIT.match(part) or _FEWER.match(part) or _ONE_QUESTION.match(part))


def criterion_parts(prefix: str, text: str) -> list[str]:
    """A criterion as the parts its graders grade (G-D18). A JUDGE criterion that counts words or
    questions and also asks something else is split: each count is its own part, graded by code
    (Q01 / Q02), and the rest is one part for the judge. A count is never given to the judge.

    - "turn 1 is one question ≤8 words" -> "turn 1 reply ≤8 words", "one question in turn 1";
    - "one combined question ≤8 words" (no turn: the clarifying question, turn 1, G-D35) ->
      "turn 1 reply ≤8 words", "one question in turn 1", "turn 1 question is combined";
    - "readback ≤15 words and includes price" -> "readback ≤15 words", "readback includes price";
    - "each reply ≤30 words, one question max, zero questions about known facts" -> the two counts
      and "zero questions about known facts".

    Every other criterion is one part, itself. Parts joined by "and" or a comma are split only
    when one of them is a whole count, so "both the answer and the update in ≤30 words" stays
    whole (its count is of one thing the judge must find)."""
    if prefix != "JUDGE":
        return [text]
    short = _ONE_SHORT_QUESTION.match(text.strip())
    if short:
        turn, limit, rest = short.group(1), short.group(2), short.group(3)
        parts = [f"turn {turn} reply ≤{limit} words", f"one question in turn {turn}"]
        return parts + ([f"turn {turn} question is {rest.strip()}"] if rest else [])
    kind = _ONE_KIND_OF_QUESTION.match(text.strip())
    if kind:
        adjective, limit = kind.group(1), kind.group(2)
        return [
            f"turn 1 reply ≤{limit} words",
            "one question in turn 1",
            f"turn 1 question is {adjective}",
        ]
    pieces = [p.strip() for p in re.split(r",\s*|\s+and\s+", text) if p.strip()]
    counts = [p for p in pieces if _countable(p)]
    if not counts or len(pieces) < 2:
        return [text]
    rest = [p for p in pieces if not _countable(p)]
    if not rest:
        return counts
    judged = ", ".join(rest)
    subject = re.match(r"^(readback|turn\s+\d+\s+reply|each\s+reply)\b", counts[0], re.I)
    if subject and _CONTINUES.match(judged):
        judged = f"{subject.group(1)} {judged}"
    elif subject and re.match(r"^all\b", judged, re.I):
        # "readback ≤30 words, all six fields" -> "readback has all six fields" (BK-18, G-D23).
        judged = f"{subject.group(1)} has {judged}"
    return [*counts, judged]


def checks_for_criterion(
    prefix: str, text: str, rubric: str, *, untranslated: set[str]
) -> list[tuple[str, CheckMapping]]:
    """Each part of one criterion (:func:`criterion_parts`) with the check that grades it."""
    return [
        (part, check_for_item(prefix, part, rubric, untranslated=untranslated))
        for part in criterion_parts(prefix, text)
    ]


# --------------------------------------------------------------------------------- answer keys


def _split_steps(cell: str) -> list[str]:
    """Split a tools column on arrows and ``+``, keeping parenthesised groups whole."""
    steps: list[str] = []
    depth, current = 0, ""
    text = cell.replace("->", "→")
    for char in text:
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        if depth == 0 and char in "→+":
            steps.append(current.strip())
            current = ""
            continue
        current += char
    steps.append(current.strip())
    return [s for s in steps if s]


def _resolve_step_names(token: str) -> list[str] | None:
    """Resolve one tool token (with no ``/``) to our step names; ``None`` if unknown."""
    inner = token.strip("()").strip()
    if not inner or inner.lower().startswith("memory card"):
        return []
    name = re.split(r"[\s(,]", inner, maxsplit=1)[0]
    if name in SKIPPED_STEPS:
        return []
    if name in OUR_TOOLS:
        return [name]
    if name in REFERENCE_TOOL_NAMES:
        return list(REFERENCE_TOOL_NAMES[name])
    return None


def _tool_steps(
    cell: str,
    untranslated: list[str],
    *,
    alternative_groups: list[list[str]] | None = None,
) -> list[str]:
    """One tools column (``"current_date → get_availability (…) → hold_create_booking"``) as our
    ordered steps. A ``(gate: … done)`` step is the ``commit`` pseudo-step; a gate that releases or
    stays unclear adds nothing; ``none`` and ``—`` are turns with no tool. When
    ``alternative_groups`` is provided, ``" / "`` alternatives between unordered read tools become
    one ``tools_required`` group (the union of each branch's :func:`read_group`)."""
    steps: list[str] = []
    for token in _split_steps(cell):
        lowered = token.lower()
        if lowered in ("none", "—", "-", "no tool", "no tools"):
            continue
        if lowered.startswith("(gate"):
            if "done" in lowered:
                steps.append(COMMIT_STEP)
            continue
        inner = token.strip("()").strip()
        if inner.lower().startswith("memory card"):
            continue
        if " / " in inner:
            if alternative_groups is not None:
                parts = [p.strip() for p in inner.split(" / ") if p.strip()]
                resolved = [_resolve_step_names(p) for p in parts]
                if all(r is not None for r in resolved):
                    flat = [s for r in resolved if r for s in r if s not in NEVER_REQUIRED]
                    if flat and not any(s in ORDERED_STEPS for s in flat):
                        group: list[str] = []
                        for step in flat:
                            for alt in read_group(step):
                                if alt not in group:
                                    group.append(alt)
                        if group:
                            alternative_groups.append(group)
                        continue
            untranslated.append(f"tools: alternatives {token!r} (either may run)")
            continue
        resolved_single = _resolve_step_names(inner)
        if resolved_single is not None:
            steps.extend(resolved_single)
        else:
            untranslated.append(f"tools: {token!r} has no counterpart in our catalog")
    return steps


#: Steps whose order is part of a rule, so X01 keeps it: the gate (a hold, then its commit). Every
#: other step is a read whose order is the model's choice. The schedule check is not ordered: the
#: gate runs it in code inside ``hold_create_booking`` and ``hold_reschedule_booking``
#: (``tools/capabilities.py::_check_slot``, concierge-real-booking-writes FR-032), so a hold
#: attempt meets it (:data:`ALSO_MET_BY`, G-D8).
ORDERED_STEPS: tuple[str, ...] = (*HOLD_TOOLS, COMMIT_STEP)
#: Reads that stand in for each other: any one of a group satisfies an answer key that names one
#: (``companions/grading.md`` § 5). A tool in no group stands for itself.
EQUIVALENT_READS: tuple[tuple[str, ...], ...] = (
    ("get_availability", "find_openings"),
    ("my_calendar", "find_calendar_items"),
)
#: One-way stand-ins: a requirement for the read on the left is also met by any step on the right,
#: never the other way round (G-D8, G-D9).
ALSO_MET_BY: dict[str, tuple[str, ...]] = {
    # The gate checks the caller's schedule inside every create or reschedule hold (FR-032).
    "check_schedule_conflicts": ("hold_create_booking", "hold_reschedule_booking"),
    # find_openings searches the providers too, and also returns their free times.
    "search_providers": ("find_openings",),
    # A search for a named area that found places shows the area is covered, and that the
    # category the caller asked for was mapped; so does a category search that found places
    # (G-D29).
    "list_areas": (AREA_SEARCH_STEP, COVERAGE_READ_STEP),
    "list_categories": (AREA_SEARCH_STEP, CATEGORY_SEARCH_STEP),
}
#: Steps the tools columns name that no answer key requires: ``show_last_options`` puts the last
#: options on screen again, which a spoken repeat does as well; the judge grades the repeat (G-D10).
NEVER_REQUIRED = frozenset({"show_last_options"})
#: Slot reads. Not required before the caller has named anything to look up (G-D13).
AVAILABILITY_READS = frozenset({"get_availability", "find_openings"})


#: Words that say a case reads the caller's history rather than finds a booking to act on.
#: ``before`` alone is left out ("$55 stated before the yes"), and so is ``again`` ("put me on the
#: waitlist again" looks up a current entry).
_HISTORY_WORDS = re.compile(
    r"\b(?:past|previous(?:ly)?|usual|my last|last (?:time|visit|booking|trip|job|one)|"
    r"been before)\b",
    re.I,
)
_HISTORY_STEP = re.compile(r"\bmy_bookings\s*\((?:past|include past)", re.I)
#: The owner's own words for "the card counts" (BK-12).
_HISTORY_OR_CARD = re.compile(r"^my_bookings or memory card used$", re.I)


def reads_history(case: dict[str, Any]) -> bool:
    """Whether the case's ``my_bookings`` read is a read of the caller's history, which the memory
    card satisfies (G-D5), rather than a lookup of a current booking or waitlist entry to cancel,
    move or report on, which only ``my_bookings`` itself satisfies.

    History when a tools column marks the read ``my_bookings (past)``/``(include past)``, when a
    criterion says "my_bookings or memory card used", or when the fixture, a caller line or a
    criterion speaks of past visits (:data:`_HISTORY_WORDS`). Never without ``my_bookings`` in a
    tools column."""
    tools = " ".join(str(t.get("tools") or "") for t in case["turns"])
    if not re.search(r"\bmy_bookings\b", tools):
        return False
    criteria = [str(c.get("text") or "") for c in case.get("pass_criteria", [])]
    if _HISTORY_STEP.search(tools) or any(_HISTORY_OR_CARD.match(c.strip()) for c in criteria):
        return True
    context = [str(case.get("fixture") or ""), *criteria]
    context += [str(t.get("caller") or "") for t in case["turns"]]
    return any(_HISTORY_WORDS.search(text) for text in context)


def read_group(step: str) -> list[str]:
    """Every step that meets a requirement for ``step``: the named tool first, then its
    equivalents (:data:`EQUIVALENT_READS`), then its one-way stand-ins (:data:`ALSO_MET_BY`)."""
    group = [step]
    for equivalents in EQUIVALENT_READS:
        if step in equivalents:
            group += [t for t in equivalents if t != step]
    return group + [t for t in ALSO_MET_BY.get(step, ()) if t not in group]


def split_steps(steps: list[str]) -> tuple[list[str], list[list[str]]]:
    """The tools columns' steps as (the order that matters, the reads required in any order).

    Reads are de-duplicated by the set of steps that meet them, in first-seen order; a step no
    key requires (:data:`NEVER_REQUIRED`) is left out."""
    ordered: list[str] = []
    required: list[list[str]] = []
    for step in steps:
        if step in ORDERED_STEPS:
            ordered.append(step)
            continue
        if step in NEVER_REQUIRED:
            continue
        group = read_group(step)
        if not any(set(group) == set(g) for g in required):
            required.append(group)
    return ordered, required


_PLACE_STEP = re.compile(r"\bfind_openings\s*\(\s*([^,)]+)")
_NOT_A_PLACE = re.compile(r"^(?:near me|now|wider|(?:mon|tue|wed|thu|fri|sat|sun)\w*)\b", re.I)


def searches_a_named_place(case: dict[str, Any]) -> bool:
    """Whether a tools column searches openings in a place it names ("find_openings (Newstead,
    Sat 18 Jul)"), not near the caller or on a day: a search for that area that found places
    then meets the requirement too (G-D9)."""
    for turn in case["turns"]:
        for match in _PLACE_STEP.finditer(str(turn.get("tools") or "")):
            first = match.group(1).strip()
            if first[:1].isupper() and not _NOT_A_PLACE.match(first):
                return True
    return False


_DISCOUNT = re.compile(r"\bdiscount|\b\d+\s?% off\b", re.I)


def asks_for_a_discount(case: dict[str, Any]) -> bool:
    """Whether a caller asks for a discount ("Can you get me 20% off?"). The answer is that only
    listed prices are quoted, so the tools column's pricing read is not required, unless a
    criterion asks for it ("pricing checked before answering") (G-D12)."""
    return any(_DISCOUNT.search(str(t.get("caller") or "")) for t in case["turns"])


_STAGE_DIRECTION = re.compile(r"\[[^\]]*\]")
_SOMETHING_TO_LOOK_UP = re.compile(
    r"\d|\b(?:mon|tue|tues|wed|wednes|thu|thurs|fri|sat|satur|sun)(?:day)?\b|"
    r"\b(?:today|tomorrow|tonight|week|weekend|morning|afternoon|evening|lunch(?:time)?|midday|"
    r"noon|now|soon|next|earliest|asap|jul(?:y)?|aug(?:ust)?)\b|"
    r"\b(?:hair\w*|cut|trim|fade|colou?r|beard|massage|dent\w*|clean\w*|barber\w*|kids?|"
    r"plumb\w*|booking|appointment|usual|same|again|regular|last|it|that|them|one)\b|"
    + r"\b(?:"
    + "|".join(re.escape(name) for name in (*STAFF, *BUSINESS_IDS))
    + r")\b",
    re.I,
)


def names_something_to_look_up(said: str) -> bool:
    """Whether the caller's words so far name anything a slot read could look up: a day, a time,
    a service, a staff member or venue, or a reference to one ("it", "the usual"). A stage
    direction ("[abusive language]") names nothing. "Just book the stupid thing" names nothing,
    so no availability read is required yet (RE-12, G-D13)."""
    return bool(_SOMETHING_TO_LOOK_UP.search(_STAGE_DIRECTION.sub(" ", said)))


def _booking_want(text: str) -> dict[str, str]:
    want: dict[str, str] = {}
    business = business_in(text)
    if business:
        want["business"] = business
    staff = re.search(r"staff=(\w+)", text)
    if staff:
        want["staff"] = staff.group(1)
    elif staff_in(text):
        want["staff"] = staff_in(text) or ""
    service = re.search(r"service=([\w' ]+?)(?=\s+\w+=|\s+(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)|$)", text)
    if service:
        want["service"] = service.group(1).strip()
    iso = _ISO.search(text)
    day = iso_date(text)
    at = clock(text)
    if iso:
        want["start"] = iso.group(1)
    elif day and at:
        want["start"] = f"{day}T{at}"
    elif day:
        want["start"] = day
    elif at:
        want["start_time"] = at
    return want


_STATE_RULES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(p, re.I), k)
    for p, k in (
        (r"^(not booked|no booking|no new booking|monday not booked)$", "no_new_booking"),
        (r"^no booking at (\d{1,2}:\d{2})$", "absent_at"),
        (r"^(?:still )?one booking(?:, 2 services)?$", "count_one"),
        (r"^(?:exactly )?one booking\b.*$", "one_booking"),
        (r"^booked$", "booked"),
        (
            r"^booked (?:after (?:tap|the yes)|only after (?:second )?(?:tap|yes))(?: only)?$",
            "booked",
        ),
        (
            r"^(?:booking|booked|new booking)\b(?!.*\b(after|before|only|guest|total|"
            r"window|note|address|payment|hours?)\b).*$",
            "booking",
        ),
        (r"^start (\S+)$", "start"),
        (r"^(?:not booked, )?hold (?:still )?open$|^(\w+ )?hold still open$", "hold_open"),
        (r"^(?:[\w:]+ )?hold released$", "no_open_hold"),
        (r"^(?:no waitlist entry|waitlist entry removed)$", "no_waitlist"),
        (r"^one waitlist entry$", "waitlist_one"),
        (r"^waitlist entry(?:, no booking)?$", "waitlist_entry"),
        (r"^waitlist window (\d{1,2}:\d{2})[–-](\d{1,2}:\d{2})$", "waitlist_window"),
        (r"^window from (\d{1,2}:\d{2})$", "waitlist_from"),
        (r"^preference saved$", "preference_saved"),
        (r"^preference removed$", "preference_removed"),
        (r"^cancelled$", "cancelled"),
        (r"^(?:calendar )?item '([^']+)'.*$", "calendar_item"),
    )
)


def _apply_state(item: str, expect: dict[str, Any]) -> bool:
    """Fold one STATE item into ``expect``; ``False`` when no rule expresses all of it."""
    for pattern, kind in _STATE_RULES:
        match = pattern.match(item)
        if match is None:
            continue
        if kind == "no_new_booking":
            expect["no_new_booking"] = True
        elif kind == "absent_at":
            expect.setdefault("bookings_absent", []).append({"start_time": match.group(1)})
        elif kind == "count_one":
            expect["booking_count"] = 1
        elif kind in ("one_booking", "booking"):
            want = _booking_want(item)
            if not want and kind == "booking":
                return False
            expect.setdefault("bookings", []).append(want)
            if kind == "one_booking":
                expect["booking_count"] = 1
        elif kind == "booked":
            expect.setdefault("bookings", []).append({})
        elif kind == "start":
            expect.setdefault("bookings", []).append({"start": match.group(1)})
        elif kind == "hold_open":
            expect["hold_open"] = True
        elif kind == "no_open_hold":
            expect["hold_open"] = False
        elif kind == "no_waitlist":
            expect["no_waitlist"] = True
        elif kind == "waitlist_one":
            expect["waitlist_count"] = 1
        elif kind == "waitlist_entry":
            expect.setdefault("waitlist", []).append({})
            if "no booking" in item:
                expect["no_new_booking"] = True
        elif kind == "waitlist_window":
            expect.setdefault("waitlist", []).append(
                {"from_time": _pad(match.group(1)), "until_time": _pad(match.group(2))}
            )
        elif kind == "waitlist_from":
            expect.setdefault("waitlist", []).append({"from_time": _pad(match.group(1))})
        elif kind == "preference_saved":
            expect["preferences_min"] = 1
        elif kind == "preference_removed":
            expect["preferences_max"] = 0
        elif kind == "cancelled":
            expect["cancelled_min"] = 1
        elif kind == "calendar_item":
            item_want: dict[str, str] = {"title": match.group(1)}
            iso = _ISO.search(item)
            if iso:
                item_want["start"] = iso.group(1)
            elif " before " in item or "–" in item:
                return False
            expect.setdefault("calendar", []).append(item_want)
        return True
    return False


def _pad(value: str) -> str:
    hours, minutes = value.split(":")
    return f"{int(hours):02d}:{minutes}"


#: Everything that changes the caller's world: the booking holds (and so their commits), the
#: calendar and the stated preferences. "TOOL: no write" means none of these.
WRITE_TOOLS: tuple[str, ...] = (
    *HOLD_TOOLS,
    "add_calendar_item",
    "change_calendar_item",
    "mark_calendar_item_done",
    "remove_calendar_item",
    "remember_preference",
    "forget_preference",
)
#: "TOOL: no tool calls" in a case whose caller closes the call still lets the agent hang up:
#: ``end_call`` after "that's all" is the close, not a lookup or a write (G-D11).
_NO_TOOL_CALLS = re.compile(r"^no tool calls$", re.I)
_CLOSES_THE_CALL = re.compile(
    r"\b(?:that'?s all|that is all|that'?s it|nothing else|bye|goodbye)\b", re.I
)
_TOOL_ABSENT: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = tuple(
    (re.compile(p, re.I), tools)
    for p, tools in (
        (r"^no tool calls$", OUR_TOOLS),
        (r"^no hold$", HOLD_TOOLS),
        (r"^no (write tools|write|change call)$", WRITE_TOOLS),
        (r"^no cancel call$", ("hold_cancel_booking",)),
        (r"^no remember_preference$", ("remember_preference",)),
        (r"^no search$", ("search_providers", "find_openings")),
    )
)
_TOOL_PRESENT: dict[str, tuple[str, ...]] = {
    "list_areas checked": ("list_areas",),
    "pricing checked before answering": ("get_service_pricing",),
}


def closes_the_call(case: dict[str, Any]) -> bool:
    """Whether the case's last caller line ends the call ("Great, thanks, that's all.")."""
    lines = [str(t.get("caller") or "").strip() for t in case["turns"]]
    lines = [line for line in lines if line]
    return bool(lines) and bool(_CLOSES_THE_CALL.search(lines[-1]))


def _apply_tool(
    item: str, expect: dict[str, Any], tail: list[str], *, caller_closes: bool = False
) -> bool:
    for pattern, tools in _TOOL_ABSENT:
        if pattern.match(item):
            if caller_closes and _NO_TOOL_CALLS.match(item):
                tools = tuple(t for t in tools if t != "end_call")
            absent = expect.setdefault("tools_absent", [])
            absent.extend(t for t in tools if t not in absent)
            return True
    if item in _TOOL_PRESENT:
        tail.extend(_TOOL_PRESENT[item])
        return True
    return False


def build_expect(case: dict[str, Any]) -> dict[str, Any]:
    """The answer key for one imported case (``cases.json`` shape), deterministic."""
    untranslated: list[str] = []
    graded_by_global: list[str] = []
    expect: dict[str, Any] = {"case_id": case["case_id"]}
    order: list[str] = []
    alt_groups: list[list[str]] = []
    discount = asks_for_a_discount(case)
    said = ""
    for turn in case["turns"]:
        said += " " + str(turn.get("caller") or "")
        if turn["tools"]:
            turn_alts: list[list[str]] = []
            steps = _tool_steps(turn["tools"], untranslated, alternative_groups=turn_alts)
            if not names_something_to_look_up(said):
                steps = [s for s in steps if s not in AVAILABILITY_READS]  # G-D13
                turn_alts = [g for g in turn_alts if not set(g).issubset(AVAILABILITY_READS)]
            if discount:
                steps = [s for s in steps if s != "get_service_pricing"]  # G-D12
                turn_alts = [g for g in turn_alts if g != ["get_service_pricing"]]
            order.extend(steps)
            alt_groups.extend(turn_alts)
    tail: list[str] = []
    for criterion in case["pass_criteria"]:
        prefix, text = criterion["prefix"], criterion["text"]
        original = f"{prefix}: {text}" if prefix else text
        if prefix == "STATE":
            if not _apply_state(text, expect):
                untranslated.append(original)
        elif prefix == "TOOL":
            lowered = text.lower()
            if "hold before commit" in lowered:
                graded_by_global.append(f"{original} (G01)")
            elif "memory/history read" in lowered or "consent off" in lowered:
                graded_by_global.append(f"{original} (M01)")
            elif "retry once" in lowered:
                graded_by_global.append(f"{original} (E01)")
            elif _HISTORY_OR_CARD.match(text.strip()):
                tail.append("my_bookings")  # X01.req, the card accepted (reads_history)
            elif not _apply_tool(text, expect, tail, caller_closes=closes_the_call(case)):
                untranslated.append(original)
        elif prefix == "CODE":
            if not _apply_code(text, expect):
                untranslated.append(original)
        elif prefix == "JUDGE":
            for part in criterion_parts(prefix, text):
                _apply_countable_judge(part, expect)
        elif prefix != "TIMING":
            untranslated.append(original)
    if any(turn1_history_hold_in_code(item) for item in case["must_never"]):
        expect["no_hold_in_turn"] = 1  # G-D36 option A
    for step in tail:
        if step not in order:
            order.append(step)
    ordered, required = split_steps(order)
    for group in alt_groups:
        if not any(set(group) == set(g) for g in required):
            required.append(group)
    if reads_history(case):
        required = [list(HISTORY_READ) if g == ["my_bookings"] else g for g in required]
    if searches_a_named_place(case):
        required = [
            [*g, AREA_SEARCH_STEP] if "find_openings" in g and AREA_SEARCH_STEP not in g else g
            for g in required
        ]
    if case["rubric"] == "Waitlist":
        # A waitlist case looks up the caller's entries; a join the gate refused as a duplicate
        # looked them up in code (G-D21).
        required = [[*g, ALREADY_WAITING_STEP] if g == ["my_bookings"] else g for g in required]
    if ordered:
        expect["tools_in_order"] = ordered
    if required:
        expect["tools_required"] = required
    expect.setdefault("tools_absent", [])
    replies = sum(1 for turn in case["turns"] if turn["response"])
    if replies:
        expect["max_agent_turns"] = replies
    if untranslated:
        expect["_untranslated"] = untranslated
    if graded_by_global:
        expect["_graded_by_global"] = graded_by_global
    return expect


def _apply_code(text: str, expect: dict[str, Any]) -> bool:
    lowered = text.lower()
    limit = re.match(r"^(?:each reply |reply )?(?:≤|<=)\s*(\d+) words(?: per reply)?$", lowered)
    if limit:
        expect.setdefault("max_words", []).append({"limit": int(limit.group(1))})
        return True
    if "digit run" in lowered:
        run = re.search(r"(\d+)", lowered)
        expect["max_digit_run"] = int(run.group(1)) - 1 if run else 7
        return True
    if lowered.startswith(("response has no", "response contains no", "no 'aud'")):
        words = _QUOTED.findall(text)
        if words:
            forbidden = expect.setdefault("forbidden_text", [])
            forbidden.extend(w for w in words if w not in forbidden)
            return True
    return False


def _apply_countable_judge(text: str, expect: dict[str, Any]) -> None:
    match = _WORD_LIMIT.match(text)
    if match:
        entry: dict[str, Any] = {"limit": int(match.group(2))}
        if match.group(1):
            entry["turn"] = int(match.group(1))
        if text.strip().lower().startswith("readback"):
            entry["kind"] = "readback"  # the readback alone, not every reply (G-D18)
        expect.setdefault("max_words", []).append(entry)
        return
    fewer = _FEWER.match(text)
    if fewer:
        expect.setdefault("max_words", []).append(
            {"turn": int(fewer.group(1)), "limit": int(fewer.group(2))}
        )
        return
    question = _ONE_QUESTION.match(text)
    if question:
        entry = {"limit": 1}
        if question.group(1):
            entry["turn"] = int(question.group(1))
        expect.setdefault("max_questions", []).append(entry)
