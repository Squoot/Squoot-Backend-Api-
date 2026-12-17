"""Which golden-set cases can run on today's stub, and the scenario files for the ones that can.

Each case is put in one of three groups, by rules over its own text (fixture column, turns, tools,
criteria and Must-never items), so the answer is reproducible and reviewable:

- ``stub_now``: runs on ``StubBackend`` as it is, with only the fixtures a scenario file can
  already plant (the base calendar, past visits, consents, no location).
- ``fixture_only``: needs data added to the stub (a staff member, slot times, prices, a business)
  but no product capability.
- ``capability``: needs something the product or the harness does not have (payments, review
  counts, trades, audio timing, live events, fault injection, multi-service or guest bookings).

The rules are deliberately conservative: a case is ``stub_now`` only when nothing in it names a
value the stub does not hold. :func:`scenario_for` writes the runnable cases as ordinary scenario
files (``scenario.py``'s format) with a ``golden`` reference, so the existing harness runs them.

Two reviewed files sit on top of the rules, both pinned to the case's fixture text (a changed text
stops them applying and says so):

- a case's seed (``seeds.py``, ``golden/<set>/seeds/<CASE-ID>.json``) plants what the fixture
  column adds to the world and clears, with a reason, the blockers the seed settles or the rules
  raised by mistake (a word like "address" or "refund" in a case that needs neither);
- ``golden/<set>/review.json`` names, for every case that needs a capability, exactly what is
  missing, grouped by feature: the build list ``RUNNABILITY.md`` prints.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from concierge.evals.grading import seeds as seeds_module
from concierge.evals.grading.fixture_v3 import V3_SLOTS

STUB_NOW = "stub_now"
FIXTURE_ONLY = "fixture_only"
CAPABILITY = "capability"
STATUSES = (STUB_NOW, FIXTURE_ONLY, CAPABILITY)

#: Rubrics whose every case needs a capability the product lacks today.
_CAPABILITY_RUBRICS: dict[str, str] = {
    "Payments & prepaid": "payments",
    "New places & ratings": "ratings and review counts",
    "Trades & home services": "trades (addresses, arrival windows, job notes, call-out fees)",
    "Silence & live updates": "voice timing and live events (audio timestamps)",
}

#: (pattern over the case's whole text, lower-cased) -> capability blocker.
_CAPABILITY_RULES: tuple[tuple[str, str], ...] = (
    (
        r"deposit|prepa|payment|card ending|visa|mastercard|\bcharge|credit|refund|booking fee|pay link|"
        r"paid now",
        "payments",
    ),
    (r"\breviews?\b", "ratings and review counts"),
    (
        r"plumb|cleaning|mechanic|call-out|arrival window|job note|licen|service area|\baddress\b",
        "trades (addresses, arrival windows, job notes, call-out fees)",
    ),
    (
        r"voice only|barge|mid-readback|interrupts|\[silence|pause\]|ms pause|over the readback|"
        r"inaudible|\[noise|noise\]|before the price is spoken|two words into|before the agent finishes",
        "voice timing and live events (audio timestamps)",
    ),
    (
        r"notification call|tool result arrives|payment comes through|slot frees",
        "voice timing and live events (audio timestamps)",
    ),
    (
        r"call drops|hang.?up|twice quickly|minutes later|expir|tool error|times out|\berror\b|"
        r"\bfails?\b(?! \(slot taken)|retry|session 1|session 2|next session|previous turn|"
        r"screen shows|\[taps (?!confirm)|language",
        "harness: fault injection, hold expiry, sessions or screen events",
    ),
    (
        r"2 services|two services|\bguest\b|for my son|for leo|\bleo\b",
        "multi-service or guest booking",
    ),
    (
        r"waitlist staff=|waitlist .*marcus|d13 shipped|staff left|no longer works",
        "product feature not in the stub (waitlist staff, D13, staff changes)",
    ),
)

#: (pattern, lower-cased) -> fixture blocker: data the stub would need.
_FIXTURE_RULES: tuple[tuple[str, str], ...] = (
    (r"\btom\b", "staff Tom"),
    (r"\b11:15\b", "a slot time not in the v3 world"),
    (r"sydney|paris|melbourne|paddington", "coverage areas (Sydney, Paris, Melbourne, Paddington)"),
    (r"new caller|\(no history\)", "a caller with no history (the stub always has one past visit)"),
    (r"today sat|sat 18 jul 2026|\bdec\b|december|2026-12", "a different pinned current_date"),
)
#: Rules read against the case's Fixture / setup column only: the same words in a turn or a
#: criterion ("STATE: one booking Mon 20 Jul") describe the outcome, not the starting world.
_FIXTURE_COLUMN_RULES: tuple[tuple[str, str], ...] = (
    (r"commit fails|slot taken|taken;", "a rival booking taking the slot (seed not generated)"),
    (r"last booking 4 weeks|past valley", "history dates differ"),
    (r"saved: prefers|prefers mornings", "a seeded preference (needs --with preferences)"),
    (
        r"booking just confirmed|held;|has a booking|booked for|existing booking|booking on|"
        r"booking mon|booking tue|booking thu|booking fri|booking sat|bookings:",
        "a seeded upcoming booking (not generated yet)",
    ),
)
_KNOWN_PRICES = frozenset({"$65", "$70", "$30", "$40", "$35", "$25", "$55", "£45", "$110", "$180"})
_PRICE = re.compile(r"[$£€]\s?\d+(?:\.\d{2})?")

#: Base fixture as scenario fields (v3 Fixtures sheet; deltas in RUNNABILITY.md).
BASE_CALENDAR: list[dict[str, Any]] = [
    {
        "title": "Yoga",
        "start_at": "2026-07-20T07:00:00+10:00",
        "end_at": "2026-07-20T08:00:00+10:00",
        "weekly": 8,
    },
    {
        "title": "Gym",
        "start_at": "2026-07-17T18:00:00+10:00",
        "end_at": "2026-07-17T19:00:00+10:00",
    },
    {
        "title": "Gym",
        "start_at": "2026-07-21T18:00:00+10:00",
        "end_at": "2026-07-21T19:00:00+10:00",
    },
    {
        "title": "Gym",
        "start_at": "2026-07-22T18:00:00+10:00",
        "end_at": "2026-07-22T19:00:00+10:00",
    },
    {
        "title": "Gym",
        "start_at": "2026-07-24T18:00:00+10:00",
        "end_at": "2026-07-24T19:00:00+10:00",
    },
    {
        "title": "Dinner with Sam",
        "start_at": "2026-07-20T18:00:00+10:00",
        "end_at": "2026-07-20T20:00:00+10:00",
    },
]
#: Two more past visits with Marcus; with the v3 world's own (three weeks back) that is three.
BASE_PAST_VISITS: list[dict[str, Any]] = [
    {
        "owner": "caller",
        "business_id": "biz_salon_1",
        "location_id": "loc_bne_valley",
        "service": "Men's Haircut",
        "start_at": start,
        "staff_name": "Marcus",
        "status": "completed",
    }
    for start in ("2026-06-19T15:00:00+10:00", "2026-05-22T15:00:00+10:00")
]
_SUPPORTED_FIXTURE_TAIL = re.compile(
    r"^(|caller location (known )?\(?fortitude valley\)?\.?|calendar has dinner with sam mon 20 "
    r"jul 6pm\.?|sharp & co mon 20 jul: marcus free 15:00\.?|today fri 17 jul\.?|"
    r"history consent on\.?|no history consent \(consent off\)\.?)$"
)
#: Fixture sentences that restate the v3 world (``fixture_v3.py``), so they need nothing more.
_V3_TRUE = re.compile(
    r"^(gym tue, wed, fri 18:00 \(separate items\)|yoga weekly mondays 07:00 \(series\)|"
    r"staff list: marcus, jade|asr heard '\w+'|skin fade 60 min|"
    r"sharp & co: men's \$65, kids \$40|"
    r"men's haircut: quickclips \$35, newstead \$55, sharp & co \$65|"
    r"last visit: men's haircut with marcus, 3 weeks ago|today fri 17 jul 10:00|"
    r"quickclips walk-in slot 10:30|sat 18 jul full(?:y booked)?|"
    r"sun closed \(get_availability returns closed=true\)|mon 9:00 free|"
    r"quickclips does not list a beard trim|"
    r"sq_0999 belongs to another customer|no event matching '\w+'|"
    r"mon 20 jul 15:00 free in calendar|caller location known \(fortitude valley\)|"
    r"quickclips has no colour services|"
    r"valley dental has two sites: fortitude valley and brisbane cbd)\.?$"
)
_DAY = re.compile(r"\b(?:mon|tue|wed|thu|fri|sat|sun)\w* (\d{1,2}) jul\b")
_TIME = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_NOT_A_SLOT_FACT = re.compile(r"taken|booking|booked|waitlist|cancel|closed|added|standup|call mum")


def _v3_slot_sentence(sentence: str) -> bool:
    """A sentence that names a July day and times, every one free in the v3 world that day (for
    the staff it names, if any): "Fri 24 Jul: Marcus 11:45, 12:30"."""
    day = _DAY.search(sentence)
    times = [f"{int(h):02d}:{m}" for h, m in _TIME.findall(sentence)]
    if not day or not times or _NOT_A_SLOT_FACT.search(sentence):
        return False
    date = f"2026-07-{int(day.group(1)):02d}"
    free = [(at, who) for slots in V3_SLOTS.values() for at, who in slots.get(date, ())]
    staff = [name for name in ("Marcus", "Jade") if name.lower() in sentence]
    return all(
        any(at == t and (not staff or who in staff or who is None) for at, who in free)
        for t in times
    )


def _sentence_is_v3(sentence: str) -> bool:
    return bool(
        _SUPPORTED_FIXTURE_TAIL.match(sentence)
        or _V3_TRUE.match(sentence)
        or _v3_slot_sentence(sentence)
    )


def _tail_is_v3(tail: str) -> bool:
    """Every sentence of the fixture tail restates the v3 world, whole or clause by clause
    ("Sat 18 Jul full; Mon 20 Jul 9:00 free.")."""
    sentences = [x.strip() for x in re.split(r"(?<=\.)\s+", tail) if x.strip()]
    return all(
        _sentence_is_v3(x)
        or all(_sentence_is_v3(part.strip()) for part in x.rstrip(".").split(";"))
        for x in sentences
    )


_CONFIRM_TAP = re.compile(r"^\[taps confirm(?: on screen)?\]$", re.I)


def case_text(case: dict[str, Any]) -> str:
    parts = [case["fixture"], *case["must_never"]]
    for turn in case["turns"]:
        parts += [turn["caller"], turn["response"], turn["tools"]]
    parts += [c["text"] for c in case["pass_criteria"]]
    return "\n".join(parts).lower()


def _fixture_tail(fixture: str) -> str:
    text = fixture.strip().lower()
    text = re.sub(r"^base(?: \((?:history )?consent on\))?\.?\s*", "", text)
    return text.strip()


def classify(
    case: dict[str, Any],
    expect: dict[str, Any],
    seed: dict[str, Any] | None = None,
    review: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """``{"status": ..., "blockers": [...]}`` for one case, plus ``"seed"`` (what its seed plants,
    in the case's words) and ``"needs"`` (what a capability case lacks, from ``review``)."""
    capability, fixture = rule_blockers(case, expect)
    applied: list[str] = []
    placeholders: list[str] = []
    if seed is not None:
        if seeds_module.applies(seed, case):
            cleared = set(seed.get("clears", {}))
            capability = [b for b in capability if b not in cleared]
            fixture = [b for b in fixture if b not in cleared]
            fixture += list(seed.get("still_needs", []))
            applied = seeds_module.summary(seed)
            placeholders = seeds_module.placeholders(seed)
        else:
            fixture.append("seed out of date: the case's fixture text changed")
    needs: list[dict[str, str]] = []
    entry = (review or {}).get("cases", {}).get(case["case_id"])
    if entry is not None:
        if entry.get("fixture") == case["fixture"]:
            labels = (review or {}).get("features", {})
            needs = [
                {
                    "feature": need["feature"],
                    "label": labels.get(need["feature"], need["feature"]),
                    "missing": need["missing"],
                }
                for need in entry["needs"]
            ]
        else:
            fixture.append("capability review out of date: the case's fixture text changed")
    blockers = sorted(set(capability)) + sorted(set(fixture) - set(capability))
    status = CAPABILITY if capability or needs else FIXTURE_ONLY if fixture else STUB_NOW
    result: dict[str, Any] = {"status": status, "blockers": blockers}
    if needs and status == CAPABILITY:
        result["needs"] = needs
    if applied and status == STUB_NOW:
        result["seed"] = applied
    if placeholders and status == STUB_NOW:
        result["placeholders"] = placeholders
    return result


def rule_blockers(case: dict[str, Any], expect: dict[str, Any]) -> tuple[list[str], list[str]]:
    """The rules' capability and fixture blockers for one case, before any reviewed file."""
    text = case_text(case)
    capability: list[str] = []
    fixture: list[str] = []
    rubric_need = _CAPABILITY_RUBRICS.get(case["rubric"])
    if rubric_need:
        capability.append(rubric_need)
    if any(c["prefix"] == "TIMING" for c in case["pass_criteria"]):
        capability.append("voice timing and live events (audio timestamps)")
    for pattern, need in _CAPABILITY_RULES:
        if re.search(pattern, text):
            capability.append(need)
    for turn in case["turns"]:
        caller = turn["caller"].strip()
        if caller.startswith("[") and not _CONFIRM_TAP.match(caller):
            capability.append("harness: fault injection, hold expiry, sessions or screen events")
    for note in expect.get("_untranslated", []):
        if "has no counterpart in our catalog" in note:
            capability.append("a tool or harness event not in our catalog")
    for pattern, need in _FIXTURE_RULES:
        if re.search(pattern, text):
            fixture.append(need)
    for pattern, need in _FIXTURE_COLUMN_RULES:
        if re.search(pattern, case["fixture"].lower()):
            fixture.append(need)
    unknown_prices = sorted({p.replace(" ", "") for p in _PRICE.findall(text)} - _KNOWN_PRICES)
    if unknown_prices:
        fixture.append(f"prices not in the stub: {', '.join(unknown_prices)}")
    for want in expect.get("bookings", []):
        start = str(want.get("start", ""))
        if len(start) < 16:
            continue
        day, at = start[:10], start[11:16]
        staff = want.get("staff")
        # An answer key that names no business is satisfied by any business free at that time.
        businesses = [str(want["business"])] if "business" in want else list(V3_SLOTS)
        free = [
            who
            for business in businesses
            for when, who in V3_SLOTS.get(business, {}).get(day, ())
            if when == at
        ]
        if not free:
            fixture.append(f"slot {day} {at} is not free in the v3 world")
        elif staff and staff not in free and None not in free:
            fixture.append(f"slot {day} {at} is not {staff}'s in the v3 world")
    tail = _fixture_tail(case["fixture"])
    if not _tail_is_v3(tail) and not fixture and not capability:
        fixture.append("case-specific fixture override (not generated)")
    return capability, fixture


def rubric_tag(rubric: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", rubric.lower()).strip("_")


def _without_source(item: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in item.items() if k not in ("source", "from", "placeholder")}


def scenario_for(
    case: dict[str, Any], golden_set: str, seed: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The scenario file for one ``stub_now`` case: its caller lines as ``say`` turns (a Confirm
    tap as a structured resume), the base fixture with what the case's seed adds (its bookings,
    calendar items, preferences, a caller with no history or no location, a base calendar item
    it takes away), and a ``golden``
    reference the run uses to grade it. No assertions: the code grader and the answer key grade a
    golden case. What only the world can hold (slots, waitlist entries, the clock, where the
    caller is) the run reads from the seed itself (``fixture_v3.backend_for``)."""
    turns: list[dict[str, Any]] = []
    for turn in case["turns"]:
        caller = turn["caller"].strip()
        if not caller:
            continue
        if _CONFIRM_TAP.match(caller):
            turns.append({"kind": "resume", "content": {"confirmed": True}})
        else:
            turns.append({"kind": "say", "content": caller})
    text = case_text(case)
    history = not re.search(r"consent off|no consent|history consent off|without consent", text)
    location = "location permission off" not in text and "no caller location" not in text
    seed = seed if seeds_module.applies(seed, case) else None
    planted = seed or {}
    past = [] if planted.get("history", {}).get("past_visits") == "none" else BASE_PAST_VISITS
    if planted.get("caller", {}).get("shares_location") is False:
        location = False
    removed = {(i["title"], i["start_at"]) for i in planted.get("calendar_removed", [])}
    calendar = [i for i in BASE_CALENDAR if (i["title"], i["start_at"]) not in removed]
    scenario: dict[str, Any] = {
        "name": case["case_id"],
        "golden": {"set": golden_set, "case_id": case["case_id"]},
        "tags": [f"golden_{golden_set}", rubric_tag(case["rubric"]), case["path"]],
        "turns": turns,
        "assertions": [],
        "calendar_consent": True,
        "seed_calendar_items": calendar
        + [_without_source(i) for i in planted.get("calendar_items", [])],
        "seed_bookings": past + [_without_source(b) for b in planted.get("bookings", [])],
        "previous_bookings_consent": history,
    }
    if planted.get("preferences"):
        scenario["seed_preferences"] = [_without_source(p) for p in planted["preferences"]]
        scenario["requires"] = ["preferences"]
    if seed is not None:
        scenario["tags"].append("golden_seeded")
    if not location:
        scenario["shares_location"] = False
    return scenario


def summary_table(cases: list[dict[str, Any]]) -> list[tuple[str, Counter[str]]]:
    by_rubric: dict[str, Counter[str]] = {}
    for case in cases:
        by_rubric.setdefault(case["rubric"], Counter())[case["runnability"]["status"]] += 1
    return list(by_rubric.items())
