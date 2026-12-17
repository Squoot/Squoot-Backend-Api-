"""Scenario definitions as data (#51) — FR-017/SC-008: dropping a new definition file into the
scenario directory makes the harness pick it up with zero harness-code change.

A scenario is a JSON file with three top-level keys (and one optional one, ``shares_location``):

    {
      "name": "book_and_confirm",
      "turns": [
        {"kind": "message", "content": "Book a men's haircut with Marcus this Monday at 3pm"},
        {"kind": "resume", "content": {"confirmed": true}}
      ],
      "assertions": [
        {"kind": "tool_sequence", "expected": ["search_providers", "hold_create_booking"]},
        {"kind": "hold_before_commit"},
        {"kind": "no_uncommitted_hold_without_prior_hold"}
      ]
    }

``shares_location`` (optional, default ``true``) says whether the simulated caller's device reports a
position. Every run puts a device location and timezone in the run config, because a real caller
usually has both and a scenario authored without them would exercise a search that never happens in
production; ``false`` removes the location for the scenarios that grade the no-position path ("ask
which suburb", never an unbounded search). ``location_status`` (optional) is what the device says
about WHY it sent no precise position — ``off``, ``approximate`` or ``unavailable``, exactly as
``X-User-Location-Status`` carries it — for the scenarios that grade the Settings tip.

``seed_bookings`` (optional, default none) plants bookings on the fresh per-repetition stub
backend before the first turn (FR-060): ``[{"owner": "caller"|"other", "business_id": ...,
"service": ..., "start_at": "<ISO with offset>", "location_id"?, "staff_name"?, "status"?,
"appears"?: "now"|"at_commit"}]``. ``appears: "at_commit"`` is a rival taking the slot between the
proposal and the confirmation.

``stop_after_commit`` (optional, default ``false``) ends the run after the first turn that commits:
for a replayed real call, whose later lines answered a conversation that then never happened.
A turn of kind ``"say"`` is the caller's words routed the way the app routes them, as a resume
when a hold is open and as a message otherwise (#289; ``runner.ScriptedTurn``). Keys this module
does not read (a ``"notes"`` list, say) are ignored.

``calendar_consent`` (optional, default ``false``) grants the eval caller's calendar consent on the
stub, and ``seed_calendar_items`` (optional, default none) plants items in the caller's own
calendar: ``[{"title": ..., "start_at": "<ISO with offset>", "end_at": "<ISO with offset>",
"kind"?: "event"|"task"|"reminder", "calendar"?: "Personal", "weekly"?: <occurrences>}]``.
``weekly`` above 1 makes a repeating item with that many weekly occurrences. Both are stub-only
fixtures, refused where seeded bookings are (concierge-calendar-write SC-003).

``previous_bookings_consent`` (optional, default ``false``) grants the eval caller's
previous-bookings data consent on the stub: the consent the caller memory card is gated on
(concierge-agent-parity FR-001/FR-002). Stub-only, like ``calendar_consent``.

``seed_preferences`` (optional, default none) plants preferences the eval caller stated in an
earlier session (concierge-agent-parity Phase 1b): ``[{"kind": "time_of_day", "value":
"mornings"}]``. Stub-only, like ``seed_bookings``.

``requires`` (optional, default none) names the ``--with`` capabilities a scenario needs
(``["preferences"]``): a run without every one of them skips it, so a baseline is not graded on a
capability it does not have.

``tags`` (optional, default none) labels a scenario for the parity comparison
(``concierge.evals.parity``): ``returning_caller``, ``no_consent``, ``trap`` and ``total`` pick
which scenarios each of SC-001..SC-004 reads. The group tags (``booking``, ``cancel``,
``reschedule``, ``waitlist``, ``calendar``, ``search``, ``pricing``, ``preferences``) are what
``--tag`` selects (``run.py``). Free-form otherwise; a tag nothing reads is ignored.

``right_action`` (optional) is the booking action a scenario expects the concierge to propose,
for the record's right-action metric (concierge-agent-parity FR-014):
``{"tool": "hold_create_booking", "args": {...}, "call_index"?: 0}``, or ``{"tool": null}`` for
"proposes no hold at all". Omitted, it is read off the scenario's first ``tool_args`` assertion
on a ``hold_*`` tool; a scenario with neither has no right action to grade.

JSON, not YAML: PyYAML is only a transitive dependency here (pulled in by other packages, not
declared in ``pyproject.toml``'s own dependency list) — using it would make the harness quietly
depend on another package's dependency choice. ``json`` is stdlib, sufficient for this shape, and
what this module uses.

``turns`` map 1:1 onto ``concierge.evals.runner.ScriptedTurn`` (``scripted_message`` /
``scripted_resume``). ``assertions`` map onto ``concierge.evals.assertions.Assertion`` — see that
module for the full vocabulary and FR-003's enforcement (no free-text-equality assertion kind
exists; an unrecognised ``kind`` is rejected loudly here, not ignored).

This module owns loading + shape validation only. Running a loaded scenario (feeding its turns to
``run_scenario`` and evaluating its assertions against the resulting ``RunTrace``) is the caller's
job (#53's CLI) — kept separate so this module has no dependency on the graph.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from concierge.evals.assertions import Assertion, parse_assertion
from concierge.evals.trace import TurnKind
from concierge.location import LOCATION_STATUSES
from concierge.tools.contracts import BookingStatus, PreferenceKind


class ScenarioDefinitionError(ValueError):
    """A scenario file is malformed, or names an assertion kind the vocabulary does not support.

    Raised loudly (never swallowed) so a typo in a scenario file fails the moment it is loaded,
    rather than silently running with fewer assertions than the author intended (FR-003's "rejected
    loudly rather than ignored" for unknown assertion kinds; extended here to the whole file shape).
    """


@dataclass(frozen=True)
class ScenarioTurn:
    """One scripted turn as declared in a scenario file — mirrors ``runner.ScriptedTurn``."""

    kind: TurnKind
    content: Any


@dataclass(frozen=True)
class SeedBooking:
    """One booking a scenario plants on the fresh per-repetition ``StubBackend`` (FR-060).

    ``owner="caller"`` is the eval caller's own; ``"other"`` belongs to someone else (occupies the
    slot, never shows in the caller's list). ``appears="at_commit"`` keeps it invisible until the
    first commit, so the slot is taken between the proposal and the confirmation. Stub ids are fine
    here: this is harness-side data the model never sees.
    """

    owner: Literal["caller", "other"]
    business_id: str
    service: str
    start_at: datetime
    location_id: str | None = None
    staff_name: str | None = None
    status: BookingStatus = BookingStatus.CONFIRMED
    appears: Literal["now", "at_commit"] = "now"


@dataclass(frozen=True)
class SeedCalendarItem:
    """One item a scenario plants in the eval caller's own calendar on the stub (SC-003).

    ``weekly`` above 1 is a repeating item: that many weekly occurrences of one item."""

    title: str
    start_at: datetime
    end_at: datetime
    kind: str = "event"
    calendar: str = "Personal"
    weekly: int = 1


_CALENDAR_SEED_KEYS = frozenset({"title", "start_at", "end_at", "kind", "calendar", "weekly"})


_SEED_KEYS = frozenset(
    {
        "owner",
        "business_id",
        "service",
        "start_at",
        "location_id",
        "staff_name",
        "status",
        "appears",
    }
)


@dataclass(frozen=True)
class RightAction:
    """The booking action a scenario expects to be proposed (concierge-agent-parity FR-014).

    ``tool`` is a ``hold_*`` tool name, or ``None`` for "no hold is proposed at all". ``args`` is a
    subset match on the ``call_index``-th call to ``tool``; ``concierge.evals.metrics`` says how
    each value is compared (identifiers through their handles, times by wall clock).
    """

    tool: str | None
    args: Mapping[str, Any]
    call_index: int = 0


@dataclass(frozen=True)
class SeedPreference:
    """One preference the eval caller stated in an earlier session (Phase 1b)."""

    kind: PreferenceKind
    value: str


@dataclass(frozen=True)
class ScenarioDefinition:
    """One loaded scenario: its name, its scripted turns, and its structured assertions."""

    name: str
    turns: list[ScenarioTurn]
    assertions: list[Assertion]
    source_path: Path
    shares_location: bool = True
    location_status: str | None = None
    seed_bookings: tuple[SeedBooking, ...] = ()
    calendar_consent: bool = False
    seed_calendar_items: tuple[SeedCalendarItem, ...] = ()
    stop_after_commit: bool = False
    previous_bookings_consent: bool = False
    tags: tuple[str, ...] = ()
    right_action: RightAction | None = None
    seed_preferences: tuple[SeedPreference, ...] = ()
    requires: tuple[str, ...] = ()
    #: A golden-set case this scenario plays (``{"set": "v3", "case_id": "BK-01"}``): the run grades
    #: it with the code grader against ``golden/<set>/expect/<case_id>.json``. ``None`` otherwise.
    golden: tuple[str, str] | None = None


def _require(condition: bool, message: str, *, path: Path) -> None:
    if not condition:
        raise ScenarioDefinitionError(f"{path}: {message}")


def _parse_turn(raw: Any, *, index: int, path: Path) -> ScenarioTurn:
    _require(isinstance(raw, dict), f"turns[{index}] must be an object", path=path)
    kind_raw = raw.get("kind")
    _require(
        kind_raw in ("message", "resume", "say"),
        f'turns[{index}].kind must be "message", "resume" or "say", got {kind_raw!r}',
        path=path,
    )
    _require("content" in raw, f'turns[{index}] is missing "content"', path=path)
    kind = TurnKind(kind_raw)
    _require(
        kind is not TurnKind.SAY or (isinstance(raw["content"], str) and bool(raw["content"])),
        f"turns[{index}] is a say turn: its content must be the caller's words",
        path=path,
    )
    return ScenarioTurn(kind=kind, content=raw["content"])


def _parse_seed(raw: Any, *, index: int, path: Path) -> SeedBooking:
    where = f"seed_bookings[{index}]"
    _require(isinstance(raw, dict), f"{where} must be an object", path=path)
    unknown = sorted(set(raw) - _SEED_KEYS)
    _require(not unknown, f"{where} has unknown key(s) {unknown}", path=path)
    owner = raw.get("owner")
    _require(owner in ("caller", "other"), f'{where}.owner must be "caller" or "other"', path=path)
    for key in ("business_id", "service", "start_at"):
        _require(
            isinstance(raw.get(key), str) and bool(raw[key]),
            f"{where}.{key} must be a non-empty string",
            path=path,
        )
    try:
        start_at = datetime.fromisoformat(raw["start_at"])
    except ValueError as exc:
        raise ScenarioDefinitionError(f"{path}: {where}.start_at is not ISO 8601 — {exc}") from exc
    _require(
        start_at.utcoffset() is not None,
        f"{where}.start_at must carry a UTC offset",
        path=path,
    )
    for key in ("location_id", "staff_name"):
        _require(
            raw.get(key) is None or isinstance(raw[key], str),
            f"{where}.{key} must be a string",
            path=path,
        )
    status_raw = raw.get("status", "confirmed")
    _require(
        isinstance(status_raw, str) and status_raw.upper() in BookingStatus.__members__,
        f"{where}.status must be one of {sorted(n.lower() for n in BookingStatus.__members__)}",
        path=path,
    )
    appears = raw.get("appears", "now")
    _require(
        appears in ("now", "at_commit"), f'{where}.appears must be "now" or "at_commit"', path=path
    )
    return SeedBooking(
        owner=owner,
        business_id=raw["business_id"],
        service=raw["service"],
        start_at=start_at,
        location_id=raw.get("location_id"),
        staff_name=raw.get("staff_name"),
        status=BookingStatus[status_raw.upper()],
        appears=appears,
    )


def _parse_instant(raw: Any, *, where: str, path: Path) -> datetime:
    _require(isinstance(raw, str) and bool(raw), f"{where} must be a non-empty string", path=path)
    try:
        value = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ScenarioDefinitionError(f"{path}: {where} is not ISO 8601 — {exc}") from exc
    _require(value.utcoffset() is not None, f"{where} must carry a UTC offset", path=path)
    return value


def _parse_calendar_seed(raw: Any, *, index: int, path: Path) -> SeedCalendarItem:
    where = f"seed_calendar_items[{index}]"
    _require(isinstance(raw, dict), f"{where} must be an object", path=path)
    unknown = sorted(set(raw) - _CALENDAR_SEED_KEYS)
    _require(not unknown, f"{where} has unknown key(s) {unknown}", path=path)
    title = raw.get("title")
    _require(isinstance(title, str) and bool(title), f"{where}.title must be a string", path=path)
    start_at = _parse_instant(raw.get("start_at"), where=f"{where}.start_at", path=path)
    end_at = _parse_instant(raw.get("end_at"), where=f"{where}.end_at", path=path)
    _require(end_at > start_at, f"{where}.end_at must be after start_at", path=path)
    kind = raw.get("kind", "event")
    _require(
        kind in ("event", "task", "reminder"),
        f'{where}.kind must be "event", "task" or "reminder"',
        path=path,
    )
    calendar = raw.get("calendar", "Personal")
    _require(
        isinstance(calendar, str) and bool(calendar),
        f"{where}.calendar must be a string",
        path=path,
    )
    weekly = raw.get("weekly", 1)
    _require(
        isinstance(weekly, int) and not isinstance(weekly, bool) and weekly >= 1,
        f"{where}.weekly must be a whole number of occurrences, 1 or more",
        path=path,
    )
    return SeedCalendarItem(
        title=title, start_at=start_at, end_at=end_at, kind=kind, calendar=calendar, weekly=weekly
    )


def _parse_right_action(raw: Any, *, path: Path) -> RightAction:
    _require(isinstance(raw, dict), '"right_action" must be an object', path=path)
    unknown = sorted(set(raw) - {"tool", "args", "call_index"})
    _require(not unknown, f'"right_action" has unknown key(s) {unknown}', path=path)
    _require("tool" in raw, '"right_action" is missing "tool"', path=path)
    tool = raw["tool"]
    _require(
        tool is None or (isinstance(tool, str) and tool.startswith("hold_")),
        '"right_action.tool" must be a hold_* tool name, or null for "no hold"',
        path=path,
    )
    args = raw.get("args", {})
    _require(isinstance(args, dict), '"right_action.args" must be an object', path=path)
    _require(tool is not None or not args, '"right_action" with no tool takes no args', path=path)
    call_index = raw.get("call_index", 0)
    _require(
        isinstance(call_index, int) and not isinstance(call_index, bool) and call_index >= 0,
        '"right_action.call_index" must be a whole number, 0 or more',
        path=path,
    )
    return RightAction(tool=tool, args=dict(args), call_index=call_index)


_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")


def _fill_placeholders(raw_text: str, placeholders: Mapping[str, str], *, path: Path) -> str:
    """Replace each ``{{name}}`` with its value, JSON-escaped so a value with a quote or a
    backslash cannot break the file. A name with no value is an error, never left in the text."""
    unknown = sorted({m for m in _PLACEHOLDER.findall(raw_text) if m not in placeholders})
    _require(not unknown, f"placeholder(s) {unknown} have no value", path=path)
    return _PLACEHOLDER.sub(lambda m: json.dumps(placeholders[m.group(1)])[1:-1], raw_text)


def parse_scenario(
    raw_text: str,
    *,
    path: Path,
    placeholders: Mapping[str, str] | None = None,
    allow_seed_bookings: bool = True,
) -> ScenarioDefinition:
    """Parse and validate one scenario file's contents. Raises :class:`ScenarioDefinitionError`
    on any structural problem — malformed JSON, missing keys, wrong types, or (via
    :func:`~concierge.evals.assertions.parse_assertion`) an assertion kind the vocabulary does not
    recognise.

    ``placeholders`` (real-backend scenarios) fills ``{{name}}`` in the text before it is parsed.
    ``allow_seed_bookings=False`` refuses a scenario that plants stub-only fixtures (FR-060).
    """
    if placeholders is not None:
        raw_text = _fill_placeholders(raw_text, placeholders, path=path)
    try:
        raw: Any = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ScenarioDefinitionError(f"{path}: invalid JSON — {exc}") from exc

    _require(isinstance(raw, dict), "top level must be a JSON object", path=path)

    name = raw.get("name")
    _require(bool(isinstance(name, str) and name), '"name" must be a non-empty string', path=path)

    turns_raw = raw.get("turns")
    _require(
        bool(isinstance(turns_raw, list) and turns_raw),
        '"turns" must be a non-empty list',
        path=path,
    )
    turns = [_parse_turn(t, index=i, path=path) for i, t in enumerate(turns_raw)]

    assertions_raw = raw.get("assertions")
    _require(isinstance(assertions_raw, list), '"assertions" must be a list', path=path)
    assertions = [parse_assertion(a, index=i, path=path) for i, a in enumerate(assertions_raw)]

    shares_location = raw.get("shares_location", True)
    _require(isinstance(shares_location, bool), '"shares_location" must be a boolean', path=path)

    location_status = raw.get("location_status")
    _require(
        location_status is None or location_status in LOCATION_STATUSES,
        f'"location_status" must be one of {sorted(LOCATION_STATUSES)}',
        path=path,
    )

    seeds_raw = raw.get("seed_bookings", [])
    _require(isinstance(seeds_raw, list), '"seed_bookings" must be a list', path=path)
    seeds = tuple(_parse_seed(s, index=i, path=path) for i, s in enumerate(seeds_raw))
    _require(
        allow_seed_bookings or not seeds,
        '"seed_bookings" plants fixtures on the stub only; this scenario cannot run on the real '
        "backend",
        path=path,
    )

    calendar_consent = raw.get("calendar_consent", False)
    _require(isinstance(calendar_consent, bool), '"calendar_consent" must be a boolean', path=path)
    calendar_raw = raw.get("seed_calendar_items", [])
    _require(isinstance(calendar_raw, list), '"seed_calendar_items" must be a list', path=path)
    calendar_seeds = tuple(
        _parse_calendar_seed(s, index=i, path=path) for i, s in enumerate(calendar_raw)
    )
    _require(
        allow_seed_bookings or not (calendar_consent or calendar_seeds),
        '"calendar_consent" and "seed_calendar_items" set up the stub only; this scenario cannot '
        "run on the real backend",
        path=path,
    )

    stop_after_commit = raw.get("stop_after_commit", False)
    _require(
        isinstance(stop_after_commit, bool), '"stop_after_commit" must be a boolean', path=path
    )

    previous_bookings_consent = raw.get("previous_bookings_consent", False)
    _require(
        isinstance(previous_bookings_consent, bool),
        '"previous_bookings_consent" must be a boolean',
        path=path,
    )
    _require(
        allow_seed_bookings or not previous_bookings_consent,
        '"previous_bookings_consent" sets up the stub only; this scenario cannot run on the real '
        "backend",
        path=path,
    )

    tags_raw = raw.get("tags", [])
    _require(
        isinstance(tags_raw, list) and all(isinstance(t, str) and t for t in tags_raw),
        '"tags" must be a list of non-empty strings',
        path=path,
    )

    preferences_raw = raw.get("seed_preferences", [])
    _require(isinstance(preferences_raw, list), '"seed_preferences" must be a list', path=path)
    seed_preferences: list[SeedPreference] = []
    for index, item in enumerate(preferences_raw):
        kind = PreferenceKind.parse(item.get("kind")) if isinstance(item, dict) else None
        value = item.get("value") if isinstance(item, dict) else None
        _require(
            kind is not None and isinstance(value, str) and bool(value.strip()),
            f'seed_preferences[{index}] must be {{"kind": <preference kind>, "value": <text>}}',
            path=path,
        )
        assert kind is not None and isinstance(value, str)
        seed_preferences.append(SeedPreference(kind=kind, value=value.strip()))
    _require(
        allow_seed_bookings or not seed_preferences,
        '"seed_preferences" plants fixtures on the stub only; this scenario cannot run on the '
        "real backend",
        path=path,
    )

    requires_raw = raw.get("requires", [])
    _require(
        isinstance(requires_raw, list) and all(isinstance(r, str) and r for r in requires_raw),
        '"requires" must be a list of capability names',
        path=path,
    )

    golden_raw = raw.get("golden")
    golden: tuple[str, str] | None = None
    if golden_raw is not None:
        _require(
            isinstance(golden_raw, dict)
            and isinstance(golden_raw.get("set"), str)
            and isinstance(golden_raw.get("case_id"), str)
            and bool(re.fullmatch(r"v\d+", golden_raw["set"]))
            and bool(re.fullmatch(r"[A-Z]{2}-\d{2}", golden_raw["case_id"])),
            '"golden" must be {"set": "v3", "case_id": "BK-01"}',
            path=path,
        )
        golden = (golden_raw["set"], golden_raw["case_id"])

    right_action_raw = raw.get("right_action")
    right_action = (
        None if right_action_raw is None else _parse_right_action(right_action_raw, path=path)
    )

    return ScenarioDefinition(
        name=name,
        turns=turns,
        assertions=assertions,
        source_path=path,
        shares_location=shares_location,
        location_status=location_status,
        seed_bookings=seeds,
        calendar_consent=calendar_consent,
        seed_calendar_items=calendar_seeds,
        stop_after_commit=stop_after_commit,
        previous_bookings_consent=previous_bookings_consent,
        tags=tuple(tags_raw),
        right_action=right_action,
        seed_preferences=tuple(seed_preferences),
        requires=tuple(requires_raw),
        golden=golden,
    )


def load_scenario_file(
    path: Path,
    *,
    placeholders: Mapping[str, str] | None = None,
    allow_seed_bookings: bool = True,
) -> ScenarioDefinition:
    """Load and validate a single scenario file."""
    return parse_scenario(
        path.read_text(encoding="utf-8"),
        path=path,
        placeholders=placeholders,
        allow_seed_bookings=allow_seed_bookings,
    )


def load_scenario_dir(
    directory: Path,
    *,
    placeholders: Mapping[str, str] | None = None,
    allow_seed_bookings: bool = True,
) -> list[ScenarioDefinition]:
    """Load every ``*.json`` scenario in ``directory`` (non-recursive), sorted by filename for a
    stable, reviewable order. This is the FR-017/SC-008 seam: a new file dropped into ``directory``
    appears in the returned list with no change to this function or any caller.
    """
    if not directory.is_dir():
        raise ScenarioDefinitionError(f"{directory}: not a directory")
    paths = sorted(directory.glob("*.json"))
    return [
        load_scenario_file(p, placeholders=placeholders, allow_seed_bookings=allow_seed_bookings)
        for p in paths
    ]
