"""The concierge changes one calendar item, at the scope the caller named, naming the version it read.

Spec: ``_spec/features/concierge-calendar-write/`` (Orkateq/squoot_AI#233), task T7 (#240) — edit an
item by occurrence, this-and-following or series scope. Criteria proved here, by id: FR-011 (change
title, time, notes, location, alerts, repeat rule, priority or calendar), FR-014 (a repeating item's
edit applies to the named occurrence only by default), FR-015 (the series only when the caller asks
for all of them), FR-016 (a repeat-rule change applies from the named occurrence onward, or to the
series when none is named), FR-036 ("from now on" is this-and-following), FR-038 (never a wider
scope than named), FR-046 (every edit names the version read), FR-031 (a stale version is re-read
and re-applied once if still the single match), FR-032 (no longer a match: tell the caller, change
nothing) and FR-033 (every other refusal is a fixed plain sentence, no retry). Test cases TC-011,
TC-014, TC-015, TC-016, TC-041, TC-043, TC-050, TC-030, TC-031 and TC-032 are named in each test.

The interface these tests define for the implementer (T8 complete reuses the PATCH call):

- tool ``change_calendar_item`` (never ``create_*`` / ``hold_*``: it runs inline in ``gate``, not held
  for ``confirm``), scope ``TOOL_SCOPES["change_calendar_item"] == "calendar:write"``. Intent-only
  args: ``item_id`` and ``calendar_id`` (``h_`` handles from ``find_calendar_items``),
  ``recurrence_id`` (optional ``h_`` handle of one occurrence), ``scope`` (``"this"`` |
  ``"following"`` | ``"series"``, default ``"this"``), then the change, every one optional:
  ``title``, ``day`` (``YYYY-MM-DD``), ``start`` / ``end`` / ``due`` (``HH:MM`` local), ``notes``,
  ``location``, ``alerts`` (minutes before), ``repeat``, ``priority``, ``move_to_calendar`` (a
  calendar *name*). No identity argument.
- HTTP, per edit: ``GET /v1/me/calendars/{calendar_id}/items/{item_id}`` reads the item and its
  version from the ``ETag`` header; then ``PATCH`` on the same path with ``If-Match`` set to that
  ETag (always sent) and a JSON body carrying only the changed field(s): ``title``, ``notes``,
  ``location``, ``alerts``, ``priority``, ``calendar_id`` (the target calendar's raw id, resolved
  from its name), ``start``/``end`` (``YYYY-MM-DDTHH:MM:SS`` local, optionally with ``time_zone`` /
  ``all_day``), and one key for the repeat rule.
- Scope travels in the PATCH query: occurrence = ``recurrence_id=<raw occurrence id>``;
  this-and-following = ``recurrence_id=<raw>&range=following``; series = neither parameter.
  A repeat-rule change with an occurrence named is this-and-following; with none, series.
- A ``412`` answer is a stale version: re-read with ``GET`` on the item path; if the item is still
  there with the same kind and title as first read, re-send the same body once with the new
  ETag; otherwise tell the caller it changed and send nothing more. Never a third PATCH.
- Every other refusal (Go's ``{"error": <code>, "message": ...}``) is one PATCH, no retry, no
  re-read, and a fixed plain sentence per reason; the fake's statuses/codes are listed in
  ``REFUSALS`` below.
- Success returns the same JSON report-back as ``add_calendar_item``: ``kind``, ``title``,
  ``when``, ``calendar`` and ``item_id`` (an ``h_`` handle).

Every request goes through the real ``HttpxTransport`` into ``httpx.MockTransport``, as
``test_calendar_write_match.py`` does, so URL, method, query, headers and request order are real.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.tools import TOOL_SCOPES, build_tools
from concierge.tools.backend_http import (
    CALENDAR_ITEMS_PATH,
    CALENDARS_PATH,
    DATA_CONSENTS_PATH,
    HttpBackend,
    HttpxTransport,
)
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

FIND = "find_calendar_items"
EDIT = "change_calendar_item"
CALLER = Principal(user_id="u1", access_token="tok-u1")
# Monday 2 November 2026, mid-morning in London (GMT since 25 October).
NOW = datetime(2026, 11, 2, 10, 0, tzinfo=UTC)
PERSONAL = "cal-personal-1"
WORK = "cal-work-1"
BOOKINGS = "cal-bookings-1"
THREAD = "u1:caledit"
FIRST_VERSION = 7


# --- the caller's items, in Go's ``listCalendarWindow`` row shape -------------------------------


def _z(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _local(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%S")


def _at(day: str, hour: int, minute: int = 0) -> datetime:
    return datetime.fromisoformat(day).replace(hour=hour, minute=minute, tzinfo=UTC)


def _event(
    item_id: str,
    title: str,
    start: datetime,
    *,
    calendar: str = PERSONAL,
    minutes: int = 60,
    recurrence_id: str | None = None,
) -> dict[str, Any]:
    end = start + timedelta(minutes=minutes)
    return {
        "item_id": item_id,
        "recurrence_id": recurrence_id,
        "calendar_id": calendar,
        "uid": f"uid-{item_id}",
        "kind": "event",
        "title": title,
        "all_day": False,
        "start": _local(start),
        "end": _local(end),
        "time_zone": "Europe/London",
        "status": "confirmed",
        "free_busy_status": "busy",
        "privacy": "public",
        "start_at": _z(start),
        "end_at": _z(end),
    }


def _task(item_id: str, title: str, due: datetime, *, calendar: str = PERSONAL) -> dict[str, Any]:
    return {
        "item_id": item_id,
        "recurrence_id": None,
        "calendar_id": calendar,
        "uid": f"uid-{item_id}",
        "kind": "task",
        "title": title,
        "due": _local(due),
        "time_zone": "Europe/London",
        "start_at": _z(due),
        "end_at": _z(due),
    }


def _weekly(item_id: str, title: str, first: datetime, weeks: int) -> list[dict[str, Any]]:
    """A weekly series: one row per occurrence, the same ``item_id``, each its own recurrence id."""
    return [
        {
            **_event(
                item_id,
                title,
                first + timedelta(weeks=n),
                recurrence_id=_z(first + timedelta(weeks=n)),
            ),
            "rrule": "FREQ=WEEKLY",
        }
        for n in range(weeks)
    ]


DENTIST = _event("item-dentist-1", "Dentist", _at("2026-11-05", 9))
CARD = _task("item-card-1", "Buy a birthday card", _at("2026-11-06", 17))
YOGA = _weekly("item-yoga-1", "Yoga class", _at("2026-11-04", 18), weeks=12)
YOGA_ON_THE_ELEVENTH = _z(_at("2026-11-11", 18))
EVERYTHING = [DENTIST, CARD, *YOGA]

# Go's refusals other than a stale version (FR-033): status, error code, and words the fixed
# sentence must contain (any one of them).
REFUSALS: dict[str, tuple[int, str, tuple[str, ...]]] = {
    "item-gone": (404, "item_not_found", ("no longer", "gone", "deleted")),
    "occurrence-gone": (404, "occurrence_not_found", ("occurrence", "that day", "that one")),
    "read-only-calendar": (
        403,
        "calendar_read_only",
        ("read-only", "read only", "can't be changed"),
    ),
    "invalid-time": (422, "invalid_time", ("time",)),
    "calendar-off": (503, "calendar_disabled", ("unavailable", "turned off", "isn't available")),
    "series-only-field": (422, "series_only_field", ("series", "every occurrence", "all of them")),
}


def _parse(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


class FakeSquoot:
    """squoot_be for one caller: consents, calendars, the window read, and one item's GET/PATCH."""

    def __init__(
        self,
        items: list[dict[str, Any]],
        *,
        refusal: tuple[int, str] | None = None,
        conflicts: int = 0,
        meanwhile: Callable[[FakeSquoot, str], None] | None = None,
    ) -> None:
        self.items = items
        self.requests: list[httpx.Request] = []
        self.refusal = refusal
        # How many PATCHes are answered 412 because the item changed on another device first;
        # ``meanwhile`` is that other change, applied before each such 412.
        self.conflicts = conflicts
        self.meanwhile = meanwhile
        self.masters: dict[str, dict[str, Any]] = {}
        for row in items:
            self.masters.setdefault(row["item_id"], dict(row))
        self.versions: dict[str, int] = dict.fromkeys(self.masters, FIRST_VERSION)
        self.gone: set[str] = set()
        # The ETag each item GET served, in order — what each later PATCH must name.
        self.served_etags: list[str] = []

    @staticmethod
    def item_route(request: httpx.Request) -> tuple[str, str] | None:
        """``/v1/me/calendars/{calendar_id}/items/{item_id}`` -> (calendar_id, item_id)."""
        match = re.fullmatch(
            re.escape(CALENDARS_PATH) + r"/([^/]+)/items/([^/]+)", request.url.path
        )
        return (match.group(1), match.group(2)) if match else None

    def _etag(self, item_id: str) -> str:
        return f'"v{self.versions[item_id]}"'

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        route = self.item_route(request)
        if route is not None:
            return self._item(request, route[1])
        if path == DATA_CONSENTS_PATH:
            return httpx.Response(
                200,
                json={
                    "items": [
                        {"kind": "calendar", "granted": True},
                        {"kind": "bookings", "granted": True},
                    ]
                },
            )
        if path == CALENDARS_PATH and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {"id": BOOKINGS, "kind": "bookings", "name": "Bookings", "read_only": True},
                        {"id": PERSONAL, "kind": "personal", "name": "Personal"},
                        {"id": WORK, "kind": "personal", "name": "Work"},
                    ],
                    "default_calendar_id": PERSONAL,
                    "sync_token": "s1",
                },
            )
        if path == CALENDAR_ITEMS_PATH and request.method == "GET":
            start = _parse(request.url.params["from"])
            end = _parse(request.url.params["to"])
            rows = sorted(
                (
                    r
                    for r in self.items
                    if r["item_id"] not in self.gone and start <= _parse(r["start_at"]) < end
                ),
                key=lambda r: r["start_at"],
            )
            return httpx.Response(
                200, json={"items": rows, "pgs": 1 if rows else 0, "cnt": len(rows)}
            )
        if path == "/v1/auth/me":
            return httpx.Response(200, json={"first_name": "Ann", "timezone": "Europe/London"})
        return httpx.Response(404, json={"error": "not found"})

    def _item(self, request: httpx.Request, item_id: str) -> httpx.Response:
        if item_id not in self.masters or item_id in self.gone:
            return httpx.Response(404, json={"error": "item_not_found", "message": "not found"})
        row = self.masters[item_id]
        if request.method == "GET":
            etag = self._etag(item_id)
            self.served_etags.append(etag)
            return httpx.Response(200, json=row, headers={"ETag": etag})
        if request.method != "PATCH":
            return httpx.Response(405, json={"error": "method_not_allowed"})
        if self.refusal is not None:
            status, code = self.refusal
            return httpx.Response(status, json={"error": code, "message": code.replace("_", " ")})
        if self.conflicts > 0:
            self.conflicts -= 1
            self.versions[item_id] += 1
            if self.meanwhile is not None:
                self.meanwhile(self, item_id)
            return httpx.Response(
                412, json={"error": "version_mismatch", "message": "item changed"}
            )
        if_match = request.headers.get("If-Match")
        if if_match is not None and _bare(if_match) != _bare(self._etag(item_id)):
            return httpx.Response(412, json={"error": "version_mismatch", "message": "stale"})
        row.update(json.loads(request.content or b"{}"))
        self.versions[item_id] += 1
        return httpx.Response(200, json=row, headers={"ETag": self._etag(item_id)})

    def backend(self) -> HttpBackend:
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
        return HttpBackend(
            base_url="http://be.test",
            transport=HttpxTransport(session_factory=lambda: client),
            now=lambda: NOW,
        )

    def item_calls(self) -> list[httpx.Request]:
        """Every request on the single-item path, reads and writes, in order."""
        return [r for r in self.requests if self.item_route(r) is not None]

    def patches(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.method == "PATCH"]

    def writes(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.method != "GET"]


def _bare(etag: str) -> str:
    """An ETag as compared: weak prefix and quotes stripped."""
    value = etag.strip()
    if value.startswith("W/"):
        value = value[2:]
    return value.strip('"')


def _body(request: httpx.Request) -> dict[str, Any]:
    parsed = json.loads(request.content or b"{}")
    assert isinstance(parsed, dict), request.content
    return parsed


def _config(thread: str = THREAD) -> RunnableConfig:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: CALLER, "thread_id": thread}}


def _tools(backend: Any, store: InMemoryHandleStore) -> dict[str, Any]:
    tools = {t.name: t for t in build_tools(backend, handle_store=store)}
    # The edit tool is checked first: a red run names this task's missing tool.
    assert EDIT in tools, f"the catalog has no {EDIT} tool yet"
    assert FIND in tools, f"the catalog has no {FIND} tool"
    return tools


async def _call(tools: dict[str, Any], name: str, args: dict[str, Any], call_id: str) -> str:
    message = await tools[name].ainvoke(
        {"name": name, "args": args, "id": call_id, "type": "tool_call"}, _config()
    )
    return str(message.content)


async def _found(tools: dict[str, Any], **description: Any) -> dict[str, Any]:
    """The single match ``find_calendar_items`` gives for the description, handles and all."""
    result = json.loads(await _call(tools, FIND, description, "f"))
    (match,) = result["matches"]
    return dict(match)


async def _edit(
    fake: FakeSquoot,
    description: dict[str, Any],
    change: dict[str, Any],
    *,
    occurrence: bool = True,
) -> str:
    """Find the item the caller described, then change it; the edit's tool result."""
    tools = _tools(fake.backend(), InMemoryHandleStore())
    match = await _found(tools, **description)
    args: dict[str, Any] = {"item_id": match["item_id"], "calendar_id": match["calendar_id"]}
    if occurrence and "recurrence_id" in match:
        args["recurrence_id"] = match["recurrence_id"]
    return await _call(tools, EDIT, {**args, **change}, "e")


def _scope_of(request: httpx.Request) -> tuple[str | None, str | None]:
    """(recurrence_id, range) from a PATCH's query — Go's ``occurrenceOf`` inputs."""
    return request.url.params.get("recurrence_id"), request.url.params.get("range")


YOGA_ON_ELEVENTH = {"title": "yoga", "day": "2026-11-11"}
YOGA_ANY_DAY = {"title": "yoga"}
SERIES: tuple[None, None] = (None, None)
OCCURRENCE = (YOGA_ON_THE_ELEVENTH, None)
FOLLOWING = (YOGA_ON_THE_ELEVENTH, "following")


@pytest.fixture(autouse=True)
def _pinned(pin_capability_clock: Callable[[datetime], None]) -> None:
    pin_capability_clock(NOW)


# --- TC-011 (FR-011) ----------------------------------------------------------------------------


def test_tc011_fr011_the_edit_tool_is_an_inline_calendar_write_with_intent_only_args() -> None:
    """FR-011: the edit tool exists, is a calendar write, takes every editable field and the scope,
    and nothing that identifies the caller."""
    from concierge.tools.backend import StubBackend

    tools = _tools(StubBackend(now=NOW), InMemoryHandleStore())
    schema = tools[EDIT].args
    for arg in (
        "item_id",
        "calendar_id",
        "recurrence_id",
        "scope",
        "title",
        "day",
        "start",
        "end",
        "due",
        "notes",
        "location",
        "alerts",
        "repeat",
        "priority",
        "move_to_calendar",
    ):
        assert arg in schema, f"{EDIT} has no {arg!r} argument"
    for identity in ("user_id", "access_token", "principal"):
        assert identity not in schema, f"{identity!r} must never be a model argument"
    assert TOOL_SCOPES.get(EDIT) == "calendar:write"


_FIELD_KEYS = {"title", "start", "end", "due", "notes", "location", "alerts", "priority"}


@pytest.mark.parametrize(
    ("description", "change", "allowed", "check"),
    [
        (
            {"title": "dentist"},
            {"title": "Orthodontist"},
            {"title"},
            lambda b: b.get("title") == "Orthodontist",
        ),
        (
            {"title": "dentist"},
            {"day": "2026-11-05", "start": "10:00", "end": "11:00"},
            {"start", "end", "time_zone", "all_day"},
            lambda b: str(b.get("start", "")).startswith("2026-11-05T10:00"),
        ),
        (
            {"title": "dentist"},
            {"notes": "Bring the referral letter"},
            # Arbiter 2026-11-06: Go's key for notes is description (items.go:310).
            {"description"},
            lambda b: b.get("description") == "Bring the referral letter",
        ),
        (
            {"title": "dentist"},
            {"location": "12 High Street"},
            {"location"},
            # Arbiter 2026-11-06: Go reads location as {"name": ...} (items.go:311).
            lambda b: b.get("location") == {"name": "12 High Street"},
        ),
        (
            {"title": "dentist"},
            {"alerts": [30]},
            {"alerts"},
            lambda b: "30" in json.dumps(b.get("alerts")),
        ),
        (
            {"title": "dentist"},
            {"repeat": "weekly"},
            None,
            lambda b: len(b) == 1 and not (set(b) & (_FIELD_KEYS | {"calendar_id"})),
        ),
        (
            {"title": "birthday card"},
            {"priority": "high"},
            {"priority"},
            lambda b: b.get("priority") not in (None, ""),
        ),
        (
            {"title": "dentist"},
            {"move_to_calendar": "Work"},
            {"calendar_id"},
            lambda b: b.get("calendar_id") == WORK,
        ),
    ],
    ids=["title", "time", "notes", "location", "alerts", "repeat", "priority", "calendar"],
)
async def test_tc011_fr011_each_field_change_is_one_patch_carrying_only_that_field(
    description: dict[str, Any],
    change: dict[str, Any],
    allowed: set[str] | None,
    check: Callable[[dict[str, Any]], bool],
) -> None:
    """FR-011: changing one field of the single matching item sends exactly one PATCH on that
    item, whose body carries that field and nothing else, and the result reports the change."""
    fake = FakeSquoot(EVERYTHING)

    text = await _edit(fake, description, change)

    patches = fake.patches()
    assert len(patches) == 1, f"expected one PATCH, sent {len(patches)}: {text}"
    body = _body(patches[0])
    if allowed is not None:
        assert set(body) <= allowed, f"the PATCH carries more than the change: {body}"
    assert check(body), body
    assert fake.writes() == patches, "an edit sends no other kind of write"
    report = json.loads(text)
    assert str(report.get("item_id", "")).startswith("h_"), text


async def test_tc011_fr011_through_the_graph_the_edit_runs_inline_without_an_interrupt() -> None:
    """FR-011 through the real assembly: the model finds the dentist, then changes its title — the
    PATCH is sent in the same turn, nothing waits on a confirmation."""
    fake = FakeSquoot(EVERYTHING)
    find = {"name": FIND, "args": {"title": "dentist"}, "id": "m1", "type": "tool_call"}

    class Model:
        def __init__(self) -> None:
            self.calls = 0

        async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
            self.calls += 1
            if self.calls == 1:
                return AIMessage(content="", tool_calls=[find])
            if self.calls == 2:
                (found,) = [
                    m for m in messages if isinstance(m, ToolMessage) and m.tool_call_id == "m1"
                ]
                (match,) = json.loads(str(found.content))["matches"]
                edit = {
                    "name": EDIT,
                    "args": {
                        "item_id": match["item_id"],
                        "calendar_id": match["calendar_id"],
                        "title": "Orthodontist",
                    },
                    "id": "m2",
                    "type": "tool_call",
                }
                return AIMessage(content="", tool_calls=[edit])
            return AIMessage(content="Done, it's now called Orthodontist.")

    _tools(fake.backend(), InMemoryHandleStore())  # a red run names what is missing
    model = Model()
    graph = build_graph(
        fake.backend(), checkpointer=InMemorySaver(), model_factory=lambda t, tools: model
    )
    config = _config()
    result = await graph.ainvoke({"messages": [], "pending_confirmation": None}, config=config)

    assert "__interrupt__" not in result
    assert not (await graph.aget_state(config)).interrupts
    (patch,) = fake.patches()
    assert _body(patch) == {"title": "Orthodontist"}
    assert fake.masters["item-dentist-1"]["title"] == "Orthodontist"


# --- TC-014 (FR-014, EC-009) --------------------------------------------------------------------


@pytest.mark.parametrize("scope", [None, "this"], ids=["unnamed", "this"])
async def test_tc014_fr014_editing_one_weekly_occurrence_is_scoped_to_that_occurrence(
    scope: str | None,
) -> None:
    """FR-014: "move Wednesday's yoga to 7" on a weekly class — the PATCH names that occurrence and
    no wider range, whether the scope is left unsaid or said as this one."""
    fake = FakeSquoot(EVERYTHING)
    change: dict[str, Any] = {"day": "2026-11-11", "start": "19:00", "end": "20:00"}
    if scope is not None:
        change["scope"] = scope

    await _edit(fake, YOGA_ON_ELEVENTH, change)

    (patch,) = fake.patches()
    assert _scope_of(patch) == OCCURRENCE, patch.url
    assert patch.url.path.endswith("/items/item-yoga-1")


# --- TC-015 (FR-015) ----------------------------------------------------------------------------


@pytest.mark.parametrize("named_occurrence", [True, False], ids=["from-an-occurrence", "no-day"])
async def test_tc015_fr015_all_of_them_edits_the_series(named_occurrence: bool) -> None:
    """FR-015: "rename all of them" — the PATCH carries no occurrence and no range, so Go applies
    it to the whole series, even when the item was found by one occurrence's day."""
    fake = FakeSquoot(EVERYTHING)
    description = YOGA_ON_ELEVENTH if named_occurrence else YOGA_ANY_DAY

    await _edit(fake, description, {"title": "Pilates", "scope": "series"})

    (patch,) = fake.patches()
    assert _scope_of(patch) == SERIES, patch.url
    assert _body(patch) == {"title": "Pilates"}


# --- TC-016 (FR-016) ----------------------------------------------------------------------------


async def test_tc016_fr016_a_repeat_rule_change_at_a_named_occurrence_is_this_and_following() -> (
    None
):
    """FR-016: "make it fortnightly from the eleventh" — the repeat rule changes from that
    occurrence onward, never just that one occurrence and never the series before it."""
    fake = FakeSquoot(EVERYTHING)

    await _edit(fake, YOGA_ON_ELEVENTH, {"repeat": "fortnightly"})

    (patch,) = fake.patches()
    assert _scope_of(patch) == FOLLOWING, patch.url


async def test_tc016_fr016_a_repeat_rule_change_naming_no_occurrence_is_series_wide() -> None:
    """FR-016: "make my yoga fortnightly" with no day named — the series."""
    fake = FakeSquoot(EVERYTHING)

    await _edit(fake, YOGA_ANY_DAY, {"repeat": "fortnightly"}, occurrence=False)

    (patch,) = fake.patches()
    assert _scope_of(patch) == SERIES, patch.url


# --- TC-041 (FR-036) ----------------------------------------------------------------------------


async def test_tc041_fr036_from_now_on_edits_that_occurrence_and_the_later_ones() -> None:
    """FR-036: "from the eleventh on, yoga starts at 7" — this-and-following at that occurrence."""
    fake = FakeSquoot(EVERYTHING)

    await _edit(
        fake,
        YOGA_ON_ELEVENTH,
        {"day": "2026-11-11", "start": "19:00", "end": "20:00", "scope": "following"},
    )

    (patch,) = fake.patches()
    assert _scope_of(patch) == FOLLOWING, patch.url


# --- TC-043 (FR-038, EC-015) --------------------------------------------------------------------


async def test_tc043_fr038_an_occurrence_calendar_move_is_sent_occurrence_scoped() -> None:
    """FR-038: moving one occurrence to Work is sent at occurrence scope — not widened to get
    round a field Go only changes on the whole series."""
    fake = FakeSquoot(EVERYTHING)

    await _edit(fake, YOGA_ON_ELEVENTH, {"move_to_calendar": "Work", "scope": "this"})

    (patch,) = fake.patches()
    assert _scope_of(patch) == OCCURRENCE, patch.url
    assert _body(patch).get("calendar_id") == WORK


async def test_tc043_fr038_go_refusing_a_series_only_field_maps_to_its_sentence_no_series_request() -> (
    None
):
    """FR-038 with FR-033: Go refuses the occurrence-scoped calendar move as a series-only field —
    the caller gets that sentence, and no series-wide or following request is ever tried."""
    status, code, words = REFUSALS["series-only-field"]
    fake = FakeSquoot(EVERYTHING, refusal=(status, code))

    text = await _edit(fake, YOGA_ON_ELEVENTH, {"move_to_calendar": "Work", "scope": "this"})

    patches = fake.patches()
    assert len(patches) == 1, [str(p.url) for p in patches]
    assert all(_scope_of(p) == OCCURRENCE for p in patches)
    assert any(w in text.lower() for w in words), text
    assert code not in text


@pytest.mark.parametrize(
    ("description", "change", "expected"),
    [
        (YOGA_ON_ELEVENTH, {"title": "Pilates"}, OCCURRENCE),
        (YOGA_ON_ELEVENTH, {"title": "Pilates", "scope": "this"}, OCCURRENCE),
        (YOGA_ON_ELEVENTH, {"title": "Pilates", "scope": "following"}, FOLLOWING),
        (YOGA_ON_ELEVENTH, {"notes": "Bring a mat", "scope": "this"}, OCCURRENCE),
    ],
    ids=["unnamed", "this", "following", "notes-this"],
)
async def test_tc043_fr038_every_write_carries_exactly_the_named_scope(
    description: dict[str, Any], change: dict[str, Any], expected: tuple[str | None, str | None]
) -> None:
    """FR-038: the request's scope is the one named — an occurrence is never sent as following or
    series, following is never sent as series."""
    fake = FakeSquoot(EVERYTHING)

    await _edit(fake, description, change)

    (patch,) = fake.patches()
    assert _scope_of(patch) == expected, patch.url


# --- TC-050 (FR-046) ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("description", "change", "occurrence"),
    [
        ({"title": "dentist"}, {"title": "Orthodontist"}, True),
        (YOGA_ON_ELEVENTH, {"title": "Pilates", "scope": "this"}, True),
        (YOGA_ON_ELEVENTH, {"title": "Pilates", "scope": "following"}, True),
        (YOGA_ANY_DAY, {"title": "Pilates", "scope": "series"}, False),
    ],
    ids=["one-off", "occurrence", "following", "series"],
)
async def test_tc050_fr046_every_edit_names_the_version_it_read(
    description: dict[str, Any], change: dict[str, Any], occurrence: bool
) -> None:
    """FR-046: the edit reads the item, then its PATCH carries ``If-Match`` with the ETag that read
    served — at every scope."""
    fake = FakeSquoot(EVERYTHING)

    await _edit(fake, description, change, occurrence=occurrence)

    calls = fake.item_calls()
    assert [r.method for r in calls] == ["GET", "PATCH"], [f"{r.method} {r.url}" for r in calls]
    if_match = calls[1].headers.get("If-Match")
    assert if_match is not None, "the PATCH names no version"
    assert _bare(if_match) == _bare(fake.served_etags[0]) == f"v{FIRST_VERSION}"


# --- TC-030 (FR-031, EC-002) --------------------------------------------------------------------


def _notes_changed_elsewhere(fake: FakeSquoot, item_id: str) -> None:
    fake.masters[item_id]["notes"] = "Added on the phone"


def _renamed_elsewhere(fake: FakeSquoot, item_id: str) -> None:
    fake.masters[item_id]["title"] = "Car service"


def _deleted_elsewhere(fake: FakeSquoot, item_id: str) -> None:
    fake.gone.add(item_id)


async def test_tc030_fr031_a_stale_version_is_re_read_and_re_applied_once_with_the_new_one() -> (
    None
):
    """FR-031: the dentist's notes were changed on the phone after it was read, so Go refuses the
    rename as stale; it is still the single match, so: read, write, read, write — the second write
    names the new version and carries the same change."""
    fake = FakeSquoot(EVERYTHING, conflicts=1, meanwhile=_notes_changed_elsewhere)

    text = await _edit(fake, {"title": "dentist"}, {"title": "Orthodontist"})

    calls = fake.item_calls()
    assert [r.method for r in calls] == ["GET", "PATCH", "GET", "PATCH"], [
        f"{r.method} {r.url}" for r in calls
    ]
    first, second = calls[1], calls[3]
    assert _bare(first.headers.get("If-Match", "")) == f"v{FIRST_VERSION}"
    assert _bare(second.headers.get("If-Match", "")) == f"v{FIRST_VERSION + 1}"
    assert _bare(second.headers["If-Match"]) == _bare(fake.served_etags[1])
    assert _body(first) == _body(second) == {"title": "Orthodontist"}
    assert fake.masters["item-dentist-1"]["title"] == "Orthodontist"
    assert str(json.loads(text).get("item_id", "")).startswith("h_"), text


async def test_tc030_fr031_the_re_apply_happens_once_only() -> None:
    """FR-031: re-applied once — a second stale refusal is not chased with a third write."""
    fake = FakeSquoot(EVERYTHING, conflicts=2, meanwhile=_notes_changed_elsewhere)

    await _edit(fake, {"title": "dentist"}, {"title": "Orthodontist"})

    assert len(fake.patches()) == 2, [str(p.url) for p in fake.patches()]
    assert fake.masters["item-dentist-1"]["title"] == "Dentist"


# --- TC-031 (FR-032) ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "meanwhile", [_renamed_elsewhere, _deleted_elsewhere], ids=["renamed", "deleted"]
)
async def test_tc031_fr032_no_longer_the_match_after_the_re_read_sends_nothing_more(
    meanwhile: Callable[[FakeSquoot, str], None],
) -> None:
    """FR-032: the stale refusal's re-read finds the item renamed or gone — one write only, the
    item is left as it is, and the caller is told it changed."""
    fake = FakeSquoot(EVERYTHING, conflicts=1, meanwhile=meanwhile)

    text = await _edit(fake, {"title": "dentist"}, {"notes": "Bring the referral letter"})

    calls = fake.item_calls()
    assert [r.method for r in calls] == ["GET", "PATCH", "GET"], [
        f"{r.method} {r.url}" for r in calls
    ]
    assert len(fake.writes()) == 1
    assert "description" not in fake.masters["item-dentist-1"]
    assert re.search(r"changed|no longer|deleted|gone|removed", text.lower()), text
    assert "item-dentist-1" not in text


# --- TC-032 (FR-033, EC-003, EC-012, EC-013) ----------------------------------------------------


@pytest.mark.parametrize("reason", sorted(REFUSALS))
async def test_tc032_fr033_each_other_refusal_is_one_request_and_a_fixed_sentence(
    reason: str,
) -> None:
    """FR-033: item gone, occurrence gone, read-only calendar, invalid time, calendar service off,
    series-only field — each is one PATCH, no retry and no re-read, and a plain sentence naming
    its reason, the same every time."""
    status, code, words = REFUSALS[reason]
    texts: list[str] = []
    for _ in range(2):
        fake = FakeSquoot(EVERYTHING, refusal=(status, code))
        texts.append(await _edit(fake, YOGA_ON_ELEVENTH, {"day": "2026-11-11", "start": "19:00"}))
        calls = fake.item_calls()
        assert [r.method for r in calls] == ["GET", "PATCH"], [f"{r.method} {r.url}" for r in calls]
        assert len(fake.writes()) == 1

    first, again = texts
    assert first == again, "the refusal sentence must be fixed"
    assert any(w in first.lower() for w in words), f"{reason}: {first!r}"
    assert code not in first, f"the backend's code reached the caller: {first!r}"
    for raw in ("item-yoga-1", YOGA_ON_THE_ELEVENTH, PERSONAL):
        assert raw not in first, f"{raw!r} reached the model"


async def test_tc032_fr033_every_refusal_reason_has_its_own_sentence() -> None:
    """FR-033: the six reasons are six different sentences — none is folded into another."""
    sentences: dict[str, str] = {}
    for reason, (status, code, _) in REFUSALS.items():
        fake = FakeSquoot(EVERYTHING, refusal=(status, code))
        sentences[reason] = await _edit(fake, YOGA_ON_ELEVENTH, {"title": "Pilates"})

    assert len(set(sentences.values())) == len(REFUSALS), sentences


async def _call_in_zone(
    tools: dict[str, Any], name: str, args: dict[str, Any], call_id: str, zone: str
) -> str:
    from concierge.config import TIMEZONE_CONFIG_KEY

    config: RunnableConfig = {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: CALLER,
            "thread_id": THREAD,
            TIMEZONE_CONFIG_KEY: zone,
        }
    }
    message = await tools[name].ainvoke(
        {"name": name, "args": args, "id": call_id, "type": "tool_call"}, config
    )
    return str(message.content)


async def test_stub_backend_moving_event_updates_times_and_clears_old_schedule_clash(
    pin_capability_clock: Callable[[datetime], None],
) -> None:
    """CL-08: StubBackend.update_calendar_item must move start_at/end_at so check_schedule sees
    the new slot instead of the old one."""
    from zoneinfo import ZoneInfo

    from concierge.tools.backend import StubBackend
    from concierge.tools.contracts import DataConsentKind

    brisbane = ZoneInfo("Australia/Brisbane")
    clock = datetime(2026, 7, 20, 0, 0, tzinfo=UTC)
    pin_capability_clock(clock)
    backend = StubBackend(now=clock)
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    old_start = datetime(2026, 7, 23, 18, 0, tzinfo=brisbane)
    old_end = datetime(2026, 7, 23, 20, 0, tzinfo=brisbane)
    backend.seed_calendar_item(title="Dinner with Sam", start_at=old_start, end_at=old_end)

    tools = _tools(backend, InMemoryHandleStore())
    match = await _found(tools, title="Dinner with Sam")
    report = json.loads(
        await _call_in_zone(
            tools,
            EDIT,
            {
                "item_id": match["item_id"],
                "calendar_id": match["calendar_id"],
                "start": "20:00",
                "end": "22:00",
            },
            "move-dinner",
            "Australia/Brisbane",
        )
    )
    assert str(report.get("item_id", "")).startswith("h_"), report

    old_slot = await backend.check_schedule(
        CALLER,
        business_id="biz_salon_1",
        location_id="loc_bne_valley",
        service="Men's Haircut",
        start_at=datetime(2026, 7, 23, 18, 30, tzinfo=brisbane),
    )
    assert old_slot.clashes == [], f"old time still clashes: {old_slot.clashes}"

    new_slot = await backend.check_schedule(
        CALLER,
        business_id="biz_salon_1",
        location_id="loc_bne_valley",
        service="Men's Haircut",
        start_at=datetime(2026, 7, 23, 20, 30, tzinfo=brisbane),
    )
    assert len(new_slot.clashes) == 1 and "Dinner with Sam" in new_slot.clashes[0].message


async def test_stub_backend_moving_weekly_event_respects_occurrence_and_following_scopes() -> None:
    """Repeating occurrences on StubBackend move individually for 'this' and shift together for
    'following' without moving earlier occurrences."""
    from zoneinfo import ZoneInfo

    from concierge.tools.backend import StubBackend
    from concierge.tools.contracts import DataConsentKind

    brisbane = ZoneInfo("Australia/Brisbane")
    backend = StubBackend(now=NOW)
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    backend.seed_calendar_item(
        title="Yoga class",
        start_at=datetime(2026, 11, 4, 18, 0, tzinfo=brisbane),
        end_at=datetime(2026, 11, 4, 19, 0, tzinfo=brisbane),
        weekly=3,
    )
    tools = _tools(backend, InMemoryHandleStore())
    match = await _found(tools, title="Yoga class", day="2026-11-11")
    report = json.loads(
        await _call_in_zone(
            tools,
            EDIT,
            {
                "item_id": match["item_id"],
                "calendar_id": match["calendar_id"],
                "recurrence_id": match["recurrence_id"],
                "scope": "following",
                "start": "19:00",
                "end": "20:30",
            },
            "move-yoga",
            "Australia/Brisbane",
        )
    )
    assert str(report.get("item_id", "")).startswith("h_"), report

    entries = [e for e in backend._calendar_entries if e.title == "Yoga class"]
    assert [(e.start_at, e.end_at) for e in entries] == [
        (
            datetime(2026, 11, 4, 18, 0, tzinfo=brisbane),
            datetime(2026, 11, 4, 19, 0, tzinfo=brisbane),
        ),
        (
            datetime(2026, 11, 11, 19, 0, tzinfo=brisbane).astimezone(UTC),
            datetime(2026, 11, 11, 20, 30, tzinfo=brisbane).astimezone(UTC),
        ),
        (
            datetime(2026, 11, 18, 19, 0, tzinfo=brisbane).astimezone(UTC),
            datetime(2026, 11, 18, 20, 30, tzinfo=brisbane).astimezone(UTC),
        ),
    ]


async def test_stub_backend_moving_reminder_due_updates_start_at() -> None:
    """Moving a reminder's due time updates its stored instant in StubBackend."""
    from zoneinfo import ZoneInfo

    from concierge.tools.backend import StubBackend
    from concierge.tools.contracts import DataConsentKind

    brisbane = ZoneInfo("Australia/Brisbane")
    backend = StubBackend(now=NOW)
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    backend.seed_calendar_item(
        title="Buy flowers",
        kind="reminder",
        start_at=datetime(2026, 11, 5, 17, 0, tzinfo=brisbane),
        end_at=datetime(2026, 11, 5, 17, 0, tzinfo=brisbane),
    )
    tools = _tools(backend, InMemoryHandleStore())
    match = await _found(tools, title="Buy flowers")
    report = json.loads(
        await _call_in_zone(
            tools,
            EDIT,
            {
                "item_id": match["item_id"],
                "calendar_id": match["calendar_id"],
                "due": "19:30",
            },
            "move-reminder",
            "Australia/Brisbane",
        )
    )
    assert str(report.get("item_id", "")).startswith("h_"), report

    (entry,) = [e for e in backend._calendar_entries if e.title == "Buy flowers"]
    assert entry.start_at == datetime(2026, 11, 5, 19, 30, tzinfo=brisbane).astimezone(UTC)
