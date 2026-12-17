"""The concierge deletes the one calendar item the caller named, within the scope they named.

Spec: ``_spec/features/concierge-calendar-write/`` (Orkateq/squoot_AI#233), task T9 (#242).
Criteria proved here, by id: FR-013 (delete an item when the caller asks, removing that item only),
FR-047 (a retried deletion that finds the item already gone is reported as deleted) and INV-003 (a
calendar write changes only the item the caller named, within the scope the caller named; no bulk
change or bulk delete). Test cases TC-013, TC-051 and TC-036 are named in each test.

The interface these tests define for the implementer, beyond T2's ``add_calendar_item``, T4's
retry and T6's ``find_calendar_items`` / ``resolve_strict``:

- tool ``remove_calendar_item`` (never ``delete_*``/``create_*``/``confirm_*``/``hold_*``: a calendar
  write runs inline in ``gate``, unheld). Args, all opaque ``h_`` handles a ``find_calendar_items``
  match issued in this conversation: ``item_id`` (one string, never a list), ``calendar_id``,
  optional ``recurrence_id`` (one occurrence), and ``scope``: ``"this"`` (the default) |
  ``"following"`` | ``"series"``. No identity argument; the principal rides
  ``RunnableConfig["configurable"]``.
- ``TOOL_SCOPES["remove_calendar_item"] == "calendar:write"``.
- HTTP: ``DELETE /v1/me/calendars/{calendar_id}/items/{item_id}`` with the caller's bearer and an
  ``If-Match`` header carrying the item's ``version`` as read (from the window row or from
  ``GET /v1/me/calendars/{calendar_id}/items/{item_id}``). Occurrence scope rides the query: scope
  ``this`` sends the raw recurrence id; ``following`` sends it plus the value ``following``;
  ``series`` sends no recurrence id and no ``following``. A repeating item with no occurrence named
  is never deleted whole under ``this`` / ``following``.
- The tool result is JSON with ``"deleted": true`` when the item is gone — including when the first
  DELETE got no answer (``httpx.ReadTimeout``) and its retry found the item already gone (404).
  Two silences are T4's could-not-confirm sentence, never ``"deleted": true``.

Every request goes through the real ``HttpxTransport`` into ``httpx.MockTransport``, as
``test_calendar_write_match.py`` does, so URL, method, headers, query and request order are real.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.config import get_settings
from concierge.tools import TOOL_SCOPES, build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.backend_http import (
    CALENDAR_ITEMS_PATH,
    CALENDARS_PATH,
    DATA_CONSENTS_PATH,
    HttpBackend,
    HttpxTransport,
)
from concierge.tools.contracts import DataConsentKind
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

REMOVE = "remove_calendar_item"
FIND = "find_calendar_items"
ADD = "add_calendar_item"
SCOPE = "calendar:write"
CALLER = Principal(user_id="u1", access_token="tok-u1")
# Monday 2 November 2026, mid-morning in London (GMT since 25 October).
NOW = datetime(2026, 11, 2, 10, 0, tzinfo=UTC)
PERSONAL = "cal-personal-1"
WORK = "cal-work-1"
BOOKINGS = "cal-bookings-1"
THREAD = "u1:caldelete"
VERSION = 7
PAGE_SIZE = 3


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
    recurrence_id: str | None = None,
) -> dict[str, Any]:
    end = start + timedelta(minutes=60)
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
        "version": VERSION,
    }


def _weekly(item_id: str, title: str, first: datetime, weeks: int) -> list[dict[str, Any]]:
    """A weekly series: one row per occurrence, the same ``item_id``, each its own recurrence id."""
    return [
        _event(
            item_id, title, first + timedelta(weeks=n), recurrence_id=_z(first + timedelta(weeks=n))
        )
        for n in range(weeks)
    ]


DENTIST = _event("item-dentist-1", "Dentist", _at("2026-11-05", 9))
DENTIST_WORK = _event("item-dentist-2", "Dentist", _at("2026-11-12", 14), calendar=WORK)
LUNCH = _event("item-lunch-1", "Team lunch", _at("2026-11-05", 12, 30), calendar=WORK)
YOGA = _weekly("item-yoga-1", "Yoga class", _at("2026-11-04", 18), weeks=20)
YOGA_ON_THE_ELEVENTH = _z(_at("2026-11-11", 18))
YOGA_OCCURRENCES = {str(r["recurrence_id"]) for r in YOGA}


def _parse(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _query_values(request: httpx.Request) -> list[str]:
    return [value for _, value in request.url.params.multi_items()]


class FakeSquoot:
    """squoot_be for one caller: consents, calendars, a paged window read, one-item read, delete.

    The delete route behaves as Go's: ``DELETE /v1/me/calendars/{id}/items/{item_id}`` removes the
    item (or, with an occurrence in the query, that occurrence; with ``following`` too, that one and
    every later one), and answers 404 for an item that is not there. A delete told to time out is
    still RECEIVED and applied before its answer is lost — the case a retry exists for.
    """

    def __init__(self, items: list[dict[str, Any]], *, delete_timeouts: int = 0) -> None:
        self.items = [dict(r) for r in items]
        self.delete_timeouts = delete_timeouts
        self.requests: list[httpx.Request] = []

    @staticmethod
    def _item_route(path: str) -> tuple[str, str] | None:
        """``/v1/me/calendars/{cal}/items/{item}`` -> (cal, item)."""
        if not path.startswith(CALENDARS_PATH + "/"):
            return None
        parts = path[len(CALENDARS_PATH) + 1 :].split("/")
        if len(parts) == 3 and parts[1] == "items" and parts[0] and parts[2]:
            return parts[0], parts[2]
        return None

    def _rows(self, calendar_id: str, item_id: str) -> list[dict[str, Any]]:
        return [
            r for r in self.items if r["calendar_id"] == calendar_id and r["item_id"] == item_id
        ]

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.headers.get("Authorization") != "Bearer tok-u1":
            return httpx.Response(401, json={"error": "unauthenticated"})
        path = request.url.path
        route = self._item_route(path)
        if route is not None and request.method == "DELETE":
            return self._delete(request, *route)
        if route is not None and request.method == "GET":
            rows = self._rows(*route)
            if not rows:
                return httpx.Response(404, json={"error": "not found"})
            return httpx.Response(200, json=rows[0])
        if path == DATA_CONSENTS_PATH:
            return httpx.Response(
                200,
                json={
                    "items": [
                        {"kind": "calendar", "granted": True, "changed_at": "2026-10-30T09:00:00Z"},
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
            page = int(request.url.params.get("page", "1"))
            rows = sorted(
                (r for r in self.items if start <= _parse(r["start_at"]) < end),
                key=lambda r: r["start_at"],
            )
            pages = math.ceil(len(rows) / PAGE_SIZE)
            chunk = rows[(page - 1) * PAGE_SIZE : page * PAGE_SIZE]
            return httpx.Response(200, json={"items": chunk, "pgs": pages, "cnt": len(rows)})
        if path == "/v1/auth/me":
            return httpx.Response(200, json={"first_name": "Ann", "timezone": "Europe/London"})
        return httpx.Response(404, json={"error": "not found"})

    def _delete(self, request: httpx.Request, calendar_id: str, item_id: str) -> httpx.Response:
        rows = self._rows(calendar_id, item_id)
        if not rows:
            # Arbiter 2026-11-06: a still-silent server stays silent, so FR-047's two-silences
            # control is reachable (the 404 check used to pre-empt the second timeout).
            if self.delete_timeouts > 0:
                self.delete_timeouts -= 1
                raise httpx.ReadTimeout("no answer", request=request)
            return httpx.Response(404, json={"error": "not found"})
        values = _query_values(request)
        occurrence = next((v for v in values if v in {r.get("recurrence_id") for r in rows}), None)
        if occurrence is None:
            gone = rows
        elif "following" in values:
            gone = [r for r in rows if str(r["recurrence_id"]) >= occurrence]
        else:
            gone = [r for r in rows if r["recurrence_id"] == occurrence]
        self.items = [r for r in self.items if not any(r is g for g in gone)]
        if self.delete_timeouts > 0:
            self.delete_timeouts -= 1
            raise httpx.ReadTimeout("no answer", request=request)
        return httpx.Response(204)

    def backend(self) -> HttpBackend:
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
        return HttpBackend(
            base_url="http://be.test",
            transport=HttpxTransport(session_factory=lambda: client),
            now=lambda: NOW,
        )

    def deletes(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.method == "DELETE"]

    def changes(self) -> list[httpx.Request]:
        """Every request that is not a read: deletes, and any create or edit sent by mistake."""
        return [r for r in self.requests if r.method != "GET"]

    def titles_left(self) -> list[str]:
        return sorted({str(r["title"]) for r in self.items})

    def count(self, item_id: str) -> int:
        return sum(1 for r in self.items if r["item_id"] == item_id)


def _config() -> RunnableConfig:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: CALLER, "thread_id": THREAD}}


def _tools(backend: Any, store: InMemoryHandleStore | None = None) -> dict[str, Any]:
    catalog = build_tools(backend, handle_store=store or InMemoryHandleStore())
    tools = {t.name: t for t in catalog}
    assert REMOVE in tools, f"the catalog has no {REMOVE} tool yet"
    assert FIND in tools, f"the catalog has no {FIND} tool yet"
    return tools


def _json(text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
    except ValueError:
        pytest.fail(f"the result is not JSON: {text!r}")
    assert isinstance(parsed, dict), text
    return parsed


def _is_deleted_report(text: str) -> bool:
    try:
        parsed = json.loads(text)
    except ValueError:
        return False
    return isinstance(parsed, dict) and parsed.get("deleted") is True


class Session:
    """One conversation's tools over one backend and one handle store: find, then remove."""

    def __init__(self, backend: Any) -> None:
        self.tools = _tools(backend, InMemoryHandleStore())

    async def find(self, **args: Any) -> dict[str, Any]:
        message = await self.tools[FIND].ainvoke(
            {"name": FIND, "args": args, "id": "f", "type": "tool_call"}, _config()
        )
        return _json(str(message.content))

    async def remove(self, args: dict[str, Any], call_id: str = "d") -> str:
        message = await self.tools[REMOVE].ainvoke(
            {"name": REMOVE, "args": args, "id": call_id, "type": "tool_call"}, _config()
        )
        return str(message.content)


def _reference(match: dict[str, Any], **extra: Any) -> dict[str, Any]:
    """The delete args for one match: its handles, as the model would pass them."""
    args = {"item_id": match["item_id"], "calendar_id": match["calendar_id"]}
    if match.get("recurrence_id"):
        args["recurrence_id"] = match["recurrence_id"]
    return args | extra


def _match_in(found: dict[str, Any], calendar: str) -> dict[str, Any]:
    (match,) = [m for m in found.get("matches", []) if m.get("calendar") == calendar]
    assert isinstance(match, dict), match
    return match


class DeletingModel:
    """A scripted model: search for the item, delete the match in ``calendar``, then reply."""

    def __init__(self, find_args: dict[str, Any], calendar: str) -> None:
        self.find_args = find_args
        self.calendar = calendar
        self.seen: list[list[Any]] = []

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.seen.append(list(messages))
        if len(self.seen) == 1:
            call = {"name": FIND, "args": self.find_args, "id": "m1", "type": "tool_call"}
            return AIMessage(content="", tool_calls=[call])
        if len(self.seen) == 2:
            found = _json(_tool_text(messages, "m1"))
            match = _match_in(found, self.calendar)
            call = {"name": REMOVE, "args": _reference(match), "id": "d1", "type": "tool_call"}
            return AIMessage(content="", tool_calls=[call])
        return AIMessage(content="Done, it's gone.")


def _tool_text(messages: list[Any], call_id: str) -> str:
    found = [m for m in messages if isinstance(m, ToolMessage) and m.tool_call_id == call_id]
    assert len(found) == 1, f"tool call {call_id!r} was answered {len(found)} times"
    return str(found[0].content)


async def _run_graph(
    backend: Any, find_args: dict[str, Any], calendar: str
) -> tuple[dict[str, Any], DeletingModel, Any, RunnableConfig]:
    _tools(backend)  # a red run names what is missing
    model = DeletingModel(find_args, calendar)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    config = _config()
    result = await graph.ainvoke({"messages": [], "pending_confirmation": None}, config=config)
    return result, model, graph, config


@pytest.fixture(autouse=True)
def _pinned(pin_capability_clock: Callable[[datetime], None]) -> None:
    pin_capability_clock(NOW)


@pytest.fixture(autouse=True)
def _writable(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Read-only mode is OFF unless a test turns it on; settings are a cached singleton."""
    monkeypatch.setenv("CONCIERGE_READ_ONLY_MODE", "false")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


# --- TC-013 (FR-013, INV-003) -------------------------------------------------------------------


def test_tc013_fr013_the_delete_tool_is_a_calendar_write_named_for_intent() -> None:
    """FR-013: the tool exists, is not a ``delete_*`` / ``create_*`` / ``confirm_*`` / ``hold_*``
    name, needs ``calendar:write``, and takes references and a scope — no identity."""
    tools = _tools(StubBackend(now=NOW))
    assert not REMOVE.startswith(("delete_", "create_", "confirm_", "hold_", "reschedule_"))
    assert TOOL_SCOPES.get(REMOVE) == SCOPE
    schema = tools[REMOVE].args
    for arg in ("item_id", "calendar_id", "recurrence_id", "scope"):
        assert arg in schema, f"{REMOVE} has no {arg!r} argument"
    for identity in ("user_id", "access_token", "principal"):
        assert identity not in schema, f"{identity!r} must never be a model argument"


async def test_tc013_fr013_inv003_of_two_items_one_delete_names_the_chosen_item_only() -> None:
    """FR-013, INV-003: a dentist and a team lunch; deleting the dentist sends exactly one delete,
    to the dentist's own route, as the caller — and the lunch is untouched."""
    fake = FakeSquoot([DENTIST, LUNCH])
    session = Session(fake.backend())

    match = _match_in(await session.find(title="dentist"), "Personal")
    text = await session.remove(_reference(match))

    (delete,) = fake.deletes()
    assert delete.url.path == f"{CALENDARS_PATH}/{PERSONAL}/items/item-dentist-1"
    assert delete.headers["Authorization"] == "Bearer tok-u1"
    assert fake.changes() == [delete], "a delete sends nothing else that changes the calendar"
    assert fake.titles_left() == ["Team lunch"]
    assert _is_deleted_report(text), text


async def test_tc013_fr013_inv003_of_two_same_titled_items_only_the_chosen_one_goes() -> None:
    """INV-003: two "Dentist" events in different calendars; the caller picked the Work one — one
    delete, to that item in that calendar, and the Personal dentist stays."""
    fake = FakeSquoot([DENTIST, DENTIST_WORK])
    session = Session(fake.backend())

    match = _match_in(await session.find(title="dentist"), "Work")
    await session.remove(_reference(match))

    (delete,) = fake.deletes()
    assert delete.url.path == f"{CALENDARS_PATH}/{WORK}/items/item-dentist-2"
    assert fake.count("item-dentist-1") == 1
    assert fake.count("item-dentist-2") == 0


async def test_tc013_fr013_the_delete_carries_the_version_it_read() -> None:
    """FR-013: the delete is conditional on the item being the one read — ``If-Match`` carries the
    item's version, so a changed item is not removed blind."""
    fake = FakeSquoot([DENTIST, LUNCH])
    session = Session(fake.backend())

    match = _match_in(await session.find(title="dentist"), "Personal")
    await session.remove(_reference(match))

    (delete,) = fake.deletes()
    assert "If-Match" in delete.headers, "the delete carries no If-Match version"
    sent = delete.headers["If-Match"].strip().removeprefix("W/").strip('"')
    assert sent == str(VERSION), delete.headers["If-Match"]


async def test_tc013_fr013_inv003_through_the_graph_one_delete_runs_in_the_turn() -> None:
    """FR-013, INV-003 through the real assembly: the model finds the dentist and deletes it in one
    turn — inline, no interrupt, one delete naming that item, the lunch untouched, and the reply is
    written from a result saying it was deleted."""
    fake = FakeSquoot([DENTIST, LUNCH])

    result, model, graph, config = await _run_graph(
        fake.backend(), {"title": "dentist"}, "Personal"
    )

    (delete,) = fake.deletes()
    assert delete.url.path == f"{CALENDARS_PATH}/{PERSONAL}/items/item-dentist-1"
    assert fake.titles_left() == ["Team lunch"]
    assert "__interrupt__" not in result
    assert result.get("pending_confirmation") is None
    assert not (await graph.aget_state(config)).interrupts
    assert len(model.seen) == 3
    assert _is_deleted_report(_tool_text(model.seen[-1], "d1"))


async def test_tc013_fr013_the_stub_deletes_one_item_and_the_calendar_read_shows_the_other() -> (
    None
):
    """FR-013: the stub seam answers the delete too — what it removed ``my_calendar`` no longer
    lists, and the other item is still there."""
    backend = StubBackend(now=NOW)
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    backend.seed_calendar_item(
        title="Dentist", start_at=_at("2026-11-05", 9), end_at=_at("2026-11-05", 10)
    )
    backend.seed_calendar_item(
        title="Team lunch", start_at=_at("2026-11-05", 12), end_at=_at("2026-11-05", 13)
    )
    session = Session(backend)

    (match,) = (await session.find(title="dentist"))["matches"]
    text = await session.remove(_reference(match))
    message = await session.tools["my_calendar"].ainvoke(
        {
            "name": "my_calendar",
            "args": {"date_from": "2026-11-05"},
            "id": "r",
            "type": "tool_call",
        },
        _config(),
    )

    assert _is_deleted_report(text), text
    listed = json.loads(str(message.content))
    assert [i["title"] for i in listed["items"]] == ["Team lunch"]


async def test_tc013_inv003_scope_this_deletes_only_the_named_occurrence() -> None:
    """INV-003: "delete yoga on the eleventh" — one delete of the series' item carrying that
    occurrence and no ``following``; the other nineteen Wednesdays stay."""
    fake = FakeSquoot([DENTIST, *YOGA])
    session = Session(fake.backend())

    (match,) = (await session.find(title="yoga", day="2026-11-11"))["matches"]
    await session.remove(_reference(match, scope="this"))

    (delete,) = fake.deletes()
    assert delete.url.path == f"{CALENDARS_PATH}/{PERSONAL}/items/item-yoga-1"
    values = _query_values(delete)
    assert YOGA_ON_THE_ELEVENTH in values, f"the occurrence is not named: {values!r}"
    assert "following" not in values
    assert fake.count("item-yoga-1") == 19
    assert fake.count("item-dentist-1") == 1


async def test_tc013_inv003_scope_defaults_to_the_one_occurrence() -> None:
    """INV-003: with no scope stated, a named occurrence is deleted alone — never more."""
    fake = FakeSquoot([*YOGA])
    session = Session(fake.backend())

    (match,) = (await session.find(title="yoga", day="2026-11-11"))["matches"]
    await session.remove(_reference(match))

    (delete,) = fake.deletes()
    values = _query_values(delete)
    assert YOGA_ON_THE_ELEVENTH in values and "following" not in values, values
    assert fake.count("item-yoga-1") == 19


async def test_tc013_inv003_scope_following_deletes_that_occurrence_and_later_ones_only() -> None:
    """INV-003: "this and following" carries the occurrence and ``following`` — the Wednesday
    before it stays."""
    fake = FakeSquoot([*YOGA])
    session = Session(fake.backend())

    (match,) = (await session.find(title="yoga", day="2026-11-11"))["matches"]
    await session.remove(_reference(match, scope="following"))

    (delete,) = fake.deletes()
    values = _query_values(delete)
    assert YOGA_ON_THE_ELEVENTH in values, values
    assert "following" in values, values
    assert fake.count("item-yoga-1") == 1


async def test_tc013_inv003_scope_series_deletes_the_whole_series_as_named() -> None:
    """INV-003: "delete every yoga class" — one delete of the item with no occurrence in the query
    and no ``following``, so the whole series goes, and nothing else."""
    fake = FakeSquoot([DENTIST, *YOGA])
    session = Session(fake.backend())

    (match,) = (await session.find(title="yoga", day="2026-11-11"))["matches"]
    await session.remove(_reference(match, scope="series"))

    (delete,) = fake.deletes()
    assert delete.url.path == f"{CALENDARS_PATH}/{PERSONAL}/items/item-yoga-1"
    values = _query_values(delete)
    assert not YOGA_OCCURRENCES & set(values), values
    assert "following" not in values
    assert fake.count("item-yoga-1") == 0
    assert fake.count("item-dentist-1") == 1


@pytest.mark.parametrize("scope", ["this", "following"])
async def test_tc013_inv003_a_series_with_no_occurrence_named_is_never_deleted_whole(
    scope: str,
) -> None:
    """INV-003: the series was matched with no day, so no occurrence was named — a "this" or
    "following" delete must not widen to the whole series. Any delete sent names an occurrence."""
    fake = FakeSquoot([*YOGA])
    session = Session(fake.backend())

    (match,) = (await session.find(title="yoga"))["matches"]
    args = {"item_id": match["item_id"], "calendar_id": match["calendar_id"], "scope": scope}
    await session.remove(args)

    for delete in fake.deletes():
        assert YOGA_OCCURRENCES & set(_query_values(delete)), "a whole-series delete was sent"
    assert fake.count("item-yoga-1") >= 19


# --- TC-051 (FR-047) ----------------------------------------------------------------------------


async def test_tc051_fr047_a_delete_with_no_answer_whose_retry_finds_it_gone_is_reported_deleted() -> (
    None
):
    """FR-047: the first delete is applied but its answer is lost; the retry finds the item gone
    (404) — the result reports it deleted, not an error and not "could not confirm"."""
    fake = FakeSquoot([DENTIST, LUNCH], delete_timeouts=1)
    session = Session(fake.backend())

    match = _match_in(await session.find(title="dentist"), "Personal")
    text = await session.remove(_reference(match))

    deletes = fake.deletes()
    assert 1 <= len(deletes) <= 2, f"expected the delete and at most one retry, saw {len(deletes)}"
    assert all(d.url.path == f"{CALENDARS_PATH}/{PERSONAL}/items/item-dentist-1" for d in deletes)
    assert fake.titles_left() == ["Team lunch"]
    assert _is_deleted_report(text), (
        f"a delete whose retry found it gone was not reported: {text!r}"
    )


async def test_tc051_fr047_through_the_graph_the_reply_is_written_from_deleted() -> None:
    """FR-047 through the real assembly: one tool call, the lost answer recovered inside it, and
    the model's reply written from a result saying the item was deleted."""
    fake = FakeSquoot([DENTIST, LUNCH], delete_timeouts=1)

    result, model, _, _ = await _run_graph(fake.backend(), {"title": "dentist"}, "Personal")

    text = _tool_text(result["messages"], "d1")
    assert _is_deleted_report(text), text
    assert any(isinstance(m, ToolMessage) and m.content == text for m in model.seen[-1])
    assert len(model.seen) == 3, "the retry is the tool's own, not a second call the model made"


async def test_tc051_fr047_control_two_silences_are_not_reported_deleted() -> None:
    """FR-047 control: "deleted" comes from the retry's answer, not from the timeout — when the
    retry gets no answer either, the result never claims the item was deleted."""
    fake = FakeSquoot([DENTIST, LUNCH], delete_timeouts=2)
    session = Session(fake.backend())

    match = _match_in(await session.find(title="dentist"), "Personal")
    text = await session.remove(_reference(match))

    assert len(fake.deletes()) == 2
    assert not _is_deleted_report(text), text
    assert "confirm" in text.lower(), text


# --- TC-036 (INV-003) ---------------------------------------------------------------------------


def _has_array(schema: Any) -> bool:
    """True when a property's JSON schema admits a list anywhere (``type``, ``anyOf``, ...)."""
    if isinstance(schema, dict):
        if schema.get("type") == "array" or "items" in schema:
            return True
        return any(_has_array(v) for v in schema.values())
    if isinstance(schema, list):
        return any(_has_array(v) for v in schema)
    return False


def _is_item_reference(name: str) -> bool:
    lowered = name.lower()
    return "item" in lowered or lowered in ("ids", "refs", "references", "targets", "target")


def _calendar_write_tools() -> dict[str, Any]:
    tools = _tools(StubBackend(now=NOW))
    return {name: tool for name, tool in tools.items() if TOOL_SCOPES.get(name) == SCOPE}


def test_tc036_inv003_the_create_and_delete_tools_are_both_calendar_writes() -> None:
    """INV-003: the rule below is checked over every calendar write tool — which includes at least
    the create and the delete."""
    writes = _calendar_write_tools()
    assert {ADD, REMOVE} <= set(writes), sorted(writes)


def test_tc036_inv003_every_calendar_write_takes_at_most_one_item_reference_and_no_list() -> None:
    """INV-003: for each calendar write tool in the catalog, its schema has at most one item
    reference argument, and no argument that is a list of items or ids — there is no bulk form."""
    writes = _calendar_write_tools()
    assert REMOVE in writes, f"{REMOVE} is not a calendar write"

    for name, tool in writes.items():
        schema = tool.args
        references = [arg for arg in schema if _is_item_reference(arg)]
        assert len(references) <= 1, f"{name} takes several item references: {references}"
        for arg, arg_schema in schema.items():
            if _is_item_reference(arg) or arg.lower().endswith(("_ids", "ids")):
                assert not _has_array(arg_schema), f"{name}.{arg} accepts a list: {arg_schema}"
        for bulk in ("items", "item_ids", "ids", "all", "every", "bulk"):
            assert bulk not in schema, f"{name} has a bulk argument {bulk!r}"


def test_tc036_inv003_the_delete_takes_exactly_one_item_as_a_single_string() -> None:
    """INV-003: the delete's one item reference is a single string, and its scope is one of the
    three named scopes, defaulting to the one occurrence."""
    schema = _calendar_write_tools()[REMOVE].args

    references = [arg for arg in schema if _is_item_reference(arg)]
    assert references == ["item_id"], references
    assert not _has_array(schema["item_id"]), schema["item_id"]
    assert not _has_array(schema["calendar_id"]), schema["calendar_id"]
    scope = schema["scope"]
    assert set(json.dumps(scope).split('"')) >= {"this", "following", "series"}, scope
    assert scope.get("default") == "this", scope
