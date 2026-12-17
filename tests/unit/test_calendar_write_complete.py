"""The concierge marks a task or reminder done, or not done, and leaves an event alone.

Spec: ``_spec/features/concierge-calendar-write/`` (Orkateq/squoot_AI#233), task T8 (#241).
Criterion proved here, by id: FR-012 (the concierge MUST mark a task or reminder done, or not done,
when the caller asks), with spec assumption A3 (completion applies to tasks and reminders; a request
to complete an event is answered plainly, with no change). Test case TC-012 is named in each test.

The interface these tests define for the implementer, on top of T2 (``add_calendar_item``) and T6
(``find_calendar_items``, ``handles.resolve_strict``):

- tool ``mark_calendar_item_done`` (never ``create_*``, ``hold_*`` or ``confirm_*``: a calendar
  write runs inline in ``gate``, unheld), intent-only args: ``item_id`` and ``calendar_id`` (``h_``
  handles a ``find_calendar_items`` match issued in this conversation), ``recurrence_id`` (optional
  ``h_`` handle for one occurrence of a repeating item) and ``done`` (``bool``, default ``True``;
  ``False`` clears completion). No identity argument: the principal rides
  ``RunnableConfig["configurable"]``.
- ``TOOL_SCOPES["mark_calendar_item_done"] == "calendar:write"``.
- HTTP: ``PATCH /v1/me/calendars/{calendar_id}/items/{item_id}`` with the caller's bearer, a JSON
  body carrying ``progress`` (the completed value when ``done`` is true, a different, not-completed
  value when it is false), and the item's CURRENT version as ``If-Match`` (or a ``version`` query
  parameter). The version is the one the backend serves on the item now — a stale one gets 412.
  For a repeating item named by occurrence, the PATCH targets the series' item id and carries that
  occurrence's recurrence id in the query, so only that occurrence changes.
- An event is never patched: the tool answers in plain words that only tasks and reminders can be
  marked done, and sends no write.
- The tool result is JSON naming ``kind``, ``title`` and ``done`` (the state now saved) — the
  report-back the reply is written from — with no raw item or calendar id.

Every request goes through the real ``HttpxTransport`` into ``httpx.MockTransport``, as
``test_calendar_write_create.py`` does, so URL, method, headers, body and request order are real.
"""

from __future__ import annotations

import json
import math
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
from concierge.tools.backend import StubBackend
from concierge.tools.backend_http import (
    CALENDAR_ITEMS_PATH,
    CALENDARS_PATH,
    DATA_CONSENTS_PATH,
    HttpBackend,
    HttpxTransport,
)
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

MARK = "mark_calendar_item_done"
FIND = "find_calendar_items"
CALLER = Principal(user_id="u1", access_token="tok-u1")
# Monday 2 November 2026, mid-morning in London (GMT since 25 October).
NOW = datetime(2026, 11, 2, 10, 0, tzinfo=UTC)
PERSONAL = "cal-personal-1"
BOOKINGS = "cal-bookings-1"
THREAD = "u1:calcomplete"
FIRST_VERSION = 7


def _z(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _local(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%S")


def _at(day: str, hour: int, minute: int = 0) -> datetime:
    return datetime.fromisoformat(day).replace(hour=hour, minute=minute, tzinfo=UTC)


def _due_item(
    kind: str, item_id: str, title: str, due: datetime, *, recurrence_id: str | None = None
) -> dict[str, Any]:
    """A task or reminder in Go's window-row shape."""
    return {
        "item_id": item_id,
        "recurrence_id": recurrence_id,
        "calendar_id": PERSONAL,
        "uid": f"uid-{item_id}",
        "kind": kind,
        "title": title,
        "due": _local(due),
        "time_zone": "Europe/London",
        "start_at": _z(due),
        "end_at": _z(due),
        "version": FIRST_VERSION,
    }


def _event(item_id: str, title: str, start: datetime) -> dict[str, Any]:
    end = start + timedelta(hours=1)
    return {
        "item_id": item_id,
        "recurrence_id": None,
        "calendar_id": PERSONAL,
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
        "version": FIRST_VERSION,
    }


CARD_TASK = _due_item("task", "item-task-card", "Buy a birthday card", _at("2026-11-03", 17))
RENT_REMINDER = _due_item("reminder", "item-rem-rent", "Pay rent", _at("2026-11-04", 9))
DENTIST_EVENT = _event("item-ev-dentist", "Dentist", _at("2026-11-05", 9))
# A weekly task: one row per occurrence, the same item id, each its own recurrence id.
PLANTS = [
    _due_item(
        "task",
        "item-task-plants",
        "Water the plants",
        _at("2026-11-04", 8) + timedelta(weeks=n),
        recurrence_id=_z(_at("2026-11-04", 8) + timedelta(weeks=n)),
    )
    for n in range(6)
]
PLANTS_ON_THE_ELEVENTH = _z(_at("2026-11-11", 8))

EVERYTHING = [CARD_TASK, RENT_REMINDER, DENTIST_EVENT, *PLANTS]
RAW_IDS = {
    PERSONAL,
    BOOKINGS,
    "item-task-card",
    "item-rem-rent",
    "item-ev-dentist",
    "item-task-plants",
}


def _parse(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _version_sent(request: httpx.Request) -> str | None:
    """The version a write named: ``If-Match`` (quotes and a weak prefix stripped) or ``?version``."""
    header = str(request.headers.get("If-Match") or "")
    if header:
        return header.strip().removeprefix("W/").strip('"')
    version = request.url.params.get("version")
    return None if version is None else str(version)


class FakeSquoot:
    """squoot_be for one caller: consents, calendars, the paged window read, and the item route
    (``GET`` one item / ``PATCH`` it, versioned: a missing or stale version is refused with 412)."""

    def __init__(self, items: list[dict[str, Any]]) -> None:
        self.items = [dict(row) for row in items]
        self.requests: list[httpx.Request] = []
        self.versions: dict[str, int] = {row["item_id"]: FIRST_VERSION for row in items}
        self.stale: list[httpx.Request] = []

    def _item_path(self, path: str) -> tuple[str, str] | None:
        prefix = CALENDARS_PATH + "/"
        if not path.startswith(prefix):
            return None
        parts = path[len(prefix) :].split("/")
        if len(parts) == 3 and parts[1] == "items" and parts[0] and parts[2]:
            return parts[0], parts[2]
        return None

    def _row(self, calendar_id: str, item_id: str) -> dict[str, Any] | None:
        for row in self.items:
            if row["item_id"] == item_id and row["calendar_id"] == calendar_id:
                return {**row, "version": self.versions[item_id]}
        return None

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        target = self._item_path(path)
        if target is not None:
            row = self._row(*target)
            if row is None:
                return httpx.Response(404, json={"error": "not found"})
            if request.method == "GET":
                return httpx.Response(
                    200, json=row, headers={"ETag": f'"{self.versions[row["item_id"]]}"'}
                )
            if request.method == "PATCH":
                item_id = row["item_id"]
                if _version_sent(request) != str(self.versions[item_id]):
                    self.stale.append(request)
                    return httpx.Response(412, json={"error": "version mismatch"})
                body = json.loads(request.content or b"{}")
                self.versions[item_id] += 1
                for stored in self.items:
                    if stored["item_id"] == item_id:
                        stored.update(body)
                updated = {**row, **body, "version": self.versions[item_id]}
                return httpx.Response(
                    200, json=updated, headers={"ETag": f'"{self.versions[item_id]}"'}
                )
            return httpx.Response(405, json={"error": "method not allowed"})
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
                (
                    {**r, "version": self.versions[r["item_id"]]}
                    for r in self.items
                    if start <= _parse(r["start_at"]) < end
                ),
                key=lambda r: r["start_at"],
            )
            size = 50
            pages = math.ceil(len(rows) / size)
            chunk = rows[(page - 1) * size : page * size]
            return httpx.Response(200, json={"items": chunk, "pgs": pages, "cnt": len(rows)})
        if path == "/v1/auth/me":
            return httpx.Response(200, json={"first_name": "Ann", "timezone": "Europe/London"})
        return httpx.Response(404, json={"error": "not found"})

    def backend(self) -> HttpBackend:
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
        return HttpBackend(
            base_url="http://be.test",
            transport=HttpxTransport(session_factory=lambda: client),
            now=lambda: NOW,
        )

    def writes(self) -> list[httpx.Request]:
        """Anything but a read."""
        return [r for r in self.requests if r.method != "GET"]

    def patches(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.method == "PATCH"]


def _config() -> RunnableConfig:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: CALLER, "thread_id": THREAD}}


def _tools(backend: Any, store: InMemoryHandleStore) -> dict[str, Any]:
    tools = {t.name: t for t in build_tools(backend, handle_store=store)}
    assert MARK in tools, f"the catalog has no {MARK} tool yet"
    return tools


def _json(text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
    except ValueError:
        pytest.fail(f"the result is not JSON: {text!r}")
    assert isinstance(parsed, dict), text
    return parsed


def _maybe_json(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


async def _call(tools: dict[str, Any], name: str, args: dict[str, Any], call_id: str) -> str:
    message = await tools[name].ainvoke(
        {"name": name, "args": args, "id": call_id, "type": "tool_call"}, _config()
    )
    return str(message.content)


async def _match(tools: dict[str, Any], **description: Any) -> dict[str, Any]:
    """The one ``find_calendar_items`` match for ``description`` — the handles a write is given."""
    found = _json(await _call(tools, FIND, description, "f"))
    assert found.get("outcome") == "one", found
    (match,) = found["matches"]
    return dict(match)


def _handles(match: dict[str, Any], *, occurrence: bool = False) -> dict[str, Any]:
    args = {"item_id": match["item_id"], "calendar_id": match["calendar_id"]}
    if occurrence:
        args["recurrence_id"] = match["recurrence_id"]
    return args


def _is_completed(value: object) -> bool:
    """Go's ``progress`` value for a finished item: the completed word, or 100 per cent."""
    if value is True or (isinstance(value, int) and not isinstance(value, bool) and value == 100):
        return True
    if isinstance(value, str):
        word = value.strip().lower()
        return ("complet" in word or word == "done") and not word.startswith(("in", "not", "un"))
    return False


def _progress(request: httpx.Request) -> object:
    body = json.loads(request.content or b"{}")
    assert "progress" in body, f"the completion write carries no progress: {body!r}"
    return body["progress"]


@pytest.fixture(autouse=True)
def _pinned(pin_capability_clock: Callable[[datetime], None]) -> None:
    pin_capability_clock(NOW)


# --- TC-012 (FR-012) ----------------------------------------------------------------------------


def test_tc012_fr012_the_completion_tool_takes_handles_and_a_done_flag_and_needs_calendar_write() -> (
    None
):
    """FR-012: the tool exists under an intent name, takes the match's references and ``done``, no
    identity argument, and its scope is ``calendar:write``."""
    tools = _tools(StubBackend(now=NOW), InMemoryHandleStore())
    assert not MARK.startswith(("create_", "hold_", "confirm_"))
    assert TOOL_SCOPES.get(MARK) == "calendar:write"
    schema = tools[MARK].args
    for arg in ("item_id", "calendar_id", "recurrence_id", "done"):
        assert arg in schema, f"{MARK} has no {arg!r} argument"
    for identity in ("user_id", "access_token", "principal"):
        assert identity not in schema, f"{identity!r} must never be a model argument"


@pytest.mark.parametrize(
    ("description", "kind", "title"),
    [
        ({"kind": "task", "title": "birthday card"}, "task", "Buy a birthday card"),
        ({"kind": "reminder", "title": "rent"}, "reminder", "Pay rent"),
    ],
    ids=["task", "reminder"],
)
async def test_tc012_fr012_a_task_and_a_reminder_are_each_marked_done_then_not_done(
    description: dict[str, Any], kind: str, title: str
) -> None:
    """FR-012, TC-012: done, then not done — two updates on the item's own route, each with the
    caller's bearer and the version the item has at that moment; the first sets completion, the
    second clears it, and each report-back says which state was saved."""
    fake = FakeSquoot(EVERYTHING)
    store = InMemoryHandleStore()
    tools = _tools(fake.backend(), store)
    match = await _match(tools, **description)

    done = _json(await _call(tools, MARK, {**_handles(match), "done": True}, "d1"))
    undone = _json(await _call(tools, MARK, {**_handles(match), "done": False}, "d2"))

    patches = fake.patches()
    assert len(patches) == 2, [f"{r.method} {r.url}" for r in fake.writes()]
    assert fake.writes() == patches, "completion is a PATCH and nothing else"
    assert fake.stale == [], "each update must name the item's current version"
    item_id = "item-task-card" if kind == "task" else "item-rem-rent"
    for request in patches:
        assert request.url.path == f"{CALENDARS_PATH}/{PERSONAL}/items/{item_id}"
        assert request.headers["Authorization"] == "Bearer tok-u1"
    set_to, cleared_to = _progress(patches[0]), _progress(patches[1])
    assert _is_completed(set_to), f"done=True sent progress {set_to!r}"
    assert not _is_completed(cleared_to), f"done=False sent progress {cleared_to!r}"
    assert cleared_to != set_to

    assert (done.get("kind"), done.get("title"), done.get("done")) == (kind, title, True), done
    assert (undone.get("kind"), undone.get("title"), undone.get("done")) == (kind, title, False)


async def test_tc012_fr012_done_is_the_default_when_the_flag_is_left_out() -> None:
    """FR-012: "mark it done" — the tool called with only the references sets completion."""
    fake = FakeSquoot(EVERYTHING)
    tools = _tools(fake.backend(), InMemoryHandleStore())
    match = await _match(tools, kind="task", title="birthday card")

    await _call(tools, MARK, _handles(match), "d1")

    (patch,) = fake.patches()
    assert _is_completed(_progress(patch))


async def test_tc012_fr012_an_event_is_answered_plainly_and_nothing_is_written() -> None:
    """FR-012 with A3: completion is for tasks and reminders — asked to complete an event, the tool
    says so in plain words and sends no write at all."""
    fake = FakeSquoot(EVERYTHING)
    tools = _tools(fake.backend(), InMemoryHandleStore())
    match = await _match(tools, kind="event", title="dentist")

    text = await _call(tools, MARK, {**_handles(match), "done": True}, "d1")

    assert fake.writes() == []
    assert "event" in text.lower(), text
    assert "task" in text.lower() or "reminder" in text.lower(), text
    report = _maybe_json(text)
    assert report is None or report.get("done") is not True, "an event was reported done"


async def test_tc012_fr012_a_repeating_task_named_by_day_completes_that_occurrence_only() -> None:
    """FR-012: one occurrence of a weekly task — the single update targets the series' item and
    names that occurrence, so the other weeks stay as they were."""
    fake = FakeSquoot(EVERYTHING)
    tools = _tools(fake.backend(), InMemoryHandleStore())
    match = await _match(tools, title="water the plants", day="2026-11-11")

    await _call(tools, MARK, {**_handles(match, occurrence=True), "done": True}, "d1")

    (patch,) = fake.patches()
    assert patch.url.path == f"{CALENDARS_PATH}/{PERSONAL}/items/item-task-plants"
    named = [v for _, v in patch.url.params.multi_items()]
    assert PLANTS_ON_THE_ELEVENTH in named, f"the occurrence is not named: {patch.url}"
    assert _is_completed(_progress(patch))
    assert fake.stale == []


@pytest.mark.parametrize(
    "item_id", ["item-task-card", "h_never_issued_0000000000"], ids=["raw-id", "made-up"]
)
async def test_tc012_fr012_a_reference_not_issued_here_marks_nothing(item_id: str) -> None:
    """FR-012: only an item the caller's search found can be completed — a raw id or a made-up
    reference fails closed with no write, and is not reported as done."""
    fake = FakeSquoot(EVERYTHING)
    tools = _tools(fake.backend(), InMemoryHandleStore())
    match = await _match(tools, kind="task", title="birthday card")

    text = await _call(
        tools, MARK, {"item_id": item_id, "calendar_id": match["calendar_id"], "done": True}, "d1"
    )

    assert fake.writes() == []
    report = _maybe_json(text)
    assert report is None or report.get("done") is not True, text


class HandleFollowingModel:
    """A scripted model: search, then complete the one match by the handles it was given, then reply."""

    def __init__(self, description: dict[str, Any], done: bool) -> None:
        self.description = description
        self.done = done
        self.seen: list[list[Any]] = []

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.seen.append(list(messages))
        step = len(self.seen)
        if step == 1:
            call = {"name": FIND, "args": self.description, "id": "m1", "type": "tool_call"}
            return AIMessage(content="", tool_calls=[call])
        if step == 2:
            (found,) = [
                m for m in messages if isinstance(m, ToolMessage) and m.tool_call_id == "m1"
            ]
            (match,) = _json(str(found.content))["matches"]
            args = {**_handles(match), "done": self.done}
            call = {"name": MARK, "args": args, "id": "w1", "type": "tool_call"}
            return AIMessage(content="", tool_calls=[call])
        return AIMessage(content="Done.")


async def test_tc012_fr012_through_the_graph_completion_runs_inline_and_is_reported_back() -> None:
    """FR-012 through the real assembly: the completion runs in the turn that asked for it, with no
    interrupt, and the model replies from a report-back that names the item and carries no raw id."""
    fake = FakeSquoot(EVERYTHING)
    _tools(fake.backend(), InMemoryHandleStore())  # a red run names what is missing
    model = HandleFollowingModel({"kind": "reminder", "title": "rent"}, done=True)
    graph = build_graph(
        fake.backend(), checkpointer=InMemorySaver(), model_factory=lambda t, tools: model
    )
    config = _config()

    result = await graph.ainvoke({"messages": [], "pending_confirmation": None}, config=config)

    (patch,) = fake.patches()
    assert _is_completed(_progress(patch))
    assert "__interrupt__" not in result
    assert not (await graph.aget_state(config)).interrupts
    assert len(model.seen) == 3
    (answer,) = [
        m for m in result["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "w1"
    ]
    report = _json(str(answer.content))
    assert (report.get("title"), report.get("done")) == ("Pay rent", True)
    written_from = " ".join(str(getattr(m, "content", m)) for m in model.seen[-1])
    assert "Pay rent" in written_from
    leaked = {raw for raw in RAW_IDS if raw in written_from}
    assert not leaked, f"raw identifiers reached the model: {sorted(leaked)}"
