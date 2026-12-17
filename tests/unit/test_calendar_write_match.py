"""The concierge finds the calendar item a write is about, and names it to the model only by reference.

Spec: ``_spec/features/concierge-calendar-write/`` (Orkateq/squoot_AI#233), task T6 (#239) — item
references and the match search. Criteria proved here, by id: FR-039 (match on kind, title words,
day and calendar as far as stated), FR-040 (every page of every window is read), FR-041 (a cut-off
read is neither "no match" nor "one match"), FR-017 (several matches are listed, no write), FR-018
(no match is said, no write), FR-019 (a booking is never a match; the booking flow is named),
FR-037 (a repeating item named with no day: ask next or every, no write), INV-002 (no raw item or
calendar id reaches the model) and INV-007 (a calendar write accepts only a reference issued in the
same conversation). Test cases TC-044, TC-045, TC-046, TC-017, TC-018, TC-019, TC-042, TC-035 and
TC-055 are named in each test.

The interface these tests define for the implementer (T7 edit, T8 complete and T9 delete build on
it):

- tool ``find_calendar_items`` — a model-facing READ (scope ``calendar:read``; the match is not
  folded into the write tools). Intent-only args, every one optional: ``kind`` (``"event"`` |
  ``"task"`` | ``"reminder"``), ``title`` (the caller's words for it), ``day`` (``YYYY-MM-DD``),
  ``calendar`` (a calendar *name*). No identity argument. It reads the caller's items from 30 days
  back to 365 days ahead (the caller's own days), in windows of at most 62 days, following every
  page of every window.
- Its result is JSON: ``outcome`` is one of ``"one"``, ``"several"``, ``"none"``, ``"uncertain"``
  or ``"next_or_every"``; ``matches`` lists each candidate with ``title``, ``kind``, ``calendar``
  (the name), ``when`` (said the way ``my_calendar`` says it), ``item_id`` (an ``h_`` handle),
  ``calendar_id`` (an ``h_`` handle), ``recurrence_id`` (an ``h_`` handle, present when a single
  occurrence of a repeating item was picked by its day) and ``repeats`` (``True`` for a repeating
  item). A repeating item is ONE match, never one per occurrence. Bookings are never matches.
- Paging over ``GET CALENDAR_ITEMS_PATH``: the request carries ``from``, ``to``, ``time_zone`` and a
  1-based ``page`` (absent means page 1); the answer is Squoot's list envelope ``{"items", "pgs",
  "cnt"}``, ``pgs`` being the window's page count (``0`` for an empty window).
- ``concierge.tools.handles.resolve_strict(store, conversation_id, value) -> str | None`` (async):
  the real id only for a handle ``store`` issued in that conversation; a raw id, a made-up handle,
  another conversation's handle or a non-string is ``None`` — never passed through.
- ``add_calendar_item``'s report-back (T2) also carries the new item's ``item_id`` as an ``h_``
  handle, so a follow-up edit can name what was just made, and no raw id.

Every request goes through the real ``HttpxTransport`` into ``httpx.MockTransport``, as
``test_calendar_read.py`` does, so URL, method, query and request order are all real.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable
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
from concierge.tools.contracts import DataConsentKind
from concierge.tools.handles import InMemoryHandleStore, conversation_id_of
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

FIND = "find_calendar_items"
ADD = "add_calendar_item"
CALLER = Principal(user_id="u1", access_token="tok-u1")
# Monday 2 November 2026, mid-morning in London (GMT since 25 October).
NOW = datetime(2026, 11, 2, 10, 0, tzinfo=UTC)
PERSONAL = "cal-personal-1"
WORK = "cal-work-1"
BOOKINGS = "cal-bookings-1"
THREAD = "u1:calmatch"
OTHER_THREAD = "u1:calmatch-other"
PAGE_SIZE = 3

ONE, SEVERAL, NONE, UNCERTAIN, NEXT_OR_EVERY = (
    "one",
    "several",
    "none",
    "uncertain",
    "next_or_every",
)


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


def _reminder(
    item_id: str, title: str, due: datetime, *, calendar: str = PERSONAL
) -> dict[str, Any]:
    return {
        "item_id": item_id,
        "recurrence_id": None,
        "calendar_id": calendar,
        "uid": f"uid-{item_id}",
        "kind": "reminder",
        "title": title,
        "due": _local(due),
        "time_zone": "Europe/London",
        "start_at": _z(due),
        "end_at": _z(due),
    }


def _weekly(item_id: str, title: str, first: datetime, weeks: int) -> list[dict[str, Any]]:
    """A weekly series: one row per occurrence, the same ``item_id``, each its own recurrence id."""
    return [
        _event(
            item_id,
            title,
            first + timedelta(weeks=n),
            recurrence_id=_z(first + timedelta(weeks=n)),
        )
        for n in range(weeks)
    ]


def _booking(appointment_id: str, title: str, start: datetime) -> dict[str, Any]:
    return {
        "item_id": f"booking:{appointment_id}",
        "kind": "booking",
        "read_only": True,
        "appointment_id": appointment_id,
        "role": "own",
        "calendar_id": BOOKINGS,
        "title": title,
        "start_at": _z(start),
        "end_at": _z(start + timedelta(minutes=45)),
        "status": "confirmed",
        "free_busy_status": "busy",
    }


DENTIST_PERSONAL = _event("item-dentist-1", "Dentist", _at("2026-11-05", 9))
DENTIST_WORK = _event("item-dentist-2", "Dentist", _at("2026-11-12", 14), calendar=WORK)
CALL_DENTIST = _reminder("item-call-dentist", "Call the dentist", _at("2026-11-05", 12))
TEAM_LUNCH = _event("item-lunch-1", "Team lunch", _at("2026-11-05", 12, 30), calendar=WORK)
# Twenty Wednesdays from 4 November: the series runs across more than one 62-day window.
YOGA = _weekly("item-yoga-1", "Yoga class", _at("2026-11-04", 18), weeks=20)
YOGA_ON_THE_ELEVENTH = _z(_at("2026-11-11", 18))
BOOKED_DENTIST = _booking("appt-dentist-1", "Dentist", _at("2026-11-06", 10))

EVERYTHING = [DENTIST_PERSONAL, DENTIST_WORK, CALL_DENTIST, TEAM_LUNCH, *YOGA, BOOKED_DENTIST]


def _raw_identifiers(rows: Iterable[dict[str, Any]]) -> set[str]:
    """Every identifier in the rows the backend served — none may reach the model (INV-002)."""
    found: set[str] = {PERSONAL, WORK, BOOKINGS}
    for row in rows:
        for field in ("item_id", "uid", "calendar_id", "recurrence_id", "appointment_id"):
            if row.get(field):
                found.add(str(row[field]))
    return found


def _parse(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


class FakeSquoot:
    """squoot_be for one caller: consents, calendars, a paged window read, the create route."""

    def __init__(
        self,
        items: list[dict[str, Any]],
        *,
        page_size: int = PAGE_SIZE,
        fails: Callable[[datetime, datetime, int], bool] | None = None,
    ) -> None:
        self.items = items
        self.page_size = page_size
        self.fails = fails or (lambda start, end, page: False)
        self.requests: list[httpx.Request] = []
        # (from, to, page) for every window read, and the page count each window answered with.
        self.window_reads: list[tuple[datetime, datetime, int]] = []
        self.window_pages: dict[tuple[datetime, datetime], int] = {}
        self._created = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if request.method == "POST" and path.startswith(CALENDARS_PATH + "/"):
            self._created += 1
            body = json.loads(request.content or b"{}")
            return httpx.Response(
                201,
                json={
                    **body,
                    "item_id": f"item-new-{self._created}",
                    "uid": f"uid-new-{self._created}",
                    "calendar_id": path[len(CALENDARS_PATH) + 1 : -len("/items")],
                },
            )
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
            page = int(request.url.params.get("page", "1"))
            self.window_reads.append((start, end, page))
            if self.fails(start, end, page):
                return httpx.Response(500, json={"error": "boom"})
            rows = sorted(
                (r for r in self.items if start <= _parse(r["start_at"]) < end),
                key=lambda r: r["start_at"],
            )
            pages = math.ceil(len(rows) / self.page_size)
            self.window_pages[(start, end)] = pages
            chunk = rows[(page - 1) * self.page_size : page * self.page_size]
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
        """Anything but a read — a match search, whatever it finds, sends none of these."""
        return [r for r in self.requests if r.method != "GET"]


class ReadingModel:
    """A scripted model that keeps what it was given on each call."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.seen: list[list[Any]] = []

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.seen.append(list(messages))
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Which one did you mean?")


def _config(thread: str = THREAD) -> RunnableConfig:
    return {"configurable": {PRINCIPAL_CONFIG_KEY: CALLER, "thread_id": thread}}


def _tools(backend: Any, store: InMemoryHandleStore | None = None) -> dict[str, Any]:
    catalog = build_tools(backend, handle_store=store or InMemoryHandleStore())
    tools = {t.name: t for t in catalog}
    assert FIND in tools, f"the catalog has no {FIND} tool yet"
    return tools


def _result(text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
    except ValueError:
        pytest.fail(f"the match result is not JSON: {text!r}")
    assert isinstance(parsed, dict), text
    return parsed


async def _find_text(
    backend: Any,
    *,
    store: InMemoryHandleStore | None = None,
    thread: str = THREAD,
    **args: Any,
) -> str:
    tools = _tools(backend, store)
    message = await tools[FIND].ainvoke(
        {"name": FIND, "args": args, "id": "f", "type": "tool_call"}, _config(thread)
    )
    return str(message.content)


async def _find(backend: Any, **kwargs: Any) -> dict[str, Any]:
    return _result(await _find_text(backend, **kwargs))


def _matched(result: dict[str, Any]) -> list[tuple[str, str]]:
    return sorted((str(m.get("title")), str(m.get("calendar"))) for m in result.get("matches", []))


async def _run_graph(
    backend: Any, args: dict[str, Any]
) -> tuple[dict[str, Any], ReadingModel, Any, RunnableConfig]:
    """One turn: the model searches for the item the caller described, then replies."""
    _tools(backend)  # a red run names what is missing
    call = {"name": FIND, "args": args, "id": "m1", "type": "tool_call"}
    model = ReadingModel([AIMessage(content="", tool_calls=[call])])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    config = _config()
    result = await graph.ainvoke({"messages": [], "pending_confirmation": None}, config=config)
    return result, model, graph, config


def _tool_text(result: dict[str, Any], call_id: str) -> str:
    (message,) = [
        m for m in result["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == call_id
    ]
    return str(message.content)


def _written_from(model: ReadingModel) -> str:
    return " ".join(str(getattr(m, "content", m)) for m in model.seen[-1])


def _strict_resolver() -> Callable[..., Any]:
    """``handles.resolve_strict``, looked up at call time so its absence is a red test, not a
    collection error."""
    from concierge.tools import handles

    resolver: Callable[..., Any] | None = getattr(handles, "resolve_strict", None)
    assert resolver is not None, "concierge.tools.handles has no resolve_strict yet"
    return resolver


@pytest.fixture(autouse=True)
def _pinned(pin_capability_clock: Callable[[datetime], None]) -> None:
    pin_capability_clock(NOW)


# --- TC-044 (FR-039) ----------------------------------------------------------------------------


def test_tc044_fr039_the_match_search_is_a_read_with_intent_only_description_args() -> None:
    """FR-039: the search takes the caller's description — kind, title words, day, calendar name —
    and nothing that identifies the caller or an item; it is a calendar read."""
    tools = _tools(StubBackend(now=NOW))
    schema = tools[FIND].args
    for arg in ("kind", "title", "day", "calendar"):
        assert arg in schema, f"{FIND} has no {arg!r} argument"
    for identity in ("user_id", "access_token", "principal", "calendar_id", "item_id"):
        assert identity not in schema, f"{identity!r} must never be a model argument"
    assert TOOL_SCOPES.get(FIND) == "calendar:read"


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        (
            {"kind": "event", "title": "dentist", "day": "2026-11-05", "calendar": "Personal"},
            [("Dentist", "Personal")],
        ),
        (
            {"title": "dentist"},
            [("Call the dentist", "Personal"), ("Dentist", "Personal"), ("Dentist", "Work")],
        ),
        ({"title": "dentist", "kind": "event"}, [("Dentist", "Personal"), ("Dentist", "Work")]),
        (
            {"title": "dentist", "day": "2026-11-05"},
            [("Call the dentist", "Personal"), ("Dentist", "Personal")],
        ),
        ({"title": "Dentist", "calendar": "Work"}, [("Dentist", "Work")]),
        ({"kind": "reminder", "day": "2026-11-05"}, [("Call the dentist", "Personal")]),
        ({"title": "lunch", "day": "2026-11-05"}, [("Team lunch", "Work")]),
    ],
    ids=["all-four", "words-only", "kind", "day", "calendar", "kind-and-day", "other-words"],
)
async def test_tc044_fr039_exactly_the_items_that_fit_the_description_are_matches(
    description: dict[str, Any], expected: list[tuple[str, str]]
) -> None:
    """FR-039: kind, title words, day and calendar each narrow the match, as far as stated."""
    fake = FakeSquoot(EVERYTHING)

    result = await _find(fake.backend(), **description)

    assert _matched(result) == expected
    assert result.get("outcome") == (ONE if len(expected) == 1 else SEVERAL)


async def test_tc044_fr039_a_weekly_item_is_one_match_not_one_per_occurrence() -> None:
    """FR-039: twenty occurrences of one weekly series, across several windows, are one match."""
    fake = FakeSquoot(EVERYTHING)

    result = await _find(fake.backend(), kind="event", title="yoga class")

    assert _matched(result) == [("Yoga class", "Personal")]
    assert result["matches"][0].get("repeats") is True


async def test_tc044_fr039_a_weekly_item_named_with_its_day_is_that_one_occurrence() -> None:
    """FR-039: with a day stated, the series' occurrence on that day is the single match, and the
    model gets a reference to that occurrence."""
    fake = FakeSquoot(EVERYTHING)
    store = InMemoryHandleStore()

    result = await _find(fake.backend(), store=store, title="yoga", day="2026-11-11")

    assert result.get("outcome") == ONE
    (match,) = result["matches"]
    assert "eleventh of November" in str(match.get("when")), match
    occurrence = str(match.get("recurrence_id", ""))
    assert occurrence.startswith("h_"), match
    resolve = _strict_resolver()
    assert await resolve(store, conversation_id_of(_config()), occurrence) == YOGA_ON_THE_ELEVENTH


# --- TC-045 (FR-040) ----------------------------------------------------------------------------


async def test_tc045_fr040_every_window_and_every_page_of_the_search_window_is_read() -> None:
    """FR-040: 30 days back to 365 ahead, in windows of at most 62 days with no gap between them,
    and every page each window has — the one fitting item sits on a late page of a late window."""
    fillers = [
        _event(f"item-standup-{n}", f"Stand-up {n}", _at("2027-04-01", 8) + timedelta(days=n))
        for n in range(25)
    ]
    late_dentist = _event("item-dentist-late", "Dentist", _at("2027-04-20", 9))
    fake = FakeSquoot([TEAM_LUNCH, *YOGA, *fillers, late_dentist])

    result = await _find(fake.backend(), title="dentist")

    assert result.get("outcome") == ONE
    (match,) = result["matches"]
    assert "twentieth of April" in str(match.get("when")), match

    windows = sorted(fake.window_pages)
    assert len(windows) >= 7, f"395 days need at least seven 62-day windows, read {len(windows)}"
    for start, end in windows:
        assert end - start <= timedelta(days=62, hours=1), (start, end)
    for (_, previous_end), (next_start, _) in zip(windows, windows[1:], strict=False):
        assert next_start <= previous_end, f"a gap between {previous_end} and {next_start}"
    assert windows[0][0] <= NOW - timedelta(days=29)
    assert windows[-1][1] >= NOW + timedelta(days=364)

    for window, pages in fake.window_pages.items():
        read = {page for start, end, page in fake.window_reads if (start, end) == window}
        assert set(range(1, pages + 1)) <= read, f"{window}: {pages} pages, read {sorted(read)}"
    assert max(fake.window_pages.values()) >= 3, "the fixture must spread a window over pages"
    assert fake.writes() == []


# --- TC-046 (FR-041, EC-016) --------------------------------------------------------------------


def _second_pages_fail(start: datetime, end: datetime, page: int) -> bool:
    return page >= 2


def _later_windows_fail(start: datetime, end: datetime, page: int) -> bool:
    return start >= datetime(2027, 5, 1, tzinfo=UTC)


@pytest.mark.parametrize(
    "cut_off", [_second_pages_fail, _later_windows_fail], ids=["page", "window"]
)
@pytest.mark.parametrize(
    ("title", "fits"), [("dentist", 1), ("piano", 0)], ids=["one-fits", "none-fits"]
)
async def test_tc046_fr041_a_cut_off_read_is_neither_no_match_nor_one_match(
    cut_off: Callable[[datetime, datetime, int], bool], title: str, fits: int
) -> None:
    """FR-041: part of the window could not be read, so one visible fit is not "the" item and no
    visible fit is not "none" — the result is uncertain, and nothing is written."""
    fillers = [
        _event(f"item-standup-{n}", f"Stand-up {n}", _at("2027-06-01", 8) + timedelta(days=n))
        for n in range(10)
    ]
    fake = FakeSquoot([DENTIST_PERSONAL, *fillers], fails=cut_off)

    text = await _find_text(fake.backend(), title=title)
    result = _result(text)

    assert len(fake.window_reads) > 1
    assert any(cut_off(s, e, p) for s, e, p in fake.window_reads), "the cut-off was never hit"
    assert result.get("outcome") == UNCERTAIN, text
    assert result.get("outcome") not in (ONE, NONE)
    assert len(result.get("matches", [])) == fits
    assert fake.writes() == []


# --- TC-017 (FR-017) ----------------------------------------------------------------------------


async def test_tc017_fr017_two_dentists_are_both_listed_and_nothing_is_written() -> None:
    """FR-017 through the real graph: "delete the dentist" with two dentist events — the result
    lists both, each with its own reference and its day, asks which, and no write is sent."""
    fake = FakeSquoot([DENTIST_PERSONAL, DENTIST_WORK, TEAM_LUNCH])

    result, model, graph, config = await _run_graph(fake.backend(), {"title": "dentist"})

    text = _tool_text(result, "m1")
    found = _result(text)
    assert found.get("outcome") == SEVERAL
    assert _matched(found) == [("Dentist", "Personal"), ("Dentist", "Work")]
    references = [str(m.get("item_id", "")) for m in found["matches"]]
    assert all(r.startswith("h_") for r in references), references
    assert len(set(references)) == 2
    days = " ".join(str(m.get("when")) for m in found["matches"])
    assert "fifth of November" in days and "twelfth of November" in days
    assert "which" in text.lower(), text
    assert fake.writes() == []
    assert "__interrupt__" not in result
    assert not (await graph.aget_state(config)).interrupts
    assert "Dentist" in _written_from(model)


async def test_tc017_fr017_the_stub_lists_both_dentists_too() -> None:
    """FR-017: the stub seam answers the same way — two seeded dentists are two candidates."""
    backend = StubBackend(now=NOW)
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    backend.seed_calendar_item(
        title="Dentist", start_at=_at("2026-11-05", 9), end_at=_at("2026-11-05", 10)
    )
    backend.seed_calendar_item(
        title="Dentist", start_at=_at("2026-11-12", 14), end_at=_at("2026-11-12", 15)
    )

    result = await _find(backend, title="dentist")

    assert result.get("outcome") == SEVERAL
    assert len(result["matches"]) == 2
    assert len({m.get("item_id") for m in result["matches"]}) == 2


# --- TC-018 (FR-018, EC-005) --------------------------------------------------------------------


async def test_tc018_fr018_no_fitting_item_is_said_as_none_and_nothing_is_written() -> None:
    """FR-018 through the real graph: "move my piano lesson" with no piano lesson anywhere in the
    window — the result says none matched, lists nothing, and no write is sent."""
    fake = FakeSquoot(EVERYTHING)

    result, _, _, _ = await _run_graph(fake.backend(), {"title": "piano lesson"})

    found = _result(_tool_text(result, "m1"))
    assert found.get("outcome") == NONE
    assert found.get("matches", []) == []
    say = str(found.get("say") or "").casefold()
    assert "offer to add" in say, say
    assert "do not ask" in say and "name" in say and "day" in say, say
    assert fake.window_reads, "a 'none' must come from reading the window, not from skipping it"
    assert fake.writes() == []


# --- TC-019 (FR-019, EC-008) --------------------------------------------------------------------


async def test_tc019_fr019_a_booking_titled_dentist_is_not_a_candidate_and_the_booking_flow_is_named() -> (
    None
):
    """FR-019: the only "Dentist" in the window is a booking — it is no match, nothing is written,
    and the result points to the booking flow; the booking's identifiers stay out."""
    fake = FakeSquoot([BOOKED_DENTIST, TEAM_LUNCH])

    text = await _find_text(fake.backend(), title="dentist")
    found = _result(text)

    assert found.get("outcome") == NONE
    assert found.get("matches", []) == []
    assert "my_bookings" in text, text
    assert "appt-dentist-1" not in text and "booking:" not in text
    assert fake.writes() == []


async def test_tc019_fr019_beside_a_booking_only_the_calendar_dentist_is_a_match() -> None:
    """FR-019: a booking and a calendar event share the title — only the event is a candidate."""
    fake = FakeSquoot([BOOKED_DENTIST, DENTIST_PERSONAL])

    found = await _find(fake.backend(), title="dentist")

    assert found.get("outcome") == ONE
    assert _matched(found) == [("Dentist", "Personal")]
    assert all(m.get("kind") != "booking" for m in found["matches"])


# --- TC-042 (FR-037, EC-014) --------------------------------------------------------------------


async def test_tc042_fr037_a_weekly_item_named_with_no_day_asks_next_or_every() -> None:
    """FR-037: "cancel my yoga" with a weekly yoga class — one series, and the result asks whether
    the next occurrence or every one is meant; nothing is written."""
    fake = FakeSquoot(EVERYTHING)

    text = await _find_text(fake.backend(), title="yoga")
    found = _result(text)

    assert found.get("outcome") == NEXT_OR_EVERY, text
    (match,) = found["matches"]
    assert match.get("repeats") is True
    lowered = text.lower()
    assert "next" in lowered and "every" in lowered, text
    assert fake.writes() == []


async def test_tc042_fr037_a_one_off_item_named_with_no_day_is_not_asked_about() -> None:
    """FR-037's counterpart: the next-or-every question is only for a repeating item."""
    fake = FakeSquoot(EVERYTHING)

    found = await _find(fake.backend(), title="lunch")

    assert found.get("outcome") == ONE


# --- TC-035 (INV-002) ---------------------------------------------------------------------------


async def test_tc035_inv002_the_match_result_carries_only_handles_never_a_raw_id() -> None:
    """INV-002: every item, calendar, occurrence, uid and appointment id the backend served is
    absent from what the model sees; each match is referenced by an ``h_`` handle instead."""
    fake = FakeSquoot(EVERYTHING)
    descriptions: list[dict[str, Any]] = [
        {"title": "dentist"},
        {"title": "yoga"},
        {"title": "yoga", "day": "2026-11-11"},
    ]

    for description in descriptions:
        text = await _find_text(fake.backend(), **description)
        leaked = {raw for raw in _raw_identifiers(EVERYTHING) if raw in text}
        assert not leaked, f"raw identifiers reached the model: {sorted(leaked)}"
        for match in _result(text)["matches"]:
            assert str(match.get("item_id", "")).startswith("h_"), match
            assert str(match.get("calendar_id", "")).startswith("h_"), match
            if "recurrence_id" in match:
                assert str(match["recurrence_id"]).startswith("h_"), match


async def test_tc035_inv002_through_the_graph_the_model_never_sees_a_raw_id() -> None:
    """INV-002 through the real assembly: everything the model had in front of it when it replied."""
    fake = FakeSquoot(EVERYTHING)

    result, model, _, _ = await _run_graph(fake.backend(), {"title": "dentist"})

    assert _result(_tool_text(result, "m1")).get("outcome") == SEVERAL
    seen = _written_from(model)
    leaked = {raw for raw in _raw_identifiers(EVERYTHING) if raw in seen}
    assert not leaked, f"raw identifiers reached the model: {sorted(leaked)}"


async def test_tc035_inv002_a_write_result_names_the_new_item_by_handle_only() -> None:
    """INV-002: the create's report-back refers to the new item by a handle that resolves in this
    conversation, and carries none of the raw ids the backend answered with."""
    fake = FakeSquoot([])
    store = InMemoryHandleStore()
    tools = _tools(fake.backend(), store)
    args = {
        "kind": "event",
        "title": "Dinner with Sam",
        "day": "2026-11-03",
        "start": "19:00",
        "end": "21:00",
        "calendar": "Personal",
    }

    message = await tools[ADD].ainvoke(
        {"name": ADD, "args": args, "id": "w", "type": "tool_call"}, _config()
    )
    text = str(message.content)

    for raw in ("item-new-1", "uid-new-1", PERSONAL):
        assert raw not in text, f"{raw!r} reached the model"
    reference = str(_result(text).get("item_id", ""))
    assert reference.startswith("h_"), text
    resolve = _strict_resolver()
    assert await resolve(store, conversation_id_of(_config()), reference) == "item-new-1"


# --- TC-055 (INV-007) ---------------------------------------------------------------------------


async def test_tc055_inv007_a_reference_issued_in_this_conversation_resolves_strictly() -> None:
    """INV-007's positive control: the item and calendar references a match issued resolve, in the
    same conversation, to the ids a write needs."""
    fake = FakeSquoot([DENTIST_PERSONAL])
    store = InMemoryHandleStore()

    (match,) = (await _find(fake.backend(), store=store, title="dentist"))["matches"]

    resolve = _strict_resolver()
    conversation = conversation_id_of(_config())
    assert await resolve(store, conversation, match["item_id"]) == "item-dentist-1"
    assert await resolve(store, conversation, match["calendar_id"]) == PERSONAL


@pytest.mark.parametrize(
    ("given", "thread"),
    [
        ("raw", THREAD),
        ("made-up", THREAD),
        ("other-conversation", OTHER_THREAD),
        ("empty", THREAD),
        ("not-a-string", THREAD),
    ],
)
async def test_tc055_inv007_any_other_value_fails_closed_and_sends_nothing(
    given: str, thread: str
) -> None:
    """INV-007: a raw item id, a made-up reference, another conversation's reference (and an empty
    or non-string value) each resolve to nothing — a raw id is never passed through — and resolving
    sends no request at all."""
    fake = FakeSquoot([DENTIST_PERSONAL])
    store = InMemoryHandleStore()
    (match,) = (await _find(fake.backend(), store=store, title="dentist"))["matches"]
    value: object = {
        "raw": "item-dentist-1",
        "made-up": "h_never_issued_0000000000",
        "other-conversation": match["item_id"],
        "empty": "",
        "not-a-string": 42,
    }[given]
    sent_before = len(fake.requests)

    resolve = _strict_resolver()
    resolved = await resolve(store, conversation_id_of(_config(thread)), value)

    assert resolved is None, f"{given!r} resolved to {resolved!r}"
    assert len(fake.requests) == sent_before
