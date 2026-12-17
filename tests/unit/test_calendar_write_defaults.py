"""A new calendar item is filled the way the app would, from only what the caller said.

Spec: ``_spec/features/concierge-calendar-write/`` (Orkateq/squoot_AI#233), task T3 (#236).
Criteria proved here, by id: FR-002 (default calendar when none is named), FR-003 (an unknown
calendar name writes nothing and names the caller's calendars), FR-004 (day-only event is all-day),
FR-005 (start-only event ends one wall-clock hour later), FR-006 (event with no day: ask, no write),
FR-007 (task with no due date carries none), FR-008 (reminder with no time: ask, no write), FR-009
(alerts, repeat, notes and location stay empty unless stated), FR-010 (every date and time in the
caller's own zone), FR-035 (a reminder with no stated alert carries one at its own time) and FR-050
(unknown caller zone: ask for it before a timed write). Test cases TC-002..TC-010, TC-040 and TC-054
are named in each test.

Builds on the interface T2 (#235) defined — tool ``add_calendar_item`` (intent-only args ``kind``,
``title``, ``day``, ``start``, ``end``, ``due``, ``calendar``, ``all_day``, ``notes``,
``location``, ``alerts``, ``repeat``), ``POST /v1/me/calendars/{id}/items`` with Go's body fields
(``uid``, ``kind``, ``title``, ``description``, ``location``, ``all_day``, ``start``, ``end``,
``due``, ``time_zone``, ``recurrence_rule``, ``alerts``, ``priority``), calendars and the default
from ``GET /v1/me/calendars``. The caller's zone is resolved as ``my_calendar`` and
``current_date`` resolve it: the profile zone (``GET /v1/auth/me``) first, then
``TIMEZONE_CONFIG_KEY`` in ``RunnableConfig["configurable"]``. Here both carry the same zone, or
neither does.

Every request goes through the real ``HttpxTransport`` into ``httpx.MockTransport``, as
``test_calendar_write_create.py`` does, so path, method and body are all real. Times in a request
body are compared as instants, so an RFC 3339 string with an offset and a local time beside
``time_zone`` are both accepted.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.config import TIMEZONE_CONFIG_KEY
from concierge.tools import build_tools
from concierge.tools.backend_http import (
    CALENDARS_PATH,
    DATA_CONSENTS_PATH,
    HttpBackend,
    HttpxTransport,
)
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

WRITE = "add_calendar_item"
CALLER = Principal(user_id="u1", access_token="tok-u1")
LONDON = "Europe/London"
SYDNEY = "Australia/Sydney"
# Monday 2 November 2026, mid-morning in London (GMT since 25 October).
NOW = datetime(2026, 11, 2, 10, 0, tzinfo=UTC)
TOMORROW = "2026-11-03"
# Saturday 3 October 2026, 23:30 in Sydney (AEST, +10). Sydney moves to AEDT (+11) at 02:00 on
# Sunday 4 October, so "tomorrow at 9" is on the far side of the change from "now".
SYDNEY_NOW = datetime(2026, 10, 3, 23, 30, tzinfo=ZoneInfo(SYDNEY)).astimezone(UTC)
SYDNEY_TOMORROW = "2026-10-04"
SYDNEY_TODAY = "2026-10-03"

BOOKINGS = "cal-bookings-1"
WORK = "cal-work-1"
PERSONAL = "cal-personal-1"
THREAD = "u1:calwrite-defaults"

# The fields FR-009 says stay empty unless stated, by their Go body names.
UNSTATED_FIELDS = ("alerts", "recurrence_rule", "description", "location")

DINNER: dict[str, Any] = {
    "kind": "event",
    "title": "Dinner with Sam",
    "day": TOMORROW,
    "start": "19:00",
}
RENT: dict[str, Any] = {"kind": "reminder", "title": "Pay rent", "day": TOMORROW, "due": "09:00"}


def _consents() -> dict[str, Any]:
    return {
        "items": [
            {"kind": "calendar", "granted": True, "changed_at": "2026-10-30T09:00:00Z"},
            {"kind": "bookings", "granted": True},
            {"kind": "address", "granted": False},
        ]
    }


class FakeSquoot:
    """squoot_be for one caller with three calendars: a read-only Bookings one, Work, and Personal.

    Personal is the default, and it is deliberately *not* the first writable calendar listed, so a
    write that picks "the first one it can" lands in Work and is caught.
    """

    def __init__(self, *, zone: str | None = LONDON, now: datetime = NOW) -> None:
        self.zone = zone
        self.now = now
        self.requests: list[httpx.Request] = []
        self._created = 0

    @staticmethod
    def is_write(request: httpx.Request) -> bool:
        """Any mutating request under ``/v1/me/calendars/`` counts as a write."""
        return request.method in {"POST", "PUT", "PATCH", "DELETE"} and request.url.path.startswith(
            CALENDARS_PATH + "/"
        )

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if self.is_write(request):
            self._created += 1
            calendar_id = path[len(CALENDARS_PATH) + 1 :].split("/", 1)[0]
            body = json.loads(request.content or b"{}")
            return httpx.Response(
                201,
                json={
                    **body,
                    "item_id": f"item-new-{self._created}",
                    "uid": f"uid-new-{self._created}",
                    "calendar_id": calendar_id,
                },
            )
        if path == DATA_CONSENTS_PATH:
            return httpx.Response(200, json=_consents())
        if path == CALENDARS_PATH and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {"id": BOOKINGS, "kind": "bookings", "name": "Bookings", "read_only": True},
                        {"id": WORK, "kind": "personal", "name": "Work", "is_default": False},
                        {
                            "id": PERSONAL,
                            "kind": "personal",
                            "name": "Personal",
                            "is_default": True,
                        },
                    ],
                    "default_calendar_id": PERSONAL,
                    "sync_token": "s1",
                },
            )
        if path == "/v1/auth/me":
            profile: dict[str, Any] = {"first_name": "Ann"}
            if self.zone is not None:
                profile["timezone"] = self.zone
            return httpx.Response(200, json=profile)
        return httpx.Response(404, json={"error": "not found"})

    def backend(self) -> HttpBackend:
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
        now = self.now
        return HttpBackend(
            base_url="http://be.test",
            transport=HttpxTransport(session_factory=lambda: client),
            now=lambda: now,
        )

    def writes(self) -> list[httpx.Request]:
        return [r for r in self.requests if self.is_write(r)]

    def write_bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.writes()]

    def only_body(self) -> dict[str, Any]:
        bodies = self.write_bodies()
        assert len(bodies) == 1, f"expected exactly one write, got {len(bodies)}"
        return bodies[0]


class ReadingModel:
    """A scripted model that keeps what it was given on each call."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.seen: list[list[Any]] = []

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.seen.append(list(messages))
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else?")


def _call(args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"name": WRITE, "args": args, "id": call_id, "type": "tool_call"}


def _config(zone: str | None = LONDON) -> RunnableConfig:
    configurable: dict[str, Any] = {"thread_id": THREAD, PRINCIPAL_CONFIG_KEY: CALLER}
    if zone is not None:
        configurable[TIMEZONE_CONFIG_KEY] = zone
    return {"configurable": configurable}


def _tools(backend: Any) -> dict[str, Any]:
    tools = {t.name: t for t in build_tools(backend, handle_store=InMemoryHandleStore())}
    assert WRITE in tools, f"the catalog has no {WRITE} tool yet"
    return tools


async def _invoke(fake: FakeSquoot, args: dict[str, Any], config: RunnableConfig) -> str:
    message = await _tools(fake.backend())[WRITE].ainvoke(_call(args, "c"), config)
    return str(message.content)


async def _run_graph(
    fake: FakeSquoot, args: dict[str, Any], config: RunnableConfig
) -> tuple[str, ReadingModel, dict[str, Any]]:
    """One turn through the real graph: the model asks for one write, then replies."""
    backend = fake.backend()
    _tools(backend)
    model = ReadingModel(
        [AIMessage(content="", tool_calls=[_call(args, "w1")]), AIMessage(content="Okay.")]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    result = await graph.ainvoke({"messages": [], "pending_confirmation": None}, config=config)
    (message,) = [
        m for m in result["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "w1"
    ]
    return str(message.content), model, result


def _report(text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
    except ValueError:
        pytest.fail(f"the write result is not a JSON report-back: {text!r}")
    assert isinstance(parsed, dict), text
    return parsed


def _reads_as_saved(text: str) -> bool:
    """True when a tool result is T2's report-back of a saved item (``{kind, title, when,
    calendar}``) rather than an ask or a refusal."""
    try:
        parsed = json.loads(text)
    except ValueError:
        return False
    return isinstance(parsed, dict) and "calendar" in parsed and "when" in parsed


def _instant(body: Mapping[str, Any], field: str) -> datetime:
    """A timed body field as an instant: an offset string, or a local time beside ``time_zone``."""
    raw = body.get(field)
    assert isinstance(raw, str) and "T" in raw, f"{field} is not a timed value: {raw!r}"
    parsed = datetime.fromisoformat(raw)
    if parsed.tzinfo is None:
        zone = body.get("time_zone")
        assert zone, f"{field} {raw!r} is a local time with no time_zone beside it"
        parsed = parsed.replace(tzinfo=ZoneInfo(str(zone)))
    return parsed.astimezone(UTC)


def _local(day: str, hhmm: str, zone: str) -> datetime:
    """The instant a wall-clock time on a day names in ``zone``."""
    naive = datetime.fromisoformat(f"{day}T{hhmm}:00")
    return naive.replace(tzinfo=ZoneInfo(zone)).astimezone(UTC)


def _is_at_time(alert: Any) -> bool:
    """One alert that fires at the item's own time, in any reasonable wire shape: ``0`` minutes
    before, an ISO duration of zero, or an object whose numeric offsets are all zero."""
    if isinstance(alert, bool):
        return False
    if isinstance(alert, int | float):
        return alert == 0
    if isinstance(alert, str):
        return alert.lstrip("+-") in {"0", "PT0M", "PT0S", "PT0H", "P0D"}
    if isinstance(alert, Mapping):
        numbers = [
            v for v in alert.values() if isinstance(v, int | float) and not isinstance(v, bool)
        ]
        durations = [
            v for v in alert.values() if isinstance(v, str) and v.lstrip("+-").startswith("P")
        ]
        if numbers:
            return all(n == 0 for n in numbers)
        return bool(durations) and all(_is_at_time(d) for d in durations)
    return False


@pytest.fixture(autouse=True)
def _pinned(pin_capability_clock: Callable[[datetime], None]) -> None:
    pin_capability_clock(NOW)


# --- TC-002 (FR-002) ----------------------------------------------------------------------------


async def test_tc002_fr002_with_no_calendar_named_the_item_goes_to_the_default_calendar() -> None:
    """FR-002: no calendar named — the request path names the default (Personal), not the first
    writable calendar listed (Work), and the report-back names it."""
    fake = FakeSquoot()

    text = await _invoke(fake, DINNER, _config())

    (write,) = fake.writes()
    assert write.method == "POST"
    assert write.url.path == f"{CALENDARS_PATH}/{PERSONAL}/items"
    assert _report(text).get("calendar") == "Personal"


@pytest.mark.parametrize(
    "args",
    [{"kind": "task", "title": "Buy a birthday card"}, RENT],
    ids=["task", "reminder"],
)
async def test_tc002_fr002_tasks_and_reminders_also_go_to_the_default_calendar(
    args: dict[str, Any],
) -> None:
    """FR-002: the default applies to every kind, not just events."""
    fake = FakeSquoot()

    await _invoke(fake, args, _config())

    (write,) = fake.writes()
    assert write.url.path == f"{CALENDARS_PATH}/{PERSONAL}/items"


async def test_tc002_fr002_through_the_graph_the_default_calendar_takes_the_write() -> None:
    """FR-002 through the real assembly: one write, to the default, in one turn of two model calls."""
    fake = FakeSquoot()

    text, model, result = await _run_graph(fake, DINNER, _config())

    assert [w.url.path for w in fake.writes()] == [f"{CALENDARS_PATH}/{PERSONAL}/items"]
    assert _report(text).get("calendar") == "Personal"
    assert "__interrupt__" not in result
    assert len(model.seen) == 2


# --- TC-003 (FR-003) ----------------------------------------------------------------------------


async def test_tc003_fr003_a_calendar_the_caller_lacks_writes_nothing_and_names_theirs() -> None:
    """FR-003: "Gym" is not one of the caller's calendars — zero writes, and the result names the
    calendars they do have rather than falling back to the default."""
    fake = FakeSquoot()

    text = await _invoke(fake, {**DINNER, "calendar": "Gym"}, _config())

    assert fake.writes() == []
    assert any(r.url.path == CALENDARS_PATH for r in fake.requests), "calendars were never read"
    assert "Personal" in text and "Work" in text, text
    assert not _reads_as_saved(text), text


async def test_tc003_fr003_through_the_graph_the_unknown_calendar_is_answered_not_written() -> None:
    """FR-003 through the real assembly: the tool call is answered with the calendar names and the
    turn ends with no write and no interrupt."""
    fake = FakeSquoot()

    text, model, result = await _run_graph(
        fake, {"kind": "task", "title": "Stretch", "calendar": "Gym"}, _config()
    )

    assert fake.writes() == []
    assert "Personal" in text and "Work" in text, text
    assert "__interrupt__" not in result
    assert len(model.seen) == 2


# --- TC-004 (FR-004) ----------------------------------------------------------------------------


async def test_tc004_fr004_an_event_with_a_day_and_no_time_asks_rather_than_going_all_day() -> None:
    """FR-004 (amended): a day and no time, with no ``all_day``, is ASKED about — a time the model
    dropped must never become a silent whole-day block."""
    fake = FakeSquoot()

    result = await _invoke(
        fake, {"kind": "event", "title": "School concert", "day": TOMORROW}, _config()
    )

    assert fake.writes() == []
    assert "Not saved" in result and "all day" in result


async def test_tc004_fr004_an_event_stated_all_day_is_all_day() -> None:
    """FR-004: ``all_day`` stated — ``all_day`` true and a date-only start on that day."""
    fake = FakeSquoot()

    await _invoke(
        fake,
        {"kind": "event", "title": "Sam's birthday", "day": TOMORROW, "all_day": True},
        _config(),
    )

    body = fake.only_body()
    assert body.get("all_day") is True, body
    start = str(body.get("start"))
    assert start.startswith(TOMORROW) and "T" not in start, f"not a date-only start: {start!r}"


# --- TC-005 (FR-005) ----------------------------------------------------------------------------


async def test_tc005_fr005_an_event_with_a_start_and_no_end_ends_an_hour_later() -> None:
    """FR-005: 19:00 tomorrow in London and no end — the end is 20:00, one hour after the start."""
    fake = FakeSquoot()

    await _invoke(fake, DINNER, _config())

    body = fake.only_body()
    assert body.get("all_day") in (None, False), body
    start, end = _instant(body, "start"), _instant(body, "end")
    assert start == _local(TOMORROW, "19:00", LONDON)
    assert end == _local(TOMORROW, "20:00", LONDON)
    assert end - start == timedelta(minutes=60)


async def test_tc005_fr005_a_stated_end_is_kept_rather_than_replaced_by_the_hour() -> None:
    """FR-005 applies only when no end is given: a stated end of 21:00 is sent as 21:00."""
    fake = FakeSquoot()

    await _invoke(fake, {**DINNER, "end": "21:00"}, _config())

    assert _instant(fake.only_body(), "end") == _local(TOMORROW, "21:00", LONDON)


# --- TC-006 (FR-006) ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args",
    [
        {"kind": "event", "title": "Dinner with Sam", "start": "19:00"},
        {"kind": "event", "title": "Dinner with Sam"},
    ],
    ids=["time-no-day", "no-day-no-time"],
)
async def test_tc006_fr006_an_event_with_no_day_asks_for_the_day_and_writes_nothing(
    args: dict[str, Any],
) -> None:
    """FR-006: no day given — zero writes, and the result asks which day."""
    fake = FakeSquoot()

    text = await _invoke(fake, args, _config())

    assert fake.writes() == []
    lowered = text.lower()
    assert "day" in lowered or "date" in lowered, text
    assert not _reads_as_saved(text), "an ask is not a report-back of a saved item: " + text


async def test_tc006_fr006_through_the_graph_the_missing_day_is_asked_with_no_write() -> None:
    """FR-006 through the real assembly: the ask answers the tool call, nothing is held or sent."""
    fake = FakeSquoot()

    text, model, result = await _run_graph(
        fake, {"kind": "event", "title": "Dinner with Sam", "start": "19:00"}, _config()
    )

    assert fake.writes() == []
    assert "day" in text.lower() or "date" in text.lower(), text
    assert not _reads_as_saved(text), text
    assert "__interrupt__" not in result
    assert result.get("pending_confirmation") is None
    assert len(model.seen) == 2


# --- TC-007 (FR-007) ----------------------------------------------------------------------------


async def test_tc007_fr007_a_task_with_no_due_date_is_created_with_no_due() -> None:
    """FR-007: a task with no due date is still written, and its request carries no ``due``."""
    fake = FakeSquoot()

    await _invoke(fake, {"kind": "task", "title": "Buy a birthday card"}, _config())

    body = fake.only_body()
    assert body.get("kind") == "task"
    assert "due" not in body, f"a task with no stated due date was sent one: {body.get('due')!r}"


# --- TC-008 (FR-008) ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args",
    [
        {"kind": "reminder", "title": "Pay rent", "day": TOMORROW},
        {"kind": "reminder", "title": "Pay rent"},
    ],
    ids=["day-no-time", "no-day-no-time"],
)
async def test_tc008_fr008_a_reminder_with_no_time_asks_for_the_time_and_writes_nothing(
    args: dict[str, Any],
) -> None:
    """FR-008: a reminder with no time — zero writes, and the result asks what time."""
    fake = FakeSquoot()

    text = await _invoke(fake, args, _config())

    assert fake.writes() == []
    assert "time" in text.lower(), text
    assert not _reads_as_saved(text), text


async def test_tc008_fr008_through_the_graph_the_missing_time_is_asked_with_no_write() -> None:
    """FR-008 through the real assembly."""
    fake = FakeSquoot()

    text, model, result = await _run_graph(
        fake, {"kind": "reminder", "title": "Pay rent", "day": TOMORROW}, _config()
    )

    assert fake.writes() == []
    assert "time" in text.lower(), text
    assert "__interrupt__" not in result
    assert len(model.seen) == 2


# --- TC-009 (FR-009) ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args",
    [
        DINNER,
        {"kind": "event", "title": "Sam's birthday", "day": TOMORROW, "all_day": True},
        {"kind": "task", "title": "Buy a birthday card", "day": TOMORROW, "due": "17:00"},
    ],
    ids=["timed-event", "all-day-event", "task"],
)
async def test_tc009_fr009_unstated_alerts_repeat_notes_and_location_are_absent(
    args: dict[str, Any],
) -> None:
    """FR-009: only kind, title and time stated — no ``alerts``, ``recurrence_rule``,
    ``description`` or ``location`` in the request."""
    fake = FakeSquoot()

    await _invoke(fake, args, _config())

    body = fake.only_body()
    present = {f: body[f] for f in UNSTATED_FIELDS if f in body}
    assert present == {}, f"unstated fields were sent: {present}"


async def test_tc009_fr009_a_reminder_sends_its_own_alert_and_nothing_else_unstated() -> None:
    """FR-009 with its FR-035 exception: a reminder carries its alert, and still no repeat, notes
    or location."""
    fake = FakeSquoot()

    await _invoke(fake, RENT, _config())

    body = fake.only_body()
    present = {f: body[f] for f in ("recurrence_rule", "description", "location") if f in body}
    assert present == {}, f"unstated fields were sent: {present}"


async def test_tc009_fr009_what_the_caller_did_state_is_sent() -> None:
    """FR-009, the other half: stated notes, location, alert and repeat are carried, so the empty
    fields above are empty because they were unstated, not because none is ever sent."""
    fake = FakeSquoot()

    await _invoke(
        fake,
        {
            "kind": "event",
            "title": "Book club",
            "day": TOMORROW,
            "start": "18:00",
            "notes": "Bring the second volume",
            "location": "The Crown, Islington",
            "alerts": [30],
            "repeat": "FREQ=WEEKLY;BYDAY=TU",
        },
        _config(),
    )

    body = fake.only_body()
    assert body.get("description") == "Bring the second volume"
    # Arbiter 2026-11-06: Go reads location as {"name": ...} (squoot_be calendar/items.go:292-296).
    assert body.get("location") == {"name": "The Crown, Islington"}
    assert "FREQ=WEEKLY" in str(body.get("recurrence_rule")), body
    alerts = body.get("alerts")
    assert isinstance(alerts, list) and len(alerts) == 1, alerts
    assert not _is_at_time(alerts[0]), f"a 30-minute alert was sent as an at-time one: {alerts}"


# --- TC-010 (FR-010, EC-007) --------------------------------------------------------------------


async def test_tc010_fr010_tomorrow_at_nine_in_sydney_across_the_dst_change(
    pin_capability_clock: Callable[[datetime], None],
) -> None:
    """FR-010, EC-007: at 23:30 on Saturday 3 October in Sydney (AEST, +10), "tomorrow at 9" is
    Sunday 4 October at 09:00 AEDT (+11) — the far side of the change. The start is that instant,
    not 09:00 UTC and not 09:00 at today's +10; the end is one wall-clock hour later."""
    pin_capability_clock(SYDNEY_NOW)
    fake = FakeSquoot(zone=SYDNEY, now=SYDNEY_NOW)

    text = await _invoke(
        fake,
        {"kind": "event", "title": "Brunch", "day": SYDNEY_TOMORROW, "start": "09:00"},
        _config(SYDNEY),
    )

    body = fake.only_body()
    start, end = _instant(body, "start"), _instant(body, "end")
    assert start == datetime(2026, 10, 3, 22, 0, tzinfo=UTC), start  # 09:00 at +11
    assert start.astimezone(ZoneInfo(SYDNEY)).date().isoformat() == SYDNEY_TOMORROW
    assert end == _local(SYDNEY_TOMORROW, "10:00", SYDNEY)
    when = str(_report(text).get("when", ""))
    assert "fourth of October" in when and "nine in the morning" in when, when


async def test_tc010_fr010_the_same_wall_clock_either_side_of_the_change_is_two_offsets(
    pin_capability_clock: Callable[[datetime], None],
) -> None:
    """FR-010, EC-007: 09:00 on Saturday (+10) and 09:00 on Sunday (+11) are 23 hours apart, not 24
    — each date is read in the caller's zone on its own day, not at one fixed offset."""
    pin_capability_clock(SYDNEY_NOW)
    fake = FakeSquoot(zone=SYDNEY, now=SYDNEY_NOW)
    tool = _tools(fake.backend())[WRITE]

    for day in (SYDNEY_TODAY, SYDNEY_TOMORROW):
        await tool.ainvoke(
            _call({"kind": "event", "title": "Swim", "day": day, "start": "09:00"}, day),
            _config(SYDNEY),
        )

    saturday, sunday = (_instant(b, "start") for b in fake.write_bodies())
    assert saturday == datetime(2026, 10, 2, 23, 0, tzinfo=UTC)
    assert sunday == datetime(2026, 10, 3, 22, 0, tzinfo=UTC)
    assert sunday - saturday == timedelta(hours=23)


async def test_tc010_fr010_a_reminder_time_is_the_callers_own() -> None:
    """FR-010: a reminder due at 09:00 is 09:00 in the caller's zone (Sydney), not in UTC."""
    fake = FakeSquoot(zone=SYDNEY)

    await _invoke(fake, RENT, _config(SYDNEY))

    assert _instant(fake.only_body(), "due") == _local(TOMORROW, "09:00", SYDNEY)


# --- TC-040 (FR-035) ----------------------------------------------------------------------------


async def test_tc040_fr035_a_reminder_with_no_stated_alert_carries_one_at_its_own_time() -> None:
    """FR-035: a reminder with a time and no alert stated — exactly one alert, at its own time
    (Go refuses a reminder with none)."""
    fake = FakeSquoot()

    await _invoke(fake, RENT, _config())

    alerts = fake.only_body().get("alerts")
    assert isinstance(alerts, list) and len(alerts) == 1, f"expected one alert: {alerts!r}"
    assert _is_at_time(alerts[0]), f"the alert is not at the reminder's own time: {alerts[0]!r}"


async def test_tc040_fr035_a_stated_alert_replaces_the_at_time_default() -> None:
    """FR-035 is only for "states none": a reminder with a stated 15-minute alert carries that one
    and no extra at-time alert."""
    fake = FakeSquoot()

    await _invoke(fake, {**RENT, "alerts": [15]}, _config())

    alerts = fake.only_body().get("alerts")
    assert isinstance(alerts, list) and len(alerts) == 1, alerts
    assert not _is_at_time(alerts[0]), alerts


# --- TC-054 (FR-050) ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args",
    [
        DINNER,
        RENT,
        {"kind": "task", "title": "Buy a birthday card", "day": TOMORROW, "due": "17:00"},
    ],
    ids=["event", "reminder", "task"],
)
async def test_tc054_fr050_with_no_known_zone_a_timed_write_asks_for_it_and_sends_nothing(
    args: dict[str, Any],
) -> None:
    """FR-050: no zone on the profile and none in config — zero writes (no UTC fallback for a
    write), and the result asks for the caller's time zone."""
    fake = FakeSquoot(zone=None)

    text = await _invoke(fake, args, _config(zone=None))

    assert fake.writes() == []
    lowered = text.lower()
    assert "time zone" in lowered or "timezone" in lowered, text
    assert not _reads_as_saved(text), text


async def test_tc054_fr050_through_the_graph_the_zone_is_asked_with_no_write() -> None:
    """FR-050 through the real assembly: the ask answers the tool call; nothing is held or sent."""
    fake = FakeSquoot(zone=None)

    text, model, result = await _run_graph(fake, DINNER, _config(zone=None))

    assert fake.writes() == []
    assert "time zone" in text.lower() or "timezone" in text.lower(), text
    assert "__interrupt__" not in result
    assert len(model.seen) == 2
