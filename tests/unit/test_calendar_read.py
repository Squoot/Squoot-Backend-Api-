"""The concierge reads the caller's calendar, and only behind their calendar consent.

Spec: the monorepo's ``_spec/features/squoot-calendar/`` (Orkateq/squoot#1704) — FR-039 (the
concierge can read the caller's items for a window), FR-040 and INV-009 (never while the caller's
calendar consent is not granted). Test cases TC-057, TC-058 and TC-067 are proved here, by name.

Every request goes through the real ``HttpxTransport`` into ``httpx.MockTransport``, so the URL,
the query, the caller's bearer and the order of requests are all real. The response shapes are
Go's ``openapi.yaml`` as the calendar contract landed it (Orkateq/squoot#1691: ``listCalendarWindow``
answering ``CalendarOccurrence`` and ``CalendarBookingItem`` rows, ``CalendarList``) and its shipped
``GET /me/data-consents`` (``DataConsent``: ``kind`` by name, ``granted``).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage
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
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

CALLER = Principal(user_id="u1", access_token="tok-u1")
# Monday 2 November 2026, mid-morning in London (GMT since 25 October).
NOW = datetime(2026, 11, 2, 10, 0, tzinfo=UTC)
TOMORROW = "2026-11-03"
PERSONAL = "cal-personal-1"
BOOKINGS = "cal-bookings-1"

DINNER = {
    "item_id": "item-dinner-1",
    "recurrence_id": None,
    "calendar_id": PERSONAL,
    "uid": "uid-dinner-1",
    "kind": "event",
    "title": "Dinner with Sam",
    "location": {"name": "Dishoom", "latitude": 51.512, "longitude": -0.127},
    "all_day": False,
    "start": "2026-11-03T19:00:00",
    "end": "2026-11-03T21:00:00",
    "time_zone": "Europe/London",
    "status": "confirmed",
    "free_busy_status": "busy",
    "privacy": "public",
    "start_at": "2026-11-03T19:00:00Z",
    "end_at": "2026-11-03T21:00:00Z",
}
BOOKING_ITEM = {
    "item_id": "booking:appt-haircut-1",
    "kind": "booking",
    "read_only": True,
    "appointment_id": "appt-haircut-1",
    "role": "own",
    "calendar_id": BOOKINGS,
    "title": "Haircut · Studio 9",
    "start_at": "2026-11-03T10:00:00Z",
    "end_at": "2026-11-03T10:45:00Z",
    "status": "confirmed",
    "free_busy_status": "busy",
}
APPOINTMENT = {
    "id": "appt-haircut-1",
    "booking_ref": "SQ-HAIR1",
    "status": 2,
    "start_at": "2026-11-03T10:00:00Z",
    "end_at": "2026-11-03T10:45:00Z",
    "business": {"id": "biz-studio-9", "name": "Studio 9"},
    "services": [{"service_id": "s1", "name": "Haircut", "staff": {"id": "st1", "name": "Ola"}}],
    "location_id": "loc-studio-9",
    "timezone": "Europe/London",
}


def _consents(calendar: bool | None) -> dict[str, Any]:
    """Go's ``GET /me/data-consents``: every kind, in a fixed order; ``None`` leaves calendar out."""
    rows: list[dict[str, Any]] = []
    if calendar is not None:
        rows.append({"kind": "calendar", "granted": calendar, "changed_at": "2026-10-30T09:00:00Z"})
    rows += [{"kind": "bookings", "granted": True}, {"kind": "address", "granted": False}]
    return {"items": rows}


class FakeSquoot:
    """squoot_be for one caller: their consents, calendars, window, bookings and profile."""

    def __init__(
        self,
        *,
        calendar_consent: bool | None = True,
        consent_status: int = 200,
        window: list[dict[str, Any]] | None = None,
        window_status: int = 200,
        calendars_status: int = 200,
    ) -> None:
        self.calendar_consent = calendar_consent
        self.consent_status = consent_status
        self.window = [DINNER, BOOKING_ITEM] if window is None else window
        self.window_status = window_status
        self.calendars_status = calendars_status
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == DATA_CONSENTS_PATH:
            if self.consent_status != 200:
                return httpx.Response(self.consent_status, json={"error": "boom"})
            return httpx.Response(200, json=_consents(self.calendar_consent))
        if path == CALENDAR_ITEMS_PATH:
            if self.window_status != 200:
                return httpx.Response(self.window_status, json={"error": "not found"})
            return httpx.Response(200, json={"items": self.window})
        if path == CALENDARS_PATH:
            if self.calendars_status != 200:
                return httpx.Response(self.calendars_status, json={"error": "boom"})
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
        if path == "/v1/me/appointments":
            return httpx.Response(200, json={"items": [APPOINTMENT], "pgs": 1, "cnt": 1})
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

    def paths(self) -> list[str]:
        return [r.url.path for r in self.requests]

    def calendar_requests(self) -> list[httpx.Request]:
        """Every request that read the calendar itself — the thing INV-009 forbids without consent."""
        return [r for r in self.requests if r.url.path.startswith("/v1/me/calendar")]


class ReadingModel:
    """A scripted model that keeps what it was given on each call, so a test can assert what the
    reply was written from."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.seen: list[list[Any]] = []

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.seen.append(list(messages))
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else?")


def _whats_on_tomorrow(model_reply: str) -> list[AIMessage]:
    """What a model does with "what's on tomorrow?": both reads in one turn, then the answer."""
    return [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "my_calendar",
                    "args": {"date_from": TOMORROW},
                    "id": "call_cal",
                    "type": "tool_call",
                },
                {"name": "my_bookings", "args": {}, "id": "call_book", "type": "tool_call"},
            ],
        ),
        AIMessage(content=model_reply),
    ]


async def _ask(fake: FakeSquoot, reply: str) -> tuple[dict[str, Any], ReadingModel]:
    model = ReadingModel(_whats_on_tomorrow(reply))
    graph = build_graph(
        fake.backend(), checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    config = {"configurable": {PRINCIPAL_CONFIG_KEY: CALLER, "thread_id": "u1:cal"}}
    result = await graph.ainvoke({"messages": [], "pending_confirmation": None}, config=config)
    return result, model


def _tool_text(result: dict[str, Any], call_id: str) -> str:
    (message,) = [
        m for m in result["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == call_id
    ]
    return str(message.content)


def _what_the_reply_was_written_from(model: ReadingModel) -> str:
    """Everything the model had in front of it when it wrote the reply (its last call)."""
    return " ".join(str(getattr(m, "content", m)) for m in model.seen[-1])


@pytest.fixture(autouse=True)
def _pinned(pin_capability_clock: Callable[[datetime], None]) -> None:
    pin_capability_clock(NOW)


# --- TC-057 (FR-039, AC-039.1) ------------------------------------------------------------------


async def test_tc057_with_consent_the_reply_is_written_from_the_dinner_and_the_bookings() -> None:
    fake = FakeSquoot(calendar_consent=True)

    result, model = await _ask(fake, "Tomorrow you have a haircut at ten and dinner with Sam.")

    calendar = json.loads(_tool_text(result, "call_cal"))
    assert calendar["items"] == [
        {
            "title": "Dinner with Sam",
            "kind": "event",
            "calendar": "Personal",
            "when": "Tuesday the third of November, from seven in the evening until nine in the "
            "evening",
            "where": "Dishoom",
        }
    ]
    assert calendar["timezone"] == "Europe/London"
    written_from = _what_the_reply_was_written_from(model)
    assert "Dinner with Sam" in written_from
    assert "Haircut" in written_from and "Studio 9" in written_from
    assert "dinner with sam" in result["messages"][-1].content.lower()


async def test_tc057_the_window_is_the_callers_own_day_asked_with_their_own_token() -> None:
    fake = FakeSquoot(calendar_consent=True)

    await _ask(fake, "ok")

    (window,) = [r for r in fake.requests if r.url.path == CALENDAR_ITEMS_PATH]
    assert dict(window.url.params) == {
        "from": "2026-11-03T00:00:00Z",
        "to": "2026-11-04T00:00:00Z",
        "time_zone": "Europe/London",
    }
    for request in fake.calendar_requests():
        assert request.headers["Authorization"] == "Bearer tok-u1"
    # The consent is read first, and the calendar only after it.
    first_consent = fake.paths().index(DATA_CONSENTS_PATH)
    assert all(fake.requests.index(r) > first_consent for r in fake.calendar_requests())


async def test_booking_items_are_counted_not_listed_so_my_bookings_stays_their_one_source() -> None:
    fake = FakeSquoot(calendar_consent=True)

    result, _ = await _ask(fake, "ok")

    text = _tool_text(result, "call_cal")
    calendar = json.loads(text)
    assert [item["title"] for item in calendar["items"]] == ["Dinner with Sam"]
    assert "Haircut" not in text and "Studio 9" not in text
    assert "1 of the caller's bookings" in calendar["bookings"]
    assert "my_bookings" in calendar["bookings"]


async def test_no_identifier_of_the_calendar_reaches_the_model() -> None:
    fake = FakeSquoot(calendar_consent=True)

    result, _ = await _ask(fake, "ok")

    text = _tool_text(result, "call_cal")
    for identifier in (PERSONAL, BOOKINGS, "item-dinner-1", "uid-dinner-1", "appt-haircut-1"):
        assert identifier not in text


# --- TC-058 (FR-040, AC-040.1) ------------------------------------------------------------------


async def test_tc058_with_consent_withdrawn_the_tool_says_not_permitted_and_lists_nothing() -> None:
    fake = FakeSquoot(calendar_consent=False)

    result, model = await _ask(fake, "Tomorrow you have a haircut at ten.")

    text = _tool_text(result, "call_cal")
    assert "not permitted" in text.lower()
    assert "Dinner" not in text
    assert "Dinner" not in _what_the_reply_was_written_from(model)
    assert "Dinner" not in result["messages"][-1].content


# --- TC-067 (INV-009) ---------------------------------------------------------------------------


@pytest.mark.parametrize("consent", [False, None], ids=["withdrawn", "never-given"])
async def test_tc067_with_consent_off_no_calendar_request_is_made_in_the_session(
    consent: bool | None,
) -> None:
    fake = FakeSquoot(calendar_consent=consent)

    result, _ = await _ask(fake, "ok")

    assert "not permitted" in _tool_text(result, "call_cal").lower()
    assert DATA_CONSENTS_PATH in fake.paths()
    assert fake.calendar_requests() == []


async def test_tc067_a_consent_that_cannot_be_read_reads_no_calendar_and_is_not_not_permitted() -> (
    None
):
    fake = FakeSquoot(consent_status=500)

    result, _ = await _ask(fake, "ok")

    text = _tool_text(result, "call_cal")
    assert fake.calendar_requests() == []
    assert "could not be read" in text
    assert "not permitted" not in text.lower(), "a failed read is not the caller's refusal"


async def test_the_consent_is_read_before_every_use_so_a_withdrawal_holds_at_once() -> None:
    fake = FakeSquoot(calendar_consent=True)
    tools = {t.name: t for t in build_tools(fake.backend(), handle_store=InMemoryHandleStore())}
    config = {"configurable": {PRINCIPAL_CONFIG_KEY: CALLER, "thread_id": "u1:cal"}}
    call = {"name": "my_calendar", "args": {"date_from": TOMORROW}, "id": "c", "type": "tool_call"}

    first = (await tools["my_calendar"].ainvoke(call, config)).content
    fake.calendar_consent = False
    second = (await tools["my_calendar"].ainvoke(call, config)).content

    assert "Dinner with Sam" in first
    assert "not permitted" in second.lower()
    assert fake.paths().count(DATA_CONSENTS_PATH) == 2
    assert len([r for r in fake.requests if r.url.path == CALENDAR_ITEMS_PATH]) == 1


# --- the window, refused before anything is read ------------------------------------------------


async def _call(fake: FakeSquoot, principal: Principal = CALLER, **args: Any) -> str:
    tools = {t.name: t for t in build_tools(fake.backend(), handle_store=InMemoryHandleStore())}
    config = {"configurable": {PRINCIPAL_CONFIG_KEY: principal, "thread_id": "u1:cal"}}
    message = await tools["my_calendar"].ainvoke(
        {"name": "my_calendar", "args": args, "id": "c", "type": "tool_call"}, config
    )
    return str(message.content)


@pytest.mark.parametrize(
    ("args", "says"),
    [
        ({"date_from": "2026-11-01", "date_to": "2027-01-02"}, "at most 62 days"),
        ({"date_from": "2026-11-05", "date_to": "2026-11-03"}, "on or before"),
        ({"date_from": "tomorrow"}, "YYYY-MM-DD"),
    ],
)
async def test_a_bad_window_is_refused_before_anything_is_read(
    args: dict[str, Any], says: str
) -> None:
    fake = FakeSquoot(calendar_consent=True)

    text = await _call(fake, **args)

    assert says in text
    assert fake.requests == []


async def test_sixty_two_days_is_one_window_ending_at_the_last_days_midnight() -> None:
    fake = FakeSquoot(calendar_consent=True, window=[])

    await _call(fake, date_from="2026-11-01", date_to="2027-01-01")

    (window,) = [r for r in fake.requests if r.url.path == CALENDAR_ITEMS_PATH]
    assert window.url.params["from"] == "2026-11-01T00:00:00Z"
    assert window.url.params["to"] == "2027-01-02T00:00:00Z"


async def test_a_token_without_the_calendar_scope_is_refused_before_the_consent_is_read() -> None:
    fake = FakeSquoot(calendar_consent=True)
    scoped = Principal(user_id="u1", access_token="tok-u1", scopes=frozenset({"bookings:read"}))

    text = await _call(fake, scoped, date_from=TOMORROW)

    assert "calendar:read" in text
    assert fake.requests == []


def test_the_calendar_read_has_its_own_scope() -> None:
    assert TOOL_SCOPES["my_calendar"] == "calendar:read"


# --- what the model is told ---------------------------------------------------------------------


async def test_a_calendar_list_that_fails_still_lists_the_items_without_a_calendar_name() -> None:
    fake = FakeSquoot(calendar_consent=True, calendars_status=500)

    calendar = json.loads(await _call(fake, date_from=TOMORROW))

    assert [item["title"] for item in calendar["items"]] == ["Dinner with Sam"]
    assert "calendar" not in calendar["items"][0]


async def test_a_calendar_the_backend_does_not_serve_is_said_as_none_to_read() -> None:
    fake = FakeSquoot(calendar_consent=True, window_status=404)

    text = await _call(fake, date_from=TOMORROW)

    assert "no Squoot calendar" in text
    assert "not permitted" not in text.lower()


async def test_a_calendar_that_cannot_be_read_is_never_said_as_a_clear_day() -> None:
    fake = FakeSquoot(calendar_consent=True, window_status=500)

    text = await _call(fake, date_from=TOMORROW)

    assert "could not be read" in text
    assert "Do not say" in text


async def test_all_day_items_tasks_reminders_and_states_are_said_the_way_people_say_them() -> None:
    window = [
        {
            "item_id": "i-trip",
            "calendar_id": PERSONAL,
            "kind": "event",
            "title": "Lisbon trip",
            "all_day": True,
            "start": "2026-11-03",
            "end": "2026-11-06",
            "status": "tentative",
            "start_at": "2026-11-03T00:00:00Z",
            "end_at": "2026-11-06T00:00:00Z",
        },
        {
            "item_id": "i-holiday",
            "calendar_id": PERSONAL,
            "kind": "event",
            "title": "Bank holiday",
            "all_day": True,
            "start": "2026-11-03",
            "end": "2026-11-04",
        },
        {
            "item_id": "i-rent",
            "calendar_id": PERSONAL,
            "kind": "reminder",
            "title": "Pay rent",
            "due": "2026-11-03T09:00:00",
            "time_zone": "Europe/London",
            "start_at": "2026-11-03T09:00:00Z",
            "end_at": "2026-11-03T09:00:00Z",
            "progress": "completed",
        },
        {
            "item_id": "i-gym",
            "calendar_id": "cal-unknown",
            "kind": "event",
            "title": "Gym",
            "status": "cancelled",
            "start_at": "2026-11-03T22:30:00Z",
            "end_at": "2026-11-04T00:15:00Z",
        },
    ]
    fake = FakeSquoot(calendar_consent=True, window=window)

    calendar = json.loads(await _call(fake, date_from=TOMORROW))

    assert calendar["items"] == [
        {
            "title": "Lisbon trip",
            "kind": "event",
            "calendar": "Personal",
            "when": "all day from Tuesday the third of November until Thursday the fifth of "
            "November",
            "status": "tentative",
        },
        {
            "title": "Bank holiday",
            "kind": "event",
            "calendar": "Personal",
            "when": "Tuesday the third of November, all day",
        },
        {
            "title": "Pay rent",
            "kind": "reminder",
            "calendar": "Personal",
            "when": "due Tuesday the third of November at nine in the morning",
            "done": True,
        },
        {
            "title": "Gym",
            "kind": "event",
            "when": "from Tuesday the third of November at half past ten in the evening until "
            "Wednesday the fourth of November at quarter past twelve in the morning",
            "status": "cancelled",
        },
    ]
    assert "bookings" not in calendar


async def test_an_unreadable_row_is_left_out_rather_than_failing_the_whole_day() -> None:
    fake = FakeSquoot(calendar_consent=True, window=[{"kind": "event"}, "junk", DINNER])

    calendar = json.loads(await _call(fake, date_from=TOMORROW))

    assert [item["title"] for item in calendar["items"]] == ["Dinner with Sam"]


async def test_a_long_window_lists_at_most_fifty_and_says_how_many_more() -> None:
    start = datetime(2026, 11, 3, 8, 0, tzinfo=UTC)
    window = [
        {
            **DINNER,
            "item_id": f"i-{n}",
            "title": f"Stand-up {n}",
            "start_at": (start + timedelta(days=n)).isoformat(),
            "end_at": (start + timedelta(days=n, minutes=15)).isoformat(),
        }
        for n in range(55)
    ]
    fake = FakeSquoot(calendar_consent=True, window=window)

    calendar = json.loads(await _call(fake, date_from=TOMORROW, date_to="2026-12-31"))

    assert len(calendar["items"]) == 50
    assert "5 more" in calendar["not_listed"]


# --- the stub answers the same way --------------------------------------------------------------


async def _stub_call(backend: StubBackend, **args: Any) -> str:
    tools = {t.name: t for t in build_tools(backend, handle_store=InMemoryHandleStore())}
    config = {"configurable": {PRINCIPAL_CONFIG_KEY: CALLER, "thread_id": "u1:cal"}}
    message = await tools["my_calendar"].ainvoke(
        {"name": "my_calendar", "args": args, "id": "c", "type": "tool_call"}, config
    )
    return str(message.content)


async def test_the_stub_reads_nothing_until_the_calendar_consent_is_given() -> None:
    backend = StubBackend(now=NOW)
    backend.seed_calendar_item(
        title="Dinner with Sam",
        start_at=datetime(2026, 11, 3, 19, 0, tzinfo=UTC),
        end_at=datetime(2026, 11, 3, 21, 0, tzinfo=UTC),
    )

    refused = await _stub_call(backend, date_from=TOMORROW)
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    listed = json.loads(await _stub_call(backend, date_from=TOMORROW))

    assert "not permitted" in refused.lower() and "Dinner" not in refused
    assert backend.calendar_reads == 1
    assert [(i["title"], i["calendar"]) for i in listed["items"]] == [
        ("Dinner with Sam", "Personal")
    ]


def test_the_consent_kinds_match_the_backends_numbering_and_names() -> None:
    assert [(k.value, k.wire_name) for k in DataConsentKind] == [
        (1, "calendar"),
        (2, "bookings"),
        (3, "address"),
    ]
