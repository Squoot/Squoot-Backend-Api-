"""A calendar create lands at the time the caller said, on their clock, and never twice.

Three defects reported from the iOS client ("add the school concert, 5 to 8 pm" saved at 4 am, as
all day, or a second time beside the first), each pinned here through the real tool, the real
``HttpBackend`` and ``httpx.MockTransport`` — so the zone, the parsed times and the request body
are all the ones Go would receive:

1. **Zone.** The device's zone (``X-Timezone`` → ``TIMEZONE_CONFIG_KEY``) wins over a stale or
   ``UTC`` profile zone. The iOS app renders the calendar in the device zone, so any other zone
   shifts the item by the difference: 17:00 on a UTC clock is 04:00 in Sydney (AEDT, +11).
2. **Time of day.** ``5pm`` and ``17:00`` both mean 17:00; ``5:00`` (one hour digit, no am/pm) is
   refused rather than read as 05:00; an end twelve-plus hours before the start is a misread, not
   an overnight event; a day with no time is asked about rather than saved all day.
3. **Duplicates and clashes.** The day is read first. A similar title that day, or a timed event
   overlapping the new one, answers ``possible_duplicate`` / ``clash`` and writes nothing until
   the caller has answered (``add_anyway``).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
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
    CALENDAR_ITEMS_PATH,
    CALENDARS_PATH,
    DATA_CONSENTS_PATH,
    HttpBackend,
    HttpxTransport,
)
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

WRITE = "add_calendar_item"
CALLER = Principal(user_id="u1", access_token="tok-u1")
SYDNEY = "Australia/Sydney"
# Saturday 14 November 2026, 09:00 in Sydney (AEDT, +11).
NOW = datetime(2026, 11, 14, 9, 0, tzinfo=ZoneInfo(SYDNEY)).astimezone(UTC)
FRIDAY = "2026-11-20"
PERSONAL = "cal-personal-1"
SCHOOL = "cal-school-1"
THREAD = "u1:calwrite-accuracy"

CONCERT: dict[str, Any] = {
    "kind": "event",
    "title": "School concert",
    "day": FRIDAY,
    "start": "17:00",
    "end": "20:00",
}


def _local(day: str, hhmm: str, zone: str = SYDNEY) -> datetime:
    return datetime.fromisoformat(f"{day}T{hhmm}:00").replace(tzinfo=ZoneInfo(zone))


def _row(title: str, start: datetime, end: datetime, **extra: Any) -> dict[str, Any]:
    """One timed row of ``GET /v1/me/calendar-items``, as Go answers it."""
    return {
        "item_id": f"item-{title.replace(' ', '-').lower()}",
        "calendar_id": SCHOOL,
        "kind": "event",
        "title": title,
        "start_at": start.astimezone(UTC).isoformat().replace("+00:00", "Z"),
        "end_at": end.astimezone(UTC).isoformat().replace("+00:00", "Z"),
        "time_zone": SYDNEY,
        "status": "confirmed",
        **extra,
    }


class FakeSquoot:
    """squoot_be for one caller: two writable calendars and a day of existing items."""

    def __init__(
        self,
        *,
        profile_zone: str | None = None,
        existing: list[dict[str, Any]] | None = None,
        window_status: int = 200,
    ) -> None:
        self.profile_zone = profile_zone
        self.existing = existing or []
        self.window_status = window_status
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if request.method == "POST" and path.startswith(CALENDARS_PATH + "/"):
            body = json.loads(request.content)
            return httpx.Response(201, json={**body, "id": "item-new", "calendar_id": PERSONAL})
        if path == DATA_CONSENTS_PATH:
            return httpx.Response(200, json={"items": [{"kind": "calendar", "granted": True}]})
        if path == CALENDARS_PATH:
            return httpx.Response(
                200,
                json={
                    "items": [
                        {"id": PERSONAL, "name": "Personal", "is_default": True},
                        {"id": SCHOOL, "name": "School"},
                    ],
                    "default_calendar_id": PERSONAL,
                },
            )
        if path == CALENDAR_ITEMS_PATH:
            if self.window_status != 200:
                return httpx.Response(self.window_status, json={"error": "down"})
            return httpx.Response(200, json={"items": self.existing, "pgs": 1})
        if path == "/v1/auth/me":
            profile: dict[str, Any] = {"first_name": "Ann"}
            if self.profile_zone:
                profile["timezone"] = self.profile_zone
            return httpx.Response(200, json=profile)
        return httpx.Response(404, json={"error": "not found"})

    def backend(self) -> HttpBackend:
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
        return HttpBackend(
            base_url="http://be.test",
            transport=HttpxTransport(session_factory=lambda: client),
            now=lambda: NOW,
        )

    def writes(self) -> list[dict[str, Any]]:
        return [
            json.loads(r.content)
            for r in self.requests
            if r.method == "POST" and r.url.path.startswith(CALENDARS_PATH + "/")
        ]

    def window_reads(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path == CALENDAR_ITEMS_PATH]


def _config(device_zone: str | None = SYDNEY) -> RunnableConfig:
    configurable: dict[str, Any] = {"thread_id": THREAD, PRINCIPAL_CONFIG_KEY: CALLER}
    if device_zone is not None:
        configurable[TIMEZONE_CONFIG_KEY] = device_zone
    return {"configurable": configurable}


async def _invoke(fake: FakeSquoot, args: dict[str, Any], config: RunnableConfig) -> str:
    tools = {t.name: t for t in build_tools(fake.backend(), handle_store=InMemoryHandleStore())}
    call = {"name": WRITE, "args": args, "id": "c1", "type": "tool_call"}
    message = await tools[WRITE].ainvoke(call, config)
    return str(message.content)


def _sent_at(body: dict[str, Any], field: str) -> datetime:
    """A timed body field as an aware datetime in the zone sent beside it."""
    return datetime.fromisoformat(body[field]).replace(tzinfo=ZoneInfo(body["time_zone"]))


@pytest.fixture(autouse=True)
def _pinned(pin_capability_clock: Callable[[datetime], None]) -> None:
    pin_capability_clock(NOW)


# --- 1. Zone ------------------------------------------------------------------------------------


async def test_the_device_zone_beats_a_utc_profile_zone_so_5pm_is_5pm_where_they_are() -> None:
    """The reported incident: profile ``UTC``, phone in Sydney. 17:00 must be sent as 17:00
    Sydney — on the UTC clock it would be 04:00 the next morning in the app."""
    fake = FakeSquoot(profile_zone="UTC")

    await _invoke(fake, CONCERT, _config(device_zone=SYDNEY))

    (body,) = fake.writes()
    assert body["time_zone"] == SYDNEY
    assert _sent_at(body, "start") == _local(FRIDAY, "17:00")
    assert _sent_at(body, "end") == _local(FRIDAY, "20:00")


async def test_with_no_device_zone_the_profile_zone_is_used() -> None:
    fake = FakeSquoot(profile_zone=SYDNEY)

    await _invoke(fake, CONCERT, _config(device_zone=None))

    (body,) = fake.writes()
    assert body["time_zone"] == SYDNEY


# --- 2. Time of day -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("start", "end"),
    [("17:00", "20:00"), ("5pm", "8pm"), ("5 PM", "8:00 p.m.")],
    ids=["24-hour", "12-hour", "12-hour-spaced"],
)
async def test_5_to_8_pm_is_sent_as_17_to_20_however_it_is_written(start: str, end: str) -> None:
    fake = FakeSquoot()

    await _invoke(fake, {**CONCERT, "start": start, "end": end}, _config())

    (body,) = fake.writes()
    assert body["start"] == f"{FRIDAY}T17:00:00"
    assert body["end"] == f"{FRIDAY}T20:00:00"


async def test_a_bare_5_00_is_refused_rather_than_read_as_five_in_the_morning() -> None:
    fake = FakeSquoot()

    result = await _invoke(fake, {**CONCERT, "start": "5:00", "end": "8:00"}, _config())

    assert fake.writes() == []
    assert "ambiguous" in result and "17:00" in result


async def test_an_end_half_a_day_before_the_start_is_a_misread_not_an_overnight_event() -> None:
    """17:00 to 08:00 is "5 to 8" with the pm dropped from the end — not a 15-hour event."""
    fake = FakeSquoot()

    result = await _invoke(fake, {**CONCERT, "start": "17:00", "end": "08:00"}, _config())

    assert fake.writes() == []
    assert "Not saved" in result and "before it starts" in result


async def test_a_real_overnight_event_still_ends_the_next_morning() -> None:
    fake = FakeSquoot()

    await _invoke(fake, {**CONCERT, "title": "Party", "start": "22:00", "end": "02:00"}, _config())

    (body,) = fake.writes()
    assert body["end"] == "2026-11-21T02:00:00"


async def test_a_day_with_no_time_is_asked_about_not_saved_all_day() -> None:
    fake = FakeSquoot()

    result = await _invoke(
        fake, {"kind": "event", "title": "School concert", "day": FRIDAY}, _config()
    )

    assert fake.writes() == []
    assert "all day" in result


# --- 3. Duplicates and clashes ------------------------------------------------------------------


async def test_a_similar_title_that_day_is_a_possible_duplicate_and_nothing_is_written() -> None:
    fake = FakeSquoot(existing=[_row("Concert", _local(FRIDAY, "17:00"), _local(FRIDAY, "19:00"))])

    result = json.loads(await _invoke(fake, CONCERT, _config()))

    assert fake.writes() == []
    assert result["outcome"] == "possible_duplicate"
    assert result["saved"] is False
    (there,) = result["already_there"]
    assert there["title"] == "Concert" and there["calendar"] == "School"
    # INV-002: nothing that identifies the existing item reaches the model.
    assert "item-concert" not in json.dumps(result)
    assert "add_anyway" in result["say"]


async def test_add_anyway_after_the_caller_says_it_is_a_new_one_writes_it() -> None:
    fake = FakeSquoot(existing=[_row("Concert", _local(FRIDAY, "17:00"), _local(FRIDAY, "19:00"))])

    result = json.loads(await _invoke(fake, {**CONCERT, "add_anyway": True}, _config()))

    assert len(fake.writes()) == 1
    assert result["title"] == "School concert"
    assert fake.window_reads() == [], "add_anyway skips the check entirely"


async def test_an_overlapping_event_is_a_clash_and_nothing_is_written() -> None:
    fake = FakeSquoot(
        existing=[_row("Swim lesson", _local(FRIDAY, "18:00"), _local(FRIDAY, "19:00"))]
    )

    result = json.loads(await _invoke(fake, CONCERT, _config()))

    assert fake.writes() == []
    assert result["outcome"] == "clash"
    assert [c["title"] for c in result["clashes_with"]] == ["Swim lesson"]


@pytest.mark.parametrize(
    "existing",
    [
        _row("Swim lesson", _local(FRIDAY, "15:00"), _local(FRIDAY, "17:00")),  # ends as it starts
        _row("Swim lesson", _local(FRIDAY, "18:00"), _local(FRIDAY, "19:00"), status="cancelled"),
        _row("Concert", _local("2026-11-21", "17:00"), _local("2026-11-21", "19:00")),  # next day
    ],
    ids=["back-to-back", "cancelled", "other-day"],
)
async def test_what_is_not_a_duplicate_or_a_clash_does_not_stop_the_write(
    existing: dict[str, Any],
) -> None:
    fake = FakeSquoot(existing=[existing])

    result = json.loads(await _invoke(fake, CONCERT, _config()))

    assert len(fake.writes()) == 1
    assert "outcome" not in result
    assert "checked_for_duplicates" not in result


async def test_a_reminder_never_clashes_but_can_still_be_a_duplicate() -> None:
    meeting = _row("Parent meeting", _local(FRIDAY, "08:30"), _local(FRIDAY, "09:30"))
    fake = FakeSquoot(existing=[meeting])

    reminder = {"kind": "reminder", "title": "Pack lunch", "day": FRIDAY, "due": "09:00"}
    saved = json.loads(await _invoke(fake, reminder, _config()))
    assert "outcome" not in saved

    again = {"kind": "reminder", "title": "Parent meeting", "day": FRIDAY, "due": "08:00"}
    asked = json.loads(await _invoke(fake, again, _config()))
    assert asked["outcome"] == "possible_duplicate"


async def test_an_unreadable_day_does_not_block_the_write_and_says_it_was_not_checked() -> None:
    fake = FakeSquoot(window_status=500)

    result = json.loads(await _invoke(fake, CONCERT, _config()))

    assert len(fake.writes()) == 1
    assert result["checked_for_duplicates"] is False


async def test_through_the_graph_a_duplicate_is_answered_in_the_same_turn_with_no_write() -> None:
    """The real assembly: the check runs inside the tool, no interrupt is raised, and the model's
    next call sees the duplicate answer."""
    fake = FakeSquoot(
        existing=[_row("School Concert", _local(FRIDAY, "17:00"), _local(FRIDAY, "20:00"))]
    )
    backend = fake.backend()
    call = {"name": WRITE, "args": CONCERT, "id": "w1", "type": "tool_call"}
    responses = [AIMessage(content="", tool_calls=[call]), AIMessage(content="Same one?")]

    class Model:
        async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
            return responses.pop(0)

    graph = build_graph(
        backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: Model()
    )
    result = await graph.ainvoke({"messages": [], "pending_confirmation": None}, config=_config())

    (message,) = [
        m for m in result["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "w1"
    ]
    assert json.loads(str(message.content))["outcome"] == "possible_duplicate"
    assert fake.writes() == []
    assert result.get("pending_confirmation") is None
