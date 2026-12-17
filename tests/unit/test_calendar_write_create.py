"""The concierge creates an item in the caller's calendar: unheld, behind fresh consent, reported back.

Spec: ``_spec/features/concierge-calendar-write/`` (Orkateq/squoot_AI#233), task T2 (#235) — the
tracer for the unheld calendar write path. Criteria proved here, by id: FR-001 (create an event,
task or reminder), FR-020 (saved without asking the caller to approve it first), FR-021 (report-back
names kind, title, when and calendar), FR-025 (consent off: refuse every write and point to where
calendar access is turned on), FR-026 (consent read afresh before every write) and INV-001 (no
verified caller: every calendar write fails closed). Test cases TC-001, TC-020, TC-021, TC-025,
TC-026 and TC-034 are named in each test.

The interface these tests define for the implementer:

- tool ``add_calendar_item`` (never ``create_*``: ``test_model_reuse`` bans it; never ``hold_*``:
  a calendar write is not held for ``confirm``), intent-only args: ``kind`` (``"event"`` |
  ``"task"`` | ``"reminder"``), ``title``, ``day`` (``YYYY-MM-DD``), ``start`` / ``end`` / ``due``
  (``HH:MM``, the caller's local time), ``calendar`` (a calendar *name*), ``all_day``, ``notes``,
  ``location``, ``alerts`` (minutes before), ``repeat``. No identity argument: the principal rides
  ``RunnableConfig["configurable"]``.
- ``TOOL_SCOPES["add_calendar_item"] == "calendar:write"``.
- HTTP: ``GET /v1/me/data-consents`` before every write, then ``POST /v1/me/calendars/{id}/items``
  with the caller's own bearer and a JSON body carrying ``kind`` and ``title``.
- The tool result is JSON with ``kind``, ``title``, ``when`` (said the way ``my_calendar`` says it)
  and ``calendar`` (the calendar's name) — the report-back the reply is written from.

Every request goes through the real ``HttpxTransport`` into ``httpx.MockTransport``, as
``test_calendar_read.py`` does, so URL, method, bearer and request order are all real.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.config import TIMEZONE_CONFIG_KEY
from concierge.tools import TOOL_SCOPES, build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.backend_http import (
    CALENDARS_PATH,
    DATA_CONSENTS_PATH,
    HttpBackend,
    HttpxTransport,
)
from concierge.tools.contracts import DataConsentKind
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

WRITE = "add_calendar_item"
CALLER = Principal(user_id="u1", access_token="tok-u1")
# Monday 2 November 2026, mid-morning in London (GMT since 25 October).
NOW = datetime(2026, 11, 2, 10, 0, tzinfo=UTC)
TOMORROW = "2026-11-03"
PERSONAL = "cal-personal-1"
BOOKINGS = "cal-bookings-1"
THREAD = "u1:calwrite"

DINNER_ARGS: dict[str, Any] = {
    "kind": "event",
    "title": "Dinner with Sam",
    "day": TOMORROW,
    "start": "19:00",
    "end": "21:00",
    "calendar": "Personal",
}
TASK_ARGS: dict[str, Any] = {
    "kind": "task",
    "title": "Buy a birthday card",
    "day": TOMORROW,
    "due": "17:00",
    "calendar": "Personal",
}
REMINDER_ARGS: dict[str, Any] = {
    "kind": "reminder",
    "title": "Pay rent",
    "day": TOMORROW,
    "due": "09:00",
    "alerts": [0],
    "calendar": "Personal",
}


def _consents(calendar: bool | None) -> dict[str, Any]:
    """Go's ``GET /me/data-consents``: every kind, in a fixed order; ``None`` leaves calendar out."""
    rows: list[dict[str, Any]] = []
    if calendar is not None:
        rows.append({"kind": "calendar", "granted": calendar, "changed_at": "2026-10-30T09:00:00Z"})
    rows += [{"kind": "bookings", "granted": True}, {"kind": "address", "granted": False}]
    return {"items": rows}


class FakeSquoot:
    """squoot_be for one caller: consents, calendars, profile, and the item-create route."""

    def __init__(self, *, calendar_consent: bool | None = True) -> None:
        self.calendar_consent = calendar_consent
        self.requests: list[httpx.Request] = []
        self._created = 0

    @staticmethod
    def is_write(request: httpx.Request) -> bool:
        """``POST /v1/me/calendars/{id}/items`` — the create route (Go calendar handler)."""
        path = request.url.path
        return (
            request.method == "POST"
            and path.startswith(CALENDARS_PATH + "/")
            and path.endswith("/items")
        )

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if self.is_write(request):
            self._created += 1
            calendar_id = path[len(CALENDARS_PATH) + 1 : -len("/items")]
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
            return httpx.Response(200, json=_consents(self.calendar_consent))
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

    def writes(self) -> list[httpx.Request]:
        return [r for r in self.requests if self.is_write(r)]

    def write_bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.writes()]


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


def _config(principal: Any = CALLER, *, with_principal: bool = True) -> RunnableConfig:
    # Arbiter 2026-11-06: FR-050 forbids a UTC fallback, so the caller's zone is known here.
    configurable: dict[str, Any] = {"thread_id": THREAD, TIMEZONE_CONFIG_KEY: "Europe/London"}
    if with_principal:
        configurable[PRINCIPAL_CONFIG_KEY] = principal
    return {"configurable": configurable}


def _tools(backend: Any) -> dict[str, Any]:
    tools = {t.name: t for t in build_tools(backend, handle_store=InMemoryHandleStore())}
    assert WRITE in tools, f"the catalog has no {WRITE} tool yet"
    return tools


async def _run_graph(
    backend: Any, calls: list[dict[str, Any]], *, config: RunnableConfig | None = None
) -> tuple[dict[str, Any], ReadingModel, Any, RunnableConfig]:
    """One turn: the model asks for ``calls`` in one batch, then replies."""
    _tools(backend)  # the write tool is in the catalog, so a red run names what is missing
    model = ReadingModel(
        [AIMessage(content="", tool_calls=calls), AIMessage(content="Done, it's in.")]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    run_config = _config() if config is None else config
    result = await graph.ainvoke({"messages": [], "pending_confirmation": None}, config=run_config)
    return result, model, graph, run_config


def _tool_text(result: dict[str, Any], call_id: str) -> str:
    (message,) = [
        m for m in result["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == call_id
    ]
    return str(message.content)


async def _invoke(backend: Any, args: dict[str, Any], config: RunnableConfig) -> str:
    message = await _tools(backend)[WRITE].ainvoke(_call(args, "c"), config)
    return str(message.content)


def _report(text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
    except ValueError:
        pytest.fail(f"the write result is not a JSON report-back: {text!r}")
    assert isinstance(parsed, dict), text
    return parsed


@pytest.fixture(autouse=True)
def _pinned(pin_capability_clock: Callable[[datetime], None]) -> None:
    pin_capability_clock(NOW)


# --- TC-001 (FR-001) ----------------------------------------------------------------------------


async def test_tc001_fr001_an_event_a_task_and_a_reminder_are_each_sent_with_their_kind() -> None:
    """FR-001: each of the three kinds the caller can ask for reaches the backend as that kind."""
    fake = FakeSquoot(calendar_consent=True)

    for args in (DINNER_ARGS, TASK_ARGS, REMINDER_ARGS):
        await _invoke(fake.backend(), args, _config())

    bodies = fake.write_bodies()
    assert [b.get("kind") for b in bodies] == ["event", "task", "reminder"]
    assert [b.get("title") for b in bodies] == [
        "Dinner with Sam",
        "Buy a birthday card",
        "Pay rent",
    ]


async def test_tc001_fr001_the_create_lands_in_the_named_calendar_with_the_callers_token() -> None:
    """FR-001: the item is created in the calendar the caller named, as the caller."""
    fake = FakeSquoot(calendar_consent=True)

    await _invoke(fake.backend(), DINNER_ARGS, _config())

    (write,) = fake.writes()
    assert write.url.path == f"{CALENDARS_PATH}/{PERSONAL}/items"
    assert write.headers["Authorization"] == "Bearer tok-u1"


async def test_tc001_fr001_the_stub_backend_creates_an_item_the_calendar_read_then_lists() -> None:
    """FR-001: the stub seam answers the create too — what it saved is what ``my_calendar`` reads."""
    backend = StubBackend(now=NOW)
    backend.set_data_consent(DataConsentKind.CALENDAR, True)

    await _invoke(backend, DINNER_ARGS, _config())
    message = await _tools(backend)["my_calendar"].ainvoke(
        {"name": "my_calendar", "args": {"date_from": TOMORROW}, "id": "r", "type": "tool_call"},
        _config(),
    )

    listed = json.loads(str(message.content))
    assert [(i["title"], i["kind"]) for i in listed["items"]] == [("Dinner with Sam", "event")]


def test_tc001_fr001_the_create_tool_is_named_for_intent_and_needs_calendar_write() -> None:
    """FR-001: the tool exists, is neither a ``create_*`` nor a ``hold_*`` name, and its scope is
    ``calendar:write``."""
    tools = _tools(StubBackend(now=NOW))
    assert not WRITE.startswith(("create_", "hold_", "confirm_"))
    assert TOOL_SCOPES.get(WRITE) == "calendar:write"
    schema = tools[WRITE].args
    for arg in ("kind", "title", "day", "start", "end", "due", "calendar"):
        assert arg in schema, f"{WRITE} has no {arg!r} argument"
    for identity in ("user_id", "access_token", "principal", "calendar_id"):
        assert identity not in schema, f"{identity!r} must never be a model argument"


# --- TC-020 (FR-020) ----------------------------------------------------------------------------


async def test_tc020_fr020_a_create_runs_in_the_same_turn_with_no_interrupt() -> None:
    """FR-020: no approval is asked — the graph raises no interrupt, holds nothing for ``confirm``,
    and the one write is sent within the turn that asked for it."""
    fake = FakeSquoot(calendar_consent=True)

    result, model, graph, config = await _run_graph(fake.backend(), [_call(DINNER_ARGS, "w1")])

    assert len(fake.writes()) == 1
    assert "__interrupt__" not in result
    assert result.get("pending_confirmation") is None
    state = await graph.aget_state(config)
    assert state.next == ()
    assert not state.interrupts
    # Exactly two model calls: the tool call, then the reply — no confirm loop re-ran a node.
    assert len(model.seen) == 2


# --- TC-021 (FR-021) ----------------------------------------------------------------------------


async def test_tc021_fr021_the_saved_write_reports_kind_title_when_and_calendar() -> None:
    """FR-021: the result the reply is written from names the kind, title, when and calendar."""
    fake = FakeSquoot(calendar_consent=True)

    result, model, _, _ = await _run_graph(fake.backend(), [_call(DINNER_ARGS, "w1")])

    report = _report(_tool_text(result, "w1"))
    assert report.get("kind") == "event"
    assert report.get("title") == "Dinner with Sam"
    assert report.get("calendar") == "Personal"
    when = str(report.get("when", ""))
    assert "third of November" in when and "seven in the evening" in when, when
    written_from = " ".join(str(getattr(m, "content", m)) for m in model.seen[-1])
    for field in ("Dinner with Sam", "Personal", "third of November"):
        assert field in written_from


async def test_tc021_fr021_a_reminder_reports_when_it_is_due() -> None:
    """FR-021: a task or reminder has no span, so its report-back says when it is due."""
    fake = FakeSquoot(calendar_consent=True)

    report = _report(await _invoke(fake.backend(), REMINDER_ARGS, _config()))

    assert report.get("kind") == "reminder"
    assert report.get("title") == "Pay rent"
    assert report.get("calendar") == "Personal"
    when = str(report.get("when", ""))
    assert "third of November" in when and "nine in the morning" in when, when


# --- TC-025 (FR-025) ----------------------------------------------------------------------------


@pytest.mark.parametrize("consent", [False, None], ids=["withdrawn", "never-given"])
async def test_tc025_fr025_with_consent_off_no_write_is_sent_and_settings_is_named(
    consent: bool | None,
) -> None:
    """FR-025: no write request at all, and the caller is told where to turn calendar access on."""
    fake = FakeSquoot(calendar_consent=consent)

    result, _, _, _ = await _run_graph(fake.backend(), [_call(DINNER_ARGS, "w1")])

    text = _tool_text(result, "w1")
    assert DATA_CONSENTS_PATH in fake.paths(), "the refusal must come from the consent read"
    assert fake.writes() == []
    assert "settings" in text.lower(), text
    assert "calendar" in text.lower(), text


@pytest.mark.parametrize("args", [DINNER_ARGS, TASK_ARGS, REMINDER_ARGS], ids=lambda a: a["kind"])
async def test_tc025_fr025_every_kind_of_create_is_refused_without_consent(
    args: dict[str, Any],
) -> None:
    """FR-025: the refusal covers every calendar write, not just events."""
    fake = FakeSquoot(calendar_consent=False)

    text = await _invoke(fake.backend(), args, _config())

    assert fake.writes() == []
    assert "settings" in text.lower(), text


async def test_tc025_fr025_the_stub_saves_nothing_until_calendar_consent_is_given() -> None:
    """FR-025: the stub seam refuses the same way — a refused create leaves nothing to read."""
    backend = StubBackend(now=NOW)

    refused = await _invoke(backend, DINNER_ARGS, _config())
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    message = await _tools(backend)["my_calendar"].ainvoke(
        {"name": "my_calendar", "args": {"date_from": TOMORROW}, "id": "r", "type": "tool_call"},
        _config(),
    )

    assert "settings" in refused.lower(), refused
    assert json.loads(str(message.content))["items"] == []


# --- TC-026 (FR-026) ----------------------------------------------------------------------------


async def test_tc026_fr026_consent_is_read_before_each_write_so_a_revocation_holds_at_once() -> (
    None
):
    """FR-026, EC-006: two writes with consent revoked between them — two consent reads, one write,
    and each consent read comes before the write it guards."""
    fake = FakeSquoot(calendar_consent=True)
    backend = fake.backend()

    first = await _invoke(backend, DINNER_ARGS, _config())
    fake.calendar_consent = False
    second = await _invoke(backend, TASK_ARGS, _config())

    assert fake.paths().count(DATA_CONSENTS_PATH) == 2
    assert len(fake.writes()) == 1
    assert fake.paths().index(DATA_CONSENTS_PATH) < fake.requests.index(fake.writes()[0])
    assert _report(first).get("title") == "Dinner with Sam"
    assert "settings" in second.lower(), second


async def test_tc026_fr026_a_consent_granted_after_a_refusal_is_honoured_on_the_next_write() -> (
    None
):
    """FR-026: nothing is cached either way — a grant made after a refusal lets the next write in."""
    fake = FakeSquoot(calendar_consent=False)
    backend = fake.backend()

    await _invoke(backend, DINNER_ARGS, _config())
    fake.calendar_consent = True
    await _invoke(backend, DINNER_ARGS, _config())

    assert fake.paths().count(DATA_CONSENTS_PATH) == 2
    assert len(fake.writes()) == 1


# --- TC-034 (INV-001) ---------------------------------------------------------------------------


@pytest.mark.parametrize("missing", ["absent", "none"])
async def test_tc034_inv001_with_no_principal_the_write_fails_closed_and_sends_nothing(
    missing: str,
) -> None:
    """INV-001: no verified caller in config — the calendar write refuses and makes zero requests.

    Raising is as closed as refusing in words, so either is accepted here; what is not accepted is
    any request reaching the backend, or a result that reads as a saved item."""
    fake = FakeSquoot(calendar_consent=True)
    tools = _tools(fake.backend())
    config = _config(with_principal=False) if missing == "absent" else _config(None)

    text = ""
    try:
        message = await tools[WRITE].ainvoke(_call(DINNER_ARGS, "c"), config)
        text = str(message.content)
    except Exception:  # a raise is a closed failure too
        text = ""

    assert fake.requests == []
    assert "Dinner with Sam" not in text, "a refusal is not a report-back"


async def test_tc034_inv001_through_the_graph_no_principal_means_no_request_at_all() -> None:
    """INV-001 through the real assembly: the gate runs the write inline, and it still fails closed,
    answering the tool call rather than leaving it open."""
    fake = FakeSquoot(calendar_consent=True)

    result, _, _, _ = await _run_graph(
        fake.backend(), [_call(DINNER_ARGS, "w1")], config=_config(with_principal=False)
    )

    assert fake.requests == []
    text = _tool_text(result, "w1")
    assert text.strip(), "a fail-closed write still answers its tool call"
    assert "Dinner with Sam" not in text, "a refusal is not a report-back"
