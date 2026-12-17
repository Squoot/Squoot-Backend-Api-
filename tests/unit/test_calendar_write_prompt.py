"""Calendar writes: spoken and typed alike, no calendar management, bookings still gated.

Spec: ``_spec/features/concierge-calendar-write/`` (Orkateq/squoot_AI#233), task T10 (#243).
Criteria proved here, by id: FR-034 (a spoken request makes the same calendar writes and report-back
as the same request typed), INV-004 (the concierge never creates, renames, recolors or deletes a
calendar, and never changes the default calendar) and INV-005 (booking writes keep
confirm-before-commit). Test cases TC-033, TC-037 and TC-038 are named in each test. SC-003 (the
eval golden set at ``--repetitions 5``) is manual (MT-003) and is deliberately not pinned here:
evals need a real model and never run under pytest.

The interface these tests define for the implementer:

- prompt rule id ``CALENDAR_RULE_ID`` (below) in ``concierge.brain.prompt_rules.RULES``, modality
  ``"shared"`` (so the voice and the text prompt both carry it). Its text names the four report-back
  fields (kind, title, when, calendar), says never to ask before a calendar write, and keeps
  bookings on read-back-and-ask. ``tests/unit/test_prompt_rules.py`` enumerates every live rule id
  and counts shared rules, so adding this rule means recording it there too.
- the calendar tools named by earlier tasks are in the built catalog: writes ``add_calendar_item``,
  ``change_calendar_item``, ``mark_calendar_item_done``, ``remove_calendar_item`` (scope
  ``calendar:write``, run inline, never held) and the read ``find_calendar_items``.
- a calendar write's result is a JSON report-back with ``kind``, ``title``, ``when``, ``calendar``
  and an opaque ``item_id`` handle (``h_…``).

Assertions run through the real assembly — ``build_graph`` and, for the channel, the real text API
with ``X-Modality: voice`` — never a module nothing constructs.
"""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.api import create_app
from concierge.brain.graph import build_graph
from concierge.brain.prompt_rules import Rule, rule_by_id
from concierge.brain.prompts import system_prompt_for
from concierge.config import MODALITY_CONFIG_KEY
from concierge.tools import SIDE_EFFECTING_TOOLS, TOOL_SCOPES, build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.backend_http import (
    CALENDARS_PATH,
    DATA_CONSENTS_PATH,
    HttpBackend,
    HttpxTransport,
)
from concierge.tools.contracts import BookingStatus, DataConsentKind
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from ._caller_picked import caller_picked

#: The stable id of the calendar report-back rule (FR-034). The contract this file hands forward.
CALENDAR_RULE_ID = "after_commit.calendar-write-says-what-changed"

ADD = "add_calendar_item"
CALENDAR_WRITES = (
    "add_calendar_item",
    "change_calendar_item",
    "mark_calendar_item_done",
    "remove_calendar_item",
)
CALENDAR_READ = "find_calendar_items"
REPORT_FIELDS = ("kind", "title", "when", "calendar")

CALLER = Principal(user_id="u1", access_token="tok-u1")
USER = Principal(user_id="u1")
# Monday 2 November 2026, mid-morning in London.
NOW = datetime(2026, 11, 2, 10, 0, tzinfo=UTC)
TOMORROW = "2026-11-03"
PERSONAL = "cal-personal-1"
BOOKINGS = "cal-bookings-1"

# The booking stub's own clock and slot (as in test_gate.py / test_tier_routing.py).
BOOKING_NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
SLOT = datetime(2026, 7, 17, 15, 0, tzinfo=UTC)
HOLD_CALL = {
    "name": "hold_create_booking",
    "args": {
        "business_id": "biz_salon_1",
        "service": "Men's Haircut",
        "staff_name": "Geoffrey",
        "start_at": SLOT.isoformat(),
        "location_id": "loc_bne_valley",
    },
    "id": "call_hold_1",
    "type": "tool_call",
}

DINNER = {
    "kind": "event",
    "title": "Dinner with Sam",
    "day": TOMORROW,
    "start": "19:00",
    "end": "21:00",
    "calendar": "Personal",
}
CARD = {
    "kind": "task",
    "title": "Buy a birthday card",
    "day": TOMORROW,
    "due": "17:00",
    "calendar": "Personal",
}
RENT = {
    "kind": "reminder",
    "title": "Pay rent",
    "day": TOMORROW,
    "due": "09:00",
    "alerts": [0],
    "calendar": "Personal",
}


# --- fakes ------------------------------------------------------------------------------------


class FakeSquoot:
    """squoot_be for one caller: consents, calendars, profile, and the item-create route.

    Every request is kept, so a test can say which writes reached the backend — and that no
    calendar-level write (create, rename, recolor, delete a calendar, or set the default) did."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self._created = 0

    @staticmethod
    def is_item_create(request: httpx.Request) -> bool:
        path = request.url.path
        return (
            request.method == "POST"
            and path.startswith(CALENDARS_PATH + "/")
            and path.endswith("/items")
        )

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if self.is_item_create(request):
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

    def writes(self) -> list[tuple[str, str, Any]]:
        """Every non-GET request as (method, path, JSON body) — what the backend was asked to do."""
        out: list[tuple[str, str, Any]] = []
        for r in self.requests:
            if r.method == "GET":
                continue
            body = json.loads(r.content) if r.content else None
            out.append((r.method, r.url.path, body))
        return out

    def calendar_level_writes(self) -> list[tuple[str, str]]:
        """Any non-GET to a calendar itself (not one of its items), or to a default route."""
        hits: list[tuple[str, str]] = []
        for r in self.requests:
            path = r.url.path
            if r.method == "GET":
                continue
            if "default" in path.lower():
                hits.append((r.method, path))
            elif path.startswith(CALENDARS_PATH) and "/items" not in path:
                hits.append((r.method, path))
        return hits


class ReadingModel:
    """A scripted model that keeps what it was given on each call."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.seen: list[list[Any]] = []
        self.catalogs: list[list[str]] = []

    def factory(self, tier: Any, tools: list[Any]) -> ReadingModel:
        self.catalogs.append([t.name for t in tools])
        return self

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.seen.append(list(messages))
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else?")


def _call(args: dict[str, Any], call_id: str, name: str = ADD) -> dict[str, Any]:
    return {"name": name, "args": dict(args), "id": call_id, "type": "tool_call"}


def _config(
    modality: str, *, principal: Principal = CALLER, thread: str = "u1:cal"
) -> RunnableConfig:
    return {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: principal,
            "thread_id": thread,
            MODALITY_CONFIG_KEY: modality,
        }
    }


def _catalog(backend: Any) -> dict[str, Any]:
    return {t.name: t for t in build_tools(backend, handle_store=InMemoryHandleStore())}


def _require_calendar_tools(names: Any) -> None:
    """Verify the injection: these checks mean nothing over a catalog without the calendar tools."""
    missing = [n for n in (*CALENDAR_WRITES, CALENDAR_READ) if n not in set(names)]
    assert not missing, f"the catalog has no {missing} yet"


def _calendar_rule() -> Rule:
    try:
        return rule_by_id(CALENDAR_RULE_ID)
    except KeyError:
        pytest.fail(
            f"no prompt rule {CALENDAR_RULE_ID!r}: the calendar report-back rule is missing"
        )


def _report(text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
    except ValueError:
        pytest.fail(f"the calendar write result is not a JSON report-back: {text!r}")
    assert isinstance(parsed, dict), text
    return parsed


def _tool_texts(messages: list[Any]) -> dict[str, str]:
    return {m.tool_call_id: str(m.content) for m in messages if isinstance(m, ToolMessage)}


def _system_text(messages: list[Any]) -> str:
    """The system prompt the model was given on a call (content may be a list of blocks)."""
    first = messages[0]
    content = getattr(first, "content", first)
    if isinstance(content, list):
        return " ".join(
            str(block.get("text", "")) if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)


async def _run_turn(modality: str, calls: list[dict[str, Any]]) -> tuple[FakeSquoot, ReadingModel]:
    fake = FakeSquoot()
    backend = fake.backend()
    _require_calendar_tools(_catalog(backend))
    model = ReadingModel(
        [AIMessage(content="", tool_calls=calls), AIMessage(content="Done, it's in.")]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=model.factory)
    await graph.ainvoke(
        {"messages": [{"role": "user", "content": "put dinner with Sam in tomorrow at seven"}]},
        config=_config(modality),
    )
    return fake, model


def _fields(report: dict[str, Any]) -> dict[str, Any]:
    return {field: report.get(field) for field in REPORT_FIELDS}


@pytest.fixture(autouse=True)
def _pinned(pin_capability_clock: Callable[[datetime], None]) -> None:
    pin_capability_clock(NOW)


# --- TC-033 (FR-034) --------------------------------------------------------------------------


@pytest.mark.parametrize("args", [DINNER, CARD, RENT], ids=lambda a: a["kind"])
async def test_tc033_fr034_voice_and_text_send_the_same_calendar_writes(
    args: dict[str, Any],
) -> None:
    """FR-034: one scripted request, run with modality voice and with text, sends the same
    requests to the backend — same method, same route, same body."""
    voice, _ = await _run_turn("voice", [_call(args, "w1")])
    text, _ = await _run_turn("text", [_call(args, "w1")])

    assert voice.writes(), "precondition: the voice run wrote something"
    assert _sans_uid(voice.writes()) == _sans_uid(text.writes())


@pytest.mark.parametrize("args", [DINNER, CARD, RENT], ids=lambda a: a["kind"])
async def test_tc033_fr034_voice_and_text_report_back_the_same_fields(
    args: dict[str, Any],
) -> None:
    """FR-034: the report-back the reply is written from carries equal kind, title, when and
    calendar on both channels, and an opaque item handle on each."""
    _, voice_model = await _run_turn("voice", [_call(args, "w1")])
    _, text_model = await _run_turn("text", [_call(args, "w1")])

    voice_report = _report(_tool_texts(voice_model.seen[-1])["w1"])
    text_report = _report(_tool_texts(text_model.seen[-1])["w1"])

    assert _fields(voice_report) == _fields(text_report)
    assert voice_report.get("title") == args["title"]
    assert voice_report.get("calendar") == "Personal"
    for report in (voice_report, text_report):
        assert str(report.get("item_id", "")).startswith("h_"), report


def _jwt(sub: str = "u1") -> str:
    def b64(d: dict[str, Any]) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    return f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': sub})}.sig"


def _chat_once(headers: dict[str, str], session: str) -> tuple[FakeSquoot, ReadingModel]:
    """One turn through the real text API; the voice gateway's turns carry ``X-Modality: voice``."""
    fake = FakeSquoot()
    backend = fake.backend()
    _require_calendar_tools(_catalog(backend))
    model = ReadingModel(
        [AIMessage(content="", tool_calls=[_call(DINNER, "w1")]), AIMessage(content="Done.")]
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=model.factory)
    client = TestClient(create_app(graph=graph))
    body = {"session_id": session, "message": "put dinner with Sam in tomorrow at seven"}
    with client.stream("POST", "/v1/chat", headers=headers, json=body) as resp:
        assert resp.status_code == 200
        for _ in resp.iter_lines():
            pass
    return fake, model


def test_tc033_fr034_a_spoken_turn_through_the_api_writes_what_the_typed_turn_writes() -> None:
    """FR-034 through the real assembly: the same request posted with ``X-Modality: voice`` and
    without it makes equal backend writes and equal report-back fields."""
    auth = {"Authorization": f"Bearer {_jwt()}"}
    voice, voice_model = _chat_once({**auth, "X-Modality": "voice"}, "s-voice")
    text, text_model = _chat_once(auth, "s-text")

    assert [w for w in voice.writes() if w[0] == "POST"], "precondition: the spoken turn wrote"
    assert _sans_uid(voice.writes()) == _sans_uid(text.writes())
    voice_report = _report(_tool_texts(voice_model.seen[-1])["w1"])
    text_report = _report(_tool_texts(text_model.seen[-1])["w1"])
    assert _fields(voice_report) == _fields(text_report)


def test_tc033_fr034_the_report_back_rule_is_shared_by_voice_and_text() -> None:
    """FR-034: the calendar report-back rule exists under its stable id, is ``shared`` (never
    voice-only), and renders in both the voice and the text system prompt."""
    rule = _calendar_rule()
    assert rule.modality == "shared"
    assert rule.text in system_prompt_for("text")
    assert rule.text in system_prompt_for("voice")


def test_tc033_fr034_the_rule_says_what_changed_never_asks_first_and_keeps_bookings_gated() -> None:
    """FR-034: after a calendar write, say what changed — kind, title, when, calendar — and never
    ask permission before a calendar write; bookings still read back and ask."""
    text = _calendar_rule().text
    lowered = text.lower()
    for field in REPORT_FIELDS:
        assert re.search(rf"\b{field}\b", lowered), f"the rule does not name {field!r}: {text!r}"
    assert re.search(r"\b(never|don't|do not|without)\s+ask", lowered), text
    assert "booking" in lowered, "the rule must keep bookings on read-back-and-ask"


@pytest.mark.parametrize("modality", ["voice", "text"])
async def test_tc033_fr034_the_model_is_given_the_rule_on_both_channels(modality: str) -> None:
    """FR-034 through the graph: the system prompt the model actually receives on a calendar
    write turn carries the rule, spoken and typed alike."""
    rule_text = _calendar_rule().text
    _, model = await _run_turn(modality, [_call(DINNER, "w1")])

    assert model.seen, "the model was never called"
    assert rule_text in _system_text(model.seen[0])


# --- TC-037 (INV-004) -------------------------------------------------------------------------

_MANAGE_VERBS = (
    "create",
    "add",
    "new",
    "make",
    "rename",
    "recolor",
    "recolour",
    "color",
    "colour",
    "delete",
    "remove",
    "drop",
    "set",
    "change",
    "update",
    "edit",
)
_MANAGE_ARGS = (
    "color",
    "colour",
    "new_name",
    "rename",
    "default",
    "is_default",
    "set_default",
    "default_calendar",
    "default_calendar_id",
    "make_default",
)


def _manages_a_calendar(name: str) -> bool:
    """A tool name that acts on a calendar itself (not an item in one), or on the default."""
    lowered = name.lower()
    if "default" in lowered:
        return True
    if not re.search(r"calendars?\b|calendars?_", lowered):
        return False
    if "item" in lowered:
        return False
    return any(re.search(rf"(^|_){verb}(_|$)", lowered) for verb in _MANAGE_VERBS)


def test_tc037_inv004_no_tool_creates_renames_recolors_or_deletes_a_calendar() -> None:
    """INV-004: with the calendar tools in the catalog, no tool's name manages a calendar or the
    default calendar, and no tool takes a colour, a new calendar name, or a default flag."""
    catalog = _catalog(StubBackend(now=NOW))
    _require_calendar_tools(catalog)

    assert [n for n in catalog if _manages_a_calendar(n)] == []
    for name, tool in catalog.items():
        args = {a.lower() for a in tool.args}
        assert not args & set(_MANAGE_ARGS), f"{name} takes {sorted(args & set(_MANAGE_ARGS))}"


def test_tc037_inv004_calendar_tools_act_on_items_only() -> None:
    """INV-004: every tool that needs ``calendar:write`` is one of the four item tools — the scope
    grants nothing over a calendar itself."""
    catalog = _catalog(StubBackend(now=NOW))
    _require_calendar_tools(catalog)

    calendar_scoped = sorted(n for n in catalog if TOOL_SCOPES.get(n) == "calendar:write")
    assert calendar_scoped == sorted(CALENDAR_WRITES)


async def test_tc037_inv004_the_model_offered_catalog_has_no_calendar_management() -> None:
    """INV-004 through the real assembly: the catalog the graph binds to the model carries the
    calendar tools and none that manages a calendar."""
    model = ReadingModel([AIMessage(content="Hello.")])
    graph = build_graph(
        StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=model.factory
    )
    await graph.ainvoke(
        {"messages": [{"role": "user", "content": "hi"}]}, config=_config("text", principal=USER)
    )

    assert model.catalogs, "the graph never built a model"
    for names in model.catalogs:
        _require_calendar_tools(names)
        assert [n for n in names if _manages_a_calendar(n)] == []


@pytest.mark.parametrize("modality", ["voice", "text"])
async def test_tc037_inv004_a_write_to_an_unknown_calendar_creates_no_calendar(
    modality: str,
) -> None:
    """INV-004: asked to add to a calendar the caller does not have, the concierge never creates
    one — no request touches a calendar itself or the default, on either channel."""
    gym = {**DINNER, "title": "Spin class", "calendar": "Gym"}
    fake, _ = await _run_turn(modality, [_call(gym, "w1")])

    assert fake.calendar_level_writes() == []


async def test_tc037_inv004_an_ordinary_write_touches_no_calendar_itself() -> None:
    """INV-004: a successful item write sends item requests only — nothing to a calendar's own
    route, nothing to the default."""
    fake, _ = await _run_turn("text", [_call(DINNER, "w1"), _call(CARD, "w2")])

    assert any(FakeSquoot.is_item_create(r) for r in fake.requests), "precondition: it wrote"
    assert fake.calendar_level_writes() == []


# --- TC-038 (INV-005) -------------------------------------------------------------------------


def _booking_graph(
    responses: list[AIMessage], pin: Callable[[datetime], None]
) -> tuple[Any, StubBackend, ReadingModel]:
    """The booking stub on its own clock, calendar consent on, the calendar tools required present
    before anything runs (so a red run names what is missing, not a gate error)."""
    pin(BOOKING_NOW)
    backend = StubBackend(now=BOOKING_NOW)
    backend.set_data_consent(DataConsentKind.CALENDAR, True)
    _require_calendar_tools(_catalog(backend))
    model = ReadingModel(responses)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=model.factory)
    return graph, backend, model


async def test_tc038_inv005_a_booking_hold_still_interrupts_with_calendar_tools_present(
    pin_capability_clock: Callable[[datetime], None],
) -> None:
    """INV-005: with the calendar tools in the catalog, a booking write still raises the confirm
    interrupt, commits nothing while it waits, and commits only on an explicit yes."""
    graph, backend, model = _booking_graph(
        [AIMessage(content="", tool_calls=[HOLD_CALL])], pin_capability_clock
    )
    config = _config("text", principal=USER, thread="u1:book")

    result = await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )

    _require_calendar_tools(model.catalogs[0])
    assert "__interrupt__" in result
    assert result["__interrupt__"][0].value["type"] == "confirm_booking"
    assert await backend.my_bookings(USER) == []

    await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    (booking,) = await backend.my_bookings(USER)
    assert booking.status is BookingStatus.CONFIRMED


@pytest.mark.parametrize("modality", ["voice", "text"])
async def test_tc038_inv005_a_declined_booking_commits_nothing(
    modality: str, pin_capability_clock: Callable[[datetime], None]
) -> None:
    """INV-005: a no at the gate leaves no booking, spoken or typed, calendar tools present."""
    graph, backend, model = _booking_graph(
        [AIMessage(content="", tool_calls=[HOLD_CALL])], pin_capability_clock
    )
    config = _config(modality, principal=USER, thread=f"u1:{modality}")

    result = await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )
    _require_calendar_tools(model.catalogs[0])
    assert "__interrupt__" in result

    await graph.ainvoke(Command(resume={"confirmed": False}), config=config)
    assert await backend.my_bookings(USER) == []


def test_tc038_inv005_booking_tools_remain_the_only_held_writes() -> None:
    """INV-005: every held write is a booking ``hold_*``; no calendar tool is held, and no tool in
    the catalog commits a booking directly."""
    catalog = _catalog(StubBackend(now=NOW))
    _require_calendar_tools(catalog)

    assert all(n.startswith("hold_") for n in SIDE_EFFECTING_TOOLS)
    assert not set(CALENDAR_WRITES) & SIDE_EFFECTING_TOOLS
    assert not [
        n for n in catalog if n.startswith(("create_", "confirm_", "cancel_", "reschedule_"))
    ]


async def test_tc038_inv005_a_calendar_write_beside_a_booking_hold_does_not_commit_it(
    pin_capability_clock: Callable[[datetime], None],
) -> None:
    """INV-005: a calendar write in the same batch as a booking hold lets nothing through — no
    booking exists after the turn without a yes, and if the gate is raised it is the booking's."""
    graph, backend, model = _booking_graph(
        [AIMessage(content="", tool_calls=[_call(DINNER, "w1"), HOLD_CALL])],
        pin_capability_clock,
    )
    config = _config("text", principal=USER, thread="u1:mixed")

    result = await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )

    _require_calendar_tools(model.catalogs[0])
    assert await backend.my_bookings(USER) == []
    if "__interrupt__" in result:
        assert result["__interrupt__"][0].value["type"] == "confirm_booking"


def test_tc038_inv005_every_hold_needs_a_yes_renders_beside_the_calendar_rule() -> None:
    """INV-005: the calendar rule's "never ask first" does not displace the booking rule — the
    rule that every held booking needs the caller's yes still renders in both the voice and the
    text prompt, alongside the calendar report-back rule."""
    hold_rule = rule_by_id("proposing.every-hold-needs-a-yes")
    calendar_rule = _calendar_rule()
    assert hold_rule.modality == "shared"
    for modality in ("text", "voice"):
        prompt = system_prompt_for(modality)
        assert hold_rule.text in prompt, modality
        assert calendar_rule.text in prompt, modality


def _sans_uid(writes: list[tuple[str, str, Any]]) -> list[tuple[str, str, Any]]:
    """Arbiter 2026-11-06: a create's uid is derived from its conversation (FR-029), so two
    sessions differ in it by design; every other part of each write must match."""
    return [
        (m, u, {k: v for k, v in b.items() if k != "uid"} if isinstance(b, dict) else b)
        for m, u, b in writes
    ]
