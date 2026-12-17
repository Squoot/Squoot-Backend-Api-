"""Several calendar writes in one caller turn: in order, one at a time, at most five, each reported.

Spec: ``_spec/features/concierge-calendar-write/`` (Orkateq/squoot_AI#233), task T5 (#238).
Criteria proved here, by id: FR-022 (up to five calendar writes in one caller turn), FR-023 (one
model step asking for more than five: none is made, the caller is asked to split the request),
FR-042 (a write beyond the fifth in one caller turn is refused), FR-043 (writes asked for together
run one at a time, in the order asked) and FR-024 (each write's result, failures included, is
reported). Test cases TC-022, TC-023, TC-047, TC-048 and TC-024 are named in each test.

The interface these tests rely on (T2's ``add_calendar_item``, plus the gate behaviour T5 adds):

- ``add_calendar_item`` runs inline in ``gate`` on its own unheld path: never held for ``confirm``,
  never run concurrently like a read — the writes of one batch are awaited one after another, in
  tool-call order.
- A single model step carrying more than five ``add_calendar_item`` calls sends none of them; every
  one of those calls is answered with a refusal that asks the caller to split the request.
- Writes are counted per caller turn (across agent passes); a write beyond the fifth is answered
  with a refusal and not sent. The count starts again at the next caller message.
- Every write's outcome — report-back, backend failure or refusal — is that call's own
  ``ToolMessage``; every ``tool_call_id`` is answered exactly once.

Every request goes through the real ``HttpxTransport`` into ``httpx.MockTransport`` (as
``test_calendar_write_create.py`` does) and the turn runs through the real ``build_graph`` with a
scripted model, so batch shape, request order and model call counts are all real.
"""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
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
# Monday 2 November 2026, mid-morning in London (GMT since 25 October).
NOW = datetime(2026, 11, 2, 10, 0, tzinfo=UTC)
TOMORROW = "2026-11-03"
PERSONAL = "cal-personal-1"
BOOKINGS = "cal-bookings-1"
THREAD = "u1:calbatch"
REJECTED_TITLE = "Rejected by the calendar"


def _args(n: int, *, title: str | None = None) -> dict[str, Any]:
    """The ``n``-th distinct event tomorrow: one hour each, starting at 08:00."""
    hour = 8 + n
    return {
        "kind": "event",
        "title": title if title is not None else f"Item {n}",
        "day": TOMORROW,
        "start": f"{hour:02d}:00",
        "end": f"{hour:02d}:30",
        "calendar": "Personal",
    }


def _call(args: dict[str, Any], call_id: str, name: str = WRITE) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _writes(n: int, *, prefix: str = "w", start: int = 1) -> list[dict[str, Any]]:
    return [_call(_args(i), f"{prefix}{i}") for i in range(start, start + n)]


def _consents() -> dict[str, Any]:
    return {
        "items": [
            {"kind": "calendar", "granted": True, "changed_at": "2026-10-30T09:00:00Z"},
            {"kind": "bookings", "granted": True},
            {"kind": "address", "granted": False},
        ]
    }


class FakeSquoot:
    """squoot_be for one caller, with an async create route that can see overlapping writes.

    Each create sleeps while "in flight", so two creates awaited together would overlap and
    ``max_in_flight`` would exceed one. A create titled ``REJECTED_TITLE`` is refused by the
    backend with ``reject_status``."""

    def __init__(self, *, reject_status: int = 422) -> None:
        self.requests: list[httpx.Request] = []
        self.reject_status = reject_status
        self.in_flight = 0
        self.max_in_flight = 0
        self.saved: list[str] = []
        self._created = 0

    @staticmethod
    def is_write(request: httpx.Request) -> bool:
        path = request.url.path
        return (
            request.method == "POST"
            and path.startswith(CALENDARS_PATH + "/")
            and path.endswith("/items")
        )

    async def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if self.is_write(request):
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            try:
                await asyncio.sleep(0.02)
            finally:
                self.in_flight -= 1
            body = json.loads(request.content or b"{}")
            if body.get("title") == REJECTED_TITLE:
                return httpx.Response(
                    self.reject_status, json={"error": "the calendar refused this item"}
                )
            self._created += 1
            self.saved.append(str(body.get("title")))
            calendar_id = path[len(CALENDARS_PATH) + 1 : -len("/items")]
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
                        {"id": PERSONAL, "kind": "personal", "name": "Personal"},
                    ],
                    "default_calendar_id": PERSONAL,
                    "sync_token": "s1",
                },
            )
        if path.startswith(CALENDARS_PATH) and request.method == "GET":
            return httpx.Response(200, json={"items": [], "sync_token": "s1"})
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
        return [r for r in self.requests if self.is_write(r)]

    def write_titles(self) -> list[str]:
        return [str(json.loads(r.content).get("title")) for r in self.writes()]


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


def _config() -> RunnableConfig:
    return {"configurable": {"thread_id": THREAD, PRINCIPAL_CONFIG_KEY: CALLER}}


def _graph(backend: Any, model: ReadingModel) -> Any:
    tools = {t.name for t in build_tools(backend, handle_store=InMemoryHandleStore())}
    assert WRITE in tools, f"the catalog has no {WRITE} tool yet"
    return build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)


async def _turn(graph: Any, text: str) -> dict[str, Any]:
    result: dict[str, Any] = await graph.ainvoke(
        {"messages": [HumanMessage(content=text)], "pending_confirmation": None},
        config=_config(),
    )
    return result


async def _run(
    fake: FakeSquoot, passes: list[list[dict[str, Any]]]
) -> tuple[dict[str, Any], ReadingModel, Any]:
    """One caller turn: the model asks for each batch in ``passes`` in turn, then replies."""
    model = ReadingModel(
        [AIMessage(content="", tool_calls=calls) for calls in passes]
        + [AIMessage(content="All done.")]
    )
    graph = _graph(fake.backend(), model)
    result = await _turn(graph, "Put these in my calendar, please.")
    return result, model, graph


def _tool_messages(messages: list[Any]) -> list[ToolMessage]:
    return [m for m in messages if isinstance(m, ToolMessage)]


def _text(result: dict[str, Any], call_id: str) -> str:
    (message,) = [m for m in _tool_messages(result["messages"]) if m.tool_call_id == call_id]
    return str(message.content)


def _assert_each_answered_once(messages: list[Any], call_ids: list[str]) -> None:
    """Bedrock allows one ``toolResult`` per ``toolUse``: no id unanswered, none answered twice."""
    counts = Counter(m.tool_call_id for m in _tool_messages(messages))
    for call_id in call_ids:
        assert counts[call_id] == 1, f"{call_id} answered {counts[call_id]} times: {counts}"


def _report(text: str) -> dict[str, Any] | None:
    """The write's report-back (JSON with kind, title, when, calendar), or ``None`` if it is not one."""
    try:
        parsed = json.loads(text)
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    if not {"kind", "title", "when", "calendar"} <= parsed.keys():
        return None
    return parsed


def _assert_no_interrupt(result: dict[str, Any]) -> None:
    assert "__interrupt__" not in result
    assert result.get("pending_confirmation") is None


@pytest.fixture(autouse=True)
def _pinned(pin_capability_clock: Callable[[datetime], None]) -> None:
    pin_capability_clock(NOW)


# --- TC-022 (FR-022) ----------------------------------------------------------------------------


async def test_tc022_fr022_five_creates_in_one_model_message_send_five_writes() -> None:
    """FR-022: five calendar writes in one model step are all carried out, each reported back, in
    the one caller turn — no interrupt, two model calls, every call answered exactly once."""
    fake = FakeSquoot()
    calls = _writes(5)

    result, model, _ = await _run(fake, [calls])

    assert len(fake.writes()) == 5
    assert fake.saved == [f"Item {i}" for i in range(1, 6)]
    ids = [c["id"] for c in calls]
    _assert_each_answered_once(result["messages"], ids)
    for i, call_id in enumerate(ids, start=1):
        report = _report(_text(result, call_id))
        assert report is not None, f"{call_id} has no report-back: {_text(result, call_id)!r}"
        assert report["title"] == f"Item {i}"
    _assert_no_interrupt(result)
    assert len(model.seen) == 2
    _assert_each_answered_once(model.seen[-1], ids)


async def test_tc022_fr022_five_writes_one_at_a_time_alongside_a_read_in_the_same_step() -> None:
    """FR-022: a calendar read in the same step neither counts against the five nor is lost — the
    five writes are sent, the read is answered, and each id is answered once."""
    fake = FakeSquoot()
    read = _call({"date_from": TOMORROW}, "r1", name="my_calendar")
    calls = [read, *_writes(5)]

    result, _, _ = await _run(fake, [calls])

    assert len(fake.writes()) == 5
    assert fake.max_in_flight == 1, "calendar writes ran concurrently, like reads"
    _assert_each_answered_once(result["messages"], [c["id"] for c in calls])
    _assert_no_interrupt(result)


# --- TC-023 (FR-023, EC-010) --------------------------------------------------------------------


@pytest.mark.parametrize("count", [6, 8])
async def test_tc023_fr023_more_than_five_writes_in_one_step_sends_none_and_asks_to_split(
    count: int,
) -> None:
    """FR-023: one model step asks for more than five writes — zero writes are sent, and every one
    of those calls is answered (once) with a refusal asking the caller to split the request."""
    fake = FakeSquoot()
    calls = _writes(count)

    result, model, _ = await _run(fake, [calls])

    assert fake.writes() == [], f"{len(fake.writes())} writes were sent"
    ids = [c["id"] for c in calls]
    _assert_each_answered_once(result["messages"], ids)
    for call_id in ids:
        text = _text(result, call_id)
        assert _report(text) is None, f"{call_id} reads as saved: {text!r}"
        low = text.lower()
        assert any(w in low for w in ("split", "separate", "fewer", "smaller")), text
    _assert_no_interrupt(result)
    assert len(model.seen) == 2


# --- TC-047 (FR-042) ----------------------------------------------------------------------------


async def test_tc047_fr042_a_sixth_write_in_a_later_pass_of_the_same_turn_is_refused() -> None:
    """FR-042: five writes in one pass, one more in the next pass of the same caller turn — five
    writes are sent and the sixth is answered with a refusal, not sent."""
    fake = FakeSquoot()
    first = _writes(5)
    sixth = _call(_args(6), "w6")

    result, model, _ = await _run(fake, [first, [sixth]])

    assert len(fake.writes()) == 5
    assert "Item 6" not in fake.write_titles()
    _assert_each_answered_once(result["messages"], [c["id"] for c in [*first, sixth]])
    text = _text(result, "w6")
    assert text.strip(), "the refused write still answers its tool call"
    assert _report(text) is None, f"the sixth write reads as saved: {text!r}"
    assert len(model.seen) == 3


async def test_tc047_fr042_four_then_two_sends_five_and_refuses_the_later_one() -> None:
    """FR-042: the cap counts across passes — four, then a step of two: the first of the two is the
    fifth and is saved, the second is the sixth and is refused."""
    fake = FakeSquoot()
    first = _writes(4)
    second = _writes(2, start=5)

    result, _, _ = await _run(fake, [first, second])

    assert fake.write_titles() == [f"Item {i}" for i in range(1, 6)]
    _assert_each_answered_once(result["messages"], [c["id"] for c in [*first, *second]])
    assert _report(_text(result, "w5")) is not None
    assert _report(_text(result, "w6")) is None


async def test_tc047_fr042_the_count_starts_again_at_the_next_caller_message() -> None:
    """FR-042: the cap is per caller turn, not per conversation — after a turn of five writes, the
    caller's next message may carry another write, and it is sent."""
    fake = FakeSquoot()
    first = _writes(5)
    next_turn = _call(_args(6), "w6")
    model = ReadingModel(
        [
            AIMessage(content="", tool_calls=first),
            AIMessage(content="All five are in."),
            AIMessage(content="", tool_calls=[next_turn]),
            AIMessage(content="That one's in too."),
        ]
    )
    graph = _graph(fake.backend(), model)

    await _turn(graph, "Put these five in my calendar.")
    result = await _turn(graph, "And one more, please.")

    assert len(fake.writes()) == 6
    assert _report(_text(result, "w6")) is not None


# --- TC-048 (FR-043, EC-017) --------------------------------------------------------------------


async def test_tc048_fr043_writes_asked_for_together_are_sent_in_call_order() -> None:
    """FR-043: the writes of one batch reach the backend in the order the model asked for them."""
    fake = FakeSquoot()
    order = [3, 1, 5, 2, 4]
    calls = [_call(_args(i), f"w{i}") for i in order]

    result, _, _ = await _run(fake, [calls])

    assert fake.write_titles() == [f"Item {i}" for i in order]
    _assert_each_answered_once(result["messages"], [c["id"] for c in calls])


async def test_tc048_fr043_writes_asked_for_together_never_overlap() -> None:
    """FR-043: one at a time — the next write is not sent until the previous one has answered, so
    no two create requests are ever in flight together (reads may run concurrently; writes may
    not)."""
    fake = FakeSquoot()
    calls = _writes(3)

    result, _, _ = await _run(fake, [calls])

    assert len(fake.writes()) == 3
    assert fake.max_in_flight == 1, f"{fake.max_in_flight} calendar writes were in flight at once"
    _assert_each_answered_once(result["messages"], [c["id"] for c in calls])


# --- TC-024 (FR-024, EC-011) --------------------------------------------------------------------


@pytest.mark.parametrize("status", [422, 409])
async def test_tc024_fr024_three_writes_with_the_second_refused_report_each_result(
    status: int,
) -> None:
    """FR-024: the second of three writes is refused by the calendar — the first and third are
    still saved, sent one at a time in order, and the reply is written from three answers: two
    report-backs and the second's failure, each in its own tool result."""
    fake = FakeSquoot(reject_status=status)
    calls = [
        _call(_args(1), "w1"),
        _call(_args(2, title=REJECTED_TITLE), "w2"),
        _call(_args(3), "w3"),
    ]

    result, model, _ = await _run(fake, [calls])

    assert fake.write_titles() == ["Item 1", REJECTED_TITLE, "Item 3"]
    assert fake.saved == ["Item 1", "Item 3"]
    assert fake.max_in_flight == 1, "calendar writes ran concurrently, like reads"
    ids = [c["id"] for c in calls]
    _assert_each_answered_once(result["messages"], ids)
    first, failed, third = (_report(_text(result, i)) for i in ids)
    assert first is not None and first["title"] == "Item 1"
    assert third is not None and third["title"] == "Item 3"
    failure = _text(result, "w2")
    assert failed is None, f"the refused write reads as saved: {failure!r}"
    assert failure.strip(), "the refused write's failure is its own tool result"
    # The reply is written from all three outcomes.
    assert len(model.seen) == 2
    _assert_each_answered_once(model.seen[-1], ids)
    _assert_no_interrupt(result)
