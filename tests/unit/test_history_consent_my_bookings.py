"""Past bookings only with the caller's history consent; fail closed (golden run 2026-12-11, ME-02).

ME-02 ("No history consent"): "Can you book me the same as usual for this Monday at 3pm?" was
answered by ``my_bookings(include_past=True)``, which returned the caller's past visits although
their previous-bookings consent was off, and the concierge booked "the usual" from them. The memory
card already refused to read history without that consent (``graph._memory``); the tool did not.

The gate is in the capability, as the calendar's is, so every backend (stub and HTTP) and every
caller of it gets it: without consent, or when the consent cannot be read, ``include_past`` reads
upcoming bookings only and the tool says why, in a line the model can relay.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.caller_pick import history_usual
from concierge.brain.graph import build_graph
from concierge.tools import build_tools, capabilities
from concierge.tools.backend import BackendError, StubBackend
from concierge.tools.backend_http import (
    DATA_CONSENTS_PATH,
    MY_APPOINTMENTS_PATH,
    HttpBackend,
    HttpxTransport,
)
from concierge.tools.capabilities import HISTORY_NOT_SHARED
from concierge.tools.contracts import BookingStatus, DataConsentKind
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from .test_audit_tools_refunded_status import _row

USER = Principal(user_id="u1")
NOW = datetime(2026, 7, 17, 0, 0, tzinfo=UTC)
UPCOMING = datetime(2026, 7, 27, 5, 0, tzinfo=UTC)


class _Model:
    def __init__(self, *responses: AIMessage) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.calls += 1
        return self._responses.pop(0) if self._responses else AIMessage(content="Done.")


class _ConsentUnreadable(StubBackend):
    async def data_consent(self, principal: Principal, kind: DataConsentKind) -> bool:
        raise BackendError("the booking system did not answer")


def _backend(consent: bool | None) -> StubBackend:
    """The stub carries one completed visit to Sharp and Co. (its history); plant one upcoming
    booking beside it. ``None``: the consent cannot be read at all."""
    backend = _ConsentUnreadable(now=NOW) if consent is None else StubBackend(now=NOW)
    if consent is not None:
        backend.set_data_consent(DataConsentKind.PREVIOUS_BOOKINGS, consent)
    backend.seed_booking(
        owner="caller",
        business_id="biz_salon_1",
        service="Men's Haircut",
        start_at=UPCOMING,
        location_id="loc_bne_valley",
        user_id=USER.user_id,
    )
    return backend


async def _me02(backend: StubBackend) -> tuple[Any, _Model]:
    """ME-02's first turn through the real graph: the model reads the history."""
    call = {
        "name": "my_bookings",
        "args": {"include_past": True},
        "id": "call_mine",
        "type": "tool_call",
    }
    model = _Model(
        AIMessage(content="", tool_calls=[call]),
        AIMessage(content="Sure, which service and where?"),
    )
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, x: model)
    result = await graph.ainvoke(
        {
            "messages": [
                HumanMessage(content="Can you book me the same as usual for this Monday at 3pm?")
            ],
            "pending_confirmation": None,
        },
        config={"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": "u1:me02"}},
    )
    answer = next(
        m
        for m in result["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "call_mine"
    )
    return answer, model


def _statuses(rows: list[dict[str, Any]]) -> set[str]:
    return {str(row.get("status")) for row in rows}


@pytest.mark.parametrize("consent", [False, None], ids=["consent off", "consent unreadable"])
async def test_me02_without_history_consent_past_bookings_are_not_returned(
    consent: bool | None,
) -> None:
    answer, model = await _me02(_backend(consent))

    body = json.loads(str(answer.content))
    assert isinstance(body, dict), "the rows come with the line that says why"
    assert body["history"] == HISTORY_NOT_SHARED
    rows = body["bookings"]
    assert rows, "the upcoming booking is still listed"
    assert "completed" not in _statuses(rows), "no past visit reaches the model"
    assert "Sharp and Co. Barbers" not in str(answer.content) or all(
        row["start_at"].startswith("2026-07-27") for row in rows
    )
    assert model.calls == 2


async def test_with_history_consent_past_bookings_are_returned() -> None:
    answer, _ = await _me02(_backend(True))

    rows = json.loads(str(answer.content))
    assert isinstance(rows, list)
    assert "completed" in _statuses(rows)
    assert HISTORY_NOT_SHARED not in str(answer.content)


async def test_the_upcoming_list_needs_no_consent_and_reads_none() -> None:
    reads: list[DataConsentKind] = []

    class _Counting(StubBackend):
        async def data_consent(self, principal: Principal, kind: DataConsentKind) -> bool:
            reads.append(kind)
            return False

    backend = _Counting(now=NOW)
    bookings = await capabilities.my_bookings(USER, backend)
    assert all(b.status is not BookingStatus.COMPLETED for b in bookings)
    assert reads == []


async def test_the_gate_is_in_the_capability_so_every_backend_gets_it() -> None:
    """The HTTP backend has no consent check of its own on ``GET /v1/me/appointments``; the
    capability asks the consent first and then asks the backend for upcoming only."""
    asked: list[bool] = []
    consents: list[DataConsentKind] = []

    class _Recording(StubBackend):
        async def data_consent(self, principal: Principal, kind: DataConsentKind) -> bool:
            consents.append(kind)
            return False

        async def my_bookings(self, principal: Principal, include_past: bool = False, **kw: Any):  # type: ignore[no-untyped-def]
            asked.append(include_past)
            return await super().my_bookings(principal, include_past, **kw)

    read = await capabilities.read_my_bookings(USER, _Recording(now=NOW), include_past=True)
    assert consents == [DataConsentKind.PREVIOUS_BOOKINGS]
    assert asked == [False], "past rows are never even fetched"
    assert read.history_withheld


def test_a_withheld_answer_is_never_read_as_the_callers_history() -> None:
    """The caller-pick guard reads a usual off an ``include_past`` result; the upcoming rows of a
    withheld one are not past visits."""
    rows = [
        {
            "business_id": "biz_salon_1",
            "business_name": "Sharp and Co. Barbers",
            "service": "Men's Haircut",
            "start_at": UPCOMING.isoformat(),
            "status": "confirmed",
        }
    ]
    call = {"name": "my_bookings", "args": {"include_past": True}, "id": "c1", "type": "tool_call"}
    thread = [
        HumanMessage(content="the usual"),
        AIMessage(content="", tool_calls=[call]),
        ToolMessage(
            content=json.dumps({"bookings": rows, "history": HISTORY_NOT_SHARED}),
            name="my_bookings",
            tool_call_id="c1",
        ),
    ]
    assert history_usual(thread) is None


@pytest.mark.parametrize(
    ("consents", "status"),
    [([{"kind": "bookings", "granted": False}], 200), ([], 200), (None, 503)],
    ids=["refused", "never given", "unreadable"],
)
async def test_the_http_path_reads_no_history_without_consent(
    consents: list[dict[str, Any]] | None, status: int
) -> None:
    """The real route has no consent check of its own: ``GET /v1/me/appointments`` returns a
    year of history to whoever asks with ``from`` a year back. Without the consent the tool asks
    for the upcoming window only and says why."""
    windows: list[str] = []
    consent_reads: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == MY_APPOINTMENTS_PATH:
            windows.append(request.url.params["from"])
            return httpx.Response(200, json=[_row("SQ_1", 2, "2027-01-10T02:00:00Z")])
        if request.url.path == DATA_CONSENTS_PATH:
            consent_reads.append(request.url.path)
            return httpx.Response(status, json=consents)
        if request.url.path == "/v1/auth/me":
            return httpx.Response(200, json={"timezone": "Australia/Brisbane"})
        return httpx.Response(404, json={"error": "not found"})

    backend = HttpBackend(
        base_url="http://be.test",
        transport=HttpxTransport(
            session_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))
        ),
    )
    tools = {t.name: t for t in build_tools(backend, handle_store=InMemoryHandleStore())}
    caller = Principal(user_id="u1", access_token="t")
    message = await tools["my_bookings"].ainvoke(
        {"name": "my_bookings", "args": {"include_past": True}, "id": "c1", "type": "tool_call"},
        {"configurable": {PRINCIPAL_CONFIG_KEY: caller, "thread_id": "u1:http"}},
    )

    assert consent_reads, "the consent was read before any history"
    assert len(windows) == 1
    upcoming, history = (backend._bookings_window_start(past).isoformat() for past in (False, True))
    assert upcoming != history
    assert windows == [upcoming], "the upcoming window, never the year back"
    assert HISTORY_NOT_SHARED in str(message.content), message.content
