"""Every free slot reaches the model with the time to SAY, worded on the venue's clock.

Dev call e1f78839, 2026-11-27 13:14:29Z: Happy Pets in Liverpool (Europe/London) answered free
times 13:15, 13:30, 13:45, 14:00, 14:15, 14:30 and 16:00 for that Friday. London's zero offset
serialises as ``"2026-11-27T13:15:00Z"``, which reads as UTC, and the model was left to turn the
raw instant into words itself. It said "there is a one o'clock ... or half past two this afternoon":
one o'clock was never free.

So the ``get_availability`` TOOL words each slot's start on the venue's clock as ``when``, the way
the hold's readback already does, and the model says that instead of doing clock arithmetic.
``start_at`` is unchanged, so a hold and a slot card still get the exact instant. These tests drive
the REAL tool wrapper over ``HttpBackend`` + ``httpx.MockTransport``, and the real graph over the
stub, and read what the model is actually handed.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.tools import build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.backend_http import HttpBackend, HttpxTransport
from concierge.tools.handles import InMemoryHandleStore
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

CALLER = Principal(user_id="u1", access_token="t")
BUSINESS, LOCATION, SERVICE = "biz_pets", "loc_pets", "svc_prepay"
DAY = "2026-11-27"
# The incident's Friday, exactly as the tool returned it.
INCIDENT_TIMES = ("13:15", "13:30", "13:45", "14:00", "14:15", "14:30", "16:00")
SPOKEN = {
    "13:15": "quarter past one in the afternoon",
    "13:30": "half past one in the afternoon",
    "13:45": "quarter to two in the afternoon",
    "14:00": "two in the afternoon",
    "14:15": "quarter past two in the afternoon",
    "14:30": "half past two in the afternoon",
    "16:00": "four in the afternoon",
}


class FakeFunnel:
    """The booking funnel's three public reads, for one venue in ``zone``."""

    def __init__(self, zone: str, slots: list[dict[str, str]]) -> None:
        self.zone = zone
        self.slots = slots

    def _answer(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/profile"):
            return httpx.Response(
                200,
                json={
                    "business": {"id": BUSINESS, "name": "Happy Pets", "currency": "GBP"},
                    "location": {"id": LOCATION, "timezone": self.zone},
                    "services": [
                        {
                            "id": SERVICE,
                            "name": "Prepayment Service",
                            "price": 180,
                            "duration_minutes": 60,
                        }
                    ],
                },
            )
        if path.endswith("/staff"):
            return httpx.Response(200, json=[{"id": "stf_john", "display_name": "John Doe"}])
        if path.endswith("/availability"):
            return httpx.Response(200, json={"slots": self.slots})
        raise AssertionError(f"unexpected path {path}")

    def backend(self) -> HttpBackend:
        client = httpx.AsyncClient(transport=httpx.MockTransport(self._answer))
        return HttpBackend(base_url="http://be.test", transport=HttpxTransport(lambda: client))


async def _ask(fake: FakeFunnel) -> Any:
    tools = {t.name: t for t in build_tools(fake.backend(), handle_store=InMemoryHandleStore())}
    start = datetime(2026, 11, 27, 0, 0, tzinfo=UTC)
    args = {
        "business_id": BUSINESS,
        "service": "Prepayment Service",
        "date_from": start,
        "date_to": start + timedelta(days=1),
    }
    config = {"configurable": {PRINCIPAL_CONFIG_KEY: CALLER, "thread_id": "spoken-times"}}
    return await tools["get_availability"].ainvoke(args, config=config)


def _london_incident_slots() -> list[dict[str, str]]:
    return [{"start_at": f"{DAY}T{t}:00Z", "end_at": f"{DAY}T{t}:00Z"} for t in INCIDENT_TIMES]


async def test_the_incident_slots_each_carry_the_time_to_say_on_the_venue_clock() -> None:
    result = await _ask(FakeFunnel("Europe/London", _london_incident_slots()))

    assert isinstance(result, dict), result
    assert result["timezone"] == "Europe/London"
    (day,) = result["days"]
    assert day["day"] == "Friday 2026-11-27"
    said = [slot["when"] for slot in day["slots"]]
    assert said == [SPOKEN[t] for t in INCIDENT_TIMES]
    # "one o'clock" was the invented time: no slot may be worded as it.
    assert not any(words.startswith("one ") for words in said)


async def test_start_at_is_untouched_so_holds_and_cards_get_the_exact_instant() -> None:
    result = await _ask(FakeFunnel("Europe/London", _london_incident_slots()))

    starts = [slot["start_at"] for slot in result["days"][0]["slots"]]
    assert [datetime.fromisoformat(s) for s in starts] == [
        datetime.fromisoformat(f"{DAY}T{t}:00+00:00") for t in INCIDENT_TIMES
    ]


async def test_the_words_follow_the_venue_clock_not_utc() -> None:
    """A Brisbane venue's 09:00 is 23:00 UTC the day before: it is said as nine in the morning."""
    result = await _ask(
        FakeFunnel(
            "Australia/Brisbane",
            [{"start_at": "2026-11-26T23:00:00Z", "end_at": "2026-11-26T23:30:00Z"}],
        )
    )

    (day,) = result["days"]
    assert day["day"] == "Friday 2026-11-27"
    assert [slot["when"] for slot in day["slots"]] == ["nine in the morning"]


async def test_the_model_is_handed_the_words_through_the_real_graph() -> None:
    """The real graph, its real tool catalog and the stub's London venue (Soho): the ToolMessage the
    model reads carries ``when`` on every slot, worded on London's clock."""
    now = datetime(2026, 11, 27, 13, 0, tzinfo=UTC)  # a Friday; London is on UTC in winter
    call = {
        "name": "get_availability",
        "args": {
            "business_id": "biz_salon_4",
            "service": "Men's Haircut",
            "date_from": "2026-11-30T00:00:00",
            "date_to": "2026-11-30T23:59:00",
            "location_id": "loc_lon_soho",
        },
        "id": "call_avail_london",
        "type": "tool_call",
    }
    replies = [AIMessage(content="", tool_calls=[call]), AIMessage(content="Which suits?")]

    class Scripted:
        async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
            return replies.pop(0) if replies else AIMessage(content="Anything else?")

    model = Scripted()
    graph = build_graph(
        StubBackend(now=now), checkpointer=InMemorySaver(), model_factory=lambda t, tools: model
    )
    config = {"configurable": {PRINCIPAL_CONFIG_KEY: Principal(user_id="u1"), "thread_id": "g"}}
    result = await graph.ainvoke({"messages": [], "pending_confirmation": None}, config=config)

    (answer,) = [
        m
        for m in result["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "call_avail_london"
    ]
    content = str(answer.content)
    assert "Europe/London" in content
    assert '"when": "nine in the morning"' in content
    assert content.count('"when"') == content.count('"start_at"') > 0
