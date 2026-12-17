"""TC-029/TC-030/TC-031 (FR-021a, FR-021b) — through the real graph (T-5b, #120).

TC-029/TC-030 (FR-021a): the confirmation gate's internal record (``ToolMessage.artifact``,
``brain/graph.py``'s ``pending_confirmation``) must keep carrying the real ``hold_id`` and business
id, and everything actually handed to the model (the vendor boundary in this test — see
``ScriptedModel`` in ``test_gate.py``) must never contain either. TC-031 (FR-021b): a handle issued
before an interrupt must still resolve once the turn resumes, and — per this repo's recorded
lesson on ``LangGraph`` replay — assert model call COUNTS, not just the final booked state.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.graph import build_graph
from concierge.config import LOCATION_CONFIG_KEY
from concierge.tools.backend import StubBackend
from concierge.tools.contracts import BookingStatus
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from ._caller_picked import caller_picked

USER = Principal(user_id="u1")
NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
SLOT = datetime(2026, 7, 20, 15, 0, tzinfo=UTC)

SEARCH_CALL = {
    "name": "search_providers",
    "args": {"query": ""},
    "id": "call_search_1",
    "type": "tool_call",
}


class RecordingModel:
    """Stands in for Bedrock (the vendor). Every message list it is asked to see is captured, so
    a test can assert nothing vendor-bound ever carries a real identifier.
    """

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls = 0
        self.seen_messages: list[Any] = []

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.calls += 1
        self.seen_messages.append(messages)
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Anything else I can help with?")


CALLER_POSITION = (-27.4698, 153.0251)


def _config(thread: str) -> dict:
    # A located caller: a search with no name needs somewhere to search around, and one with
    # neither a position nor an area is refused before anything is sent.
    return {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: USER,
            "thread_id": thread,
            LOCATION_CONFIG_KEY: CALLER_POSITION,
        }
    }


def _hold_call(business_id: str, location_id: str) -> dict:
    return {
        "name": "hold_create_booking",
        "args": {
            "business_id": business_id,
            "service": "Men's Haircut",
            "staff_name": "Geoffrey",
            "start_at": SLOT.isoformat(),
            "location_id": location_id,
        },
        "id": "call_hold_1",
        "type": "tool_call",
    }


async def _search_then_hold(model: RecordingModel, backend: StubBackend, config: dict, graph):
    """Run the search → hold turn, returning the handles the model was issued so a later resume
    can supply them back (mirrors what a real model does across turns).
    """
    result = await graph.ainvoke({"messages": [], "pending_confirmation": None}, config=config)
    search_reply = next(
        m for m in result["messages"] if getattr(m, "tool_call_id", None) == "call_search_1"
    )
    import json

    providers = json.loads(search_reply.content)
    return providers[0]["business_id"], providers[0]["location_id"]


async def test_tc029_and_tc030_the_gates_internal_record_stays_real_and_is_never_sent_to_a_vendor() -> (
    None
):
    """FR-021a: the pending-confirmation record carries the real hold_id/business_id, and no value
    from that internal record ever appears in anything the (scripted) vendor model was shown.
    """
    backend = StubBackend(now=NOW)
    model = RecordingModel([AIMessage(content="", tool_calls=[SEARCH_CALL])])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    config = _config("u1:tc029")

    biz_handle, loc_handle = await _search_then_hold(model, backend, config, graph)

    model._responses.append(AIMessage(content="", tool_calls=[_hold_call(biz_handle, loc_handle)]))
    result = await graph.ainvoke(
        {
            "messages": caller_picked(_hold_call(biz_handle, loc_handle)),
            "pending_confirmation": None,
        },
        config=config,
    )

    assert "__interrupt__" in result
    state = await graph.aget_state(config)
    pending = state.values["pending_confirmation"]

    # TC-029: the internal record is real, not a handle.
    assert pending["hold_id"] == "hold_0001"
    assert pending["hold_id"] in backend._holds

    # TC-030: capture everything shown to the vendor (every ``ainvoke`` call this whole run) and
    # prove neither the real hold_id nor the real business_id appears in it — the model only ever
    # saw the handle, and the hold_id never reaches it at all (``_hold_content`` withholds it).
    vendor_payload = str(model.seen_messages)
    assert "hold_0001" not in vendor_payload, "the real hold_id must never reach the vendor"
    assert "biz_salon_1" not in vendor_payload, "the real business_id must never reach the vendor"
    assert biz_handle in vendor_payload, "the handle IS expected to have reached the vendor"


async def test_tc031_a_handle_issued_before_an_interrupt_still_resolves_after_resume() -> None:
    """FR-021b: the handle minted in the search turn (before the hold interrupts the graph) must
    still resolve once the interrupted turn resumes with the user's yes.

    Also asserts model CALL COUNTS across the resume (this repo's recorded replay lesson): the
    hold call must run exactly once, not be silently re-issued by a LangGraph replay of the node
    that proposed it.
    """
    backend = StubBackend(now=NOW)
    model = RecordingModel([AIMessage(content="", tool_calls=[SEARCH_CALL])])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)
    config = _config("u1:tc031")

    biz_handle, loc_handle = await _search_then_hold(model, backend, config, graph)
    calls_after_search = model.calls

    model._responses.append(AIMessage(content="", tool_calls=[_hold_call(biz_handle, loc_handle)]))
    await graph.ainvoke(
        {
            "messages": caller_picked(_hold_call(biz_handle, loc_handle)),
            "pending_confirmation": None,
        },
        config=config,
    )
    calls_after_hold_proposed = model.calls
    assert calls_after_hold_proposed == calls_after_search + 1, (
        "proposing the hold must cost exactly one model call"
    )
    assert len(backend._holds) == 1, "the handle must have resolved — a hold now exists"

    # Resume with the user's yes. The interrupt/confirm loop replays the confirm node body on
    # resume (documented in brain/graph.py and exercised in test_gate.py) — assert the call count
    # the commit costs is exactly what a fresh yes should cost, not inflated by a replayed hold
    # proposal re-resolving (or failing to re-resolve) the same handle a second time.
    await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    calls_after_commit = model.calls
    assert calls_after_commit == calls_after_hold_proposed + 1, (
        f"the yes must cost exactly one further model call (the post-commit reply), got "
        f"{calls_after_commit - calls_after_hold_proposed}"
    )

    bookings = await backend.my_bookings(USER)
    assert len(bookings) == 1, "the handle resolved across the resume and the booking committed"
    assert bookings[0].status is BookingStatus.CONFIRMED
    assert bookings[0].business_id == "biz_salon_1"
