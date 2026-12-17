"""Two ``/v1/chat`` usages the Go voice gateway starts relying on, already supported and pinned here
(``brain-voice-warm-path`` FR-020, FR-021, EC-015, EC-016; TC-021, TC-022).

Sent as the gateway sends them: straight to ``/v1/chat`` over HTTP, voice modality, greeted, with
the caller's bearer. The brain is the real graph and gate over a scripted streaming model.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.api import create_app
from concierge.brain.graph import build_graph
from concierge.memory import thread_id
from concierge.tools.backend import StubBackend
from concierge.tools.principal import Principal

from ._a2ui import CAPS, book
from ._warm_path import jwt
from .test_conversation_log_agents import StreamingScriptedModel

NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
HOLD_CALL = {
    "name": "hold_create_booking",
    "args": {
        "business_id": "biz_salon_1",
        "service": "Men's Haircut",
        "staff_name": "Geoffrey",
        "start_at": (NOW + timedelta(hours=3)).isoformat(),
        "location_id": "loc_bne_valley",
    },
    "id": "call_hold_1",
    "type": "tool_call",
}
BOOKED = "You're booked with Geoffrey at three."
# What the gateway sends with every delegated turn and tap (squoot_voice brain/brain.go).
GATEWAY = {"X-Modality": "voice", "X-Voice-Greeted": "true"}


class _Brain:
    def __init__(self, replies: list[AIMessage]) -> None:
        self.backend = StubBackend(now=NOW)
        model = StreamingScriptedModel(replies=replies)
        self.graph = build_graph(
            self.backend, checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
        )
        self.app = create_app(graph=self.graph, backend=self.backend)

    async def post(
        self, body: dict[str, Any], *, caller: str = "u1", headers: dict[str, str] | None = None
    ) -> list[tuple[str, dict[str, Any]]]:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://brain.test"
        ) as client:
            response = await client.post(
                "/v1/chat",
                headers={"Authorization": f"Bearer {jwt(caller)}", **(headers or GATEWAY)},
                json=body,
            )
        assert response.status_code == 200
        events: list[tuple[str, dict[str, Any]]] = []
        name = None
        for line in response.text.splitlines():
            if line.startswith("event:"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and name:
                events.append((name, json.loads(line.split(":", 1)[1].strip())))
                name = None
        return events

    async def armed(self, caller: str, session: str) -> bool:
        config = {"configurable": {"thread_id": thread_id(caller, session)}}
        return bool((await self.graph.aget_state(config)).interrupts)

    async def messages(self, caller: str, session: str) -> list[Any]:
        config = {"configurable": {"thread_id": thread_id(caller, session)}}
        return list((await self.graph.aget_state(config)).values.get("messages") or [])

    async def booked(self, caller: str = "u1") -> int:
        return len(await self.backend.my_bookings(Principal(user_id=caller)))


def _cleared(hold: str) -> tuple[str, dict[str, Any]]:
    """The ``deleteSurface`` that takes ``hold``'s confirm card down (`concierge-agent-ui`
    FR-014, FR-021)."""
    return (
        "action",
        {
            "type": "a2ui",
            "data": {
                "messages": [{"version": "1.0", "deleteSurface": {"surfaceId": f"confirm-{hold}"}}]
            },
        },
    )


async def test_a_voice_tap_resumes_only_the_hold_it_names() -> None:
    """FR-020, EC-015: with hold A armed on a voice thread, a tap naming hold B resumes nothing
    and answers card B cleared, then done; a tap naming A answers A's gate."""
    brain = _Brain([AIMessage(content="", tool_calls=[HOLD_CALL]), AIMessage(content=BOOKED)])
    conversation = str(uuid.uuid4())

    asked = await brain.post({"session_id": conversation, "message": "book a haircut at three"})
    [hold_a] = [data["hold_id"] for name, data in asked if name == "confirm"]

    stale = await brain.post(
        {"session_id": conversation, "a2ui_action": book("hold-b"), "a2ui_capabilities": CAPS}
    )
    assert stale == [_cleared("hold-b"), ("done", {"session_id": conversation})]
    assert await brain.armed("u1", conversation), "gate A is still armed"
    assert await brain.booked() == 0

    answered = await brain.post({"session_id": conversation, "a2ui_action": book(hold_a)})
    assert answered[-1][0] == "done"
    assert not await brain.armed("u1", conversation)
    assert await brain.booked() == 1


async def test_a_tap_naming_a_hold_with_no_gate_armed_resumes_nothing() -> None:
    """FR-020: no gate armed at all, and a tap naming a hold: nothing resumed, the card cleared."""
    brain = _Brain([AIMessage(content="Anything else?")])
    conversation = str(uuid.uuid4())

    events = await brain.post(
        {"session_id": conversation, "a2ui_action": book("hold-gone"), "a2ui_capabilities": CAPS}
    )

    assert events == [_cleared("hold-gone"), ("done", {"session_id": conversation})]
    assert await brain.booked() == 0
    assert await brain.messages("u1", conversation) == []


async def test_a_gateway_session_id_keys_the_thread_by_caller() -> None:
    """FR-021, EC-016: the gateway's conversation id as the session id keys the thread with the
    verified caller. Voice and text turns of one caller on it share one thread; a second caller
    sending the same id has a thread of their own."""
    brain = _Brain(
        [AIMessage(content="Hello."), AIMessage(content="Typed back."), AIMessage(content="Hi.")]
    )
    conversation = f"conv_{uuid.uuid4().hex}"

    await brain.post({"session_id": conversation, "message": "hello"})
    await brain.post(
        {"session_id": conversation, "message": "typing now"}, headers={"X-Modality": "text"}
    )
    await brain.post({"session_id": conversation, "message": "hello"}, caller="u2")

    one = await brain.messages("u1", conversation)
    other = await brain.messages("u2", conversation)
    assert thread_id("u1", conversation) == f"u1:{conversation}"
    assert [m.content for m in one] == ["hello", "Hello.", "typing now", "Typed back."]
    assert [m.content for m in other] == ["hello", "Hi."]
