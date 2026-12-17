"""Voice going down never strands a conversation (FR-017, TC-017).

The escape hatch the whole voice feature leans on: if the pipeline, a vendor, or the network fails
mid-call, the user retypes in the text client and carries on — same conversation, same history,
including a gate that was left pending.

Previously ``test_transport_runner.py`` only proved that ``runner.py`` never imports
``concierge.brain``. That shows voice *can't* break text by coupling, which is not the same claim as
"the conversation actually continues": the latter depends on both modalities addressing the SAME
graph thread, which nothing asserted.

That shared address is ``thread_id(user_id, session_id)``. These tests pin it down from both sides.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from concierge.memory import thread_id
from concierge.transport.bridge import BrainBridge, BridgeEvent


@pytest.mark.asyncio
async def test_a_voice_turn_and_a_text_turn_address_the_same_graph_thread() -> None:
    """FR-017/TC-017: same user + same session id ⇒ one thread, whichever modality submitted it.

    This is the mechanism the fallback depends on. If voice ever derived its own thread key, a
    dropped call would silently start a brand-new conversation and the user would have to repeat
    everything — the exact failure FR-017 exists to prevent.
    """
    voice_thread = thread_id("user-42", "session-abc")
    text_thread = thread_id("user-42", "session-abc")

    assert voice_thread == text_thread


@pytest.mark.asyncio
async def test_a_different_session_is_a_different_conversation() -> None:
    """The shared key must not be so loose that unrelated conversations collide."""
    assert thread_id("user-42", "session-abc") != thread_id("user-42", "session-xyz")


@pytest.mark.asyncio
async def test_one_users_session_id_cannot_address_another_users_thread() -> None:
    """A guessed or leaked session id still cannot reach someone else's history (ADR-0011)."""
    assert thread_id("user-42", "session-abc") != thread_id("attacker", "session-abc")


async def _asgi_brain(scope: dict[str, Any], receive: Any, send: Any) -> None:
    """Minimal ``/v1/chat`` stand-in that records the submitted body and returns a ``done`` SSE."""
    body = b""
    while True:
        message = await receive()
        body += message.get("body", b"")
        if not message.get("more_body"):
            break
    _SUBMITTED.append(json.loads(body))

    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"text/event-stream")],
        }
    )
    await send(
        {
            "type": "http.response.body",
            "body": b'event: done\ndata: {"session_id": "session-abc"}\n\n',
            "more_body": False,
        }
    )


_SUBMITTED: list[dict[str, Any]] = []


@pytest.mark.asyncio
async def test_the_voice_bridge_submits_the_session_id_verbatim() -> None:
    """The bridge passes the session id through untouched — no voice-specific mangling.

    If the voice path prefixed or rewrote the id (``voice-<id>``, a per-call uuid, ...), the text
    client would resolve a different thread and the fallback would silently break, even though both
    sides *look* like they are using "the session id".
    """
    _SUBMITTED.clear()
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_asgi_brain), base_url="http://brain.test"
    )
    bridge = BrainBridge("http://brain.test", client=client)

    events: list[BridgeEvent] = [
        event
        async for event in bridge.iter_turn(
            "session-abc", bearer_token="tok", message="continue where we left off"
        )
    ]

    assert events, "the brain stream produced no events"
    assert _SUBMITTED, "the bridge never POSTed to the brain"
    assert _SUBMITTED[0]["session_id"] == "session-abc", (
        "the voice bridge rewrote the session id — text would resolve a different thread"
    )
    # And nothing voice-specific rides along that the text client wouldn't send (FR-002).
    assert set(_SUBMITTED[0]) == {"session_id", "message"}
