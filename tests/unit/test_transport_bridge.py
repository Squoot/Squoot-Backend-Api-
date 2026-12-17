"""The brain bridge (#3) — a fake ASGI SSE server stands in for ``/v1/chat``; no AWS, no network.

Covers the sub-issue's Definition of Done: TC-001 (shared ``session_id``), TC-002 (ordinary
turn payload, no voice-specific field), TC-018 (mid-turn stream drop is a distinct outcome, no
retry, no hang), cancellation mid-stream, and all six event types parsing correctly.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from concierge.transport.bridge import (
    BrainBridge,
    BridgeEvent,
    EventType,
    StreamDropped,
)

# ---------------------------------------------------------------------------------------------
# A minimal fake ASGI app that speaks the exact SSE wire format ``api/events.py::sse`` produces:
# ``event: <type>\r\ndata: <json>\r\n\r\n`` per frame. Kept dependency-free (no sse-starlette) so
# this test exercises the bridge's own parser against the literal bytes the real server emits.
# ---------------------------------------------------------------------------------------------


def _sse_bytes(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\r\ndata: {json.dumps(data)}\r\n\r\n".encode()


class FakeChatApp:
    """Records every request it receives and streams a scripted sequence of SSE frames back.

    ``responses`` is a queue of "what to send for the next request" — either a list of raw byte
    chunks to stream (a normal or truncated turn), or an exception instance to raise mid-stream
    (simulating a dropped connection).
    """

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.scripts: list[list[bytes] | BaseException] = []

    def script_frames(self, *frames: bytes) -> None:
        self.scripts.append(list(frames))

    def script_drop(self, exc: BaseException) -> None:
        self.scripts.append(exc)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        assert scope["type"] == "http"
        body = b""
        while True:
            message = await receive()
            body += message.get("body", b"")
            if not message.get("more_body"):
                break

        headers = {k.decode(): v.decode() for k, v in scope["headers"]}
        self.requests.append(
            {
                "path": scope["path"],
                "headers": headers,
                "json": json.loads(body) if body else None,
            }
        )

        script = self.scripts.pop(0) if self.scripts else []

        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/event-stream")],
            }
        )

        if isinstance(script, BaseException):
            # Simulate a mid-stream connection drop: send a partial frame, then blow up before
            # the ASGI response completes. httpx surfaces this as a stream/transport error.
            await send(
                {
                    "type": "http.response.body",
                    "body": _sse_bytes("token", {"text": "partial"}),
                    "more_body": True,
                }
            )
            raise script

        for chunk in script:
            await send({"type": "http.response.body", "body": chunk, "more_body": True})
        await send({"type": "http.response.body", "body": b"", "more_body": False})


def _bridge(app: FakeChatApp, **kwargs: Any) -> BrainBridge:
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://brain.test")
    return BrainBridge("http://brain.test", client=client, **kwargs)


async def _collect(bridge: BrainBridge, **kwargs: Any) -> list[BridgeEvent]:
    return [event async for event in bridge.iter_turn(**kwargs)]


# --- TC-002: ordinary turn payload, no voice-specific field --------------------------------------


async def test_message_turn_posts_ordinary_chat_request_payload() -> None:
    app = FakeChatApp()
    app.script_frames(_sse_bytes("done", {"session_id": "s1"}))
    bridge = _bridge(app)

    await _collect(bridge, session_id="s1", bearer_token="tok123", message="book a haircut")

    assert len(app.requests) == 1
    req = app.requests[0]
    assert req["path"] == "/v1/chat"
    # Exactly the ChatRequest shape — session_id + message. No voice-specific field anywhere.
    assert req["json"] == {"session_id": "s1", "message": "book a haircut"}
    assert req["headers"]["authorization"] == "Bearer tok123"


_BOOK = {
    "version": "1.0",
    "action": {
        "name": "confirm",
        "surfaceId": "confirm-h1",
        "sourceComponentId": "root",
        "timestamp": "2026-11-22T10:00:00Z",
        "context": {"hold_id": "h1", "confirmed": True},
    },
}


async def test_tap_turn_posts_the_a2ui_action_not_message() -> None:
    """`concierge-agent-ui` FR-005: a tap goes to the brain as the A2UI action, unread."""
    app = FakeChatApp()
    app.script_frames(_sse_bytes("done", {"session_id": "s1"}))
    bridge = _bridge(app)

    await _collect(bridge, session_id="s1", bearer_token="tok", a2ui_action=_BOOK)

    assert app.requests[0]["json"] == {"session_id": "s1", "a2ui_action": _BOOK}


async def test_capabilities_ride_the_body_when_known() -> None:
    """FR-004: the app's renderer capabilities go with the turn, and only when known."""
    caps = {"1.0": {"supportedCatalogIds": ["squoot.concierge.v1"]}}
    app = FakeChatApp()
    app.script_frames(_sse_bytes("done", {"session_id": "s1"}), _sse_bytes("done", {}))
    bridge = _bridge(app)

    await _collect(bridge, session_id="s1", bearer_token="t", message="hi", a2ui_capabilities=caps)

    assert app.requests[0]["json"] == {
        "session_id": "s1",
        "message": "hi",
        "a2ui_capabilities": caps,
    }


async def test_exactly_one_of_message_or_a2ui_action_is_required() -> None:
    bridge = _bridge(FakeChatApp())

    with pytest.raises(ValueError):
        await _collect(bridge, session_id="s1", bearer_token="t")  # neither

    with pytest.raises(ValueError):
        await _collect(
            bridge, session_id="s1", bearer_token="t", message="hi", a2ui_action=_BOOK
        )  # both


def test_voice_modality_header_is_sent_client_side_only() -> None:
    """The bridge MAY send X-Modality: voice (falls out naturally) — server-side handling is #4."""
    app = FakeChatApp()
    app.script_frames(_sse_bytes("done", {"session_id": "s1"}))
    bridge = _bridge(app)

    asyncio.run(_collect(bridge, session_id="s1", bearer_token="t", message="hi"))

    assert app.requests[0]["headers"]["x-modality"] == "voice"


def test_a_known_location_rides_a_header_and_leaves_the_body_alone() -> None:
    """TC-002 still holds with a location: the BODY stays exactly ``ChatRequest``-shaped.

    That is why this is a header at all. The body is the turn; location is per-session context, the
    same argument that already put ``X-Modality`` there. A body field would make the voice bridge's
    payload diverge from the text client's, which FR-002 forbids.
    """
    app = FakeChatApp()
    app.script_frames(_sse_bytes("done", {"session_id": "s1"}))
    bridge = _bridge(app)

    asyncio.run(
        _collect(
            bridge,
            session_id="s1",
            bearer_token="t",
            message="find me a barber",
            user_location=(-27.4698, 153.0251),
        )
    )

    request = app.requests[0]
    assert request["headers"]["x-user-location"] == "-27.4698,153.0251"
    assert request["json"] == {"session_id": "s1", "message": "find me a barber"}


def test_an_unknown_location_sends_no_header_at_all() -> None:
    """Absent means absent — not an empty string or a sentinel the server must decode.

    A caller who declines the browser prompt should be indistinguishable, on the wire, from a text
    client that has no concept of location.
    """
    app = FakeChatApp()
    app.script_frames(_sse_bytes("done", {"session_id": "s1"}))
    bridge = _bridge(app)

    asyncio.run(_collect(bridge, session_id="s1", bearer_token="t", message="hi"))

    assert "x-user-location" not in app.requests[0]["headers"]


def test_the_greeted_header_is_sent_only_when_the_caller_asks() -> None:
    """Left off, the brain's greeting is the only one; the realtime path asks for it, because it
    greets for itself (2026-10-09: "Hi Ann" twice in one breath)."""
    app = FakeChatApp()
    app.script_frames(_sse_bytes("done", {"session_id": "s1"}))
    app.script_frames(_sse_bytes("done", {"session_id": "s1"}))
    bridge = _bridge(app)

    async def _both() -> None:
        await _collect(bridge, session_id="s1", bearer_token="t", message="hi")
        await _collect(bridge, session_id="s1", bearer_token="t", message="hi", voice_greeted=True)

    asyncio.run(_both())

    assert "x-voice-greeted" not in app.requests[0]["headers"]
    assert app.requests[1]["headers"]["x-voice-greeted"] == "true"


# --- TC-001: same session_id the text client would use -------------------------------------------


async def test_same_session_id_is_forwarded_verbatim_for_thread_sharing() -> None:
    """FR-001: the bridge does not derive/rewrite thread_id — it forwards the caller's session_id
    unchanged, which is exactly the identity ``/v1/chat`` uses to compute the shared graph thread
    (``memory.thread_id``). A live end-to-end history check needs a real brain (Bedrock-gated); this
    asserts the structural precondition instead — the same session_id used by a hypothetical text
    turn is the one this bridge places in the wire payload, unmodified.
    """
    app = FakeChatApp()
    app.script_frames(_sse_bytes("done", {"session_id": "shared-session-42"}))
    bridge = _bridge(app)

    text_client_session_id = "shared-session-42"
    await _collect(
        bridge, session_id=text_client_session_id, bearer_token="t", message="continue by voice"
    )

    assert app.requests[0]["json"]["session_id"] == text_client_session_id


# --- All six event types parse, action/confirm share payload shape -------------------------------


async def test_all_six_event_types_parse() -> None:
    app = FakeChatApp()
    app.script_frames(
        _sse_bytes("token", {"text": "Sure, "}),
        _sse_bytes("tool_activity", {"tool": "search_providers", "node": "tools"}),
        _sse_bytes("action", {"type": "a2ui", "data": {"messages": [{"version": "1.0"}]}}),
        _sse_bytes("action", {"type": "a2ui", "data": {"messages": []}}),
        _sse_bytes("confirm", {"hold_id": "h1", "summary": "..."}),
        _sse_bytes("done", {"session_id": "s1"}),
    )
    bridge = _bridge(app)

    events = await _collect(bridge, session_id="s1", bearer_token="t", message="find a salon")

    assert [e.type for e in events] == [
        EventType.TOKEN,
        EventType.TOOL_ACTIVITY,
        EventType.ACTION,
        EventType.ACTION,
        EventType.CONFIRM,
        EventType.DONE,
    ]
    assert events[0].data == {"text": "Sure, "}
    assert events[1].data == {"tool": "search_providers", "node": "tools"}

    # Cards are passed on unread; the gate's own event is separate (`concierge-agent-ui` FR-042).
    assert events[2].data == {"type": "a2ui", "data": {"messages": [{"version": "1.0"}]}}
    assert events[4].data == {"hold_id": "h1", "summary": "..."}


async def test_error_event_parses_and_counts_as_terminal() -> None:
    app = FakeChatApp()
    app.script_frames(_sse_bytes("error", {"message": "the concierge hit an error on this turn"}))
    bridge = _bridge(app)

    events = await _collect(bridge, session_id="s1", bearer_token="t", message="hi")

    assert events[-1].type == EventType.ERROR
    assert events[-1].data == {"message": "the concierge hit an error on this turn"}


async def test_sse_ping_comment_lines_are_ignored() -> None:
    """``EventSourceResponse(ping=15)`` sends ``: ping`` comment lines — must not break parsing."""
    app = FakeChatApp()
    app.script_frames(
        b": ping\r\n\r\n",
        _sse_bytes("token", {"text": "hi"}),
        b": ping\r\n\r\n",
        _sse_bytes("done", {"session_id": "s1"}),
    )
    bridge = _bridge(app)

    events = await _collect(bridge, session_id="s1", bearer_token="t", message="hi")

    assert [e.type for e in events] == [EventType.TOKEN, EventType.DONE]


# --- TC-018: mid-turn stream drop --------------------------------------------------------------


async def test_mid_turn_transport_error_raises_stream_dropped_not_hang() -> None:
    app = FakeChatApp()
    app.script_drop(httpx.ReadError("connection reset"))
    bridge = _bridge(app)

    with pytest.raises(StreamDropped) as exc_info:
        await _collect(bridge, session_id="s-drop", bearer_token="t", message="book a haircut")

    assert exc_info.value.session_id == "s-drop"
    assert exc_info.value.__cause__ is not None

    # No retry: exactly one POST was issued for the dropped turn.
    assert len(app.requests) == 1


async def test_stream_ending_without_a_terminal_event_raises_stream_dropped() -> None:
    """The connection can close cleanly (no exception) but still short of done/error — e.g. a
    server crash after headers but before it finishes writing. This must not be mistaken for a
    normal completion.
    """
    app = FakeChatApp()
    app.script_frames(_sse_bytes("token", {"text": "partial reply, then silence"}))
    bridge = _bridge(app)

    with pytest.raises(StreamDropped):
        await _collect(bridge, session_id="s-trunc", bearer_token="t", message="hi")

    assert len(app.requests) == 1


async def test_read_timeout_on_a_silent_stall_raises_stream_dropped_not_indefinite_wait() -> None:
    """FR-018: a stall (no bytes at all) must end via the read timeout, never hang forever.

    ``httpx.ASGITransport`` has no real socket, so it never engages httpx's read-timeout logic — an
    in-process app that never yields just blocks forever with no timeout ever firing. This needs a
    real loopback server so the read actually times out at the transport level.
    """
    import threading

    import uvicorn

    async def _never_responds(scope: dict[str, Any], receive: Any, send: Any) -> None:
        assert scope["type"] == "http"
        while True:
            message = await receive()
            if not message.get("more_body"):
                break
        await asyncio.sleep(3600)  # never sends a response — simulates a silent stall

    config = uvicorn.Config(_never_responds, host="127.0.0.1", port=0, log_level="critical")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(200):
            if server.started:
                break
            await asyncio.sleep(0.01)
        assert server.started
        port = server.servers[0].sockets[0].getsockname()[1]

        bridge = BrainBridge(f"http://127.0.0.1:{port}", read_timeout=0.2)
        try:
            with pytest.raises(StreamDropped):
                await _collect(bridge, session_id="s-stall", bearer_token="t", message="hi")
        finally:
            await bridge.aclose()
    finally:
        server.should_exit = True
        thread.join(timeout=5)


async def test_the_bridge_and_the_delegation_give_up_on_a_slow_turn_together() -> None:
    """Built as the runner builds it. 2026-10-08: a 35s brain turn was dropped at 30s while its
    answer was still coming; both budgets moved to 45s, and one must never undercut the other."""
    from concierge.transport.delegation import DEFAULT_DELEGATION_TIMEOUT_SECONDS

    bridge = BrainBridge("http://brain.test")
    try:
        assert bridge._client.timeout.read == DEFAULT_DELEGATION_TIMEOUT_SECONDS == 45.0
    finally:
        await bridge.aclose()


async def test_error_http_status_raises_stream_dropped() -> None:
    async def _http_500(scope: dict[str, Any], receive: Any, send: Any) -> None:
        while True:
            message = await receive()
            if not message.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 500, "headers": []})
        await send({"type": "http.response.body", "body": b"boom", "more_body": False})

    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_http_500), base_url="http://brain.test"
    )
    bridge = BrainBridge("http://brain.test", client=client)

    with pytest.raises(StreamDropped):
        await _collect(bridge, session_id="s1", bearer_token="t", message="hi")


# --- Cancellation mid-stream ---------------------------------------------------------------------


async def test_cancelling_the_consuming_task_aborts_the_stream_cleanly() -> None:
    """Barge-in (#7) cancels an in-flight turn. Cancelling the task awaiting ``iter_turn`` must
    unwind without hanging, without raising something other than CancelledError, and without
    requiring any extra cleanup call.
    """
    app = FakeChatApp()
    app.script_frames(
        _sse_bytes("token", {"text": "one"}),
        _sse_bytes("token", {"text": "two"}),
        _sse_bytes("token", {"text": "three"}),
        _sse_bytes("done", {"session_id": "s1"}),
    )
    bridge = _bridge(app)

    seen: list[BridgeEvent] = []
    started = asyncio.Event()

    async def _consume() -> None:
        async for event in bridge.iter_turn(session_id="s1", bearer_token="t", message="hi"):
            seen.append(event)
            started.set()
            await asyncio.sleep(3600)  # never reached again after the first event + cancel

    task = asyncio.create_task(_consume())
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert len(seen) == 1  # stopped after the first frame, not after the whole scripted sequence


async def test_breaking_out_of_the_async_for_loop_releases_the_stream() -> None:
    """Cancellation can also be a plain ``break`` — no explicit close call needed by the caller."""
    app = FakeChatApp()
    app.script_frames(
        _sse_bytes("token", {"text": "one"}),
        _sse_bytes("token", {"text": "two"}),
        _sse_bytes("done", {"session_id": "s1"}),
    )
    bridge = _bridge(app)

    seen: list[BridgeEvent] = []
    async for event in bridge.iter_turn(session_id="s1", bearer_token="t", message="hi"):
        seen.append(event)
        break

    assert len(seen) == 1

    # The bridge/client must still be usable afterwards — nothing leaked/left half-closed.
    app.script_frames(_sse_bytes("done", {"session_id": "s2"}))
    more = await _collect(bridge, session_id="s2", bearer_token="t", message="hi again")
    assert more[-1].type == EventType.DONE


# --- No branching on tool names / no confirm classification (INV-001, FR-008) ---------------------


async def test_bridge_does_not_alter_or_classify_action_or_confirm_payloads() -> None:
    """The bridge must pass tool_activity/action/confirm payloads through byte-for-byte-equivalent
    (as parsed JSON) — no re-keying, no added/removed fields, no interpretation of tool names.
    """
    tool_payload = {"tool": "hold_create_booking", "node": "tools", "extra_field": [1, 2, 3]}
    confirm_payload = {"hold_id": "h9", "summary": "haircut with Geoffrey", "confirmed": None}
    app = FakeChatApp()
    app.script_frames(
        _sse_bytes("tool_activity", tool_payload),
        _sse_bytes("confirm", confirm_payload),
        _sse_bytes("done", {"session_id": "s1"}),
    )
    bridge = _bridge(app)

    events = await _collect(bridge, session_id="s1", bearer_token="t", message="book a haircut")

    tool_event = next(e for e in events if e.type == EventType.TOOL_ACTIVITY)
    confirm_event = next(e for e in events if e.type == EventType.CONFIRM)
    assert tool_event.data == tool_payload
    assert confirm_event.data == confirm_payload


async def test_the_history_recorded_header_is_sent_only_when_the_caller_records_itself() -> None:
    """The brain writes a voice call's history unless told the voice stage already does (#270)."""
    app = FakeChatApp()
    app.script_frames(_sse_bytes("done", {"session_id": "s1"}))
    app.script_frames(_sse_bytes("done", {"session_id": "s1"}))
    bridge = _bridge(app)

    await _collect(bridge, session_id="s1", bearer_token="t", message="hi")
    await _collect(bridge, session_id="s1", bearer_token="t", message="yes", history_recorded=True)

    assert "x-history-recorded" not in app.requests[0]["headers"]
    assert app.requests[1]["headers"]["x-history-recorded"] == "true"


async def test_a_gate_answer_tells_the_brain_the_voice_stage_records_it() -> None:
    """`submit_gate_answer` is not delegated (it may carry consent), so it says so another way."""
    from concierge.transport.gate_answer import _run_gate_answer

    from .test_location_chain import _CapturingBridge

    bridge = _CapturingBridge()
    await _run_gate_answer(
        bridge=bridge,  # type: ignore[arg-type]
        session_id="s1",
        bearer_token="t",
        verbatim_answer="yes",
        previous_turn_interrupted=False,
        user_location=None,
    )

    assert bridge.calls[0]["history_recorded"] is True
    assert not bridge.calls[0].get("delegated")
