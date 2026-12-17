"""The end-of-conversation signal: `end_call` (brain) -> `hangup` (wire) -> EndFrame (transport).

Built 2026-08-21. Before it there was no way for a call to END: a caller saying "no thanks, that's
it, goodbye" was answered with "is there anything else I can help with?" and the session stayed
open until the duration cap expired.

Three properties are pinned here, each of which has a way of silently regressing:

1. The tool exists, is offered to the model, and fails closed like every other tool.
2. The wire signal is emitted from the tool's RESULT, not from the model's intent to call it.
3. It is emitted AFTER the farewell text, not when the tool runs — the ordering bug this design
   had to be built around (see `test_the_signal_is_deferred_to_the_end_of_the_stream`).

The transport half — that the EndFrame follows the spoken farewell rather than overtaking it —
is pinned in `test_transport_bridge_processor.py`.
"""

from __future__ import annotations

import inspect

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from concierge.api import _requests_end_call, _stream_turn
from concierge.api.events import EventType
from concierge.tools import SIDE_EFFECTING_TOOLS, build_tools
from concierge.tools.backend import StubBackend


def _tool(name: str):
    return {t.name: t for t in build_tools(StubBackend())}[name]


# --- the tool -----------------------------------------------------------------------------------


def test_the_model_is_offered_a_way_to_end_the_call() -> None:
    assert "end_call" in {t.name for t in build_tools(StubBackend())}


def test_ending_a_call_is_not_a_gated_write() -> None:
    """Ending a conversation books nothing, so it must not sit behind the confirm gate.

    If it were gated, saying goodbye would trigger "shall I go ahead and end the call?" — a
    confirmation prompt for the one action nobody needs to confirm.
    """
    assert "end_call" not in SIDE_EFFECTING_TOOLS


async def test_it_still_refuses_without_a_verified_principal() -> None:
    """FR-012 — fails closed with every other tool.

    Ending a session is not a booking side-effect, but a turn running without a verified principal
    is a system fault, and no tool should be the one that answers anyway.
    """
    with pytest.raises(PermissionError):
        await _tool("end_call").ainvoke({}, config={"configurable": {}})


def test_it_takes_no_model_supplied_arguments() -> None:
    """Nothing for the model to get wrong, and nothing identity-shaped to smuggle in (INV-001)."""
    assert _tool("end_call").args == {}


# --- the wire signal ----------------------------------------------------------------------------


def _tool_result(name: str, content: str) -> ToolMessage:
    return ToolMessage(content=content, name=name, tool_call_id="c1")


def test_a_successful_end_call_result_requests_the_hangup() -> None:
    assert _requests_end_call({"messages": [_tool_result("end_call", '{"ended": true}')]})


def test_another_tools_result_does_not() -> None:
    assert not _requests_end_call({"messages": [_tool_result("my_bookings", "[]")]})


def test_a_refused_end_call_does_not_hang_up() -> None:
    """Read the RESULT, never the intent.

    A tool call the gate refused (over its write budget, tool disabled) still appears in the
    message history as a call. Hanging up on that would end the session on a turn where the caller
    never got an answer — the worst possible moment to drop the line.
    """
    refusal = _tool_result("end_call", "that tool is disabled right now")
    assert not _requests_end_call({"messages": [refusal]})


def test_a_model_intending_to_end_the_call_is_not_enough() -> None:
    """An AIMessage carrying the tool CALL is not a result, and must not trigger the hangup."""
    intent = AIMessage(
        content="",
        tool_calls=[{"name": "end_call", "args": {}, "id": "c1"}],
    )
    assert not _requests_end_call({"messages": [intent]})


def test_a_non_dict_update_is_ignored() -> None:
    assert not _requests_end_call(None)
    assert not _requests_end_call("done")


# --- the ordering, which is the whole design ----------------------------------------------------


def test_the_signal_is_deferred_to_the_end_of_the_stream() -> None:
    """The bug this design exists to avoid, pinned by inspection.

    `end_call` is a READ tool: the graph runs it in the gate node and loops back to `agent`, which
    only THEN generates the farewell. So the tool result — and any hangup emitted from it — arrives
    BEFORE the words the caller is meant to hear. Emitting on sight would hang up on a silent line.

    Asserted structurally rather than behaviourally because the failure is one of ORDER within a
    single SSE stream, and `ScriptedModel` returns a plain `AIMessage`, which LangGraph's
    `messages` stream mode never yields as chunks — so a scripted end-to-end turn produces no token
    events to be ordered against. What can be checked exactly is that the emission does not live in
    the per-update helper (where the tool result is handled) but in the stream's tail.
    """
    source = inspect.getsource(_stream_turn)
    emission = f"EventType.{EventType.HANGUP.name}"

    assert source.count(emission) == 1, (
        "expected exactly one hangup emission in the stream; more than one reintroduces the "
        "risk of emitting it at the tool result"
    )
    # It must come after the safety flush that releases any remaining buffered text...
    assert source.index("Safety flush") < source.index(emission)
    # ...and before the DONE that ENDS THIS PATH, so a client that stops reading at DONE still
    # receives it. `rindex`, not `index`: the function has an earlier DONE on the unheard-gate
    # early return (which emits no hangup and returns before the flush), and anchoring on that one
    # would compare against a branch this signal never reaches.
    assert source.index(emission) < source.rindex("EventType.DONE")


def test_the_helper_that_sees_the_tool_result_does_not_emit_anything() -> None:
    """The companion assertion: detection and emission stay separate.

    `_requests_end_call` runs where the tool result lands — the exact place the signal must NOT be
    emitted. It returns a bool and nothing else.
    """
    source = inspect.getsource(_requests_end_call)
    assert "sse(" not in source
    assert "yield" not in source
