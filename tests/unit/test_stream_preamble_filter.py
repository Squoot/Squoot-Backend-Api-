"""The token stream must carry the ANSWER, never the model's think-aloud (FR-018/FR-062).

Regression for the 2026-08-21 voice transcript, where the concierge narrated its own reasoning
aloud — "Let me first check today's date and search for providers", then "Let me check the pricing
and availability at Sharp & Co. Barbers, and also check your existing bookings for clashes" —
five fragments before it said anything the caller could use. The turn loops agent -> gate -> agent
once per tool round, and every pass streamed its preamble straight through to TTS.

These exercise ``_chunk_has_tool_calls``, the predicate the ``/v1/chat`` stream filter is built on,
against the real ``AIMessageChunk`` shapes providers emit.
"""

from __future__ import annotations

from langchain_core.messages import AIMessageChunk

from concierge.api import _chunk_has_tool_calls


def test_plain_reply_is_not_suppressed() -> None:
    """The common case: a conversational answer with no tools must stream normally."""
    assert not _chunk_has_tool_calls(AIMessageChunk(content="What day suits you?"))


def test_parsed_tool_calls_are_detected() -> None:
    chunk = AIMessageChunk(
        content="Let me first check today's date.",
        tool_calls=[{"name": "current_date", "args": {}, "id": "c1", "type": "tool_call"}],
    )
    assert _chunk_has_tool_calls(chunk)


def test_partial_tool_call_chunks_are_detected() -> None:
    """The case that matters: a call is flagged from the FIRST delta, before args finish.

    Providers stream ``tool_call_chunks`` well before ``tool_calls`` is parseable. Waiting for the
    parsed form would let the preamble through in the meantime — which is precisely the bug.
    """
    chunk = AIMessageChunk(
        content="Let me check the pricing",
        tool_call_chunks=[
            {"name": "get_service_pricing", "args": '{"busi', "id": "c2", "index": 0}
        ],
    )
    assert _chunk_has_tool_calls(chunk)


def test_finish_reason_is_a_backstop() -> None:
    """A provider that reports only ``finish_reason`` still gets its preamble suppressed."""
    chunk = AIMessageChunk(
        content="Let me look that up.",
        response_metadata={"finish_reason": "tool_calls"},
    )
    assert _chunk_has_tool_calls(chunk)


def test_text_before_a_late_tool_call_is_caught_by_accumulation() -> None:
    """Text arrives first, the tool call second — the accumulated message must still be suppressed.

    DeepSeek streams the preamble's words before the tool call appears. The filter therefore tests
    the ACCUMULATED chunk, not each delta: judging deltas individually would emit the narration and
    only then discover it was a tool call, which is unrecoverable once spoken.
    """
    first = AIMessageChunk(content="Let me first check today's date")
    assert not _chunk_has_tool_calls(first)

    second = AIMessageChunk(
        content=" and search for providers.",
        tool_call_chunks=[{"name": "current_date", "args": "{}", "id": "c3", "index": 0}],
    )
    accumulated = first + second
    assert _chunk_has_tool_calls(accumulated), "the whole reply must be withheld once a call shows"
