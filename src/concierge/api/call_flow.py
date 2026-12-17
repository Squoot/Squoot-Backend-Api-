"""The brain's steps of a call (``observability/call_flow.py``): what a turn did with the gate, and
how each tool it ran went.

Read from outside the graph's nodes, for the reason ``_record_tool_events`` gives: LangGraph replays
a node on resume, so a step logged inside ``confirm`` would be logged again on every replay. The
gate's verdict is therefore taken here, from the answer the turn resumes it with, by the same
decision the ``confirm`` node applies to it (``_decide``: the realtime agent's own words are neither
a yes nor a no); tool spans come from LangChain's tool callbacks, which fire once per tool run; and
the hold's own outcomes (committed, released, unknown) are reported by the capabilities that
produce them, once each, after the interrupt loop.
"""

from __future__ import annotations

import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler

from concierge.observability.conversation_log import ConversationRecorder

__all__ = ["ToolFlowCallbacks", "gate_hold_id", "record_gate_verdict"]


def gate_hold_id(interrupts: Any) -> str | None:
    """The hold a pending gate asks about, from the graph's interrupts."""
    try:
        value = interrupts[0].value
    except (IndexError, TypeError, AttributeError):
        return None
    hold_id = value.get("hold_id") if isinstance(value, dict) else None
    return str(hold_id) if hold_id else None


def record_gate_verdict(
    recorder: ConversationRecorder,
    answer: Any,
    *,
    tapped: bool,
    hold_id: str | None,
    action: str | None = None,
) -> None:
    """``gate_verdict`` for the answer this turn resumes the gate with, and ``hold_declined`` for a
    no. Never raises: the turn must not fail for its record.

    ``reason`` names the rule that decided it (``decide_with_reason``: ``delegated``, ``empty``,
    ``qualified_tail``, ``long_no_consent``, …) and ``words_chars`` how long the answer's words
    were — never the words (FR-018). On 2026-11-27 a spoken answer was judged unclear and nothing
    said why. ``action`` is the held one, so the record judges a cancel gate's "cancel it" as
    ``confirm`` does."""
    try:
        from concierge.brain.graph import Confirmation, _answer_text, decide_with_reason

        verdict, reason = decide_with_reason(answer, action)
        words_chars = len(_answer_text(answer).strip())
    except Exception:
        return
    recorder.flow(
        "gate_verdict",
        verdict=verdict.value.lower(),
        via="tap" if tapped else "words",
        hold_id=hold_id,
        reason=reason,
        words_chars=words_chars,
    )
    if verdict is Confirmation.NO:
        recorder.flow("hold_declined", hold_id=hold_id)


class ToolFlowCallbacks(AsyncCallbackHandler):
    """``tool_start``/``tool_end`` for each tool the turn runs, and ``hold_proposed`` for a hold
    tool that returned a proposal. Names, ids and timings only — never arguments or results."""

    run_inline = True

    def __init__(self, recorder: ConversationRecorder) -> None:
        self._recorder = recorder
        self._runs: dict[UUID, tuple[str, str | None, float]] = {}

    async def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = str((serialized or {}).get("name") or kwargs.get("name") or "")
        tool_call_id = kwargs.get("tool_call_id")
        self._runs[run_id] = (name, tool_call_id, time.monotonic())
        self._recorder.flow("tool_start", tool=name, tool_call_id=tool_call_id)

    async def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        name, tool_call_id, started = self._runs.pop(run_id, ("", None, time.monotonic()))
        artifact = getattr(output, "artifact", None)
        hold_id = artifact.get("hold_id") if isinstance(artifact, dict) else None
        outcome = "ok"
        if getattr(output, "status", None) == "error":
            outcome = "error"
        elif name.startswith("hold_") and not hold_id:
            # A hold tool answers a refusal with its text and no proposal.
            outcome = "refused"
        self._recorder.flow(
            "tool_end",
            tool=name,
            tool_call_id=tool_call_id,
            duration_ms=round((time.monotonic() - started) * 1000),
            outcome=outcome,
        )
        if hold_id:
            self._recorder.flow(
                "hold_proposed",
                hold_id=str(hold_id),
                action=artifact.get("action") if isinstance(artifact, dict) else None,
                tool_call_id=tool_call_id,
            )

    async def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        name, tool_call_id, started = self._runs.pop(run_id, ("", None, time.monotonic()))
        self._recorder.flow(
            "tool_end",
            tool=name,
            tool_call_id=tool_call_id,
            duration_ms=round((time.monotonic() - started) * 1000),
            outcome="error",
            error=type(error).__name__,
        )
