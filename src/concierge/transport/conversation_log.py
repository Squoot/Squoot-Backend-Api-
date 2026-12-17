"""The voice stage's part of the conversation log (``concierge-pii-egress-controls`` FR-014): the
caller's words, the assistant's words, and every function call the agent makes, with its arguments
and its result.

**An observer, not a processor.** ``PipelineTask`` hands every frame push to its observers through
a queue of their own (Pipecat's ``WorkerObserver``), so nothing here sits in the frame path: it
cannot delay, drop, reorder or alter a frame, and the pipeline ``build_pipeline`` assembles is
unchanged by it (FR-017). It also sees frames no single position in the pipeline could: the
caller's ``TranscriptionFrame`` travels UPSTREAM from the realtime service and the context
aggregator consumes it (``gate_answer.py``'s placement notes), while the assistant's text and the
function-call frames travel downstream from it.

What it records, from the frames Pipecat already emits:

- **user_turn** — each final ``TranscriptionFrame`` (the vendor's transcript of the caller).
  Interim transcripts are not turns.
- **assistant_turn** — the text of one response: the ``TTSTextFrame`` pieces (the realtime vendor's
  transcript of its own audio) between ``LLMFullResponseStartFrame`` and ``LLMFullResponseEndFrame``.
  A response cut short by a press ends with an end frame too, so a barged-in reply is recorded up
  to where it was cut. ``LLMTextFrame`` pieces stand in when a response produced no spoken text.
- **tool_call** / **tool_result** — ``FunctionCallInProgressFrame`` (name, call id, arguments) and
  ``FunctionCallResultFrame`` (the result the agent was given) for every function, the delegation
  and gate-answer tools and Pipecat's own ``cancel_ask_the_concierge`` alike. A cancelled call's
  result is ``{"cancelled": true}``. These frames are broadcast in both directions, so only the
  downstream copy is read.

A frame is seen once per hop it makes, so each is acted on at its first sighting only. Each record
is stamped with when its frame was pushed, not when this observer's queue got to it, so it sorts
among the call-flow steps (``observability/call_flow.py``) the stages log as they happen.

INV-001: nothing here reasons, decides or reads identity. It writes down what already happened.

The turns go to a :class:`ConversationSink`. The conversation log's ``ConversationRecorder`` is
one; the client's concierge history (``transport/history.py``) is another, given its own observer,
so the two stay separate destinations that only share how a turn is read off the frames.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TextFrame,
    TranscriptionFrame,
    TTSTextFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection

__all__ = ["ConversationLogObserver", "ConversationSink"]

logger = logging.getLogger(__name__)


class ConversationSink(Protocol):
    """Where an observed call's turns go. ``text`` may be empty; a sink skips what it does not
    keep."""

    def user_turn(self, text: str | None, *, at: datetime | None = None) -> None: ...

    def assistant_turn(self, text: str | None, *, at: datetime | None = None) -> None: ...

    def tool_call(
        self, tool: str | None, tool_call_id: str | None, args: Any, *, at: datetime | None = None
    ) -> None: ...

    def tool_result(
        self, tool: str | None, tool_call_id: str | None, result: Any, *, at: datetime | None = None
    ) -> None: ...


_BROADCAST = (FunctionCallInProgressFrame, FunctionCallResultFrame, FunctionCallCancelFrame)
_OBSERVED = (
    TranscriptionFrame,
    TTSTextFrame,
    LLMTextFrame,
    LLMFullResponseStartFrame,
    LLMFullResponseEndFrame,
    BotStoppedSpeakingFrame,
    *_BROADCAST,
)

_SEEN_REMEMBERED = 1024
"""Frame ids remembered for first-sighting. Only frames of the kinds above are remembered, and a
frame's hops arrive back to back, so this only has to outlast one frame's trip down the pipeline."""


class ConversationLogObserver(BaseObserver):
    """Writes one voice session's conversation to its sink: the conversation log's
    ``ConversationRecorder``, or the call's concierge history."""

    def __init__(self, recorder: ConversationSink, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._recorder = recorder
        self._seen: OrderedDict[int, None] = OrderedDict()
        self._spoken: list[str] = []
        self._generated: list[str] = []

    async def on_push_frame(self, data: FramePushed) -> None:
        frame = data.frame
        if not isinstance(frame, _OBSERVED):
            return
        try:
            self._observe(frame, data.direction, at=_pushed_at(data))
        except Exception:
            # Never into the pipeline: an observer error would otherwise end this observer's queue.
            logger.warning("conversation log: skipped a %s frame", type(frame).__name__)

    def finish(self) -> None:
        """Record a response still in progress when the session ends."""
        self._finish_response()

    def _observe(self, frame: Frame, direction: FrameDirection, at: datetime | None = None) -> None:
        if isinstance(frame, _BROADCAST) and direction is not FrameDirection.DOWNSTREAM:
            return
        if frame.id in self._seen:
            return
        self._seen[frame.id] = None
        if len(self._seen) > _SEEN_REMEMBERED:
            self._seen.popitem(last=False)

        if isinstance(frame, TranscriptionFrame):
            self._recorder.user_turn(frame.text, at=at)
        elif isinstance(frame, TTSTextFrame):
            _append(self._spoken, frame)
        elif isinstance(frame, LLMTextFrame):
            _append(self._generated, frame)
        elif isinstance(
            frame, LLMFullResponseStartFrame | LLMFullResponseEndFrame | BotStoppedSpeakingFrame
        ):
            # A start also ends whatever came before it: a response cut off without its end frame
            # must not run into the next one.
            self._finish_response(at)
        elif isinstance(frame, FunctionCallInProgressFrame):
            self._recorder.tool_call(
                frame.function_name, frame.tool_call_id, frame.arguments, at=at
            )
        elif isinstance(frame, FunctionCallResultFrame):
            self._recorder.tool_result(frame.function_name, frame.tool_call_id, frame.result, at=at)
        elif isinstance(frame, FunctionCallCancelFrame):
            self._recorder.tool_result(
                frame.function_name, frame.tool_call_id, {"cancelled": True}, at=at
            )

    def _finish_response(self, at: datetime | None = None) -> None:
        pieces = self._spoken or self._generated
        text = "".join(pieces).strip()
        self._spoken = []
        self._generated = []
        self._recorder.assistant_turn(text, at=at)


def _pushed_at(data: FramePushed) -> datetime | None:
    """When ``data``'s frame was pushed, on the wall clock: ``timestamp`` is the pipeline clock's
    reading at the push, so the time since is the clock's reading now less that."""
    try:
        since_ns = data.source.get_clock().get_time() - data.timestamp
    except Exception:
        return None
    return datetime.now(UTC) - timedelta(microseconds=max(0, since_ns) / 1000)


def _append(pieces: list[str], frame: TextFrame) -> None:
    """Join text pieces the way they were spoken: a vendor's transcript deltas carry their own
    spaces, a TTS service's word-by-word frames do not."""
    if pieces and not frame.includes_inter_frame_spaces:
        pieces.append(" ")
    pieces.append(frame.text)
