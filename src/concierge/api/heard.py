"""What the caller heard of each spoken reply (problem 10, 2026-10-09).

A voice reply reached the thread's checkpoint exactly as the model wrote it, and every later model
call read it as said. Three kinds of text in it never were:

* **Deliberation.** ``_strip_deliberation`` keeps the model's thinking aloud off the wire; the
  checkpoint kept it.
* **What the voice stage never spoke.** The STT/TTS cascade (removed 2026-10-12) spoke at most
  ``max_spoken_sentences`` of a reply.
* **What a press cut off, and the whole of a reply nobody heard.** A barge-in stops playback part
  way through. A run whose caller pressed, cancelled or hung up while it worked carries on without
  them (``api/turns.py``) and saves a reply that is never spoken.

The next model call assumed the caller had heard all of it: a price they never heard, a question
they were never asked. So the history keeps a voice reply as it was heard, in two steps:

1. **At the end of the turn** (:func:`keep_spoken_reply`): the reply becomes the text that was sent
   to be spoken, deliberation gone, stamped with the turn's id (``X-Turn-Id``) and the length of the
   greeting sent in front of it.
2. **On a later turn** (:func:`apply_replies_heard`): the voice stage reports each reply the caller
   did not hear to the end, as how many of the characters it was sent they heard
   (``X-Replies-Heard: <turn id>=<chars>, …``; ``transport/heard.py``). The reply is cut there, back
   to a word boundary, and a note says the caller did not hear the rest; a reply they heard none of
   becomes the note alone. The unheard words are dropped, not kept beside a mark: the facts in them
   stay in the tool results the model already has, and the model is no longer told it said them.

Each step is one state update made under the thread's run lock (``api/turns.py``), with no run in
flight and nothing pending: it adds a checkpoint, never rewrites an earlier one, so a LangGraph
replay has nothing to trip on — and it is never made while a gate is armed, whose interrupt is the
one thing a resume replays. The message keeps its id, its place and its (empty) tool calls, so every
tool call is still answered exactly once and ``confirm`` stays the held call's only answerer.

A report is client-asserted and unsigned, which is fine: all it can do is shorten the caller's own
record of what they were told, never add a word to it.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import Any

from langchain_core.messages import AIMessage

from concierge.observability.call_flow import flow_id
from concierge.observability.conversation_log import ConversationRecorder

__all__ = [
    "MAX_REPORTS",
    "REPLY_KEY",
    "UNHEARD_ALL",
    "UNHEARD_REST",
    "apply_replies_heard",
    "heard_text",
    "keep_spoken_reply",
    "parse_replies_heard",
    "spoken_reply_of",
]

logger = logging.getLogger(__name__)

REPLY_KEY = "spoken_reply"
"""The ``response_metadata`` key a voice reply carries :func:`keep_spoken_reply`'s stamp under: the
turn id, the greeting's length (``offset``) and, once a report has cut it, ``heard_chars``. No
provider sends a message's response metadata to its model."""

UNHEARD_REST = "[The caller did not hear the rest of this reply.]"
"""Ends a reply the caller heard only the start of: what precedes it is all they heard."""

UNHEARD_ALL = "[The caller did not hear this reply.]"
"""The whole of a reply the caller heard none of. Never an empty message: Bedrock's Converse API
refuses a blank text block."""

MAX_REPORTS = 8
"""The most reports one ``X-Replies-Heard`` header is read for. A turn carries the replies since the
last one that reached the brain, which is one or two; anything past this is ignored."""

_REPORT = re.compile(r"\s*([^=\s]+)\s*=\s*(\d{1,7})\s*")


def parse_replies_heard(raw: str | None) -> dict[str, int]:
    """``X-Replies-Heard`` as ``{turn id: characters heard}``. A part not shaped like a report, or
    naming something that is not an id (``flow_id``), is ignored."""
    reports: dict[str, int] = {}
    for part in (raw or "").split(",")[:MAX_REPORTS]:
        match = _REPORT.fullmatch(part)
        if match is None:
            continue
        turn = flow_id(match.group(1))
        if turn is not None:
            reports[turn] = int(match.group(2))
    return reports


def heard_text(text: str, chars: int) -> str:
    """The first ``chars`` characters of ``text``, cut back to the word boundary at or before them:
    never part of a word, and never more than was heard."""
    if chars >= len(text.rstrip()):
        return text
    cut = max(chars, 0)
    while cut > 0 and not text[cut - 1].isspace() and not text[cut].isspace():
        cut -= 1
    return text[:cut].rstrip()


def spoken_reply_of(state: Any, before: Any) -> AIMessage | None:
    """The reply a run wrote: the last message of ``state``, when it is text for the caller (an AI
    message with no tool calls) that ``before`` — the thread as the run found it — did not hold.
    ``None`` while a gate is armed or a node is still pending."""
    if getattr(state, "interrupts", None) or getattr(state, "next", None):
        return None
    messages = _messages(state)
    if not messages or not isinstance(messages[-1], AIMessage) or messages[-1].tool_calls:
        return None
    if messages[-1].id in {message.id for message in _messages(before)}:
        return None
    return messages[-1]


async def keep_spoken_reply(
    graph: Any,
    thread: str,
    reply: AIMessage,
    spoken: str,
    *,
    turn_id: str,
    offset: int,
    recorder: ConversationRecorder | None = None,
) -> None:
    """Keep ``reply`` as ``spoken`` — the text sent to be spoken — stamped with ``turn_id`` and the
    ``offset`` of the greeting sent before it. Step 1 of the module docstring. A reply none of which
    was sent (all deliberation) is kept as :data:`UNHEARD_ALL`, with nothing left for a report to
    cut."""
    generated = reply.text
    stamp: dict[str, Any] = {"turn_id": turn_id, "offset": offset}
    if not spoken.strip():
        stamp["heard_chars"] = 0
    stamped = reply.model_copy(
        update={
            "content": spoken if spoken.strip() else UNHEARD_ALL,
            "response_metadata": {**reply.response_metadata, REPLY_KEY: stamp},
        }
    )
    if not await _update(graph, thread, [stamped]):
        return
    if recorder is not None:
        words = {"text": spoken}
        if generated != spoken:
            words["generated"] = generated
        recorder.flow(
            "reply_spoken",
            generated_chars=len(generated),
            spoken_chars=len(spoken),
            words=words,
        )


async def apply_replies_heard(
    graph: Any,
    thread: str,
    state: Any,
    reports: Mapping[str, int],
    recorder: ConversationRecorder | None = None,
) -> None:
    """Cut each stamped reply a report names to what the caller heard of it. Step 2 of the module
    docstring; a reply already cut, or heard in full, is left as it is."""
    if not reports:
        return
    if getattr(state, "interrupts", None) or getattr(state, "next", None):
        # Only a turn sent before its predecessor finished can meet this: the replies it reports
        # were stamped by turns that have since moved on to a gate.
        logger.info(
            "replies-heard reports left unapplied: the thread is at a gate (thread=%s)", thread
        )
        return
    updates: list[AIMessage] = []
    cuts: list[dict[str, Any]] = []
    for message in _messages(state):
        if not isinstance(message, AIMessage):
            continue
        stamp = message.response_metadata.get(REPLY_KEY)
        if not isinstance(stamp, dict) or "heard_chars" in stamp:
            continue
        turn = stamp.get("turn_id")
        if not isinstance(turn, str) or turn not in reports:
            continue
        spoken = message.text
        heard = heard_text(spoken, reports[turn] - int(stamp.get("offset") or 0))
        if heard == spoken:
            continue
        updates.append(
            message.model_copy(
                update={
                    "content": f"{heard} {UNHEARD_REST}" if heard else UNHEARD_ALL,
                    "response_metadata": {
                        **message.response_metadata,
                        REPLY_KEY: {**stamp, "heard_chars": len(heard)},
                    },
                }
            )
        )
        cuts.append(
            {
                "reply_turn_id": turn,
                "spoken_chars": len(spoken),
                "heard_chars": len(heard),
                "words": {"text": heard, "unheard": spoken[len(heard) :].strip()},
            }
        )
    if not updates or not await _update(graph, thread, updates):
        return
    if recorder is not None:
        for cut in cuts:
            recorder.flow("reply_heard", **cut)


async def _update(graph: Any, thread: str, messages: list[AIMessage]) -> bool:
    """Write ``messages`` over their namesakes as one new checkpoint, as if ``agent`` wrote them —
    whose route ends the turn on a reply with no tool calls. Never raises: a turn must not fail
    because its history could not be corrected, so a failure leaves it as it was, and says so."""
    try:
        await graph.aupdate_state(_thread_config(thread), {"messages": messages}, as_node="agent")
    except Exception:  # noqa: BLE001 — a checkpointer outage must never fail the turn
        logger.warning("could not keep the caller's history as heard (thread=%s)", thread)
        return False
    return True


def _messages(state: Any) -> list[Any]:
    values = getattr(state, "values", None)
    return list(values.get("messages") or []) if isinstance(values, dict) else []


def _thread_config(thread: str) -> dict[str, Any]:
    # Only the thread: a state update runs no model and no tool, so it needs no principal and no
    # callbacks — and a tracing callback would record an update as if it were a turn.
    return {"configurable": {"thread_id": thread}}
