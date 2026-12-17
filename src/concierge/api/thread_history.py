"""A voice turn's thread, loaded from the conversation it names (`voice-gateway-relay-only`;
squoot_AI #272).

The relay gateway no longer seeds a continued call's thread: it names the conversation (the
``session_id`` of its ``/v1/chat`` turns) and the brain reads that conversation's messages itself,
once, before the first turn's model runs. Same result as ``POST /v1/session/seed`` (which stays),
with the difference that the words come from squoot_be here, not from the caller of this service.

Rules, each one a test (`tests/unit/test_voice_loads_named_thread.py`):

- **Only into an empty thread.** A thread with messages is left alone, so the read happens once
  per thread: the state it writes is what makes every later turn skip it. A read that failed is
  not retried: the turn runs, its checkpoint is no longer empty, and so no later turn reads.
- **A read that failed says nothing about the conversation.** It may be the caller's own chat with
  a title they gave it, so the result is :attr:`ThreadLoad.UNKNOWN`, never ``NEW``, and the turn is
  not titled as a new conversation (it would overwrite theirs). Only a 404 (not theirs, or not
  there) or an empty conversation is new.
- **As the caller.** The read is made with the caller's own bearer, and squoot_be answers 404 for
  a conversation that is not theirs: the same answer as one that does not exist
  (:class:`~concierge.conversation_history.ConversationNotFound`), which here means a new thread.
  No other user's row can reach the model.
- **Never in the way.** The read is bounded (``history_load_timeout_seconds``); any failure is
  logged with the conversation id and the exception type, never a message's text, and the turn
  runs as a new thread.
"""

from __future__ import annotations

import asyncio
import logging
from enum import Enum
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from concierge.conversation_history import CLIENT, ConversationNotFound, HistoryClient

__all__ = ["ThreadLoad", "load_named_thread"]

logger = logging.getLogger(__name__)


class ThreadLoad(Enum):
    """What reading a named conversation into its thread came to."""

    LOADED = "loaded"  # its messages are the thread's context; the conversation exists
    NEW = "new"  # no such conversation for this caller (404) or an empty one
    UNKNOWN = "unknown"  # the read or the write failed: nothing is known about it


async def load_named_thread(
    graph: Any,
    config: Any,
    client: HistoryClient,
    *,
    conversation_id: str,
    bearer_token: str,
    timeout_seconds: float,
) -> ThreadLoad:
    """Load ``conversation_id``'s messages into the (empty) thread ``config`` names."""
    try:
        messages = await asyncio.wait_for(
            client.read_messages(conversation_id, bearer_token=bearer_token),
            timeout=timeout_seconds,
        )
    except ConversationNotFound:
        logger.info(
            "voice history: conversation %s is not the caller's: new thread", conversation_id
        )
        return ThreadLoad.NEW
    except Exception as exc:  # a history failure must never fail the turn
        logger.warning(
            "voice history: could not read conversation %s (%s): run without it",
            conversation_id,
            type(exc).__name__,
        )
        return ThreadLoad.UNKNOWN
    if not messages:
        return ThreadLoad.NEW
    state = [
        HumanMessage(content=m.text) if m.speaker == CLIENT else AIMessage(content=m.text)
        for m in messages
    ]
    try:
        await graph.aupdate_state(config, {"messages": state}, as_node="agent")
    except Exception as exc:
        logger.warning(
            "voice history: could not load conversation %s into its thread (%s)",
            conversation_id,
            type(exc).__name__,
        )
        return ThreadLoad.UNKNOWN
    logger.info("voice history: loaded %d messages of conversation %s", len(state), conversation_id)
    return ThreadLoad.LOADED
