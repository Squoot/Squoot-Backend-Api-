"""The ask to say it again, in the model's own words (voice-gateway-relay-only FR-024).

A voice turn the relay gateway could not transcribe (``X-Transcription-Failed``) has no caller words
to answer. The brain still asks the caller to repeat, and the ask is the model's: one call on the
fast tier with no tools bound, the voice prompt (so the spoken style rules apply) and a short
instruction for this case. It runs outside the graph on purpose: the turn reads no thread state,
resolves no gate and spends nothing, so consent stays in ``confirm`` (ADR-0008).

The fixed sentence (``concierge.api.relay.ask_to_repeat_sentence``) is only the fallback, for a call
that fails, times out or answers with something that is not one short line.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from langchain_core.messages import HumanMessage

from concierge.brain.prompts import system_message
from concierge.config import ModelTier
from concierge.observability.connections import model_tier

logger = logging.getLogger(__name__)

REPEAT_ASK_INSTRUCTION = (
    "[The caller pressed to talk, but nothing could be made out of what they said. You have no "
    "words of theirs to answer, so do not guess at them. Ask them, in one short spoken sentence, to "
    "say it again.]"
)
"""The one instruction for this case. A bracketed note, like the voice agent's own: not the
caller's words, and it asks for no tool."""

MAX_ASK_CHARS = 240
"""A longer reply is not one short ask, and is read as a model gone wrong."""


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # content blocks: keep the text ones
        return " ".join(
            block.get("text", "") if isinstance(block, dict) else str(block) for block in content
        )
    return ""


async def model_ask_to_repeat(
    model_factory: Callable[[ModelTier, list[Any]], Any],
    *,
    timeout_seconds: float,
    config: Any = None,
) -> str | None:
    """The model's ask, or ``None`` when there is none to say: the call failed, ran past
    ``timeout_seconds``, or answered with nothing or with more than one short line. The caller says the
    fixed sentence then. Logs the failure's type only, never a word of anything."""
    try:
        with model_tier(ModelTier.FAST):
            model = model_factory(ModelTier.FAST, [])
            answer = await asyncio.wait_for(
                model.ainvoke(
                    [system_message("voice"), HumanMessage(content=REPEAT_ASK_INSTRUCTION)],
                    config,
                ),
                timeout_seconds,
            )
    except Exception as exc:  # noqa: BLE001 -- FR-024: no model ask is an answer, not an error
        logger.warning("ask to repeat: the model gave none (%s)", type(exc).__name__)
        return None
    text = " ".join(_text_of(getattr(answer, "content", answer)).split())
    if not text or len(text) > MAX_ASK_CHARS:
        logger.warning(
            "ask to repeat: the model's reply was not one short line (len=%d)", len(text)
        )
        return None
    return text
