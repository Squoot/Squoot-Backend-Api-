"""Spoken replies are constrained for the ear, not the eye (C1).

`X-Modality: voice` was already carried end to end, but it reached only trace metadata: the model
got a byte-identical system prompt whether its words would be rendered as text or read aloud by a
TTS voice. Output length was a single line of hope in the shared prompt ("Be concise and natural"),
which is the wrong instrument for a constraint whose cost is dead air the user has to sit through.

The prompt asks for spoken-shaped output. The in-code sentence cap that once backed it up lived in
the STT/TTS cascade's brain stage (ADR-0012), which was removed on 2026-10-12: on OpenAI Realtime
(ADR-0014) the brain's reply is a tool result the realtime model voices, so the prompt is the
instrument tested here.
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, SystemMessage

from concierge.brain.graph import build_graph
from concierge.brain.prompts import (
    CONCIERGE_SYSTEM_PROMPT,
    CONCIERGE_VOICE_SYSTEM_PROMPT,
    system_message,
)
from concierge.config import MODALITY_CONFIG_KEY, get_settings
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

USER = Principal(user_id="u1")


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _text_of(message: SystemMessage) -> str:
    """The prompt text, whether or not a cache point wrapped it in content blocks."""
    if isinstance(message.content, str):
        return message.content
    return "".join(block.get("text", "") for block in message.content if isinstance(block, dict))


# --- The prompt ----------------------------------------------------------------------------


def test_the_voice_prompt_keeps_every_rule_the_text_prompt_states() -> None:
    """The voice variant ADDS delivery rules; it must never trade away a safety rule for brevity.

    Written as a containment check rather than a spot-check of individual rules so that a future
    edit which "trims the prompt for voice latency" fails here instead of silently dropping the
    always-confirm or never-invent-an-identifier instructions.
    """
    assert CONCIERGE_VOICE_SYSTEM_PROMPT.startswith(CONCIERGE_SYSTEM_PROMPT)
    assert len(CONCIERGE_VOICE_SYSTEM_PROMPT) > len(CONCIERGE_SYSTEM_PROMPT)


def test_the_voice_prompt_constrains_length_and_formatting() -> None:
    spoken = CONCIERGE_VOICE_SYSTEM_PROMPT.lower()

    assert "one or two sentences" in spoken
    assert "markdown" in spoken
    assert "one question" in spoken


def test_voice_and_text_get_different_prompts() -> None:
    assert _text_of(system_message("voice")) != _text_of(system_message("text"))


def test_an_unknown_modality_falls_back_to_the_text_prompt() -> None:
    """The voice rules truncate replies; applying them to a caller that never asked would lose text."""
    assert _text_of(system_message("carrier-pigeon")) == _text_of(system_message("text"))
    assert _text_of(system_message()) == _text_of(system_message("text"))


def test_both_prompts_keep_their_cache_point(monkeypatch) -> None:
    """Two static prompts means two cached prefixes (ADR-0010) — neither loses its checkpoint."""
    monkeypatch.setenv("CONCIERGE_BEDROCK_PROMPT_CACHING", "true")
    get_settings.cache_clear()

    for modality in ("text", "voice"):
        content = system_message(modality).content
        assert isinstance(content, list), modality
        assert content[-1] == {"cachePoint": {"type": "default"}}, modality


def test_the_voice_prompt_is_composed_once_not_per_call() -> None:
    """A prefix that varies between calls is a prefix that never hits the Bedrock cache."""
    assert _text_of(system_message("voice")) == _text_of(system_message("voice"))


# --- The graph reads the modality out-of-band ----------------------------------------------


class _CapturingModel:
    """Records the system prompt each turn presented to the model."""

    def __init__(self) -> None:
        self.system_prompts: list[str] = []

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self.system_prompts.append(_text_of(messages[0]))
        return AIMessage(content="Booked.")


async def _run_turn_with_modality(modality: str | None) -> str:
    from langgraph.checkpoint.memory import InMemorySaver

    model = _CapturingModel()
    graph = build_graph(
        StubBackend(), checkpointer=InMemorySaver(), model_factory=lambda tier, tools: model
    )
    configurable: dict[str, Any] = {PRINCIPAL_CONFIG_KEY: USER, "thread_id": f"u1:{modality}"}
    if modality is not None:
        configurable[MODALITY_CONFIG_KEY] = modality

    await graph.ainvoke(
        {"messages": [], "pending_confirmation": None}, config={"configurable": configurable}
    )
    return model.system_prompts[0]


async def test_a_voice_turn_gets_the_spoken_prompt() -> None:
    assert await _run_turn_with_modality("voice") == CONCIERGE_VOICE_SYSTEM_PROMPT


async def test_a_text_turn_is_unaffected() -> None:
    assert await _run_turn_with_modality("text") == CONCIERGE_SYSTEM_PROMPT


async def test_a_turn_with_no_modality_at_all_still_works() -> None:
    """The graph is also driven by the worker and by tests, neither of which sets a modality."""
    assert await _run_turn_with_modality(None) == CONCIERGE_SYSTEM_PROMPT
