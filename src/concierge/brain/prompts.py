"""System prompt(s) for the concierge brain.

Kept in one place so they can graduate to Langfuse prompt-versioning at P4. English-only for MVP
(D1.9). The always-confirm rule (D1.8) is stated to the model AND enforced structurally in the graph
— the prompt is defense-in-depth, not the enforcement.

**This prefix is the cached prefix** (ADR-0010): it and the tool schemas are static per turn, so
they sit behind a cache point. Editing this text invalidates the cache — worth it for a real
improvement, not for a whitespace tweak.

**Derived, not authored (#62).** `CONCIERGE_SYSTEM_PROMPT` and `VOICE_REGISTER_PROMPT` are rendered
from the typed rule set in `concierge.brain.prompt_rules` — they are no longer literal text here.
To change wording or sections, edit `prompt_rules.py`; this module only exposes the rendered result
under its established names so callers need not change.
"""

from __future__ import annotations

from langchain_core.messages import SystemMessage

from concierge.brain.prompt_rules import (
    render,
    render_preferences,
    render_skills,
    render_spoken,
)
from concierge.config import get_settings

CONCIERGE_SYSTEM_PROMPT = render("text")

#: The register-only fragment that `render("voice")` adds on top of `render("text")` — i.e.
#: `render("voice") == CONCIERGE_SYSTEM_PROMPT + VOICE_REGISTER_PROMPT`. Derived by slicing rather
#: than re-declared, so the two can never drift apart.
#:
#: This is a POSITIONAL slice, sound only because INV-003 guarantees `render("voice")` starts with
#: `render("text")` byte-for-byte — `SECTIONS` places every `modality="voice"` section after every
#: `modality="shared"` section, so nothing voice-only can land before the text prompt's length.
#: If that guarantee ever broke, this slice would return a wrong substring SILENTLY rather than
#: raising — the same failure shape as the `splitlines()` test retired in #63 (holds by
#: construction until it quietly does not). `TC-017` (`tests/unit/test_prompts.py`) is the test
#: that holds INV-003, so a break here fails loudly there rather than surfacing as a wrong voice
#: prompt in production.
VOICE_REGISTER_PROMPT = render("voice")[len(CONCIERGE_SYSTEM_PROMPT) :]

#: The complete voice prompt — `render("voice")`, i.e. the text prompt plus the register fragment
#: above. Exposed under its own name so callers and tests can compare a rendered system message
#: against the exact bytes the voice front end sends, without re-deriving the composition.
CONCIERGE_VOICE_SYSTEM_PROMPT = render("voice")


def system_prompt_for(modality: str = "text") -> str:
    """The system prompt for one modality.

    The rules are identical either way — only the *register* changes, because a spoken reply is
    heard once and cannot be skimmed. Anything that constrains what the concierge may DO stays in
    the shared prefix, so voice can never be talked into a laxer contract than text: one portable
    brain, text and voice front ends driving the identical graph, tools and prompt (INV-011 / P6).
    """
    if modality == "voice":
        return CONCIERGE_SYSTEM_PROMPT + VOICE_REGISTER_PROMPT
    return CONCIERGE_SYSTEM_PROMPT


def system_message(modality: str = "text", groups: tuple[str, ...] | None = None) -> SystemMessage:
    """The system prompt, with a Bedrock cache point when caching is enabled (ADR-0010).

    ``groups`` is skills on demand (concierge-agent-parity FR-011): ``None`` (the flag off) is the
    whole prompt, exactly as before; a tuple is the core plus only those rule groups. The core
    then sits behind its own cache point, shared by every state, and the groups after it behind a
    second one, so each state variant reuses the tools-plus-core prefix and caches its own tail.

    The Converse API marks a cache checkpoint with a content block; everything before it is cached.
    Bedrock silently ignores a checkpoint under the minimum cacheable length (4,096 tokens for the
    Claude 4.5 generation), so this is safe even while the prompt is short — it starts paying off
    once the tool schemas and prompt grow past the floor.

    The modality suffix sits INSIDE the cached prefix: it is static for the life of a session, so
    each modality simply warms its own cache entry rather than defeating caching for both.
    """
    if groups is not None:
        return _skills_message(modality, groups)
    prompt = system_prompt_for(modality)
    settings = get_settings()
    if settings.learned_preferences_enabled:
        # Learned preferences (concierge-agent-parity FR-050): their rules ride the cached
        # prefix, after the whole prompt, only with the flag on.
        prompt += render_preferences()
    if settings.spoken_replies_enabled:
        # Spoken replies (k=20 runs, 2026-12-11): last, after the whole prompt, only with the flag.
        prompt += render_spoken()
    # `cachePoint` is a Converse content block; the mantle endpoint speaks OpenAI Chat
    # Completions and would reject (or, worse, echo as text) an unknown block type.
    if not settings.bedrock_prompt_caching or settings.bedrock_endpoint != "runtime":
        return SystemMessage(content=prompt)

    return SystemMessage(
        content=[
            {"type": "text", "text": prompt},
            {"cachePoint": {"type": "default"}},
        ]
    )


def _skills_message(modality: str, groups: tuple[str, ...]) -> SystemMessage:
    """``system_message`` for skills on demand: the core, then the state's groups (FR-011)."""
    core, rest = render_skills(modality, groups)
    settings = get_settings()
    if settings.learned_preferences_enabled:
        # Learned preferences (FR-050): a group the flag loads in every state, after the others.
        rest += render_preferences()
    if settings.spoken_replies_enabled:
        rest += render_spoken()
    if not settings.bedrock_prompt_caching or settings.bedrock_endpoint != "runtime":
        return SystemMessage(content=core + rest)
    content: list[str | dict] = [
        {"type": "text", "text": core},
        {"cachePoint": {"type": "default"}},
    ]
    if rest:
        content += [{"type": "text", "text": rest}, {"cachePoint": {"type": "default"}}]
    return SystemMessage(content=content)
