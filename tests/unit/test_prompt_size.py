"""The system prompt is sent on every model call: its size is pinned so it cannot silently regrow.

Before the 2026-12-12 streamline (`_spec/features/concierge-agent-parity/notes/prompt-streamline.md`)
the rule set had grown round by round from eval triage to 84 rules: the eval configuration (text,
with the learned-preferences and spoken-replies groups) rendered 34,767 characters, about 8,000
tokens, before the tool schemas and the memory card. The streamline merged duplicates, cut what a
guard in code already enforces, and removed contradictions with the owner's golden cases.

A ceiling here is a decision, not a fix: raising it should come with the rule it pays for, and
with a look for the rule it belongs in or a guard that makes it unneeded.
"""

from __future__ import annotations

import pytest
import tiktoken

from concierge.brain.prompt_rules import (
    PREFERENCE_RULES,
    RULES,
    SPOKEN_RULES,
    render,
    render_preferences,
    render_spoken,
)

#: The rendered sizes before the streamline, in characters, for the record and the ratio below.
BEFORE_CHARS = {"text": 34_767, "voice": 41_736}

#: Ceilings, in characters, for the whole rendered prompt with every rule group loaded. About 5%
#: above the size the streamline left (text 18,657, voice 20,821).
CEILING_CHARS = {"text": 19_600, "voice": 21_900}

#: The same in tokens (o200k_base, the encoding the voice prompt's budget uses): text 4,356,
#: voice 4,883 after the streamline; 7,990 and 9,611 before.
CEILING_TOKENS = {"text": 4_600, "voice": 5_150}

#: At most this many rules across the default prompt and the two flag groups (57 after the
#: streamline, 84 before).
CEILING_RULES = 60


def _whole(modality: str) -> str:
    """The largest prompt a turn can get: the modality's render plus both flag-gated groups."""
    return render(modality) + render_preferences() + render_spoken()


@pytest.mark.parametrize("modality", ["text", "voice"])
def test_the_rendered_prompt_stays_under_its_character_ceiling(modality: str) -> None:
    size = len(_whole(modality))
    assert size <= CEILING_CHARS[modality], (
        f"the {modality} prompt is {size} characters, over its ceiling of "
        f"{CEILING_CHARS[modality]}: merge the new text into the rule it belongs to, or raise the "
        "ceiling deliberately"
    )


@pytest.mark.parametrize("modality", ["text", "voice"])
def test_the_rendered_prompt_stays_under_its_token_ceiling(modality: str) -> None:
    tokens = len(tiktoken.get_encoding("o200k_base").encode(_whole(modality)))
    assert tokens <= CEILING_TOKENS[modality], (modality, tokens)


@pytest.mark.parametrize("modality", ["text", "voice"])
def test_the_streamline_cut_at_least_forty_percent(modality: str) -> None:
    assert len(_whole(modality)) <= 0.6 * BEFORE_CHARS[modality]


def test_the_rule_count_stays_under_its_ceiling() -> None:
    assert len(RULES) + len(PREFERENCE_RULES) + len(SPOKEN_RULES) <= CEILING_RULES
