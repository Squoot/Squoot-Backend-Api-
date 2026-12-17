"""The voice prompt names only tools the realtime agent has (audit 2026-10-14, bug D).

It said the agent had "TWO tools, and no others", then told it to "call `end_call`" to end the
call. ``end_call`` is a text-brain tool and was never registered on the realtime session, so a
model that obeyed tried a tool that does not exist. The agent now says goodbye and the caller
closes the app.
"""

from __future__ import annotations

import re

from concierge.brain.voice_prompt import REALTIME_VOICE_SYSTEM_PROMPT
from concierge.tools import TOOL_SCOPES
from concierge.transport.delegation import ASK_THE_CONCIERGE_SCHEMA
from concierge.transport.gate_answer import GATE_ANSWER_SCHEMA

# What ``realtime_stages`` advertises to the realtime session (``ToolsSchema`` in pipeline.py).
REALTIME_TOOLS = frozenset({ASK_THE_CONCIERGE_SCHEMA.name, GATE_ANSWER_SCHEMA.name})

_QUOTED_NAME = re.compile(r"`([a-z][a-z0-9]*(?:_[a-z0-9]+)+)`")


def test_every_tool_the_voice_prompt_quotes_is_a_realtime_tool() -> None:
    quoted = set(_QUOTED_NAME.findall(REALTIME_VOICE_SYSTEM_PROMPT))
    assert quoted, "the prompt names its tools in backticks; this check would see nothing"
    assert quoted <= REALTIME_TOOLS, f"not a realtime tool: {sorted(quoted - REALTIME_TOOLS)}"


def test_the_voice_prompt_names_no_brain_tool_at_all() -> None:
    """Quoted or not: the brain's tools are behind ``ask_the_concierge``, never the agent's own."""
    named = {
        name
        for name in TOOL_SCOPES
        if re.search(rf"\b{re.escape(name)}\b", REALTIME_VOICE_SYSTEM_PROMPT)
    }
    assert not named, f"brain tools named in the voice prompt: {sorted(named)}"


def test_the_voice_prompt_still_names_both_of_its_tools() -> None:
    for tool in REALTIME_TOOLS:
        assert f"`{tool}`" in REALTIME_VOICE_SYSTEM_PROMPT
