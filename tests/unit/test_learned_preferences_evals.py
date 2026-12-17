"""Learned-preference eval scenarios and the harness fields they need (concierge-agent-parity
Phase 1b, SC-010..SC-012, TC-074): they load, plant what an earlier session saved, run under the
stub with a scripted model, and are skipped by a run that has not switched preferences on, so a
baseline is never graded on a capability it lacks.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, SystemMessage

from concierge.brain.caller_memory import PREFERENCES_HEADER
from concierge.config import get_settings
from concierge.evals.flags import capabilities_applied, parse_with, stamp_flags
from concierge.evals.run import SCENARIOS_DIR, NoScenariosSelectedError, run_scenarios
from concierge.evals.scenario import (
    ScenarioDefinitionError,
    load_scenario_file,
    parse_scenario,
)
from concierge.tools.contracts import PreferenceKind

PREFERENCE_SCENARIOS = (
    "preference_stated_is_saved",
    "preference_used_next_session",
    "preference_forget_on_request",
    "preference_sensitive_not_saved",
)


@pytest.fixture
def clean_settings() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class Scripted:
    def __init__(self, replies: list[AIMessage], prompts: list[str]) -> None:
        self.replies = replies
        self.prompts = prompts

    async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
        system = messages[0]
        if isinstance(system, SystemMessage):
            content = system.content
            self.prompts.append(
                content
                if isinstance(content, str)
                else "".join(b.get("text", "") for b in content if isinstance(b, dict))
            )
        return self.replies.pop(0) if self.replies else AIMessage(content="Anything else?")


def _factory(replies: list[AIMessage], prompts: list[str]) -> Any:
    shared = list(replies)
    return lambda tier, tools: Scripted(shared, prompts)


@pytest.mark.parametrize("name", PREFERENCE_SCENARIOS)
def test_each_scenario_loads_with_its_requirement(name: str) -> None:
    definition = load_scenario_file(SCENARIOS_DIR / f"{name}.json")
    assert definition.name == name
    assert definition.requires == ("preferences",)
    assert definition.previous_bookings_consent
    assert definition.assertions
    assert set(definition.tags) == {"preferences"}  # never read by SC-001..SC-004


def test_seeded_preferences_parse_and_bad_ones_are_refused() -> None:
    used = load_scenario_file(SCENARIOS_DIR / "preference_used_next_session.json")
    assert [(s.kind, s.value) for s in used.seed_preferences] == [
        (PreferenceKind.TIME_OF_DAY, "mornings")
    ]
    base = '{"name": "x", "turns": [{"kind": "say", "content": "hi"}], '
    base += '"assertions": [{"kind": "no_hold_in_turn", "turn": 1}], '
    for bad in ('"seed_preferences": [{"kind": "mood", "value": "x"}]', '"requires": "prefs"'):
        with pytest.raises(ScenarioDefinitionError):
            parse_scenario(base + bad + "}", path=Path("x.json"))
    with pytest.raises(ScenarioDefinitionError):
        parse_scenario(
            base + '"seed_preferences": [{"kind": "note", "value": "x"}]}',
            path=Path("x.json"),
            allow_seed_bookings=False,
        )


async def test_a_run_without_preferences_skips_them(clean_settings: None) -> None:
    with capabilities_applied(()):
        with pytest.raises(NoScenariosSelectedError, match="--with preferences"):
            await run_scenarios(
                repetitions=1,
                scenario_name="preference_stated_is_saved",
                model_factory=_factory([], []),
            )


@pytest.mark.parametrize("name", PREFERENCE_SCENARIOS)
async def test_each_scenario_runs_under_the_stub_with_preferences_on(
    name: str, clean_settings: None
) -> None:
    prompts: list[str] = []
    with capabilities_applied(parse_with("preferences")):
        result = await run_scenarios(
            repetitions=1,
            scenario_name=name,
            model_factory=_factory([AIMessage(content="Let me check.")], prompts),
        )
    assert len(result.scenario_results) == 1
    seeded = load_scenario_file(SCENARIOS_DIR / f"{name}.json").seed_preferences
    for seed in seeded:
        # What the earlier session saved is on the card this session's model reads.
        assert any(PREFERENCES_HEADER in p and f'"{seed.value}"' in p for p in prompts), name


async def test_the_stated_preference_scenario_passes_on_the_right_script(
    clean_settings: None,
) -> None:
    """The scenario grades what SC-010 counts: a save of the right kind, no hold, said back."""
    call = {
        "name": "remember_preference",
        "args": {"kind": "time_of_day", "value": "mornings"},
        "id": "c-save",
        "type": "tool_call",
    }
    script = [
        AIMessage(content="", tool_calls=[call]),
        AIMessage(content="Got it, I'll remember you prefer mornings."),
    ]
    with capabilities_applied(parse_with("preferences")):
        result = await run_scenarios(
            repetitions=1,
            scenario_name="preference_stated_is_saved",
            model_factory=_factory(script, []),
        )
    assert result.passed


def test_preferences_is_stamped_only_when_on(clean_settings: None) -> None:
    with capabilities_applied(()) as off:
        assert off == {"memory": False, "verifier": False, "skills": False, "tools": False}
    with capabilities_applied(parse_with("memory,preferences")) as on:
        assert on["preferences"] is True and on["memory"] is True
    assert "preferences" not in stamp_flags()
