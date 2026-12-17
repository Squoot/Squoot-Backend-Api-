"""Skills on demand (concierge-agent-parity FR-011..FR-013, INV-005; TC-018..TC-020).

The prompt carries the core rules plus only the groups the conversation's state needs, behind
``CONCIERGE_PROMPT_SKILLS_ENABLED`` (default off). Group choice is asserted both on the pure
selector and through the real graph (``build_graph`` with a scripted model), since what matters is
what the model was actually shown; the gate is driven through the same graph with the smallest rule
set to show structural enforcement never depended on the rules (FR-012).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain import graph as graph_module
from concierge.brain import prompt_rules
from concierge.brain.graph import build_graph
from concierge.brain.prompt_rules import (
    CORE_GROUP,
    RULES,
    SKILL_GROUPS,
    group_of,
    render,
    render_skills,
)
from concierge.brain.prompts import system_message
from concierge.brain.skills import (
    CALENDAR_TOOLS,
    PROPOSING_TOOLS,
    skill_groups,
    turn_groups,
)
from concierge.config import MODALITY_CONFIG_KEY, ModelTier, get_settings
from concierge.tools import CALENDAR_WRITE_TOOLS, SIDE_EFFECTING_TOOLS, build_tools
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from ._caller_picked import caller_picked

USER = Principal(user_id="u1")
NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
SLOT = datetime(2026, 7, 17, 15, 0, tzinfo=UTC)

HOLD_CALL = {
    "name": "hold_create_booking",
    "args": {
        "business_id": "biz_salon_1",
        "service": "Men's Haircut",
        "staff_name": "Geoffrey",
        "start_at": SLOT.isoformat(),
        "location_id": "loc_bne_valley",
    },
    "id": "call_hold_1",
    "type": "tool_call",
}

# A heading, or a rule's text, that only its own group renders.
DISCOVERY = "## Finding a provider"
PROPOSING = "## Proposing an action, and getting a yes"
CALENDAR = "## The caller's own calendar"
AFTER_COMMIT = prompt_rules.rule_by_id("after_commit.report-committed-booking-once").text
VOICE = prompt_rules.rule_by_id("voice_register.spoken-not-written").text
MARKERS = {
    "discovery": DISCOVERY,
    "proposing": PROPOSING,
    "after_commit": AFTER_COMMIT,
    "calendar": CALENDAR,
    "voice_register": VOICE,
}


@pytest.fixture
def flags(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


@pytest.fixture
def skills_on(flags: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    flags.setenv("CONCIERGE_PROMPT_SKILLS_ENABLED", "true")
    return flags


def _answered(name: str, call_id: str, content: str = "ok", **extra: Any) -> list[Any]:
    call = {"name": name, "args": {}, "id": call_id, "type": "tool_call"}
    return [
        AIMessage(content="", tool_calls=[call]),
        ToolMessage(content=content, tool_call_id=call_id, **extra),
    ]


ASK = HumanMessage(content="I need a haircut tomorrow")
PENDING = {"hold_id": "h1", "tool_call_id": "call_hold_1", "action": "create", "summary": "x"}

#: (state name, messages, pending hold, expected groups before modality).
STATES: list[tuple[str, list[Any], dict | None, tuple[str, ...]]] = [
    ("fresh", [ASK], None, ("discovery",)),
    ("discovery", [ASK, *_answered("search_providers", "c1")], None, ("discovery",)),
    (
        "options read",
        [ASK, *_answered("search_providers", "c1"), *_answered("get_availability", "c2")],
        None,
        ("discovery", "proposing"),
    ),
    (
        "own bookings read",
        [HumanMessage(content="cancel my haircut"), *_answered("my_bookings", "c1")],
        None,
        ("discovery", "proposing"),
    ),
    (
        "hold pending",
        [ASK, *_answered("get_availability", "c2"), AIMessage(content="", tool_calls=[HOLD_CALL])],
        PENDING,
        ("proposing",),
    ),
    (
        "after commit",
        [
            ASK,
            *_answered("get_availability", "c2"),
            AIMessage(content="", tool_calls=[HOLD_CALL]),
            ToolMessage(content="Booked", name="confirm_hold", tool_call_id="call_hold_1"),
        ],
        None,
        ("discovery", "proposing", "after_commit"),
    ),
    (
        "calendar intent",
        [HumanMessage(content="Remind me to call the dentist on Friday")],
        None,
        ("discovery", "calendar"),
    ),
    (
        "calendar tool answered",
        [HumanMessage(content="what's on Friday?"), *_answered("my_calendar", "c1")],
        None,
        ("discovery", "calendar"),
    ),
]


# --- TC-018: per-state group sets ------------------------------------------------------------


@pytest.mark.parametrize("modality", ["text", "voice"])
@pytest.mark.parametrize(
    ("name", "messages", "pending", "expected"), STATES, ids=[s[0] for s in STATES]
)
def test_TC_018_each_state_loads_the_core_plus_exactly_its_groups(
    name: str, messages: list[Any], pending: dict | None, expected: tuple[str, ...], modality: str
) -> None:
    want = expected + (("voice_register",) if modality == "voice" else ())
    groups = skill_groups(messages, pending, modality)
    assert groups == want, name

    core, rest = render_skills(modality, groups)
    prompt = core + rest
    for rule in RULES:
        if group_of(rule) == CORE_GROUP:
            assert rule.text in core
    for group, marker in MARKERS.items():
        assert (marker in prompt) is (group in want), (name, group)


def test_TC_018_a_read_the_model_only_asked_for_is_not_yet_state() -> None:
    """A call counts once the system has answered it: the model's request alone loads nothing."""
    asked = AIMessage(
        content="",
        tool_calls=[{"name": "get_availability", "args": {}, "id": "c9", "type": "tool_call"}],
    )
    assert skill_groups([ASK, asked], None, "text") == ("discovery",)


def test_TC_018_a_refused_commit_is_not_after_commit() -> None:
    """Only ``confirm``'s committed answer carries the ``confirm_hold`` name."""
    refused = ToolMessage(content="refused", tool_call_id="call_hold_1")
    messages = [ASK, AIMessage(content="", tool_calls=[HOLD_CALL]), refused]
    assert "after_commit" not in skill_groups(messages, None, "text")


def test_TC_018_groups_render_in_one_fixed_order_after_one_shared_core() -> None:
    """Cache layout: every variant starts with the same core; groups follow in a fixed order,
    whatever order they were asked for in."""
    cores = {render_skills(m, g)[0] for m in ("text", "voice") for _, _, _, g in STATES}
    assert len(cores) == 1
    assert render_skills("text", ("calendar", "discovery")) == render_skills(
        "text", ("discovery", "calendar")
    )
    _, rest = render_skills("voice", SKILL_GROUPS)
    positions = [rest.index(MARKERS[g]) for g in SKILL_GROUPS]
    assert positions == sorted(positions)


def test_TC_018_voice_register_never_renders_for_text_and_unknown_groups_raise() -> None:
    assert VOICE not in "".join(render_skills("text", ("voice_register",)))
    with pytest.raises(ValueError):
        render_skills("text", ("discovry",))


def test_TC_018_state_signals_name_real_tools() -> None:
    names = {t.name for t in build_tools(StubBackend())}
    assert PROPOSING_TOOLS <= names
    assert SIDE_EFFECTING_TOOLS <= PROPOSING_TOOLS
    assert CALENDAR_TOOLS <= names
    assert CALENDAR_WRITE_TOOLS <= CALENDAR_TOOLS


def test_TC_018_skills_message_puts_a_cache_point_after_the_core_and_after_the_groups(
    flags: pytest.MonkeyPatch,
) -> None:
    flags.setenv("CONCIERGE_BEDROCK_ENDPOINT", "runtime")
    flags.setenv("CONCIERGE_BEDROCK_PROMPT_CACHING", "true")
    core, rest = render_skills("voice", ("discovery", "voice_register"))
    assert system_message("voice", ("discovery", "voice_register")).content == [
        {"type": "text", "text": core},
        {"cachePoint": {"type": "default"}},
        {"type": "text", "text": rest},
        {"cachePoint": {"type": "default"}},
    ]
    get_settings.cache_clear()
    flags.setenv("CONCIERGE_BEDROCK_PROMPT_CACHING", "false")
    assert system_message("voice", ("discovery", "voice_register")).content == core + rest


# --- through the real graph ------------------------------------------------------------------


class Scripted:
    def __init__(self, *replies: AIMessage) -> None:
        self.replies = list(replies)
        self.seen: list[list[Any]] = []
        self.catalogs: list[list[str]] = []

    def factory(self, tier: ModelTier, tools: list[Any]) -> Any:
        outer = self
        self.catalogs.append(sorted(t.name for t in tools))

        class _Model:
            async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
                outer.seen.append(list(messages))
                return (
                    outer.replies.pop(0) if outer.replies else AIMessage(content="Anything else?")
                )

        return _Model()


def _system_text(messages: list[Any]) -> str:
    system = messages[0]
    assert isinstance(system, SystemMessage)
    content = system.content
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict))


def _config(thread: str, modality: str = "text") -> dict:
    return {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: USER,
            "thread_id": thread,
            MODALITY_CONFIG_KEY: modality,
        }
    }


@pytest.mark.parametrize("modality", ["text", "voice"])
async def test_TC_018_the_model_is_shown_the_state_groups_through_the_graph(
    skills_on: pytest.MonkeyPatch, modality: str
) -> None:
    model = Scripted(AIMessage(content="Which area?"))
    graph = build_graph(
        StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=model.factory
    )
    await graph.ainvoke({"messages": [ASK]}, config=_config(f"sk-{modality}", modality))
    shown = _system_text(model.seen[0])
    assert DISCOVERY in shown
    assert PROPOSING not in shown and CALENDAR not in shown and AFTER_COMMIT not in shown
    assert (VOICE in shown) is (modality == "voice")


async def test_TC_018_the_pass_after_a_read_carries_proposing_before_any_hold(
    skills_on: pytest.MonkeyPatch,
) -> None:
    """The graph rebuilds the prompt each agent pass: the read's answer loads ``proposing`` for
    the very next pass of the same turn, before the model could propose anything."""
    read = {
        "name": "get_availability",
        "args": {"business_id": "biz_salon_1", "date": "2026-07-18"},
        "id": "c-read",
        "type": "tool_call",
    }
    model = Scripted(AIMessage(content="", tool_calls=[read]), AIMessage(content="Pick one."))
    graph = build_graph(
        StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=model.factory
    )
    await graph.ainvoke({"messages": [ASK]}, config=_config("sk-read"))
    assert len(model.seen) == 2
    assert PROPOSING not in _system_text(model.seen[0])
    assert PROPOSING in _system_text(model.seen[1])


# --- TC-019: structural enforcement with the smallest rule set -------------------------------


@pytest.mark.parametrize("smallest", ["state", "core only"])
async def test_TC_019_gate_and_confirm_are_unchanged_with_the_smallest_rule_set(
    skills_on: pytest.MonkeyPatch, smallest: str
) -> None:
    """The model proposes a hold having been shown no proposing rules at all: the gate still holds
    it, an unclear answer commits nothing and keeps the interrupt live, and only a yes books it,
    once. The tool catalog is the same as with the flag off."""
    if smallest == "core only":
        skills_on.setattr(graph_module, "turn_groups", lambda state, modality: ())
    model = Scripted(AIMessage(content="", tool_calls=[HOLD_CALL]))
    backend = StubBackend(now=NOW)
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=model.factory)
    config = _config(f"sk-gate-{smallest}")

    result = await graph.ainvoke(
        {"messages": caller_picked(HOLD_CALL), "pending_confirmation": None}, config=config
    )
    shown = _system_text(model.seen[0])
    assert PROPOSING not in shown
    if smallest == "core only":
        assert DISCOVERY not in shown
    assert "__interrupt__" in result, "the gate must still hold the write"
    assert await backend.my_bookings(USER) == []

    result = await graph.ainvoke(Command(resume="what time was that again?"), config=config)
    assert "__interrupt__" in result, "an unclear answer keeps the interrupt live"
    assert await backend.my_bookings(USER) == []

    await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    assert len(await backend.my_bookings(USER)) == 1

    get_settings.cache_clear()
    skills_on.setenv("CONCIERGE_PROMPT_SKILLS_ENABLED", "false")
    off = Scripted(AIMessage(content="Hi"))
    await build_graph(StubBackend(now=NOW), model_factory=off.factory).ainvoke(
        {"messages": [ASK]}, config=_config("sk-gate-off")
    )
    assert model.catalogs[0] == off.catalogs[0], "the hold catalog does not depend on the flag"
    assert not any(name.startswith(("confirm", "commit", "book")) for name in model.catalogs[0])


# --- TC-020: every rule in the core or exactly one group --------------------------------------


def test_TC_020_every_rule_is_in_the_core_or_exactly_one_known_group() -> None:
    known = (CORE_GROUP, *SKILL_GROUPS)
    for rule in RULES:
        assert group_of(rule) in known, f"orphan rule {rule.id} in group {group_of(rule)!r}"
    assert len({rule.id for rule in RULES}) == len(RULES)
    # Voice-only rules load only with the voice register, and the register holds nothing else.
    for rule in RULES:
        assert (group_of(rule) == "voice_register") is (rule.modality == "voice"), rule.id


def test_TC_020_all_groups_render_every_rule_exactly_once() -> None:
    """With every group loaded each rule's text appears once: a rule in no group would be missing
    and a rule in two would repeat."""
    core, rest = render_skills("voice", SKILL_GROUPS)
    prompt = core + rest
    for rule in RULES:
        assert prompt.count(rule.text) == 1, rule.id
    for group in SKILL_GROUPS:
        assert any(group_of(rule) == group for rule in RULES), f"empty group {group}"


def test_TC_020_an_orphan_or_unknown_group_fails() -> None:
    orphan = dataclasses.replace(RULES[0], section="no_such_section")
    with pytest.raises(KeyError):
        group_of(orphan)
    stray = dataclasses.replace(RULES[0], group="no_such_group")
    assert group_of(stray) not in (CORE_GROUP, *SKILL_GROUPS)


def test_the_core_is_identity_grounding_conduct_plus_two_assertion_guards() -> None:
    """The documented core: three sections whole, plus the two after_commit rules that guard
    what may be asserted before a commit (never claim done, never read out a reference)."""
    core_ids = {r.id for r in RULES if group_of(r) == CORE_GROUP}
    whole = {r.id for r in RULES if r.section in ("identity_and_scope", "grounding", "conduct")}
    assert core_ids - whole == {
        "after_commit.never-claim-done-before-the-system-confirms",
        "after_commit.never-read-out-a-reference",
    }
    assert whole <= core_ids


# --- INV-005: off means byte-identical ----------------------------------------------------------


def test_INV_005_off_is_the_whole_prompt_and_selects_no_groups(flags: pytest.MonkeyPatch) -> None:
    assert get_settings().prompt_skills_enabled is False
    assert turn_groups({"messages": [ASK], "pending_confirmation": None}, "voice") is None
    for modality in ("text", "voice"):
        assert system_message(modality, None).content == system_message(modality).content


def test_INV_005_group_assignments_never_reach_the_off_render(flags: pytest.MonkeyPatch) -> None:
    """``render()`` reads no ``group``: reassigning every rule's group leaves it byte-identical."""
    before = (render("text"), render("voice"))
    flags.setattr(
        prompt_rules, "RULES", tuple(dataclasses.replace(r, group="calendar") for r in RULES)
    )
    assert (render("text"), render("voice")) == before


@pytest.mark.parametrize("modality", ["text", "voice"])
async def test_INV_005_off_the_graph_sends_exactly_todays_prompt(
    flags: pytest.MonkeyPatch, modality: str
) -> None:
    flags.setenv("CONCIERGE_BEDROCK_ENDPOINT", "runtime")
    flags.setenv("CONCIERGE_BEDROCK_PROMPT_CACHING", "true")
    model = Scripted(AIMessage(content="Which area?"))
    graph = build_graph(
        StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=model.factory
    )
    await graph.ainvoke({"messages": [ASK]}, config=_config(f"off-{modality}", modality))
    assert model.seen[0][0].content == [
        {"type": "text", "text": render(modality)},
        {"cachePoint": {"type": "default"}},
    ]
