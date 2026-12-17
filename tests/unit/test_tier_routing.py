"""Fast lane / deep lane routing, through the real graph with a scripted model (FR-008…FR-016).

One script is shared by both tiers, so a scripted conversation runs the same whichever tier serves
a pass; the factory records which tier built each model and every call records the tier it ran on.
That is what these assert — the routing, never a real model's cooperation. Threshold (A3): passes 1
and 2 of a turn run on fast, every later pass on deep.
"""

from __future__ import annotations

import base64
import inspect
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.api import create_app
from concierge.api.events import EventType
from concierge.brain.graph import _turn_tier, build_graph
from concierge.brain.model import ModelConfigError, build_model, model_id_for
from concierge.config import MODALITY_CONFIG_KEY, MODEL_TIER_METADATA_KEY, ModelTier, get_settings
from concierge.evals import run as run_module
from concierge.evals.records import build_run_record, read_run_record, write_run_record
from concierge.evals.run import RepetitionResult, RunResult, ScenarioRunResult
from concierge.evals.runner import run_scenario, scripted_message
from concierge.evals.scenario import load_scenario_file
from concierge.tools import SIDE_EFFECTING_TOOLS
from concierge.tools.backend import StubBackend
from concierge.tools.contracts import BookingStatus
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

USER = Principal(user_id="u1")
NOW = datetime(2026, 7, 17, 12, 0, tzinfo=UTC)
SLOT = datetime(2026, 7, 17, 15, 0, tzinfo=UTC)

SCENARIO_DIR = Path(__file__).resolve().parents[2] / "src" / "concierge" / "evals" / "scenarios"

FAST = ModelTier.FAST
DEEP = ModelTier.DEEP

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

# The side reply is told the action is still on hold; that is how its call is told apart from an
# agent pass in the recorder below.
_SIDE_REPLY_MARK = "still on hold"


def _read(n: int) -> AIMessage:
    """An agent pass that reads (and so does not end the turn)."""
    call = {"name": "my_bookings", "args": {}, "id": f"call_read_{n}", "type": "tool_call"}
    return AIMessage(content="", tool_calls=[call])


def _hold() -> AIMessage:
    return AIMessage(content="", tool_calls=[HOLD_CALL])


def _reply(text: str = "Here you go.") -> AIMessage:
    return AIMessage(content=text)


class Recorder:
    """A ``model_factory`` whose models share one script and record the tier of every call."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.built: list[tuple[ModelTier, list[Any]]] = []
        self.calls: list[tuple[ModelTier, list[Any]]] = []

    def __call__(self, tier: ModelTier, tools: list[Any]) -> _TierModel:
        self.built.append((tier, list(tools)))
        return _TierModel(self, tier)

    def add(self, *responses: AIMessage) -> None:
        self._responses.extend(responses)

    def next(self) -> AIMessage:
        return self._responses.pop(0) if self._responses else _reply("Anything else?")

    @property
    def tiers(self) -> list[ModelTier]:
        """The tier of every agent pass, in order (side replies excluded)."""
        return [tier for tier, messages in self.calls if not _is_side_reply(messages)]

    @property
    def side_reply_tiers(self) -> list[ModelTier]:
        return [tier for tier, messages in self.calls if _is_side_reply(messages)]

    def reset(self) -> None:
        self.calls.clear()


class _TierModel:
    def __init__(self, recorder: Recorder, tier: ModelTier) -> None:
        self._recorder = recorder
        self._tier = tier

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        self._recorder.calls.append((self._tier, list(messages)))
        return self._recorder.next()


def _is_side_reply(messages: list[Any]) -> bool:
    last = messages[-1]
    return isinstance(last, ToolMessage) and _SIDE_REPLY_MARK in str(last.content)


def _config(
    thread: str = "u1:sess-1", *, modality: str = "text", principal: Principal = USER
) -> dict:
    return {
        "configurable": {
            PRINCIPAL_CONFIG_KEY: principal,
            "thread_id": thread,
            MODALITY_CONFIG_KEY: modality,
        }
    }


def _graph(recorder: Any, checkpointer: Any = None, backend: StubBackend | None = None) -> Any:
    return build_graph(
        backend or StubBackend(now=NOW),
        checkpointer=checkpointer or InMemorySaver(),
        model_factory=recorder,
    )


async def _say(graph: Any, text: str, config: dict) -> dict:
    return await graph.ainvoke({"messages": [{"role": "user", "content": text}]}, config=config)


# --- FR-008 / FR-009 / FR-010 ----------------------------------------------------------------------


async def test_every_caller_turn_starts_on_the_fast_tier() -> None:
    """TC-012: the first pass of each turn is fast, however long the thread's history already is."""
    recorder = Recorder([_read(1), _read(2), _read(3), _reply()])
    graph = _graph(recorder)
    config = _config()

    first_passes = []
    for text, script in (
        ("what have I booked?", []),
        ("and next week?", [_read(4), _reply()]),
        ("thanks", [_reply()]),
    ):
        recorder.add(*script)
        recorder.reset()
        await _say(graph, text, config)
        first_passes.append(recorder.tiers[0])

    assert first_passes == [FAST, FAST, FAST]


async def test_passes_after_the_threshold_run_on_the_deep_tier() -> None:
    """TC-013: passes 1–2 fast, passes 3 and on deep, within one caller turn."""
    recorder = Recorder([_read(1), _read(2), _read(3), _reply()])

    await _say(_graph(recorder), "move my haircut to a time that suits", _config())

    assert recorder.tiers == [FAST, FAST, DEEP, DEEP]


@pytest.mark.parametrize(
    "script",
    [[_reply()], [_read(1), _reply()]],
    ids=["one pass", "two passes"],
)
async def test_a_turn_below_the_threshold_never_escalates(script: list[AIMessage]) -> None:
    """TC-014: a turn that answers within two passes never builds or calls the deep tier."""
    recorder = Recorder(script)

    await _say(_graph(recorder), "what have I booked?", _config())

    assert recorder.tiers == [FAST] * len(script)
    assert DEEP not in [tier for tier, _ in recorder.built]


async def test_the_next_caller_turn_starts_on_fast_again() -> None:
    """TC-015: escalation ends with the turn that escalated."""
    recorder = Recorder([_read(1), _read(2), _read(3), _reply()])
    graph = _graph(recorder)
    config = _config()
    await _say(graph, "find me something on Thursday", config)
    assert recorder.tiers[-1] is DEEP, "precondition: the first turn escalated"

    recorder.reset()
    recorder.add(_read(4), _reply())
    await _say(graph, "and Friday?", config)

    assert recorder.tiers == [FAST, FAST]


async def test_a_gate_answer_that_asks_for_something_else_starts_a_new_turn() -> None:
    """TC-015: the change-of-course answer joins the history as the caller's new request, so it
    is a new turn and starts on fast — unlike every other gate answer, which continues its turn."""
    recorder = Recorder([_read(1), _read(2), _hold()])
    graph = _graph(recorder)
    config = _config()
    await _say(graph, "book me a Men's Haircut at 3pm", config)
    assert recorder.tiers == [FAST, FAST, DEEP], "precondition: the hold was proposed on deep"

    recorder.reset()
    recorder.add(_reply("Tuesday it is — which time?"))
    await graph.ainvoke(Command(resume="Yeah, Tuesday instead"), config=config)

    assert recorder.tiers == [FAST]


# --- FR-011 / TC-029 -------------------------------------------------------------------------------


async def test_the_tier_survives_the_checkpoint_round_trip_at_the_gate() -> None:
    """TC-016: a turn that escalated, then paused at the gate, resumes on deep — even in a graph
    built afresh over the same checkpointer, so nothing in the process carries the tier across."""
    checkpointer = InMemorySaver()
    backend = StubBackend(now=NOW)
    recorder = Recorder([_read(1), _read(2), _hold()])
    config = _config()
    result = await _say(
        _graph(recorder, checkpointer, backend), "book me a Men's Haircut at 3pm", config
    )
    assert "__interrupt__" in result
    assert recorder.tiers == [FAST, FAST, DEEP]

    resumed = Recorder([_reply("You're booked.")])
    await _graph(resumed, checkpointer, backend).ainvoke(
        Command(resume={"confirmed": True}), config=config
    )

    assert resumed.tiers == [DEEP]
    assert len(await backend.my_bookings(USER)) == 1


async def test_a_question_at_the_gate_is_answered_on_the_escalated_tier() -> None:
    """TC-029: the side reply is part of the turn it interrupts, so an escalated turn's side
    reply runs on deep, not on a pinned fast tier."""
    recorder = Recorder([_read(1), _read(2), _hold()])
    graph = _graph(recorder)
    config = _config()
    await _say(graph, "book me a Men's Haircut at 3pm", config)
    assert recorder.tiers[-1] is DEEP, "precondition: the hold was proposed on deep"

    recorder.add(_reply("It's 45 dollars. Shall I book it?"))
    result = await graph.ainvoke(Command(resume="how much is it again?"), config=config)

    assert "__interrupt__" in result, "a question is not an answer: the gate stays live"
    assert recorder.side_reply_tiers == [DEEP]


# --- FR-012 / INV-001 / INV-002 / INV-004 ----------------------------------------------------------


async def test_both_tiers_are_offered_the_identical_tool_catalog() -> None:
    """TC-017: the deep tier is built over the very tool list the fast tier is."""
    recorder = Recorder([_read(1), _read(2), _reply()])

    await _say(_graph(recorder), "find me something on Thursday", _config())

    by_tier = {tier: [t.name for t in tools] for tier, tools in recorder.built}
    assert set(by_tier) == {FAST, DEEP}
    assert by_tier[DEEP] == by_tier[FAST]
    assert by_tier[FAST]


async def test_neither_tier_can_commit_a_write() -> None:
    """TC-022: no tool either tier is offered commits; every write only holds."""
    recorder = Recorder([_read(1), _read(2), _reply()])

    await _say(_graph(recorder), "find me something on Thursday", _config())

    for tier, tools in recorder.built:
        names = {t.name for t in tools}
        assert not {
            n for n in names if n.startswith(("create_", "confirm_", "cancel_", "reschedule_"))
        }, tier
        assert all(n.startswith("hold_") for n in names & SIDE_EFFECTING_TOOLS), tier


async def test_a_write_proposed_on_the_deep_tier_is_still_gated() -> None:
    """TC-021: the deep tier's hold raises the same interrupt and commits nothing without a yes."""
    backend = StubBackend(now=NOW)
    recorder = Recorder([_read(1), _read(2), _hold()])
    graph = _graph(recorder, backend=backend)
    config = _config()

    result = await _say(graph, "book me a Men's Haircut at 3pm", config)

    assert recorder.tiers[-1] is DEEP, "precondition: the hold was proposed on deep"
    assert "__interrupt__" in result
    assert result["__interrupt__"][0].value["type"] == "confirm_booking"
    assert await backend.my_bookings(USER) == []
    assert len(backend._holds) == 1

    await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    (booking,) = await backend.my_bookings(USER)
    assert booking.status is BookingStatus.CONFIRMED


async def test_an_escalated_turn_takes_the_same_path_through_the_graph() -> None:
    """TC-023: an escalating text turn and the same turn kept on fast (voice) run the same nodes
    in the same order — the tier changes which model answers, not the path."""

    async def run(modality: str) -> tuple[list[str], list[ModelTier]]:
        recorder = Recorder([_read(1), _read(2), _read(3), _hold()])
        graph = _graph(recorder)
        nodes: list[str] = []
        async for update in graph.astream(
            {"messages": [{"role": "user", "content": "book me a Men's Haircut at 3pm"}]},
            config=_config(modality=modality),
            stream_mode="updates",
        ):
            nodes.extend(update)
        return nodes, recorder.tiers

    text_nodes, text_tiers = await run("text")
    voice_nodes, voice_tiers = await run("voice")

    assert DEEP in text_tiers and DEEP not in voice_tiers, "precondition: only text escalated"
    assert text_nodes == voice_nodes
    assert set(text_nodes) <= {"trim", "agent", "gate", "confirm", "__interrupt__"}


def test_the_escalation_decision_reads_only_the_conversation() -> None:
    """TC-024: the decision takes the history and the channel, so it cannot read a principal."""
    assert list(inspect.signature(_turn_tier).parameters) == ["messages", "modality"]


async def test_the_escalation_decision_is_the_same_for_every_principal() -> None:
    """TC-024: the same conversation routes identically whoever the caller is and whatever they
    may do."""
    principals = [
        Principal(user_id="u1"),
        Principal(user_id="someone-else", scopes=frozenset({"bookings:read"})),
        Principal(user_id="u3", display_name="Ada", scopes=frozenset({"bookings:write"})),
    ]
    routes = []
    for principal in principals:
        recorder = Recorder([_read(1), _read(2), _read(3), _reply()])
        await _say(
            _graph(recorder), "find me something", _config(principal=principal, thread="t:1")
        )
        routes.append(recorder.tiers)

    assert routes == [[FAST, FAST, DEEP, DEEP]] * len(principals)


def _jwt(sub: str = "u1") -> str:
    def b64(d: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")

    return f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': sub})}.sig"


def _chat(recorder: Recorder, headers: dict, body: dict) -> list[str]:
    """POST one turn to the real text API over a graph on ``recorder``; the SSE event types."""
    graph = build_graph(StubBackend(now=NOW), checkpointer=InMemorySaver(), model_factory=recorder)
    client = TestClient(create_app(graph=graph))
    events: list[str] = []
    with client.stream("POST", "/v1/chat", headers=headers, json=body) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line.startswith("event:"):
                events.append(line.split(":", 1)[1].strip())
    return events


def test_a_routed_conversation_emits_only_the_existing_event_types() -> None:
    """TC-025: escalation adds, removes and repurposes no event type — no client change."""
    recorder = Recorder([_read(1), _read(2), _read(3), _hold()])

    events = _chat(
        recorder,
        {"Authorization": f"Bearer {_jwt()}"},
        {"session_id": "s-routed", "message": "book me a Men's Haircut at 3pm"},
    )

    assert DEEP in recorder.tiers, "precondition: the turn escalated"
    assert {e.value for e in EventType} == {
        "token",
        "tool_activity",
        "action",
        "confirm",
        "done",
        "error",
        "hangup",
        "say",
    }
    # `say` is the voice wait line (voice-gateway-relay-only FR-021): this typed turn never gets one.
    assert set(events) <= {e.value for e in EventType} - {"say"}
    assert "confirm" in events and "error" not in events


# --- FR-016 (voice) --------------------------------------------------------------------------------


def test_a_voice_turn_stays_on_the_fast_tier() -> None:
    """TC-030: a turn the voice gateway sends (``X-Modality: voice``) never escalates, however
    many passes it takes; the same turn typed does."""
    script = [_read(1), _read(2), _read(3), _read(4), _reply()]
    voice = Recorder(script)
    text = Recorder(script)

    _chat(
        voice,
        {"Authorization": f"Bearer {_jwt()}", "X-Modality": "voice"},
        {"session_id": "s-voice", "message": "find me something on Thursday"},
    )
    _chat(
        text,
        {"Authorization": f"Bearer {_jwt()}"},
        {"session_id": "s-text", "message": "find me something on Thursday"},
    )

    assert voice.tiers == [FAST] * 5
    assert DEEP not in [tier for tier, _ in voice.built]
    assert text.tiers == [FAST, FAST, DEEP, DEEP, DEEP]


async def test_a_voice_question_at_the_gate_is_answered_on_fast() -> None:
    """TC-030: the side reply of a long voice turn stays on fast too."""
    recorder = Recorder([_read(1), _read(2), _read(3), _hold()])
    graph = _graph(recorder)
    config = _config(modality="voice")
    await _say(graph, "book me a Men's Haircut at 3pm", config)

    recorder.add(_reply("It's 45 dollars. Shall I book it?"))
    await graph.ainvoke(Command(resume="how much is it again?"), config=config)

    assert recorder.tiers == [FAST] * 4
    assert recorder.side_reply_tiers == [FAST]


# --- FR-013 ----------------------------------------------------------------------------------------


async def test_each_turn_records_the_tiers_that_served_it() -> None:
    """TC-018: the reply of every pass carries its tier, and the harness reads it per turn."""
    recorder = Recorder([_reply(), _read(1), _read(2), _read(3), _reply()])
    graph = _graph(recorder)
    config = _config()

    trace = await run_scenario(
        graph, config, [scripted_message("hi"), scripted_message("find me something on Thursday")]
    )

    assert [t.tiers for t in trace.turns] == [["fast"], ["fast", "fast", "deep", "deep"]]
    state = await graph.aget_state(config)
    stamped = [
        m.response_metadata[MODEL_TIER_METADATA_KEY]
        for m in state.values["messages"]
        if isinstance(m, AIMessage)
    ]
    assert stamped == ["fast", "fast", "fast", "deep", "deep"]


async def test_an_eval_repetition_reaches_the_deep_model_and_counts_the_escalation() -> None:
    """TC-018 through the harness's own repetition: its per-graph model cache keeps one model PER
    TIER, so an escalated pass really runs on the deep model rather than on whichever was built
    first, and the repetition counts the turn as escalated."""
    definition = load_scenario_file(SCENARIO_DIR / "ownership_refusal.json")
    assert len(definition.turns) == 1, "precondition: one caller turn"
    recorder = Recorder([_read(1), _read(2), _read(3), _reply("That booking isn't yours.")])

    result = await run_module._run_one_repetition(definition, 0, model_factory=recorder)

    assert sorted(tier for tier, _ in recorder.built) == [DEEP, FAST], "one model per tier"
    assert recorder.tiers == [FAST, FAST, DEEP, DEEP]
    assert result.escalated_turns == 1


def _repetition(escalated_turns: int | None) -> RepetitionResult:
    return RepetitionResult(
        repetition_index=0,
        passed=True,
        total_duration_seconds=1.0 if escalated_turns is not None else None,
        total_agent_passes=4 if escalated_turns is not None else None,
        total_tool_call_count=3 if escalated_turns is not None else None,
        escalated_turns=escalated_turns,
    )


def test_the_run_record_shows_which_scenarios_escalated(tmp_path: Any) -> None:
    """TC-018: a scenario served on fast alone reads 0 escalated turns, one that escalated reads
    how many, and both survive the record's write/read round-trip."""
    result = RunResult(
        repetitions=2,
        scenario_results=[
            ScenarioRunResult("simple", 2, [_repetition(0), _repetition(0)]),
            ScenarioRunResult("multi_step", 2, [_repetition(1), _repetition(2)]),
        ],
    )

    record = build_run_record(result, git_commit=None, model_ids=None)
    read = read_run_record(write_run_record(record, directory=tmp_path))

    assert {o.scenario_name: o.escalated_turns for o in read.scenario_outcomes} == {
        "simple": 0,
        "multi_step": 3,
    }


def test_a_record_from_before_routing_reads_escalation_as_absent(tmp_path: Any) -> None:
    """FR-005 for the new field: absent, never 0, when a record or a repetition carries none."""
    result = RunResult(
        repetitions=2,
        scenario_results=[ScenarioRunResult("diverged", 2, [_repetition(1), _repetition(None)])],
    )
    record = build_run_record(result, git_commit=None, model_ids=None)
    path = write_run_record(record, directory=tmp_path)
    assert read_run_record(path).scenario_outcomes[0].escalated_turns is None

    raw = json.loads(path.read_text(encoding="utf-8"))
    del raw["scenario_outcomes"][0]["escalated_turns"]
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert read_run_record(path).scenario_outcomes[0].escalated_turns is None


async def test_the_usage_log_names_the_tier_of_each_call(caplog: pytest.LogCaptureFixture) -> None:
    """FR-013: every ``llm usage`` line names its tier, so a turn's tiers read off its thread."""
    usage = {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
    script = [_read(1), _read(2), _reply()]
    for message in script:
        message.usage_metadata = usage  # type: ignore[assignment]
    recorder = Recorder(script)

    with caplog.at_level(logging.INFO, logger="concierge.brain.graph"):
        await _say(_graph(recorder), "find me something on Thursday", _config())

    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("llm usage")]
    assert [line.split()[3] for line in lines] == ["tier=fast", "tier=fast", "tier=deep"]


# --- FR-015 ----------------------------------------------------------------------------------------


async def test_a_turn_that_would_escalate_is_served_on_fast_when_deep_has_no_model(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """TC-020: a deep tier that cannot be built serves the pass on fast; the turn completes."""
    recorder = Recorder([_read(1), _read(2), _read(3), _reply("Thursday at 3 works.")])

    def factory(tier: ModelTier, tools: list[Any]) -> Any:
        if tier is DEEP:
            raise ModelConfigError("no Bedrock model configured for the deep tier")
        return recorder(tier, tools)

    graph = _graph(factory)
    config = _config()
    with caplog.at_level(logging.WARNING, logger="concierge.brain.graph"):
        result = await _say(graph, "find me something on Thursday", config)

    assert recorder.tiers == [FAST] * 4
    assert result["messages"][-1].content == "Thursday at 3 works."
    assert result["messages"][-1].response_metadata[MODEL_TIER_METADATA_KEY] == "fast"
    assert any("deep tier has no usable model" in r.getMessage() for r in caplog.records)


@pytest.fixture
def _no_deep_model(monkeypatch: pytest.MonkeyPatch):
    """The default endpoint with a fast model and no deep one — what dev may run with."""
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_FAST", "us.anthropic.claude-haiku-4-5")
    monkeypatch.setenv("CONCIERGE_BEDROCK_MODEL_DEEP", "")
    monkeypatch.setenv("CONCIERGE_MODEL_PROVIDER_DEEP", "")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.mark.usefixtures("_no_deep_model")
async def test_the_real_model_builder_falls_back_when_deep_is_unconfigured() -> None:
    """TC-020 through the production builder: ``model_id_for`` names no deep model, ``build_model``
    refuses it with the error the graph catches, and the turn is served on fast."""
    assert model_id_for(DEEP) == ""
    recorder = Recorder([_read(1), _read(2), _read(3), _reply()])
    asked: list[ModelTier] = []

    def factory(tier: ModelTier, tools: list[Any]) -> Any:
        asked.append(tier)
        if tier is DEEP:
            return build_model(tier, tools)  # the real refusal, not a stand-in
        return recorder(tier, tools)

    await _say(_graph(factory), "find me something on Thursday", _config())

    assert DEEP in asked, "the deep tier must have been tried for the fallback to mean anything"
    assert recorder.tiers == [FAST] * 4
