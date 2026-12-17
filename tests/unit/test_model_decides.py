"""The model decides intent and consent; code keeps the hard checks (#286, ``model_decides``).

Real graph, real ``StubBackend`` (counted by ``SpyBackend``), and an injected model that plays
three roles by the catalog it is built with: the concierge (``hold_*`` tools in it), the consent
judge (only ``consent_verdict``) and the reply to a question at an open hold (reads only). Every
assertion is a COUNT: LangGraph replays ``confirm`` on resume, and a commit or a judge call that
ran twice would show here.

The failure turns are today's dev calls (2026-12-02, call C): at a move readback the caller said
"Yes, go ahead and move, yes" and "It was a yes", and the word lists threw both away.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from datetime import datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.api import _must_restate_gate, create_app
from concierge.brain import consent
from concierge.brain.caller_pick import NOT_OFFERED_PREFIX
from concierge.brain.graph import build_graph, delegated_answer
from concierge.config import (
    LOCATION_CONFIG_KEY,
    MODALITY_CONFIG_KEY,
    TIMEZONE_CONFIG_KEY,
    ModelTier,
    get_settings,
)
from concierge.tools.ask_first import ASK_FIRST_PREFIX
from concierge.tools.contracts import BookingStatus
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from .test_ask_first_booking import WEEKDAY, ScriptedModel, _find, _result, _turn, one_time
from .test_ask_first_booking import _config as _ask_first_config
from .test_confirm_outcomes import SLOT, SpyBackend
from .test_conversation_log_agents import StreamingScriptedModel
from .test_conversation_log_agents import _turn as app_turn

USER = Principal(user_id="u1", display_name="Seo Park")
NEW_START = "2026-07-21T10:00:00+10:00"
"""A time the stub's availability read returns for the day after SLOT (asserted, not assumed)."""
MOVE_WORDS = "Yes, go ahead and move, yes"


@pytest.fixture
def decides(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("CONCIERGE_MODEL_DECIDES", "true")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class CountingBackend(SpyBackend):
    """SpyBackend that also counts the caller's booking reads."""

    async def my_bookings(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append("my_bookings")
        return await super().my_bookings(*args, **kwargs)


class Roles:
    """One injected model factory, three scripted roles, each with its own queue and count."""

    def __init__(self, *, judge_delay: float = 0.0) -> None:
        self.agent: list[AIMessage] = []
        self.judge: list[AIMessage] = []
        self.question: list[AIMessage] = []
        self.calls = {"agent": 0, "judge": 0, "question": 0}
        self.tiers: dict[str, list[ModelTier]] = {"agent": [], "judge": [], "question": []}
        self.seen: dict[str, list[Any]] = {"agent": [], "judge": [], "question": []}
        self.judge_delay = judge_delay

    def factory(self, tier: ModelTier, tools: list[Any]) -> Any:
        names = {getattr(t, "name", "") for t in tools}
        if consent.VERDICT_TOOL_NAME in names:
            role = "judge"
        elif "hold_create_booking" in names:
            role = "agent"
        else:
            role = "question"
        roles = self

        class _Model:
            async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
                roles.calls[role] += 1
                roles.tiers[role].append(tier)
                roles.seen[role].append(messages)
                if role == "judge" and tier is ModelTier.DEEP and roles.judge_delay:
                    await asyncio.sleep(roles.judge_delay)
                queue = getattr(roles, role)
                if queue:
                    return queue.pop(0)
                return AIMessage(content="Anything else?")

        return _Model()


def _config(thread: str, modality: str | None = None) -> dict:
    configurable: dict[str, Any] = {
        PRINCIPAL_CONFIG_KEY: USER,
        "thread_id": thread,
        LOCATION_CONFIG_KEY: (-27.4698, 153.0251),
        TIMEZONE_CONFIG_KEY: "Australia/Brisbane",
    }
    if modality is not None:
        configurable[MODALITY_CONFIG_KEY] = modality
    return {"configurable": configurable}


def _call(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


async def _propose_move(
    thread: str, *, modality: str | None = None, start: str = NEW_START
) -> tuple[CountingBackend, Roles, Any, dict, str]:
    """Read the bookings, read the next day's free times, hold a move to ``start``. Returns the
    backend, the roles, the graph, the config and the live hold's id."""
    backend = CountingBackend()
    backend.seed_booking(SLOT, BookingStatus.CONFIRMED)
    roles = Roles()
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=roles.factory)
    config = _config(thread, modality)
    roles.agent.append(AIMessage(content="", tool_calls=[_call("my_bookings", {}, "c_list")]))
    first = await graph.ainvoke(
        {"messages": [HumanMessage(content="Can we move my Friday haircut?")]}, config=config
    )
    row = json.loads(
        next(m for m in first["messages"] if getattr(m, "tool_call_id", "") == "c_list").content
    )[0]
    day = (SLOT + timedelta(days=1)).date().isoformat()
    availability = _call(
        "get_availability",
        {
            "business_id": row["business_id"],
            "service": "Men's Haircut",
            "date_from": day,
            "date_to": day,
            "location_id": row["location_id"],
        },
        "c_avail",
    )
    hold = _call(
        "hold_reschedule_booking",
        {"booking_ref": row["booking_ref"], "new_start_at": start},
        "c_hold",
    )
    roles.agent += [
        AIMessage(content="", tool_calls=[availability]),
        AIMessage(content="", tool_calls=[hold]),
    ]
    # The caller names no time: which one they meant is the model's to read, not a word rule's.
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="The next day, around the same time")]}, config=config
    )
    offered = next(
        m.content for m in result["messages"] if getattr(m, "tool_call_id", "") == "c_avail"
    )
    assert NEW_START in offered, "the held time is one the availability read returned"
    state = await graph.aget_state(config)
    pending = state.values.get("pending_confirmation")
    hold_id = pending["hold_id"] if pending else ""
    return backend, roles, graph, config, hold_id


def _verdict(hold_id: str, verdict: str, quote: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            _call(
                consent.VERDICT_TOOL_NAME,
                {
                    "hold_id": consent.hold_reference(hold_id),
                    "verdict": verdict,
                    "quote": quote,
                    "reason": "scripted",
                },
                "c_verdict",
            )
        ],
    )


def _said(words: str, **heard: Any) -> dict[str, Any]:
    """A spoken gate answer as the API resumes with it under the flag."""
    return {
        "text": words,
        consent.HEARD_KEY: {
            "interrupted": False,
            "readback_unheard": False,
            "played_ms": None,
            "total_ms": None,
            **heard,
        },
    }


async def _pending(graph: Any, config: dict) -> Any:
    return (await graph.aget_state(config)).values.get("pending_confirmation")


async def _gate(graph: Any, config: dict) -> Any:
    state = await graph.aget_state(config)
    return state.interrupts[0].value if state.interrupts else None


# --- Today's failure turns, flag on -------------------------------------------------------------


async def test_yes_go_ahead_and_move_at_a_move_readback_commits(decides: None) -> None:
    backend, roles, graph, config, hold_id = await _propose_move("u1:md-move")
    assert backend.count("create_hold") == 1
    roles.judge.append(_verdict(hold_id, "yes", "Yes, go ahead and move"))

    # Pressed over the readback's tail: a fact for the model, not a reason to withhold the words.
    await graph.ainvoke(
        Command(resume=_said(MOVE_WORDS, interrupted=True, played_ms=6100, total_ms=6800)),
        config=config,
    )

    assert backend.count("confirm_hold") == 1
    assert backend.count("release_hold") == 0
    assert roles.calls["judge"] == 1
    assert await _pending(graph, config) is None
    facts = json.loads(roles.seen["judge"][0][1].content)
    assert facts["caller_words_this_turn"] == MOVE_WORDS
    assert facts["heard"]["played_ms"] == 6100 and facts["heard"]["interrupted"] is True
    assert facts["hold_id"] == consent.hold_reference(hold_id)
    assert hold_id not in roles.seen["judge"][0][1].content, "the backend's hold id never leaves"


async def test_flag_off_the_same_words_commit_the_move_too() -> None:
    """Flag off, the word lists commit it as well: "move" at a move's own gate names the action
    agreed to, not another request (k=20 runs, 11 Dec 2026). Until then they released the hold,
    as in call C."""
    get_settings.cache_clear()
    backend = CountingBackend()
    backend.seed_booking(SLOT, BookingStatus.CONFIRMED)
    from ._caller_picked import caller_picked

    roles = Roles()
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=roles.factory)
    config = _config("u1:md-off")
    roles.agent.append(AIMessage(content="", tool_calls=[_call("my_bookings", {}, "c_list")]))
    first = await graph.ainvoke({"messages": [HumanMessage(content="hi")]}, config=config)
    ref = json.loads(
        next(m for m in first["messages"] if getattr(m, "tool_call_id", "") == "c_list").content
    )[0]["booking_ref"]
    hold = _call("hold_reschedule_booking", {"booking_ref": ref, "new_start_at": NEW_START}, "h")
    roles.agent.append(AIMessage(content="", tool_calls=[hold]))
    await graph.ainvoke({"messages": caller_picked(hold)}, config=config)
    assert backend.count("create_hold") == 1

    await graph.ainvoke(Command(resume={"text": MOVE_WORDS}), config=config)

    assert backend.count("confirm_hold") == 1
    assert backend.count("release_hold") == 0
    assert roles.calls["judge"] == 0, "with the flag off no verdict is asked for"


async def test_it_was_a_yes_commits(decides: None) -> None:
    backend, roles, graph, config, hold_id = await _propose_move("u1:md-was-yes")
    roles.judge.append(_verdict(hold_id, "yes", "It was a yes"))

    await graph.ainvoke(Command(resume=_said("It was a yes.")), config=config)

    assert backend.count("confirm_hold") == 1
    assert roles.calls["judge"] == 1


async def test_yes_but_not_at_that_price_read_as_a_change_releases(decides: None) -> None:
    backend, roles, graph, config, hold_id = await _propose_move("u1:md-price-change")
    roles.judge.append(_verdict(hold_id, "change", "not at that price"))

    result = await graph.ainvoke(Command(resume=_said("Yes, but not at that price")), config=config)

    assert backend.count("confirm_hold") == 0
    assert backend.count("release_hold") == 1
    assert await _pending(graph, config) is None
    humans = [m for m in result["messages"] if isinstance(m, HumanMessage)]
    assert humans[-1].content == "Yes, but not at that price", "their words become their turn"


async def test_yes_but_not_at_that_price_never_commits_even_on_a_model_yes(
    decides: None,
) -> None:
    backend, roles, graph, config, hold_id = await _propose_move("u1:md-price-yes")
    roles.judge.append(_verdict(hold_id, "yes", "Yes"))

    await graph.ainvoke(Command(resume=_said("Yes, but not at that price")), config=config)

    assert backend.count("confirm_hold") == 0
    assert backend.count("release_hold") == 0, "the hold stays open and is asked about again"
    assert await _pending(graph, config) is not None
    gate = await _gate(graph, config)
    assert gate["hold_id"] == hold_id
    assert "yes or no" in gate["assistant_reply"]


async def test_a_model_yes_whose_quote_the_caller_never_said_does_not_commit(
    decides: None,
) -> None:
    backend, roles, graph, config, hold_id = await _propose_move("u1:md-quote")
    roles.judge.append(_verdict(hold_id, "yes", "yes go ahead"))

    await graph.ainvoke(Command(resume=_said("Sounds about right I reckon")), config=config)

    assert backend.count("confirm_hold") == 0
    assert (await _pending(graph, config))["judged_unclear"] == 1


async def test_a_yes_with_a_stop_word_does_not_commit(decides: None) -> None:
    backend, roles, graph, config, hold_id = await _propose_move("u1:md-stop")
    roles.judge.append(_verdict(hold_id, "yes", "Yes please"))

    await graph.ainvoke(Command(resume=_said("Yes please, wait a second")), config=config)

    assert backend.count("confirm_hold") == 0
    assert await _pending(graph, config) is not None


async def test_a_yes_for_another_hold_does_not_commit(decides: None) -> None:
    backend, roles, graph, config, _hold_id = await _propose_move("u1:md-other-hold")
    roles.judge.append(_verdict("some-other-hold", "yes", "Yes, go ahead"))

    await graph.ainvoke(Command(resume=_said("Yes, go ahead")), config=config)

    assert backend.count("confirm_hold") == 0


async def test_a_delegated_yes_never_commits(decides: None) -> None:
    backend, roles, graph, config, hold_id = await _propose_move("u1:md-delegated")
    roles.judge.append(_verdict(hold_id, "yes", "yes, please go ahead"))

    await graph.ainvoke(
        Command(resume=delegated_answer("The caller says yes, please go ahead")), config=config
    )

    assert backend.count("confirm_hold") == 0
    assert await _pending(graph, config) is not None


async def test_a_question_during_a_hold_reads_my_bookings_and_keeps_the_hold(
    decides: None,
) -> None:
    backend, roles, graph, config, hold_id = await _propose_move("u1:md-question")
    reads_before = backend.count("my_bookings")
    roles.judge.append(_verdict(hold_id, "question", "is my Friday one still on"))
    roles.question += [
        AIMessage(content="", tool_calls=[_call("my_bookings", {}, "c_q_list")]),
        AIMessage(content="Your haircut is still on Tuesday at one. Shall I move it, yes or no?"),
    ]

    await graph.ainvoke(Command(resume=_said("Hang on, is my Friday one still on?")), config=config)

    assert backend.count("my_bookings") == reads_before + 1, "the question read the bookings"
    assert roles.calls["question"] == 2
    assert backend.count("confirm_hold") == 0
    assert backend.count("release_hold") == 0
    pending = await _pending(graph, config)
    assert pending is not None and pending["hold_id"] == hold_id
    gate = await _gate(graph, config)
    assert gate["hold_id"] == hold_id
    assert gate["assistant_reply"].startswith("Your haircut is still on")

    # Then a yes commits, and the earlier answer is never judged again on the resume.
    roles.judge.append(_verdict(hold_id, "yes", "Yes, move it"))
    await graph.ainvoke(Command(resume=_said("Yes, move it.")), config=config)

    assert backend.count("confirm_hold") == 1
    assert roles.calls["judge"] == 2
    assert roles.calls["question"] == 2


async def test_the_unclear_cap_still_releases_and_judges_each_answer_once(
    decides: None,
) -> None:
    backend, roles, graph, config, hold_id = await _propose_move("u1:md-cap")
    for _ in range(4):
        roles.judge.append(_verdict(hold_id, "unclear", "mm"))
        roles.question.append(AIMessage(content="Sorry, was that a yes?"))
        await graph.ainvoke(Command(resume=_said("mm")), config=config)

    assert roles.calls["judge"] == 4
    assert backend.count("release_hold") == 1
    assert backend.count("confirm_hold") == 0
    assert await _pending(graph, config) is None


async def test_a_yes_from_the_fast_fallback_never_commits(
    decides: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CONCIERGE_MODEL_DECIDES_DEEP_TIMEOUT_SECONDS", "0.05")
    get_settings.cache_clear()
    backend, roles, graph, config, hold_id = await _propose_move("u1:md-fallback")
    roles.judge_delay = 1.0
    roles.judge += [
        _verdict(hold_id, "yes", "Yes, go ahead"),  # the deep call, timed out before it answers
        _verdict(hold_id, "yes", "Yes, go ahead"),  # the fast fallback's
    ]

    await graph.ainvoke(Command(resume=_said("Yes, go ahead")), config=config)

    assert roles.tiers["judge"] == [ModelTier.DEEP, ModelTier.FAST]
    assert backend.count("confirm_hold") == 0
    assert await _pending(graph, config) is not None


async def test_a_tap_still_commits_without_a_verdict(decides: None) -> None:
    backend, roles, graph, config, _hold_id = await _propose_move("u1:md-tap")

    await graph.ainvoke(Command(resume={"confirmed": True}), config=config)

    assert backend.count("confirm_hold") == 1
    assert roles.calls["judge"] == 0


# --- The hard checks kept around intent -----------------------------------------------------


async def test_a_time_no_tool_returned_is_never_held(decides: None) -> None:
    backend, _roles, graph, config, _ = await _propose_move(
        "u1:md-made-up", start="2026-07-21T10:20:00+10:00"
    )

    assert backend.count("create_hold") == 0
    assert backend.count("check_schedule") == 0, "refused before the backend is asked anything"
    assert await _pending(graph, config) is None
    messages = (await graph.aget_state(config)).values["messages"]
    refusal = next(m for m in messages if getattr(m, "tool_call_id", "") == "c_hold")
    assert str(refusal.content).startswith(NOT_OFFERED_PREFIX)


async def test_a_where_the_word_list_misses_searches_with_the_flag_on(decides: None) -> None:
    """Call B's "near my location" is in the word list now; this phrase is not."""
    said = [HumanMessage(content=f"A haircut down the road from me for {WEEKDAY}, around midday")]
    backend = one_time()

    result, _ = await _turn(backend, said, [_find()])

    assert isinstance(_result(result), dict)
    assert len(backend.searches) == 1


async def test_a_where_the_word_list_misses_is_asked_about_with_the_flag_off() -> None:
    """Control for the test above: the word list does not know "down the road from me", so a
    caller whose device shares no location is asked where."""
    get_settings.cache_clear()
    said = [HumanMessage(content=f"A haircut down the road from me for {WEEKDAY}, around midday")]
    backend = one_time()
    model = ScriptedModel([AIMessage(content="", tool_calls=[_find()]), AIMessage(content="R.")])
    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=lambda t, tools: model)

    result = await graph.ainvoke(
        {"messages": said, "pending_confirmation": None},
        config=_ask_first_config("u1:md-where", located=False),
    )

    assert str(_result(result)).startswith(ASK_FIRST_PREFIX)
    assert backend.searches == []


async def test_a_where_the_word_list_misses_searches_near_a_shared_location_with_the_flag_off() -> (
    None
):
    """With the device sharing a location, that location is the where: searched, not asked
    (golden run 2026-12-11)."""
    get_settings.cache_clear()
    said = [HumanMessage(content=f"A haircut down the road from me for {WEEKDAY}, around midday")]
    backend = one_time()

    result, _ = await _turn(backend, said, [_find()])

    assert isinstance(_result(result), dict)
    assert len(backend.searches) == 1


# --- Model and context ------------------------------------------------------------------------


async def test_a_voice_turn_runs_on_the_deep_tier_with_the_turns_facts(decides: None) -> None:
    _backend, roles, _graph, _config_, _ = await _propose_move("u1:md-voice", modality="voice")

    assert set(roles.tiers["agent"]) == {ModelTier.DEEP}
    system = roles.seen["agent"][0][0]
    assert isinstance(system, SystemMessage)
    text = system.content if isinstance(system.content, str) else json.dumps(system.content)
    assert "Caller's first name: Seo." in text
    assert "Australia/Brisbane" in text
    assert "is sharing a location" in text
    today = datetime(2026, 7, 17, 22, 0).strftime("%A %d %B %Y")  # the stub clock, in Brisbane
    assert today in text


async def test_flag_off_a_voice_turn_stays_on_fast_with_no_turn_facts() -> None:
    get_settings.cache_clear()
    roles = Roles()
    graph = build_graph(
        CountingBackend(), checkpointer=InMemorySaver(), model_factory=roles.factory
    )
    roles.agent.append(AIMessage(content="Hello."))

    await graph.ainvoke({"messages": [HumanMessage(content="hi")]}, config=_config("u1:v", "voice"))

    assert roles.tiers["agent"] == [ModelTier.FAST]
    assert "Caller's first name" not in str(roles.seen["agent"][0][0].content)


def test_a_barge_in_no_longer_withholds_the_words_but_an_unheard_gate_still_restates() -> None:
    assert _must_restate_gate(False, True, restates=0) is True  # flag off: re-stated once
    assert _must_restate_gate(False, True, restates=0, model_decides=True) is False
    assert _must_restate_gate(False, False, gate_unheard=True, model_decides=True) is True


def test_the_stop_word_tripwire_and_the_quote_check() -> None:
    for words in ("Yes, but not at that price", "yes don't", "Yes, wait", "no", "yes hang on"):
        assert consent.has_stop_word(words), words
    for words in ("Yes, go ahead and move, yes", "It was a yes.", "Yep, book it"):
        assert not consent.has_stop_word(words), words
    assert consent.quote_in_words("go ahead and move", "Yes, go ahead and move, yes")
    assert not consent.quote_in_words("go ahead", "Yes, move it")
    assert not consent.quote_in_words("", "Yes")


def test_flag_defaults_off() -> None:
    get_settings.cache_clear()
    assert get_settings().model_decides is False


async def test_the_judge_is_given_no_tool_that_commits_or_holds(decides: None) -> None:
    """ADR-0008 under the flag: the verdict call's catalog is the one verdict tool, and the
    question call's holds reads only."""
    backend, roles, graph, config, hold_id = await _propose_move("u1:md-catalog")
    catalogs: list[set[str]] = []
    factory = roles.factory

    def spying(tier: ModelTier, tools: list[Any]) -> Any:
        catalogs.append({t.name for t in tools})
        return factory(tier, tools)

    graph = build_graph(backend, checkpointer=graph.checkpointer, model_factory=spying)
    roles.judge.append(_verdict(hold_id, "question", "how much"))
    roles.question.append(AIMessage(content="It is sixty dollars. Shall I move it?"))

    await graph.ainvoke(Command(resume=_said("How much is it?")), config=config)

    assert {consent.VERDICT_TOOL_NAME} in catalogs
    question = next(c for c in catalogs if "my_bookings" in c)
    assert not any(name.startswith("hold_") or name == "confirm_hold" for name in question)
    held = [
        m for m in (await graph.aget_state(config)).values["messages"] if isinstance(m, ToolMessage)
    ]
    assert not any(m.tool_call_id == "c_hold" for m in held), "the held call is still unanswered"
    assert backend.count("confirm_hold") == 0


# --- Through the real app: a press over the readback, then a yes ---------------------------------


class _EchoJudge(BaseChatModel):
    """A judge that reads the facts it is sent, as a live one does, and says ``verdict`` about the
    hold they name, quoting ``quote``."""

    verdict: str
    quote: str
    seen: list[dict[str, Any]]

    @property
    def _llm_type(self) -> str:
        return "echo-judge"

    def _generate(self, messages: list[BaseMessage], *a: Any, **k: Any) -> ChatResult:
        facts = json.loads(str(messages[-1].content))
        self.seen.append(facts)
        args = {"hold_id": facts["hold_id"], "verdict": self.verdict, "quote": self.quote}
        call = _call(consent.VERDICT_TOOL_NAME, {**args, "reason": "r"}, "c_v")
        message = AIMessage(content="", tool_calls=[call])
        return ChatResult(generations=[ChatGeneration(message=message)])


APP_DAY = "2026-07-21"
APP_START = NEW_START


def _app(judge: _EchoJudge) -> tuple[TestClient, SpyBackend]:
    where = {"business_id": "biz_salon_1", "location_id": "loc_bne_valley"}
    availability = _call(
        "get_availability",
        {**where, "service": "Men's Haircut", "date_from": APP_DAY, "date_to": APP_DAY},
        "c_avail",
    )
    hold = _call(
        "hold_create_booking",
        {**where, "service": "Men's Haircut", "staff_name": "Marcus", "start_at": APP_START},
        "c_hold",
    )
    agent = StreamingScriptedModel(
        replies=[
            AIMessage(content="", tool_calls=[availability]),
            AIMessage(content="", tool_calls=[hold]),
        ]
    )
    backend = SpyBackend()

    def factory(tier: ModelTier, tools: list[Any]) -> Any:
        names = {getattr(t, "name", "") for t in tools}
        return judge if consent.VERDICT_TOOL_NAME in names else agent

    graph = build_graph(backend, checkpointer=InMemorySaver(), model_factory=factory)
    return TestClient(create_app(graph=graph, backend=backend)), backend


VOICE = {"X-Modality": "voice"}
CUT = {**VOICE, "X-Previous-Reply-Cut": "played_ms=1200;total_ms=8000"}


def _armed(client: TestClient, backend: SpyBackend) -> None:
    events = app_turn(client, {"message": "A men's haircut on Tuesday at ten"}, **VOICE)
    assert [kind for kind, _ in events][-2:] == ["confirm", "done"], events
    assert backend.count("create_hold") == 1


def test_app_a_yes_over_a_cut_readback_is_read_by_the_model_not_restated(decides: None) -> None:
    judge = _EchoJudge(verdict="yes", quote="go ahead and book it", seen=[])
    client, backend = _app(judge)
    _armed(client, backend)
    assert backend.count("create_hold") == 1

    app_turn(client, {"message": "Yeah, go ahead and book it"}, **CUT)

    assert backend.count("confirm_hold") == 1
    assert len(judge.seen) == 1
    assert judge.seen[0]["heard"] == {
        "interrupted": True,
        "readback_unheard": False,
        "played_ms": 1200,
        "total_ms": 8000,
    }


def test_app_flag_off_a_bare_yes_over_the_same_press_restates_and_commits_nothing() -> None:
    get_settings.cache_clear()
    judge = _EchoJudge(verdict="yes", quote="Yeah", seen=[])
    client, backend = _app(judge)
    _armed(client, backend)

    events = app_turn(client, {"message": "Yeah"}, **CUT)

    assert backend.count("confirm_hold") == 0
    assert judge.seen == []
    assert "confirm" in [kind for kind, _ in events], "the readback was re-stated"
