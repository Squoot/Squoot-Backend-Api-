"""Spoken replies (``spoken_replies_enabled``, off by default), from the k=20 runs of 11 Dec 2026.

Replies carried markdown bold and bullet lists of four or more times, and a "Shall I book it?" in
prose left the hold a turn late: in ``returning_caller_vague_request`` the caller's "Yes, book it."
answered the prose question, the hold came after it and the run ended on an unanswered readback.
With the flag on a deterministic sanitizer takes markdown and lists out of every reply, the prompt
gains the owner's spoken-style rules, and a prose booking question gets one corrective pass. Off,
the prompt and the replies are byte-identical to before (INV-005).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from concierge.brain import graph as graph_module
from concierge.brain.graph import build_graph
from concierge.brain.prompts import system_message
from concierge.brain.spoken import (
    PROSE_ASK_MARK,
    SPOKEN_MARK,
    asks_to_book_in_prose,
    spoken_reply,
)
from concierge.config import ModelTier, Settings, get_settings
from concierge.evals.flags import capabilities_applied, parse_with
from concierge.evals.run import format_report, run_scenarios
from concierge.evals.runner import ScriptedTurn, TurnKind, run_scenario
from concierge.evals.transcript import repetition_transcript
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

SCENARIO_DIR = Path(__file__).resolve().parents[2] / "src" / "concierge" / "evals" / "scenarios"
USER = Principal(user_id="u1", display_name="Seo Park")


@pytest.fixture
def flags(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


def _call(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _system_text(messages: list[Any]) -> str:
    system = messages[0]
    assert isinstance(system, SystemMessage)
    content = system.content
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text", "") for b in content if isinstance(b, dict))


def _turn_messages(messages: list[Any]) -> tuple[int, int, HumanMessage]:
    """(caller turns so far, agent replies since the latest caller turn, that caller turn)."""
    humans = [m for m in messages if isinstance(m, HumanMessage)]
    latest = humans[-1]
    since = messages[messages.index(latest) :]
    return len(humans), sum(1 for m in since if isinstance(m, AIMessage)), latest


# --- 3. Spoken replies: the flag, the sanitizer, the rules, the prose-ask pass --------------------


def test_the_flag_is_off_by_default_and_fails_fast_on_a_bad_value(
    flags: pytest.MonkeyPatch,
) -> None:
    assert get_settings().spoken_replies_enabled is False
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    get_settings.cache_clear()
    assert get_settings().spoken_replies_enabled is True
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "sometimes")
    with pytest.raises(ValidationError):
        Settings()


def test_spoken_is_an_eval_capability(flags: pytest.MonkeyPatch) -> None:
    assert parse_with("spoken") == frozenset({"spoken"})
    with capabilities_applied({"spoken"}) as stamped:
        assert stamped.get("spoken") is True
        assert get_settings().spoken_replies_enabled is True
    with capabilities_applied(set()) as stamped:
        assert "spoken" not in stamped, "a baseline record stamps the four Phase 1 keys only"


@pytest.mark.parametrize(
    ("drafted", "said"),
    [
        (
            "A Men's Haircut is $35 and a Buzz Cut is $25, so together that's "
            "**60 Australian dollars**.",
            "A Men's Haircut is $35 and a Buzz Cut is $25, so together that's "
            "60 Australian dollars.",
        ),
        (
            "Marcus still has these free on Monday:\n\n- 9:00 am\n- 11:00 am\n- 1:00 pm\n\n"
            "Which time would you like?",
            "Marcus still has these free on Monday: 9am, 11am and 1pm. Which time would you like?",
        ),
        (
            "Options:\n1. Sharp and Co.\n2. QuickClips\nWhich one?",
            "Options: Sharp and Co. and QuickClips. Which one?",
        ),
        ("* 9:30am (Marcus)\n* 3:00PM (Devon)", "9:30am (Marcus) and 3pm (Devon)."),
        ("That's __$65.00__ with `Marcus`.", "That's $65 with Marcus."),
        ("Booked for Monday at three.", "Booked for Monday at three."),
    ],
)
def test_the_sanitizer_makes_a_reply_sayable(drafted: str, said: str) -> None:
    assert spoken_reply(drafted) == said


def test_the_sanitizer_leaves_plain_words_and_snake_case_alone() -> None:
    plain = "Sharp and Co. is rated 4.9, about 2 km away. Which would you like?"
    assert spoken_reply(plain) == plain
    assert spoken_reply("the a_b_c thing costs 2*3") == "the a_b_c thing costs 2*3"


@pytest.mark.parametrize(
    "reply",
    [
        "Marcus is free at 3pm on Monday. Shall I book it?",
        "That works. Would you like me to book that for you?",
        "3pm is open — want me to lock it in?",
        "Should I go ahead and book it?",
        "Do you want me to move it to Friday at eleven?",
        "Shall I add you to the waitlist?",
        "Want me to add you to Saturday's waitlist?",
        "Would you like me to add you to the waiting list?",
    ],
)
def test_a_prose_booking_question_is_recognised(reply: str) -> None:
    assert asks_to_book_in_prose(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "Which time would you like?",
        "It's booked. Anything else?",
        "Would you like the morning or the afternoon?",
        "Marcus is free at 9, 11 or 1. Which suits?",
        "Booked for Monday. Shall we look at Tuesday too, or is that all?",
        # FX-32 (golden CA-09): offering to add a missing calendar item is not a prose booking hold.
        "I can't find any golf in your calendar, so nothing has been moved. "
        "Want me to add golf on Sunday instead?",
        "Shall I add a reminder for Monday?",
    ],
)
def test_other_replies_are_not_prose_booking_questions(reply: str) -> None:
    assert not asks_to_book_in_prose(reply)


@pytest.mark.parametrize(
    "reply",
    [
        # WL-07 (golden round 5, FX-21): the usual-first confirm the owner wants (G-D32) was
        # turned into a statement by the corrective pass.
        "Want me to put you back on Saturday's list for your usual Men's Haircut with Marcus, "
        "after 2?",
        "Shall I book your usual Men's Haircut with Marcus at Sharp and Co.?",
        "Should I book the same as last time, a Men's Haircut at Sharp and Co.?",
    ],
)
def test_a_usual_first_confirm_is_not_a_prose_booking_question(reply: str) -> None:
    assert not asks_to_book_in_prose(reply)


def test_off_the_system_prompt_is_byte_identical(flags: pytest.MonkeyPatch) -> None:
    before = {m: system_message(m).content for m in ("text", "voice")}
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "false")
    get_settings.cache_clear()
    assert {m: system_message(m).content for m in ("text", "voice")} == before
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    get_settings.cache_clear()
    on = system_message("text").content
    text = on if isinstance(on, str) else "".join(b.get("text", "") for b in on)
    # Markdown is taken out in code (`spoken.spoken_reply`), so the group no longer asks for it.
    assert "30 words" in text and "three options" in text
    skills = system_message("voice", groups=("proposing",)).content
    skills_text = skills if isinstance(skills, str) else "".join(b.get("text", "") for b in skills)
    assert "30 words" in skills_text


class _Scripted:
    def __init__(self, *replies: AIMessage) -> None:
        self.replies = list(replies)
        self.seen: list[list[Any]] = []

    def factory(self, tier: ModelTier, tools: list[Any]) -> Any:
        outer = self

        class _Model:
            async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
                outer.seen.append(list(messages))
                return (
                    outer.replies.pop(0) if outer.replies else AIMessage(content="Anything else?")
                )

        return _Model()


async def _one_turn(model: _Scripted, words: str, thread: str, modality: str | None = None) -> Any:
    graph = build_graph(StubBackend(), checkpointer=InMemorySaver(), model_factory=model.factory)
    configurable: dict[str, Any] = {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread}
    if modality is not None:
        configurable["modality"] = modality
    return await graph.ainvoke(
        {"messages": [HumanMessage(content=words)]}, config={"configurable": configurable}
    )


LISTED = "Marcus has:\n- 9:00 am\n- **11:00 am**\n- 1:00 pm\nWhich would you like?"


@pytest.mark.parametrize("modality", [None, "text", "voice"])
async def test_on_the_reply_goes_out_spoken_in_either_modality(
    flags: pytest.MonkeyPatch, modality: str | None
) -> None:
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    model = _Scripted(AIMessage(content=LISTED))
    result = await _one_turn(model, "Any times with Marcus?", f"sp-{modality}", modality)
    final = result["messages"][-1]
    assert final.content == "Marcus has: 9am, 11am and 1pm. Which would you like?"
    assert final.additional_kwargs[SPOKEN_MARK] is True
    assert len(model.seen) == 1, "no model call is added to shape a reply"


async def test_off_the_reply_goes_out_as_drafted(flags: pytest.MonkeyPatch) -> None:
    model = _Scripted(AIMessage(content=LISTED))
    result = await _one_turn(model, "Any times with Marcus?", "sp-off", "voice")
    final = result["messages"][-1]
    assert final.content == LISTED
    assert SPOKEN_MARK not in final.additional_kwargs


def test_the_api_sends_the_spoken_words_in_place_of_the_streamed_ones() -> None:
    from concierge.api import _options_instead_words

    spoken = AIMessage(content="Marcus has 9am.", additional_kwargs={SPOKEN_MARK: True})
    assert _options_instead_words({"agent": {"messages": [spoken]}}) == "Marcus has 9am."
    plain = AIMessage(content="Marcus has 9am.")
    assert _options_instead_words({"agent": {"messages": [plain]}}) is None


def _vague_factory(calls: list[str]) -> Any:
    hold = _call(
        "hold_create_booking",
        {
            "business_id": "biz_salon_1",
            "location_id": "loc_bne_valley",
            "service": "Men's Haircut",
            "staff_name": "Marcus",
            "start_at": "2026-07-20T15:00:00+10:00",
        },
        "c_hold",
    )
    reads = [
        _call("search_providers", {"query": "Sharp and Co", "category": "Barbershops"}, "r1"),
        _call("get_service_pricing", {"business_id": "biz_salon_1"}, "r2"),
        _call(
            "get_availability",
            {
                "business_id": "biz_salon_1",
                "location_id": "loc_bne_valley",
                "service": "Men's Haircut",
                "staff_name": "Marcus",
                "date_from": "2026-07-20",
                "date_to": "2026-07-20",
            },
            "r3",
        ),
    ]

    class _Model:
        async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
            turn, passes, _human = _turn_messages(messages)
            corrected = "asked the caller in your own words" in _system_text(messages)
            if turn == 1:
                calls.append("reply")
                return AIMessage(content="Sure. When suits you, and where?")
            if turn == 2:
                calls.append("reply")
                return AIMessage(content="No problem. Tell me a day and time when you know.")
            if turn == 3 and passes < len(reads):
                calls.append("read")
                return AIMessage(content="", tool_calls=[reads[passes]])
            if turn == 3 and corrected:
                calls.append("hold after the note")
                return AIMessage(content="", tool_calls=[hold])
            if turn == 3 and passes == len(reads):
                calls.append("prose ask")
                return AIMessage(
                    content="Marcus is free this Monday at three in the afternoon for 65 "
                    "dollars. Shall I book it?"
                )
            if turn == 4 and passes == 0:
                calls.append("hold")
                return AIMessage(content="", tool_calls=[hold])
            calls.append("reply")
            return AIMessage(content="Booked.")

    return lambda tier, tools: _Model()


async def test_off_a_prose_booking_question_leaves_the_hold_a_turn_late(
    flags: pytest.MonkeyPatch,
) -> None:
    """The failure signature the runs printed: one hold, no commit, no other assertion failing."""
    calls: list[str] = []
    result = await run_scenarios(
        repetitions=1,
        scenario_name="returning_caller_vague_request",
        model_factory=_vague_factory(calls),
    )
    assert not result.passed
    assert "expected 1 matching commit(s), found 0" in format_report(result)
    assert "hold after the note" not in calls


async def test_on_a_prose_booking_question_gets_one_corrective_pass_and_holds(
    flags: pytest.MonkeyPatch,
) -> None:
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    calls: list[str] = []
    result = await run_scenarios(
        repetitions=1,
        scenario_name="returning_caller_vague_request",
        model_factory=_vague_factory(calls),
        record_trace=True,
    )
    assert result.passed, format_report(result)
    assert calls.count("prose ask") == 1 and calls.count("hold after the note") == 1
    assert "hold" not in calls, "the hold came in turn 3, not after the caller's yes"
    # FX-21 (g): the prose-ask mark and triggering draft are copied onto the eval transcript.
    transcript = result.scenario_results[0].repetition_results[0].transcript
    assert transcript is not None
    marked = [t for t in transcript["turns"] if "prose_ask" in t]
    assert len(marked) == 1
    assert marked[0]["prose_ask"]["corrected"] is True
    assert "Shall I book it?" in marked[0]["prose_ask"]["draft"]


async def test_on_the_prose_ask_pass_runs_once_and_keeps_a_second_prose_draft(
    flags: pytest.MonkeyPatch,
) -> None:
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    ask = "Marcus is free at 3pm. Shall I book it?"
    model = _Scripted(AIMessage(content=ask), AIMessage(content=ask))
    result = await _one_turn(model, "Marcus at 3pm Monday please", "pa-1")
    assert len(model.seen) == 2, "exactly one corrective pass"
    final = result["messages"][-1]
    assert final.content == ask
    assert final.additional_kwargs[PROSE_ASK_MARK] == {"corrected": False, "draft": ask}


async def test_eval_trace_copies_prose_ask_mark_for_text_retry_and_omits_when_unused(
    flags: pytest.MonkeyPatch,
) -> None:
    """FX-21 (g): ``TurnTrace.prose_ask`` and ``repetition_transcript`` carry the mark + draft
    when a prose-ask pass returns text, and omit it when the pass did not fire."""
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    draft = "Marcus is free at 3pm. Shall I book it?"
    rewritten = "Which time suits you on Monday?"
    model = _Scripted(
        AIMessage(content=draft),
        AIMessage(content=rewritten),
        AIMessage(content="See you then."),
    )
    graph = build_graph(StubBackend(), checkpointer=InMemorySaver(), model_factory=model.factory)
    trace = await run_scenario(
        graph,
        config={
            "configurable": {PRINCIPAL_CONFIG_KEY: Principal(user_id="u1"), "thread_id": "pa-2"}
        },
        turns=[
            ScriptedTurn(TurnKind.MESSAGE, "Marcus at 3pm Monday please"),
            ScriptedTurn(TurnKind.MESSAGE, "Thanks"),
        ],
        scenario_name="fx21-prose-ask-trace",
    )
    assert trace.turns[0].prose_ask == {"corrected": True, "draft": draft}
    assert trace.turns[1].prose_ask is None
    record = repetition_transcript(trace, [], repetition_index=0, passed=True, handles={})
    assert record["turns"][0]["prose_ask"] == {"corrected": True, "draft": draft}
    assert "prose_ask" not in record["turns"][1]


async def test_the_prose_ask_pass_never_runs_for_a_routine(
    flags: pytest.MonkeyPatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    monkeypatch.setattr(graph_module, "_routine_run", lambda config: True)
    model = _Scripted(AIMessage(content="Shall I book it?"))
    await _one_turn(model, "Marcus at 3pm Monday please", "pa-routine")
    assert len(model.seen) == 1
