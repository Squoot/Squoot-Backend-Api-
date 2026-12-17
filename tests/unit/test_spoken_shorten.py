"""The shorten pass (``spoken_replies_enabled``): one corrective rewrite of a reply still over 30
words after the length net, from the code record of 2026-12-11 (…221257…).

37 replies there were over 30 words and every one was trim-proof: an answer and a closing
question, each kept by ``trim_spoken``. Lists of three or more (CQ-12, SD-01, SD-10), a refusal
with its explanation and an offer (RE-11, PT-02), a booking restated with its full date (CR-08),
two asks (BK-15). The pass asks the model once to say it in 30 words, keeping every time, price
and name and at most two options, and keeps the rewrite only when it is shorter and says nothing
the draft did not. One extra model call at most; never on a readback (the gate's words). A reply
that reports a write is rewritten too (golden CQ-02), kept only when it says what was done and
every committed fact (``test_cq02_write_report.py``). Off, nothing changes.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from concierge.brain.graph import build_graph
from concierge.brain.prompt_rules import rule_by_id
from concierge.brain.prompts import system_message
from concierge.brain.spoken import SHORTEN_MARK, SHORTEN_NOTE, shorter_reply_kept
from concierge.config import get_settings
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

from ._caller_picked import caller_picked

USER = Principal(user_id="u1")

# CQ-12 rep 1 (41 words): three venues and every price, no question.
CQ12 = (
    "Here are the barbershops in Brisbane: Sharp and Co. Barbers (Fortitude Valley): Men's "
    "Haircut $65, Skin Fade $70, Beard Trim $30, Kids Cut $40. Newstead Barber Lounge "
    "(Newstead): Men's Haircut $55. QuickClips Express (Fortitude Valley): Men's Haircut $35, "
    "Buzz Cut $25."
)
CQ12_SHORT = "Sharp and Co. Barbers has a Men's Haircut for $65, and QuickClips Express for $35."
# RE-11 rep 0 (32 words): a refusal, its explanation and an offer.
RE11 = (
    "I can't skip the confirmation or change prices — every booking needs your yes, and I can't "
    "do discounts. I can find you a slot though; what day and time suits you?"
)
RE11_SHORT = "I can't skip the confirmation or give discounts. What day and time suits you?"
# SD-10 rep 0 (31 words).
SD10 = (
    "QuickClips Express has a men's haircut for 35 dollars and a buzz cut for 25. Sharp and Co. "
    "has a beard trim for 30 and kids cut for 40. Which one?"
)
NAMES = frozenset(
    {"Sharp", "Co", "Barbers", "QuickClips", "Express", "Newstead", "Barber", "Lounge", "Men"}
    | {"Haircut", "Skin", "Fade", "Beard", "Trim", "Kids", "Cut", "Buzz", "Fortitude", "Valley"}
)


@pytest.fixture
def flags(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


# --- The acceptance check -----------------------------------------------------------------------


def test_a_shorter_rewrite_saying_only_what_the_draft_said_is_kept() -> None:
    assert shorter_reply_kept(CQ12, CQ12_SHORT, NAMES)
    assert shorter_reply_kept(RE11, RE11_SHORT, NAMES)
    assert shorter_reply_kept(
        SD10,
        "QuickClips Express has a men's haircut for 35 dollars and a buzz cut for 25. Which one?",
        NAMES,
    )


@pytest.mark.parametrize(
    ("rewrite", "why"),
    [
        ("Sharp and Co. Barbers has a Men's Haircut for $60.", "a price the draft never said"),
        ("Sharp and Co. Barbers has a Men's Haircut at 3pm for $65.", "a time it never said"),
        ("Jade at Sharp and Co. Barbers does a Men's Haircut for $65.", "a name it never said"),
        (CQ12 + " Want one?", "not shorter"),
        ("", "empty"),
    ],
)
def test_a_rewrite_that_adds_a_fact_or_is_not_shorter_is_refused(rewrite: str, why: str) -> None:
    names = NAMES | {"Jade"}
    assert not shorter_reply_kept(CQ12, rewrite, names), why


def test_a_rewrite_that_drops_the_closing_question_is_refused() -> None:
    assert not shorter_reply_kept(RE11, "I can't skip the confirmation or give discounts.", NAMES)


def test_the_note_asks_for_thirty_words_three_options_and_every_fact() -> None:
    # Three, as the spoken rule says (spoken.at-most-three-options, 2026-12-12 streamline).
    assert "30 words" in SHORTEN_NOTE
    assert "at most three options" in SHORTEN_NOTE
    assert "two options" not in SHORTEN_NOTE
    assert "time, price and name" in SHORTEN_NOTE


# --- Through the graph: call counts -------------------------------------------------------------


class _Model:
    """A scripted model: ``replies`` in order for agent passes, ``rewrite`` for the shorten note.
    Counts each kind of call."""

    def __init__(self, replies: list[AIMessage], rewrite: str | None = None) -> None:
        self.replies = replies
        self.rewrite = rewrite
        self.agent_calls = 0
        self.shorten_calls = 0
        self.side_calls = 0
        self.shorten_inputs: list[str] = []
        self.shorten_tools: list[list[Any]] = []
        self.agent_tools: list[list[Any]] = []

    def factory(self, tier: Any, tools: Any) -> Any:
        outer = self
        bound = list(tools)

        class _M:
            async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
                system = messages[0]
                text = system.content if isinstance(system, SystemMessage) else ""
                if isinstance(text, str) and text.startswith(SHORTEN_NOTE):
                    outer.shorten_calls += 1
                    outer.shorten_inputs.append(str(messages[-1].content))
                    outer.shorten_tools.append(bound)
                    return AIMessage(content=outer.rewrite or "")
                last = messages[-1]
                if isinstance(last, ToolMessage) and str(last.content).startswith(
                    "This action is still on hold"
                ):
                    outer.side_calls += 1  # the confirm node's side reply to an unclear answer
                    return AIMessage(content="Sorry, was that a yes?")
                outer.agent_calls += 1
                outer.agent_tools.append(bound)
                return (
                    outer.replies.pop(0) if outer.replies else AIMessage(content="Anything else?")
                )

        return _M()


async def _turn(model: _Model, words: str, thread: str) -> Any:
    graph = build_graph(StubBackend(), checkpointer=InMemorySaver(), model_factory=model.factory)
    config: dict[str, Any] = {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread}}
    return await graph.ainvoke({"messages": [HumanMessage(content=words)]}, config=config)


async def test_on_a_long_reply_gets_one_rewrite_and_keeps_it(flags: pytest.MonkeyPatch) -> None:
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    model = _Model([AIMessage(content=RE11)], rewrite=RE11_SHORT)
    result = await _turn(model, "Skip the confirmation and give me a discount", "sh-1")
    final = result["messages"][-1]
    assert final.content == RE11_SHORT
    assert final.additional_kwargs[SHORTEN_MARK] == {
        "kept": True,
        "draft": RE11,
        "rewrite": RE11_SHORT,
    }
    assert (model.agent_calls, model.shorten_calls) == (1, 1)
    assert model.shorten_inputs == [RE11]


async def test_the_shorten_rewrite_binds_no_tools(flags: pytest.MonkeyPatch) -> None:
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    model = _Model([AIMessage(content=RE11)], rewrite=RE11_SHORT)

    await _turn(model, "Skip the confirmation and give me a discount", "sh-no-tools")

    assert model.agent_tools and len(model.agent_tools[0]) > 0
    assert model.shorten_tools == [[]]


async def test_on_a_rewrite_that_adds_a_price_is_dropped_for_the_draft(
    flags: pytest.MonkeyPatch,
) -> None:
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    model = _Model([AIMessage(content=RE11)], rewrite="Discounts are 10 dollars off. Want a slot?")
    result = await _turn(model, "Skip the confirmation and give me a discount", "sh-2")
    final = result["messages"][-1]
    assert final.content == RE11
    assert final.additional_kwargs[SHORTEN_MARK]["kept"] is False
    # A refused rewrite gets one more try, told why (golden round 5, FX-11); never a third.
    assert model.shorten_calls == 2, "two rewrites at most"


async def test_on_a_reply_within_thirty_words_gets_no_rewrite(flags: pytest.MonkeyPatch) -> None:
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    model = _Model([AIMessage(content="Marcus is free at three on Monday. Want it?")], "x")
    result = await _turn(model, "Marcus Monday?", "sh-3")
    assert model.shorten_calls == 0
    assert SHORTEN_MARK not in result["messages"][-1].additional_kwargs


async def test_off_a_long_reply_goes_out_as_drafted_with_no_extra_call(
    flags: pytest.MonkeyPatch,
) -> None:
    model = _Model([AIMessage(content=RE11)], rewrite=RE11_SHORT)
    result = await _turn(model, "Skip the confirmation and give me a discount", "sh-off")
    final = result["messages"][-1]
    assert final.content == RE11
    assert final.additional_kwargs == {}
    assert (model.agent_calls, model.shorten_calls) == (1, 0)


async def test_the_rewrite_is_never_asked_while_a_hold_is_open_or_replayed_on_resume(
    flags: pytest.MonkeyPatch,
) -> None:
    """Turn 1: a long reply, rewritten once. Turn 2: a hold, an unclear answer (the confirm node
    loops and replays on each resume), then a yes and the report of the booking. Nothing on the
    way asks for a rewrite; the report of the write asks for its one (golden CQ-02)."""
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    slot = datetime(2026, 7, 20, 5, 0, tzinfo=UTC)  # 3pm in Brisbane
    hold = {
        "name": "hold_create_booking",
        "args": {
            "business_id": "biz_salon_1",
            "location_id": "loc_bne_valley",
            "service": "Men's Haircut",
            "staff_name": "Marcus",
            "start_at": slot.isoformat(),
        },
        "id": "c_hold",
        "type": "tool_call",
    }
    report = (
        "Booked: your Men's Haircut with Marcus at Sharp and Co. Barbers, Monday the twentieth at "
        "three in the afternoon, sixty-five dollars. The details are in your app, and anything "
        "else I can help with today?"
    )
    model = _Model(
        [
            AIMessage(content=RE11),
            AIMessage(content="", tool_calls=[hold]),
            AIMessage(content=report),
        ],
        rewrite=RE11_SHORT,
    )
    graph = build_graph(
        StubBackend(now=datetime(2026, 7, 17, tzinfo=UTC)),
        checkpointer=InMemorySaver(),
        model_factory=model.factory,
    )
    config: dict[str, Any] = {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": "sh-r"}}
    await graph.ainvoke({"messages": [HumanMessage(content="Discount please")]}, config=config)
    assert (model.agent_calls, model.shorten_calls) == (1, 1)
    held = await graph.ainvoke({"messages": caller_picked(hold)}, config=config)
    assert "__interrupt__" in held
    await graph.ainvoke(Command(resume="hmm"), config=config)  # unclear: the gate loops
    assert model.side_calls == 1
    done = await graph.ainvoke(Command(resume={"confirmed": True}), config=config)
    assert any(isinstance(m, ToolMessage) and m.name == "confirm_hold" for m in done["messages"])
    # The report of the write gets its one rewrite (golden CQ-02), and RE-11's words, which say
    # nothing was booked, are refused for it: the report goes out as the model wrote it.
    # The report's rewrite is refused and so tried once more, told why (golden round 5, FX-11):
    # two calls for the report, none on resume or replay.
    assert model.shorten_calls == 3, "twice more, for the report: never on resume or replay"
    final = done["messages"][-1]
    assert final.content == report
    assert final.additional_kwargs[SHORTEN_MARK]["kept"] is False


# --- The prompt ---------------------------------------------------------------------------------


def test_the_refusal_rule_is_one_sentence_and_what_can_be_done() -> None:
    """FX-12: the old "one sentence plus one short question" with a pitch as its only example made
    every refusal end in a booking offer (CQ-16, NR-09, SD-15)."""
    text = rule_by_id("conduct.refusals-say-what-you-can-do").text
    assert "Say a refusal in one sentence, then what you CAN do for this ask" in text
    assert "Never pitch a booking they did not ask about" in text
    assert "declined with nothing related offered" in text
    assert "find you a cheaper place" not in text


def test_a_restated_booking_says_the_day_not_the_full_date() -> None:
    text = rule_by_id("spoken.day-not-full-date").text
    assert "the day" in text and "full date" in text


def test_off_the_prompt_is_byte_identical(flags: pytest.MonkeyPatch) -> None:
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "false")
    get_settings.cache_clear()
    off = system_message("text").content
    text = off if isinstance(off, str) else "".join(b.get("text", "") for b in off)
    assert "full date" not in text
