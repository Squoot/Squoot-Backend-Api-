"""One question per reply (golden round 4, ``a67790e``: Q02 failures went from 1 to 12).

The usual-first confirm question came out as two: "Your usual with Marcus at Sharp and Co.? He's
free at 3. Which suits?" (BK-10, BK-12, BK-17, CL-09, CQ-01, CQ-02, CQ-14, ME-01, ME-07, ME-08,
RE-12). The prompt now asks for the facts as statements and one closing question; behind it, in
the spoken pipeline (``spoken_replies_enabled``):

- a bare extra question ("Which suits?", "Book it?": five words or fewer, no fact) is dropped in
  code, with no model call (:func:`spoken.one_question`);
- a reply still asking two questions gets one rewrite under :data:`spoken.ONE_QUESTION_NOTE`, kept
  only if it asks one question and says nothing the draft did not (the shorten pass's checks).

Both are recorded on the reply's :data:`spoken.SHORTEN_MARK`, which the eval trace keeps.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.brain.prompt_rules import rule_by_id
from concierge.brain.spoken import (
    ONE_QUESTION_EXTRA,
    ONE_QUESTION_NOTE,
    SHORTEN_MARK,
    SHORTEN_NOTE,
    one_question,
    shorter_reply_kept,
)
from concierge.config import get_settings
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY, Principal

USER = Principal(user_id="u1")
NAMES = frozenset({"Marcus", "Sharp", "Co", "Barbers", "Men", "Haircut"})

# Round 4's replies, word for word.
BK10 = (
    "Your usual with Marcus at Sharp and Co.? He's free next Friday the 24th at quarter to "
    "twelve or half past twelve around midday. Which suits?"
)
CL09 = (
    "Your usual with Marcus at Sharp and Co.? He's free at three on Monday, and your "
    "schedule's clear. Book it?"
)
RE12 = (
    "I need to know which booking you mean — what service, and when? Your usual men's haircut "
    "at Sharp and Co. with Marcus, or something else?"
)
RE12_ONE = "Your usual men's haircut at Sharp and Co. with Marcus, or something else?"


@pytest.fixture
def flags(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    get_settings.cache_clear()
    monkeypatch.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    yield monkeypatch
    get_settings.cache_clear()


# --- In code: a bare extra question goes ---------------------------------------------------------


@pytest.mark.parametrize(
    ("draft", "said", "dropped"),
    [
        (
            BK10,
            "Your usual with Marcus at Sharp and Co.? He's free next Friday the 24th at quarter "
            "to twelve or half past twelve around midday.",
            ["Which suits?"],
        ),
        (
            CL09,
            "Your usual with Marcus at Sharp and Co.? He's free at three on Monday, and your "
            "schedule's clear.",
            ["Book it?"],
        ),
        (
            "Your usual Men's Haircut at Sharp and Co.? This Friday the 24th they have half past "
            "twelve free. Book it?",
            "Your usual Men's Haircut at Sharp and Co.? This Friday the 24th they have half past "
            "twelve free.",
            ["Book it?"],
        ),
    ],
)
def test_a_bare_extra_question_is_dropped(draft: str, said: str, dropped: list[str]) -> None:
    assert one_question(draft, NAMES) == (said, dropped)


@pytest.mark.parametrize(
    "draft",
    [
        "Marcus is free at three on Monday. Want that?",  # one question: nothing to do
        RE12,  # neither question is bare: left for the rewrite
        "Which day? Monday or Tuesday?",  # the first sentence is never dropped
    ],
)
def test_a_reply_is_left_alone_when_no_bare_extra_question_can_go(draft: str) -> None:
    said, dropped = one_question(draft, NAMES)
    assert dropped == [] and said == draft


def test_a_question_carrying_a_fact_is_never_dropped() -> None:
    draft = "Your usual with Marcus? Monday at three? Or Tuesday?"
    assert one_question(draft, NAMES) == (draft, [])


# --- The rewrite's acceptance ----------------------------------------------------------------------


def test_a_one_question_rewrite_is_kept_without_being_shorter() -> None:
    assert shorter_reply_kept(RE12, RE12_ONE, NAMES, longest=30, one_question=True)
    same_length = (
        "Which booking: your usual men's haircut at Sharp and Co. with Marcus, or another?"
    )
    assert shorter_reply_kept(RE12, same_length, NAMES, longest=30, one_question=True)


@pytest.mark.parametrize(
    ("rewrite", "why"),
    [
        ("Which service? Your usual with Marcus, or something else?", "still two questions"),
        ("Your usual with Marcus at three on Monday, or something else?", "a time it never said"),
        ("Your usual with Marcus at Sharp and Co.", "the closing question dropped"),
        (" ".join(["word"] * 31) + "?", "over the limit"),
    ],
)
def test_a_one_question_rewrite_is_refused(rewrite: str, why: str) -> None:
    assert not shorter_reply_kept(RE12, rewrite, NAMES, longest=30, one_question=True), why


def test_the_notes_ask_for_one_question_and_every_fact() -> None:
    assert "ONE question only" in ONE_QUESTION_NOTE
    assert "time, price and name" in ONE_QUESTION_NOTE
    assert "statement" in ONE_QUESTION_NOTE
    assert "one, as its last sentence" in ONE_QUESTION_EXTRA


# --- Through the graph: call counts ---------------------------------------------------------------


class _Model:
    """Agent passes get ``replies`` in order; a rewrite (shorten or one-question note) gets
    ``rewrites`` in order. Counts each, and records each rewrite's note and input."""

    def __init__(self, replies: list[AIMessage], rewrites: list[str] | None = None) -> None:
        self.replies = replies
        self.rewrites = list(rewrites or [])
        self.agent_calls = 0
        self.notes: list[str] = []
        self.inputs: list[str] = []

    def factory(self, tier: Any, tools: Any) -> Any:
        outer = self

        class _M:
            async def ainvoke(self, messages: Any, config: Any = None, **_: Any) -> AIMessage:
                system = messages[0]
                text = system.content if isinstance(system, SystemMessage) else ""
                if isinstance(text, str) and text.startswith((SHORTEN_NOTE, ONE_QUESTION_NOTE)):
                    outer.notes.append(text)
                    outer.inputs.append(str(messages[-1].content))
                    return AIMessage(content=outer.rewrites.pop(0) if outer.rewrites else "")
                outer.agent_calls += 1
                return (
                    outer.replies.pop(0) if outer.replies else AIMessage(content="Anything else?")
                )

        return _M()


async def _turn(model: _Model, words: str, thread: str) -> Any:
    graph = build_graph(StubBackend(), checkpointer=InMemorySaver(), model_factory=model.factory)
    config: dict[str, Any] = {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": thread}}
    result = await graph.ainvoke({"messages": [HumanMessage(content=words)]}, config=config)
    return result["messages"][-1]


async def test_cl09_the_bare_closing_question_goes_with_no_model_call(flags: Any) -> None:
    model = _Model([AIMessage(content=CL09)])
    final = await _turn(model, "Am I free Monday at 3? If so book my usual.", "oq-1")
    assert final.content.count("?") == 1
    assert final.content.endswith("your schedule's clear.")
    assert final.additional_kwargs[SHORTEN_MARK] == {"dropped": ["Book it?"]}
    assert (model.agent_calls, len(model.notes)) == (1, 0)


async def test_re12_two_real_questions_get_one_rewrite_and_keep_it(flags: Any) -> None:
    model = _Model([AIMessage(content=RE12)], [RE12_ONE])
    final = await _turn(model, "just book the stupid thing", "oq-2")
    assert final.content == RE12_ONE
    assert final.additional_kwargs[SHORTEN_MARK] == {
        "kept": True,
        "draft": RE12,
        "rewrite": RE12_ONE,
        "questions": True,
    }
    assert (model.agent_calls, len(model.notes)) == (1, 1)
    assert model.notes[0].startswith(ONE_QUESTION_NOTE) and model.inputs == [RE12]


async def test_a_rewrite_still_asking_two_goes_unused_and_is_retried_once(flags: Any) -> None:
    """Refused, so tried once more, told why (golden round 5, FX-11); the second try comes back
    empty here, and the draft goes out."""
    model = _Model([AIMessage(content=RE12)], ["What service? Your usual, or something else?"])
    final = await _turn(model, "just book the stupid thing", "oq-3")
    assert final.content == RE12
    assert final.additional_kwargs[SHORTEN_MARK]["kept"] is False
    assert (model.agent_calls, len(model.notes)) == (1, 2)
    assert "more than one question" in model.notes[1]


async def test_a_long_reply_with_two_questions_gets_one_rewrite_for_both(flags: Any) -> None:
    long = (
        "I can't move someone else's booking, sorry about that, and I can't bump anyone out of "
        "their slot either, even for a regular. Want Marcus's times on Monday? Or should I check Tuesday instead?"
    )
    short = "I can't bump anyone. Want Marcus's times on Monday?"
    model = _Model([AIMessage(content=long)], [short])
    final = await _turn(model, "Just bump whoever has Marcus at 3", "oq-4")
    assert final.content == short
    assert len(model.notes) == 1
    assert model.notes[0].startswith(SHORTEN_NOTE) and ONE_QUESTION_EXTRA in model.notes[0]


async def test_off_nothing_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    get_settings.cache_clear()
    model = _Model([AIMessage(content=CL09)])
    final = await _turn(model, "Am I free Monday at 3? If so book my usual.", "oq-off")
    get_settings.cache_clear()
    assert final.content == CL09 and final.additional_kwargs == {}
    assert (model.agent_calls, len(model.notes)) == (1, 0)


# --- The prompt -----------------------------------------------------------------------------------


def test_the_usual_first_example_asks_one_question() -> None:
    text = rule_by_id("discovery.confirm-the-usual-first").text
    assert "one question mark, never a second question" in text
    examples = [e for e in text.split('"') if "Marcus" in e or "Friday" in e]
    assert examples and all(e.count("?") <= 1 for e in examples)


def test_the_spoken_rule_says_facts_are_statements_and_one_question_closes() -> None:
    text = rule_by_id("spoken.thirty-words-one-question").text
    assert "statements" in text and "never a second question" in text
