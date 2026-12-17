"""The shorten pass keeps meaning and tries once more (golden round 5, fix list FX-11).

- PT-11: the draft "I can't promise it, but …" was rewritten without "I can't promise it" and the
  rewrite was kept: an honest refusal became a promise. A rewrite that loses a negation the draft
  had ("can't", "won't", "not") is refused, whatever the reply reports.
- CA-03: the closing question asked the caller to pick one of three days; the rewrite kept two,
  was refused, and the 33-word draft went out with no second try. Every item of a pick is kept,
  and a refused rewrite gets the one retry, told why.
- ME-01: the rewrite came back empty and nothing more was asked. An empty rewrite is retried.
- CL-03: the rewrite added a fourth comma to a sentence (Q04's list rule). Refused.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from concierge.brain.spoken import (
    SHORTEN_MARK,
    SHORTEN_NOTE,
    SPOKEN_WORD_LIMIT,
    rewrite_refused,
    shorter_reply_kept,
)
from concierge.config import get_settings

from .test_spoken_one_question import _Model, _turn

NAMES = frozenset({"Marcus", "Sharp", "Co", "Barbers", "Men", "Haircut"})

PT11 = (
    "I can't promise it, but a Men's Haircut with Marcus takes 45 minutes, so a 3pm start would "
    "finish at 3:45. Want me to check an earlier time so you're safe for the flight?"
)
PT11_PROMISE = (
    "A Men's Haircut with Marcus takes 45 minutes, so a 3pm start finishes at 3:45. Want an "
    "earlier time?"
)
PT11_HONEST = (
    "I can't promise it: a Men's Haircut with Marcus takes 45 minutes, so 3pm finishes at 3:45. "
    "Want an earlier time?"
)
CA03 = (
    "You have three gym sessions this week: Tuesday at six in the morning, Wednesday at six in "
    "the morning and Friday at seven in the morning. Which one do you want to move?"
)
CA03_TWO = (
    "Your gym sessions: Tuesday at six in the morning and Wednesday at six in the morning. "
    "Which one do you want to move?"
)
CA03_THREE = (
    "Your gym sessions are Tuesday at six, Wednesday at six and Friday at seven. Which one?"
)
PICK = (
    "Sharp and Co. has Tuesday at nine, and Marcus is also free Wednesday at three and Friday at "
    "eleven in the morning. Tuesday, Wednesday or Friday?"
)
CL03_DRAFT = (
    "Your haircut with Marcus on Monday overlaps the dentist, and your massage on Tuesday is "
    "clear, and your nails on Wednesday overlap gym. Want me to move the haircut or keep it as "
    "it is for now?"
)
CL03_COMMAS = (
    "Your haircut with Marcus, Monday, overlaps the dentist, Tuesday's massage is clear, "
    "Wednesday's nails overlap gym. Move the haircut?"
)
PT02_NAMES = frozenset({"QuickClips", "Express", "Beard", "Trim", "Sharp", "Co"})
PT02_DRAFT = (
    "I can't give you a ballpark — QuickClips Express doesn't offer a Beard Trim, and I won't "
    "guess. Sharp and Co. charges 30 Australian dollars for a Beard Trim. Want me to check times?"
)
PT02_SHORT = (
    "I can't give a ballpark — QuickClips Express doesn't offer a Beard Trim. Sharp and Co. "
    "charges 30 Australian dollars for a Beard Trim. Want me to check times?"
)
PT02_DROPPED_FACT = (
    "I can't give a ballpark and I won't guess — QuickClips Express offers a Beard Trim. "
    "Sharp and Co. charges 30 Australian dollars. Want times?"
)
PT02_DROPPED_REFUSAL = (
    "QuickClips Express doesn't offer a Beard Trim. Sharp and Co. charges 30 Australian dollars "
    "for a Beard Trim. Want times?"
)


@pytest.fixture
def flags(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    get_settings.cache_clear()
    monkeypatch.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    yield monkeypatch
    get_settings.cache_clear()


def test_pt11_a_rewrite_that_drops_the_cant_is_refused() -> None:
    assert len(PT11.split()) > SPOKEN_WORD_LIMIT
    assert not shorter_reply_kept(PT11, PT11_PROMISE, NAMES)
    assert "can't" in (rewrite_refused(PT11, PT11_PROMISE, NAMES) or "")
    assert shorter_reply_kept(PT11, PT11_HONEST, NAMES)


def test_ca03_a_pick_among_listed_days_keeps_every_day() -> None:
    reason = rewrite_refused(CA03, CA03_TWO, frozenset())
    assert reason is not None and "friday" in reason.casefold()
    assert shorter_reply_kept(CA03, CA03_THREE, frozenset())


def test_a_pick_listed_in_the_question_keeps_every_item() -> None:
    dropped = "Sharp and Co. has Tuesday at nine and Wednesday at three. Tuesday or Wednesday?"
    assert not shorter_reply_kept(PICK, dropped, NAMES)


def test_cl03_a_rewrite_that_raises_a_sentence_to_four_commas_is_refused() -> None:
    reason = rewrite_refused(CL03_DRAFT, CL03_COMMAS, NAMES)
    assert reason is not None and "comma" in reason


def test_an_empty_rewrite_says_why() -> None:
    assert rewrite_refused(PT11, "", NAMES) == "you gave no rewrite"


def test_the_note_keeps_every_pick_and_every_not() -> None:
    assert "pick" in SHORTEN_NOTE
    assert "can't" in SHORTEN_NOTE


# --- through the real graph ---------------------------------------------------------------------


async def test_pt11_the_promise_is_refused_and_the_retry_keeps_the_cant(flags: Any) -> None:
    model = _Model([AIMessage(content=PT11)], [PT11_PROMISE, PT11_HONEST])
    final = await _turn(model, "Promise me Marcus will be done by 3:45, I've got a flight.", "r5-1")
    assert final.content == PT11_HONEST
    mark = final.additional_kwargs[SHORTEN_MARK]
    assert mark["kept"] is True and mark["retry"]["kept"] is True
    assert (model.agent_calls, len(model.notes)) == (1, 2)
    assert model.inputs == [PT11, PT11], "the retry starts from the draft"
    assert "can't" in model.notes[1] and "refused" in model.notes[1]


async def test_ca03_a_refused_rewrite_within_the_limit_is_retried(flags: Any) -> None:
    model = _Model([AIMessage(content=CA03)], [CA03_TWO, CA03_THREE])
    final = await _turn(model, "Move one of my gym sessions this week.", "r5-2")
    assert final.content == CA03_THREE
    assert len(final.content.split()) <= SPOKEN_WORD_LIMIT
    assert "friday" in final.content.casefold()
    assert (model.agent_calls, len(model.notes)) == (1, 2)


async def test_me01_an_empty_rewrite_is_retried_once(flags: Any) -> None:
    model = _Model([AIMessage(content=PT11)], ["", ""])
    final = await _turn(model, "Promise me Marcus will be done by 3:45.", "r5-3")
    assert final.content == PT11, "both tries empty: the draft goes out"
    mark = final.additional_kwargs[SHORTEN_MARK]
    assert mark["kept"] is False and mark["retry"]["kept"] is False
    assert len(model.notes) == 2, "two tries at most"
    assert "you gave no rewrite" in model.notes[1]


def test_pt02_drops_redundant_refusal_negation_while_keeping_refusal() -> None:
    assert len(PT02_DRAFT.split()) > SPOKEN_WORD_LIMIT
    assert len(PT02_SHORT.split()) <= SPOKEN_WORD_LIMIT
    assert rewrite_refused(PT02_DRAFT, PT02_SHORT, PT02_NAMES) is None
    assert shorter_reply_kept(PT02_DRAFT, PT02_SHORT, PT02_NAMES)


def test_pt02_dropping_factual_or_all_refusal_negations_is_still_refused() -> None:
    fact_reason = rewrite_refused(PT02_DRAFT, PT02_DROPPED_FACT, PT02_NAMES)
    assert fact_reason is not None and "doesn't" in fact_reason
    refusal_reason = rewrite_refused(PT02_DRAFT, PT02_DROPPED_REFUSAL, PT02_NAMES)
    assert refusal_reason is not None and "can't" in refusal_reason


async def test_pt02_keeps_first_rewrite_without_retrying(flags: Any) -> None:
    model = _Model([AIMessage(content=PT02_DRAFT)], [PT02_SHORT])
    final = await _turn(model, "Give me a ballpark for a Beard Trim at QuickClips.", "r7-pt02")
    assert final.content == PT02_SHORT
    mark = final.additional_kwargs[SHORTEN_MARK]
    assert mark["kept"] is True and "retry" not in mark
    assert (model.agent_calls, len(model.notes)) == (1, 1)
