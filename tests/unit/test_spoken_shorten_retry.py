"""The length net's second try (golden round 4, ``a67790e``: Q01 misses).

Six replies went out over 30 words with the shorten pass on, each with its one rewrite recorded:
BK-06 (32) and ME-07 (33) came back word for word; CQ-12 rep 0 (56) came back at 44 and was
refused for its count; BK-15 (33), CR-10 (36), PT-02 (31) and CQ-02 (37) were kept shorter but
still too long. When the rewrite itself is still over the limit, one more is asked, from the best
text so far (the kept rewrite, else the draft), told how long the last one was, and kept under the
same checks against that text. A rewrite within the limit, kept or refused, is never retried.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from concierge.brain.prompt_rules import rule_by_id
from concierge.brain.spoken import SHORTEN_MARK, SPOKEN_WORD_LIMIT
from concierge.config import get_settings

from .test_spoken_one_question import _Model, _turn

BK06 = (
    "Your usual Men's Haircut with Marcus at Sharp and Co. — next Friday around midday he's free "
    "at quarter to twelve, or half past twelve in the afternoon. Which would you like?"
)
BK06_SHORT = (
    "Marcus is free next Friday at quarter to twelve or half past twelve. Which would you like?"
)
CR10 = (
    "You have two: a massage at Kneaded Massage on Saturday the eighteenth at ten in the morning, "
    "and a haircut with Marcus at Sharp and Co. on Monday the twentieth at three. Which one do you "
    "mean?"
)
CR10_FIRST = (
    "Two options: a massage at Kneaded Massage on Saturday the eighteenth at ten in the morning, "
    "or a haircut with Marcus at Sharp and Co. on Monday at three. Which one do you mean?"
)
CR10_SECOND = "Cancel Saturday's massage at ten, or Monday's haircut with Marcus at three?"


@pytest.fixture
def flags(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    get_settings.cache_clear()
    monkeypatch.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    yield monkeypatch
    get_settings.cache_clear()


async def test_bk06_a_rewrite_back_word_for_word_gets_a_second_try(flags: Any) -> None:
    assert len(BK06.split()) > SPOKEN_WORD_LIMIT
    model = _Model([AIMessage(content=BK06)], [BK06, BK06_SHORT])
    final = await _turn(model, "Book my regular place next Friday around midday.", "rt-1")
    assert final.content == BK06_SHORT
    mark = final.additional_kwargs[SHORTEN_MARK]
    assert mark["kept"] is True and mark["retry"] == {"kept": True, "rewrite": BK06_SHORT}
    assert (model.agent_calls, len(model.notes)) == (1, 2)
    assert model.inputs == [BK06, BK06], "the draft again: the first rewrite was refused"
    assert f"Your last rewrite was {len(BK06.split())} words" in model.notes[1]


async def test_cr10_an_over_limit_first_rewrite_is_refused_and_retried_from_draft(
    flags: Any,
) -> None:
    """FX-30: an over-limit first rewrite is refused under ``longest=limit`` (not kept), and the
    retry starts from the draft with the word count and refusal reason."""
    model = _Model([AIMessage(content=CR10)], [CR10_FIRST, CR10_SECOND])
    final = await _turn(model, "Cancel my appointment.", "rt-2")
    assert final.content == CR10_SECOND
    assert len(final.content.split()) <= SPOKEN_WORD_LIMIT
    assert model.inputs == [CR10, CR10], "the over-limit first rewrite is refused, not kept"
    assert f"it was over {SPOKEN_WORD_LIMIT} words" in model.notes[1]
    assert (model.agent_calls, len(model.notes)) == (1, 2)


async def test_a_second_try_that_adds_a_fact_is_refused_and_the_draft_stays(flags: Any) -> None:
    """FX-30: when the first rewrite is over the limit and the retry adds a fact, neither is kept."""
    model = _Model([AIMessage(content=CR10)], [CR10_FIRST, "Cancel the massage at eleven?"])
    final = await _turn(model, "Cancel my appointment.", "rt-3")
    assert final.content == CR10
    mark = final.additional_kwargs[SHORTEN_MARK]
    assert mark["kept"] is False and mark["retry"]["kept"] is False
    assert len(model.notes) == 2, "two tries at most"


async def test_a_rewrite_within_the_limit_is_never_retried(flags: Any) -> None:
    model = _Model([AIMessage(content=CR10)], [CR10_SECOND])
    final = await _turn(model, "Cancel my appointment.", "rt-4")
    assert final.content == CR10_SECOND
    assert "retry" not in final.additional_kwargs[SHORTEN_MARK]
    assert len(model.notes) == 1


def test_cq12_every_barber_with_prices_is_at_most_three_with_one_price_each() -> None:
    """CQ-12 "Read me every barber in Brisbane with their prices" listed all three with every
    price (56 words). The owner's reference names three, one price each."""
    text = rule_by_id("spoken.at-most-three-options").text
    assert "even when more came back or the caller asks for every one" in text
    assert "one price each" in text
