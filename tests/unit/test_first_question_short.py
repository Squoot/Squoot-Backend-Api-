"""The first question on a vague request is one question of at most eight words, and never asks
where when the caller's location is known (golden BK-16, SD-04; code record ``457e1efbb7b1``).

BK-16's turn 1 was "Where and when would suit you — near you, or somewhere in particular, and what
day?" (16 words, a "where" with the location known); SD-04's was "I can help with that. What day
and time suit you, and should I look near you or somewhere else?" (20). The owner's references:
"Sure, when suits you?" (BK-16, location known) and "Sure, which area, and when?" (SD-04, none).

The deterministic place is ``find_openings``'s ask-first refusal (``tools/ask_first.py``): its
question is the model's whole reply, so it is held to eight words in code. The prompt says the
rest: ask through ``find_openings`` (it knows whether the device shares a location), in one
question of at most eight words.
"""

from __future__ import annotations

from itertools import combinations

import pytest

from concierge.brain.prompt_rules import rule_by_id
from concierge.tools.ask_first import ask_first_question

PARTS = ("what", "day", "time", "where")


@pytest.mark.parametrize(
    "missing",
    [list(c) for n in range(1, len(PARTS) + 1) for c in combinations(PARTS, n)],
    ids=lambda m: "+".join(m),
)
def test_every_first_question_is_one_question_of_at_most_eight_words(missing: list[str]) -> None:
    question = ask_first_question(missing)
    assert len(question.split()) <= 8, question
    assert question.count("?") == 1 and question.endswith("?")


@pytest.mark.parametrize(
    ("missing", "question"),
    [
        (["day", "time"], "When suits you?"),  # BK-16: the location is known, so never where
        (["day", "time", "where"], "Which area, and when?"),  # SD-04's reference
        (["time"], "What time suits you?"),
        (["day"], "What day suits you?"),
        (["where"], "Which suburb?"),  # LT-10's reference
        (["what"], "What would you like booked?"),
    ],
)
def test_the_owners_references(missing: list[str], question: str) -> None:
    assert ask_first_question(missing) == question


def test_a_known_location_is_never_asked_about() -> None:
    assert "where" not in ask_first_question(["day", "time"]).casefold()
    assert "area" not in ask_first_question(["day", "time"]).casefold()


def test_the_prompt_asks_through_find_openings_in_eight_words_or_fewer() -> None:
    text = rule_by_id("discovery.ask-first-then-real-openings").text
    assert "8 words" in text
    assert '"When suits you?"' in text
    assert "near you or somewhere else" not in text, "the old 10-word example asked where"
    assert "call `find_openings` first" in text
