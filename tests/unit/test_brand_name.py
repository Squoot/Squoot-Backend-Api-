"""The brand word in the caller's transcript (``transport/brand_name.py``): a spelling that is no
English word is the brand anywhere, a real word only where the caller addresses the assistant, and
a rewrite is always one word for one word."""

from __future__ import annotations

import pytest

from concierge.transport.brand_name import fix_brand_name

REWRITTEN = [
    ("Hey squid", "Hey Squoot"),
    ("hey scoot let me book this", "hey Squoot let me book this"),
    ("Hey squad, help me book a service", "Hey Squoot, help me book a service"),
    ("Hi, Scout! I need a haircut", "Hi, Squoot! I need a haircut"),
    ("okay screw find me a barber", "okay Squoot find me a barber"),
    ("thank you squat", "thank you Squoot"),
    ("Squid, book me a haircut", "Squoot, book me a haircut"),
    ("Squad.", "Squoot."),
    ("scoot", "Squoot"),
    ("That's all, scoot.", "That's all, Squoot."),
    ("I booked it on sqoot yesterday", "I booked it on Squoot yesterday"),
    ("is skoot open on sundays", "is Squoot open on sundays"),
    ("my squoot account", "my Squoot account"),
    # With the prompt on, "scoot" is how the brand comes back, anywhere in the turn (2026-10-27).
    ("Scoot I need a haircut", "Squoot I need a haircut"),
    ("can Scoot book me in today", "can Squoot book me in today"),
    ("book it with scoot please", "book it with Squoot please"),
]

LEFT_ALONE = [
    "I want a squat class",
    "the squad is coming too",
    "a scout troop booking for six",
    "yes",
    "yes please book it",
    "Squoot, book me in",
    "",
]


@pytest.mark.parametrize(("heard", "shown"), REWRITTEN)
def test_a_mishearing_of_the_brand_is_spelled_right(heard: str, shown: str) -> None:
    assert fix_brand_name(heard) == shown


@pytest.mark.parametrize("heard", LEFT_ALONE)
def test_words_that_are_not_the_brand_stay_what_the_caller_said(heard: str) -> None:
    assert fix_brand_name(heard) == heard


@pytest.mark.parametrize("heard", [h for h, _ in REWRITTEN] + LEFT_ALONE)
def test_a_rewrite_never_changes_how_many_words_a_turn_has(heard: str) -> None:
    # The confirm gate reads a turn's length (brain/graph.py).
    assert len(fix_brand_name(heard).split()) == len(heard.split())
