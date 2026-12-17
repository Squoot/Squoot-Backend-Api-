"""Realtime-layer audit (2026-10-14): the conversation items a vendor session is seeded with.

A transport module never names a conversation item's speaker (``test_transport_pipeline``'s
INV-001 scan), so the realtime service gets its items from ``voice_preload``:

- **R7.** The instructions go with every ``session.update``; the seed is only the caller-context
  item, without the instructions item the builder put first.
- **R1.** A replacement vendor session is told the conversation so far, and the gate question the
  caller is about to answer, as one ``system`` item.
"""

from __future__ import annotations

import pytest

from concierge.voice_preload import (
    VoicePreload,
    build_recap_items,
    build_seed_conversation_items,
)


def _text(item: object) -> str:
    content = getattr(item, "content", None)
    assert content is not None
    text = content[0].text
    assert text is not None
    return str(text)


# --- R7: a seed without the instructions item ----------------------------------------------------


def test_a_seed_without_instructions_is_only_the_caller_context_item() -> None:
    preload = VoicePreload(display_name="Radik", bookings=())

    (item,) = build_seed_conversation_items(preload, include_instructions=False)

    assert item.role == "user"
    assert "Radik" in _text(item)


def test_a_seed_without_instructions_or_a_preload_is_nothing() -> None:
    assert build_seed_conversation_items(None, include_instructions=False) == []


def test_a_seed_with_instructions_still_needs_their_text() -> None:
    with pytest.raises(ValueError, match="instructions"):
        build_seed_conversation_items(None)


# --- R1: the recap of the conversation so far ----------------------------------------------------


def test_a_recap_is_one_system_item_oldest_first_ending_on_the_open_question() -> None:
    question = "Shall I book the 10 am cut at Fade Bros on Friday?"

    (item,) = build_recap_items(
        [(True, "Book me a haircut on Friday"), (False, "Fade Bros has 10 am.")],
        open_question=question,
    )

    assert item.role == "system"
    text = _text(item)
    lines = text.splitlines()
    assert lines[1:] == [
        "Caller: Book me a haircut on Friday",
        "You: Fade Bros has 10 am.",
        f"Your question the caller has not answered yet: {question}",
    ]
    assert "renewed" in lines[0], "says why the conversation is being told again"


def test_a_recap_of_only_an_open_question_still_carries_it() -> None:
    (item,) = build_recap_items([], open_question="Shall I book it?")

    assert _text(item).endswith("Shall I book it?")


@pytest.mark.parametrize("turns", [[], [(True, ""), (False, "   ")]])
def test_a_recap_with_nothing_to_tell_is_no_item(turns: list[tuple[bool, str]]) -> None:
    assert build_recap_items(turns) == []
    assert build_recap_items(turns, open_question="") == []
