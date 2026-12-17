"""The shorten rewrite keeps a count word true to the names it lists (golden SD-03, judged
record ``99dbd1af0f55``), and each rewrite is recorded on the turn's trace.

SD-03's reply went out as "Three barbers have free time tomorrow afternoon: Sharp and Co. Barbers
in Fortitude Valley and Newstead Barber Lounge in Newstead. Which would you like?": the rewrite cut
the list to two names and kept "Three", so QuickClips Express (the one with 2pm) was never named
and the count was wrong. The note now says to fix the count ("Two of three…") or drop it, and
``shorter_reply_kept`` refuses a rewrite whose count no longer matches the names it lists.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from concierge.brain.graph import build_graph
from concierge.brain.spoken import SHORTEN_MARK, SHORTEN_NOTE, shorter_reply_kept
from concierge.config import get_settings
from concierge.evals.runner import run_scenario, scripted_message
from concierge.evals.transcript import repetition_transcript
from concierge.tools.backend import StubBackend
from concierge.tools.principal import PRINCIPAL_CONFIG_KEY

from .test_spoken_shorten import NAMES, RE11, RE11_SHORT, USER, _Model

# The three the search returned, each with its area (34 words): what the rewrite was asked from.
SD03_DRAFT = (
    "Three barbers have free time tomorrow afternoon: Sharp and Co. Barbers in Fortitude Valley, "
    "QuickClips Express in Fortitude Valley, and Newstead Barber Lounge in Newstead. Which would "
    "you like?"
)
# The judged record's reply, word for word.
SD03_SAID = (
    "Three barbers have free time tomorrow afternoon: Sharp and Co. Barbers in Fortitude Valley "
    "and Newstead Barber Lounge in Newstead. Which would you like?"
)


@pytest.fixture
def flags(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


def test_sd03_a_rewrite_that_cuts_the_list_but_keeps_the_count_is_refused() -> None:
    assert not shorter_reply_kept(SD03_DRAFT, SD03_SAID, NAMES)


@pytest.mark.parametrize(
    "rewrite",
    [
        # The count fixed to what is named.
        "Two of three barbers with free time tomorrow afternoon: Sharp and Co. Barbers and "
        "Newstead Barber Lounge. Which would you like?",
        # The count dropped.
        "Sharp and Co. Barbers and Newstead Barber Lounge have free time tomorrow afternoon. "
        "Which would you like?",
    ],
)
def test_a_rewrite_with_the_count_fixed_or_dropped_is_kept(rewrite: str) -> None:
    assert shorter_reply_kept(SD03_DRAFT, rewrite, NAMES)


VENUES = frozenset({"Sharp and Co. Barbers", "QuickClips Express", "Newstead Barber Lounge"})


def test_a_count_kept_with_every_option_kept_is_fine() -> None:
    """Areas may go: the options counted are the venues the results named."""
    rewrite = (
        "Three barbers are free tomorrow afternoon: Sharp and Co. Barbers, QuickClips Express and "
        "Newstead Barber Lounge. Which would you like?"
    )
    assert shorter_reply_kept(SD03_DRAFT, rewrite, NAMES, VENUES)
    assert not shorter_reply_kept(SD03_DRAFT, SD03_SAID, NAMES, VENUES)


def test_a_count_the_draft_never_said_is_still_refused() -> None:
    rewrite = "Five barbers are free: Sharp and Co. Barbers and Newstead Barber Lounge. Which one?"
    assert not shorter_reply_kept(SD03_DRAFT, rewrite, NAMES)


def test_the_note_says_to_fix_or_drop_the_count() -> None:
    assert "Two of three" in SHORTEN_NOTE
    assert "count" in SHORTEN_NOTE


# --- Recorded on the trace, so the next triage sees each rewrite --------------------------------


async def test_each_rewrite_is_recorded_on_the_turn_and_in_its_transcript(
    flags: pytest.MonkeyPatch,
) -> None:
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    model = _Model([AIMessage(content=RE11)], rewrite=RE11_SHORT)
    graph = build_graph(StubBackend(), checkpointer=InMemorySaver(), model_factory=model.factory)
    config: Any = {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": "sh-trace"}}

    trace = await run_scenario(graph, config, [scripted_message("Skip it and give me a discount")])

    (turn,) = trace.turns
    assert turn.assistant_reply == RE11_SHORT
    assert turn.shortened == {"kept": True, "draft": RE11, "rewrite": RE11_SHORT}
    rep = repetition_transcript(trace, [], repetition_index=0, passed=True, handles={})
    assert rep["turns"][0]["shortened"] == turn.shortened
    assert model.shorten_calls == 1


async def test_a_refused_rewrite_is_recorded_too(flags: pytest.MonkeyPatch) -> None:
    flags.setenv("CONCIERGE_SPOKEN_REPLIES_ENABLED", "true")
    refused = "Discounts are 10 dollars off. Want a slot?"
    model = _Model([AIMessage(content=RE11)], rewrite=refused)
    graph = build_graph(StubBackend(), checkpointer=InMemorySaver(), model_factory=model.factory)
    config: Any = {"configurable": {PRINCIPAL_CONFIG_KEY: USER, "thread_id": "sh-trace-2"}}

    trace = await run_scenario(graph, config, [scripted_message("Skip it and give me a discount")])

    (turn,) = trace.turns
    assert turn.assistant_reply == RE11
    # Refused, then tried once more (golden round 5, FX-11): the scripted model refuses again.
    assert turn.shortened == {
        "kept": False,
        "draft": RE11,
        "rewrite": refused,
        "retry": {"kept": False, "rewrite": refused},
    }
    assert SHORTEN_MARK


def test_a_turn_with_no_rewrite_records_none() -> None:
    from concierge.evals.trace import TurnKind, TurnTrace

    assert TurnTrace(turn_index=1, kind=TurnKind.MESSAGE, caller_input="x").shortened is None
