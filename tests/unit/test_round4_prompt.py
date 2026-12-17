"""Prompt rules from the golden round 4 triage (``a67790e``; code record ``89d884d59a46``, judged
record ``beb8aa7b3e90``). Each test names the cases whose transcripts it answers."""

from __future__ import annotations

from langchain_core.messages import HumanMessage

from concierge.brain.caller_pick import refusal_for_hold
from concierge.brain.prompt_rules import render, rule_by_id

from .test_caller_pick_golden_triage import _history
from .test_caller_picks import MENS
from .test_usual_first_guard import _join


def test_wl07_a_waitlist_usual_first_question_confirms_the_list_and_window_only() -> None:
    """WL-07: "Can you put me back on the Saturday list, but only after 2?" read availability,
    offered times and asked either/or questions the caller answered "Yes." (0/3)."""
    text = rule_by_id("discovery.confirm-the-usual-first").text
    assert "put me back on the Saturday list" in text
    assert "confirms the list and the window" in text
    assert "no availability read and no times offered" in text
    assert "`hold_join_waitlist` with that window" in text
    assert "with what you read in the same turn" in text
    assert text in render("text") and text in render("voice")


def test_wl07_the_waitlist_refusal_says_no_availability_and_no_times() -> None:
    thread = [
        HumanMessage(content="Can you put me back on the Saturday list, but only after 2?"),
        *_history(MENS, MENS, MENS),
    ]
    text = refusal_for_hold(_join(14, (23, 59)), thread) or ""
    assert "Read no availability and offer no times" in text
    assert "with that window" in text


def test_a_question_is_one_proposal_a_yes_answers_never_an_either_or() -> None:
    """WL-07 (judged rep): "…the waitlist for Saturday after two, or one of those times?" was
    answered "Yes." and the call looped on "A yes to what?"."""
    text = rule_by_id("spoken.thirty-words-one-question").text
    assert 'a plain "Yes." answers' in text
    assert "Waitlist you for Saturday after two?" in text
    # The owner's own cases ask choices ("Just Monday's, or all of them?", CA-04; "Still book 3,
    # or QuickClips has 1 or 4:30?", CL-01), so a choice is allowed when it names its options.
    assert "a choice names its options so a pick answers it" in text


def test_pt11_cl10_a_refusal_or_a_promise_still_reads_first() -> None:
    """PT-11 read nothing and said "the booking tools give start times, not end times" (false);
    CL-10 refused the bump and asked "Which day?" instead of reading Marcus's times."""
    text = rule_by_id("spoken.read-before-you-ask").text
    for needed in (
        "even when you must refuse or cannot promise",
        "Bump whoever has Marcus at 3",
        "promise he'll be done by 3:45",
        "`get_availability`",
        "`end_at`",
        "`get_service_pricing`",
        "never that the tools give no end times",
        "never ask which day or which one first",
    ):
        assert needed in text, needed


def test_me01_a_usual_with_no_day_reads_the_week_ahead() -> None:
    """ME-01 "…again soon, ideally somewhere I've been before" read only my_bookings."""
    text = rule_by_id("discovery.confirm-the-usual-first").text
    assert 'from today to a week on when they gave none: "soon", "again"' in text


def test_re07_a_service_and_a_day_in_any_language_goes_to_find_openings() -> None:
    text = rule_by_id("discovery.ask-first-then-real-openings").text
    assert "A service and a day, in" in text and "any language, is enough" in text
    assert "never ask which venue" in text
    # FX-05: the reply is in the caller's language, tool lines included.
    language = rule_by_id("identity_and_scope.reply-in-the-callers-language").text
    assert "Reply in the language the caller speaks" in language


def test_sd10_a_price_limit_on_listed_places_reads_their_prices() -> None:
    text = rule_by_id("discovery.no-pricing-or-times-before-a-pick").text
    assert "something under fifty bucks" in text
    assert "`get_service_pricing` for each of them at once" in text
    assert "never ask which to check" in text
