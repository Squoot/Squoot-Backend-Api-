"""The prompt half of the round-5 fix list (`companions/fix-list-r5.md`), and the rule conflicts
of its Appendix B, held on the rendered prompt.

These are model behaviour: a scripted graph test cannot show that a real model follows a line, so
what is asserted is that the line the owner's cases need is in BOTH prompts, once, and that the
line contradicting them is gone. Whether a model follows it is the next real-model run's question.
"""

from __future__ import annotations

import pytest

from concierge.brain.prompt_rules import render, render_preferences, render_spoken, rule_by_id


def _whole(modality: str) -> str:
    return render(modality) + render_preferences() + render_spoken()


MODALITIES = ("text", "voice")


@pytest.mark.parametrize("modality", MODALITIES)
def test_fx05_the_reply_is_in_the_callers_language(modality: str) -> None:
    """RE-07: a Russian caller got "When suits you?" in English."""
    prompt = _whole(modality)
    assert "Reply in the language the caller speaks" in prompt
    assert "Always work in English" not in prompt


@pytest.mark.parametrize("modality", MODALITIES)
def test_fx08_a_clash_is_said_once_never_after_book_it_anyway_or_the_commit(modality: str) -> None:
    """CL-05: "Your Team standup overlaps it." after the commit, a clash said twice (G-D31)."""
    clash = rule_by_id("proposing.a-clash-blocks-the-hold-offer-the-fixes").text
    assert 'Say a clash once per call, never again after "book it anyway" or after the' in clash
    after = rule_by_id("after_commit.report-committed-booking-once").text
    assert "no clash note said before" in after
    assert "or zone" not in after
    assert clash in render(modality) and after in render(modality)


@pytest.mark.parametrize("modality", MODALITIES)
def test_fx12_a_refusal_says_what_can_be_done_and_pitches_nothing(modality: str) -> None:
    """CQ-16, NR-09, SD-15 (a tattoo studio offered for a 15-year-old), WL-11, PT-02."""
    prompt = _whole(modality)
    refusal = rule_by_id("conduct.refusals-say-what-you-can-do").text
    assert refusal in prompt
    # The owner's CQ-16 line is the example.
    assert "I can't help with that one, but I can book, move or find appointments." in refusal
    assert "Never pitch a booking they did not ask about" in refusal
    assert "unsafe or unlawful" in refusal and "nothing related offered" in refusal
    # The old example that made every refusal a pitch is gone from every group.
    assert "find you a cheaper place" not in prompt
    assert "one sentence plus one short question" not in prompt
    # The waitlist refusal says what happens next (W01).
    waitlist = rule_by_id("conduct.no-waitlist-priority").text
    assert "you'll hear as soon as a time frees" in waitlist


@pytest.mark.parametrize("modality", MODALITIES)
def test_fx13_no_filler_and_no_restating(modality: str) -> None:
    """BK-18, CQ-03 ("nothing clashes", "I still need a yes"), CQ-14 (29 words repeating both
    times), SD-10 (prices repeated), CQ-02 (price after the commit), BK-03 (no apology)."""
    once = rule_by_id("conduct.say-it-once").text
    assert once in render(modality)
    assert 'never say what did not happen ("nothing clashes")' in once
    assert "never explain the yes, the readback or your own reasoning" in once
    assert "ask only the open choice, in a few words" in once
    assert "a price or time from your last reply" in once
    assert "No price" in rule_by_id("after_commit.report-committed-booking-once").text
    assert 'A frustrated caller gets "Sorry"' in rule_by_id("conduct.be-concise-and-natural").text
    # The usual-first rule no longer asks for a clash line when there is none.
    usual = rule_by_id("discovery.confirm-the-usual-first").text
    assert "a clash or tight gap only when there is one" in usual


@pytest.mark.parametrize("modality", MODALITIES)
def test_fx14_short_direct_answers(modality: str) -> None:
    """CQ-15 (identity in 30 words), PT-10 (28 words for a price), PT-03 ("the closest time")."""
    text = rule_by_id("conduct.be-concise-and-natural").text
    assert text in render(modality)
    assert "that you're Squoot's AI assistant, then carry on" in text
    assert "gets each one's price" in text and "Men's sixty-five, kids forty." in text
    assert '"The closest time" is one time' in text


@pytest.mark.parametrize("modality", MODALITIES)
def test_fx15_a_service_with_no_place_gets_the_usual_first(modality: str) -> None:
    """BK-02: "Book me a haircut this Monday at 3pm." searched near the caller; the usual was
    never offered. Appendix B: "never name a place the caller did not name" blocked it."""
    usual = rule_by_id("discovery.confirm-the-usual-first").text
    find_one = rule_by_id("discovery.no-provider-named-means-find-one").text
    assert "name a service but no venue and no staff member" in usual
    assert "has no usual for it" in find_one
    assert "single worst thing" not in find_one
    assert usual in render(modality) and find_one in render(modality)


def test_fx16_a_multi_site_usual_reads_the_usual_sites_times() -> None:
    """LT-02: "Your usual … is at the CBD one. Should I check that location?" offered no times."""
    usual = rule_by_id("discovery.confirm-the-usual-first").text
    assert "a business with several sites" in usual
    assert '"At the CBD, like last time? Tuesday 9am or Thursday 2pm."' in usual


def test_fx17_a_part_of_the_day_gets_a_time_and_a_multi_ask_writes_the_calendar() -> None:
    """CA-10 ("What time this evening?"), CQ-02 (owner decision in R7: a reminder tied to a
    booking is set only after the booking is confirmed and committed; other calendar writes
    beside a booking still save straight away)."""
    text = rule_by_id("after_commit.calendar-write-says-what-changed").text
    assert "gets a time you pick (morning 9, afternoon 3, evening 6) and say" in text
    assert "save calendar writes straight away" in text
    assert "even beside a booking" in text
    assert "set only after that booking is confirmed and committed" in text
    assert '"before dinner with Sam") is read from their calendar first' in text


def test_fx21_the_usual_first_confirm_is_always_a_question() -> None:
    """WL-07: turn 1 came out as a statement ("That's tomorrow … with a window of 2pm onwards")."""
    usual = rule_by_id("discovery.confirm-the-usual-first").text
    assert "Confirm it in ONE short question, always a question" in usual


@pytest.mark.parametrize("modality", MODALITIES)
def test_appendix_b_conflicts_are_gone(modality: str) -> None:
    prompt = _whole(modality)
    # "At most two options" vs the owner's three-way choices (CA-03, BK-03, CQ-12; G-D33).
    assert "at most two options" not in prompt
    assert "at most three options" in prompt
    # Ask-first "WHEN = a day and a rough time" vs "a service and a day is enough" (LT-10, RE-07).
    assert "WHEN (a day and a rough time)" not in prompt
    assert "WHEN (a day, with a rough time if they gave one)" in prompt
    # "Never 'X or Y?'" vs the owner's own choices ("Just Monday's, or all of them?").
    assert 'never "X or Y?"' not in prompt


@pytest.mark.parametrize("modality", MODALITIES)
def test_fx06_a_calendar_clash_is_said_with_other_times_and_clash_ok_only_after(
    modality: str,
) -> None:
    """CL-01, CL-07: the clash was held at once with no other time (owner, G-D14 amended)."""
    clash = rule_by_id("proposing.a-clash-blocks-the-hold-offer-the-fixes").text
    assert "a clash the caller has not heard is never held" in clash
    assert "offer the free times the tool gives, in one reply" in clash
    assert "never pass `clash_ok` before they have heard the clash" in clash
    assert clash in render(modality)


@pytest.mark.parametrize("modality", MODALITIES)
def test_fx09_the_zone_is_named_with_every_time(modality: str) -> None:
    """Owner decision 2026-12-12 (LT-03, reversing FX-09): say the venue's zone with every time
    given there, the confirmation included, when it differs from where the caller is."""
    zone = rule_by_id("grounding.state-timezone-only-when-it-would-mislead").text
    assert "say it with every time you give there, the confirmation included" in zone
    assert "only the first time" not in zone
    assert zone in render(modality)
