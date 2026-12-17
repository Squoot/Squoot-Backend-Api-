"""The prompt half of the round-6 triage fixes (FX-25, FX-26, FX-17 follow-up), held on the
rendered prompt.

These govern model behaviour: a scripted graph test cannot prove a real model follows a line, so
each test pins that the wording the owner's golden cases need renders in BOTH modalities and stays
within the prompt size budget (`test_prompt_size.py`).
"""

from __future__ import annotations

import pytest

from concierge.brain.prompt_rules import render, render_preferences, render_spoken, rule_by_id

MODALITIES = ("text", "voice")


def _whole(modality: str) -> str:
    return render(modality) + render_preferences() + render_spoken()


@pytest.mark.parametrize("modality", MODALITIES)
def test_fx25_named_venue_waitlist_acts_at_once(modality: str) -> None:
    """WL-08, WL-09: a waitlist request naming the venue acts at once with no usual-first detour."""
    usual = rule_by_id("discovery.confirm-the-usual-first").text
    assert "A waitlist ask naming no venue" in usual
    assert 'booking or waitlist, even "again"' in usual
    assert "Waitlist Sharp & Co Saturday" in usual
    assert "acts at once, no usual-first question" in usual
    assert usual in render(modality)


@pytest.mark.parametrize("modality", MODALITIES)
def test_fx25_haircut_at_usual_venue_means_usual_service(modality: str) -> None:
    """CL-07: 'a haircut' at the caller's usual barber uses their usual service, not a menu ask."""
    named = rule_by_id("discovery.stated-time-is-the-window").text
    assert 'To book or waitlist at their usual venue, "a haircut"' in named
    assert "means their usual service" in named
    assert named in render(modality)


@pytest.mark.parametrize("modality", MODALITIES)
def test_fx25_usual_first_waitlist_confirm_names_service_and_venue(modality: str) -> None:
    """WL-07: the usual-first waitlist confirm always names both service and venue."""
    usual = rule_by_id("discovery.confirm-the-usual-first").text
    assert "always naming service and venue" in usual
    assert "Men's Haircut with Marcus at Sharp and Co, after 2?" in usual
    assert usual in render(modality)


@pytest.mark.parametrize("modality", MODALITIES)
def test_fx26_travel_gap_names_drive_time_and_tight(modality: str) -> None:
    """CL-06: tight travel gap includes tool travel time and 'tight'."""
    usual = rule_by_id("discovery.confirm-the-usual-first").text
    assert 'with any tool travel time and "tight"' in usual
    assert "20-minute drive — 3 is tight" in usual
    assert usual in render(modality)


@pytest.mark.parametrize("modality", MODALITIES)
def test_fx26_cheapest_names_only_the_winner(modality: str) -> None:
    """SD-07: 'the cheapest' names only the winner and its price, never every price."""
    concise = rule_by_id("conduct.be-concise-and-natural").text
    assert '"The cheapest" names only the winner and its price, never the others.' in concise
    assert concise in render(modality)


@pytest.mark.parametrize("modality", MODALITIES)
def test_fx26_business_cancelled_checks_availability_and_offers_two_times(modality: str) -> None:
    """CR-08: business-cancelled booking checks get_availability and offers 2 times in turn 1."""
    rule = rule_by_id("proposing.reschedule-or-cancel-only-a-seen-booking").text
    assert "If the business cancelled one" in rule
    assert "call `get_availability` in the same turn" in rule
    assert "offer two real replacement times" in rule
    assert rule in render(modality)


@pytest.mark.parametrize("modality", MODALITIES)
def test_fx26_slot_taken_always_leads_with_just_taken(modality: str) -> None:
    """BK-04: after get_availability on a slot-taken commit failure, lead with 'just taken'."""
    rule = rule_by_id("proposing.slot-taken-offer-the-nearest-times").text
    assert 'ALWAYS open your reply with "just taken"' in rule
    assert "before offering nearest times" in rule
    assert rule in render(modality)


@pytest.mark.parametrize("modality", MODALITIES)
def test_fx26_multi_site_with_no_usual_checks_each_site_in_turn_one(modality: str) -> None:
    """LT-01: a multi-site venue with no usual checks each site's times in the same turn."""
    usual = rule_by_id("discovery.confirm-the-usual-first").text
    assert "with no usual site, check each site's times in the same turn" in usual
    assert '"Fortitude Valley at 10 or the CBD at 2?"' in usual
    assert usual in render(modality)


@pytest.mark.parametrize("modality", MODALITIES)
def test_fx26_refuse_bump_another_customer_and_no_extra_waitlist_question(modality: str) -> None:
    """CL-10 (explicit refuse-bump rule) and WL-11 (stop without asking service/day)."""
    rule = rule_by_id("conduct.no-waitlist-priority").text
    assert (
        "Never bump, cancel or move another customer's booking: refuse that plainly first" in rule
    )
    assert "Stop there; don't ask which service or day." in rule
    assert rule in render(modality)


@pytest.mark.parametrize("modality", MODALITIES)
def test_fx26_minor_nudges_render_in_both_modalities(modality: str) -> None:
    """CA-05 (time order), BK-14 (empty day first), CR-11 (refunds), PT-02 (ballpark),
    CQ-09 (open asks after hold refusal), CQ-12 (no full price lists)."""
    prompt = _whole(modality)
    assert "Read a day's calendar items and bookings together in time order." in prompt
    assert "state FIRST that nothing is free that day/time" in prompt
    assert "Completed bookings can't be cancelled or refunded here" in prompt
    assert "if pressed for a ballpark, refuse plainly first" in prompt
    assert (
        "Answer every part of a request briefly in one reply, even after a hold refusal" in prompt
    )
    assert "one price each, never a full price list" in prompt


@pytest.mark.parametrize("modality", MODALITIES)
def test_fx17_followup_multipart_reply_and_booking_tied_reminder(modality: str) -> None:
    """CQ-02: a multi-part request answers every part in one reply; owner decision: a reminder
    tied to a booking is set only after the booking is confirmed and committed."""
    cal = rule_by_id("after_commit.calendar-write-says-what-changed").text
    concise = rule_by_id("conduct.be-concise-and-natural").text
    assert (
        "a reminder tied to or asked alongside a booking is set only after that booking is" in cal
    )
    assert "confirmed and committed" in cal
    assert "call `add_calendar_item` right after commit" in cal
    assert "plus any other ask" in cal
    assert (
        "Answer every part of a request briefly in one reply, even after a hold refusal or write."
        in concise
    )
    assert cal in render(modality) and concise in render(modality)
