"""The realtime voice prompt: what it must contain, and what it must not exceed.

`brain/voice_prompt.py` replaced `render("voice")` for the realtime agent. That split bought a
1,600-token consumer-assistant prompt in place of a 4,349-token one, and it gave up the guarantee
INV-003 used to provide — that the voice prompt contained the text brain's rules by construction.

What actually mattered in that guarantee was never sameness, it was that the SAFETY-CRITICAL
behaviour survived. Nine rules in `prompt_rules.py` carry an `incident` field: each one exists
because a real call was graded 3/10, or because a regression shipped. Those are the rules a future
"let's tighten the prompt" edit would quietly drop, and this module is what stops that being
discovered on a call.

The assertions are deliberately behavioural rather than exact-string: they name the behaviour each
incident recorded, so the prompt can be reworded freely and still fail loudly if the RULE goes.
"""

from __future__ import annotations

import tiktoken

from concierge.brain.prompt_rules import RULES
from concierge.brain.voice_prompt import REALTIME_VOICE_SYSTEM_PROMPT
from concierge.voice_preload import realtime_voice_instructions

#: The ceiling this prompt was rewritten to respect. A voice agent gets stiffer and slower to the
#: point as the prompt grows; the old one was nearly three times this. Raising this number is a
#: decision, not a fix — take it deliberately.
#: 1800 -> 1900 on 7 Oct 2026 (#149): the prompt stood at 1797 and FR-054 requires the clash and
#: slot-taken guidance (about 50 tokens) in the voice front.
TOKEN_BUDGET = 1900

_ENCODING = "o200k_base"


def _tokens(text: str) -> int:
    return len(tiktoken.get_encoding(_ENCODING).encode(text))


def test_the_voice_session_is_sent_this_prompt() -> None:
    """The function the pipeline calls returns this constant, not the cascade's.

    Asserted through `realtime_voice_instructions()` — the real seam `pipeline.py` uses — rather
    than by importing the constant twice, so a future edit that points the seam elsewhere fails
    here instead of shipping a prompt nobody reviewed.
    """
    assert realtime_voice_instructions() == REALTIME_VOICE_SYSTEM_PROMPT


def test_prompt_stays_within_its_token_budget() -> None:
    """Measured, not estimated: the budget is the reason the split happened at all."""
    assert _tokens(REALTIME_VOICE_SYSTEM_PROMPT) <= TOKEN_BUDGET


def test_prompt_follows_the_documented_voice_agent_structure() -> None:
    """OpenAI's realtime prompting guide names these sections; the model is tuned for them."""
    for heading in (
        "# Role and objective",
        "# Personality and tone",
        "# Context",
        "# Tools",
        "# Instructions",
        "# Conversation flow",
        "# Safety",
    ):
        assert heading in REALTIME_VOICE_SYSTEM_PROMPT, f"missing section: {heading}"


def test_prompt_names_the_platform_and_the_role() -> None:
    """A consumer assistant has to know what it is working for to answer 'who is this?'."""
    lowered = REALTIME_VOICE_SYSTEM_PROMPT.lower()
    assert "squoot" in lowered
    assert "marketplace" in lowered
    assert "concierge" in lowered


def test_prompt_greets_the_caller_by_name_with_varied_openers() -> None:
    """The greeting is BEHAVIOUR, not decoration, and sample phrases are how the model learns it.

    OpenAI's guide is explicit that the model follows sample phrasing closely, so the openers are
    given rather than described — and a variety rule accompanies them, which is their named remedy
    for the same three words every call.
    """
    prompt = REALTIME_VOICE_SYSTEM_PROMPT
    assert "by NAME" in prompt
    assert "Vary it" in prompt
    # At least two concrete example openers, so the model has something to imitate.
    assert prompt.count('"Morning, Ann') + prompt.count('"Hi Ann') + prompt.count('"Hello Ann') >= 2
    # And it must still forbid the SECOND greeting — the 2026-08-25 double-greeting incident.
    assert "never greet again" in prompt


# ---------------------------------------------------------------------------------------------
# The nine incident-backed rules. One test each, named for the failure it prevents, so a report
# says which real call would happen again rather than "an assertion failed".
# ---------------------------------------------------------------------------------------------


def test_incident_rules_are_all_still_accounted_for() -> None:
    """Guards the guard: if someone ADDS a tenth incident rule to `prompt_rules.py`, this fails
    until it is either carried into the voice prompt or consciously listed as text-only.

    Without this, the checks below silently stop covering the rule set they were written against.
    """
    incident_ids = {rule.id for rule in RULES if rule.incident}
    covered = {
        "grounding.empty-result-is-an-answer",
        "discovery.no-provider-named-means-find-one",
        "discovery.no-pricing-or-times-before-a-pick",
        # Brain-only: the voice agent forwards the caller's own words, and the brain's voice
        # render carries it; this prompt sits at its token budget.
        "discovery.stated-time-is-the-window",
        # Brain-only for the same reason: the voice agent relays, the brain asks first.
        "discovery.ask-first-then-real-openings",
        # Brain-only too (owner decision 2026-12-12, G-D32): the voice agent delegates "book my
        # usual" to the brain, whose voice render carries it, and the gate enforces it.
        "discovery.confirm-the-usual-first",
        "proposing.every-hold-needs-a-yes",
        "proposing.a-clash-blocks-the-hold-offer-the-fixes",
        # Brain-only (golden run 2026-12-11): the voice agent delegates every turn and the
        # brain's reply carries them; this prompt sits at its token budget.
        "conduct.emergency-number-first",
        "conduct.no-waitlist-priority",
        "after_commit.boundary-applies-only-before-commit",
        "after_commit.never-claim-done-before-the-system-confirms",
        "after_commit.never-read-out-a-reference",
        "voice_register.start-with-the-answer-no-opener",
        "voice_register.deliver-shortlist-as-one-turn",
        "voice_register.say-what-a-number-is",
        "voice_register.speak-to-the-caller-not-about-them",
    }
    assert incident_ids == covered, (
        "the incident-backed rule set changed; carry the new rule into the voice prompt and add "
        f"its id here. added={incident_ids - covered} removed={covered - incident_ids}"
    )


def test_empty_result_is_an_answer_not_an_error() -> None:
    """#58: an empty list was reported to the caller as a failure to retry."""
    assert "EMPTY tool result is an answer" in REALTIME_VOICE_SYSTEM_PROMPT


def test_no_provider_named_means_offer_a_shortlist() -> None:
    """2026-08-24, 3/10: asked to find a barber, it picked one and booked toward it."""
    prompt = REALTIME_VOICE_SYSTEM_PROMPT
    assert "THREE best" in prompt
    assert "never pick for them" in prompt


def test_availability_constrained_search_is_honoured() -> None:
    """2026-08-26: "who has anything at four" got an unfiltered shortlist."""
    assert "availability was the request itself" in REALTIME_VOICE_SYSTEM_PROMPT


def test_every_hold_needs_an_explicit_yes() -> None:
    """2026-08-25: an action was treated as approved without one."""
    prompt = REALTIME_VOICE_SYSTEM_PROMPT
    assert "EVERY hold needs the caller's yes" in prompt
    assert "Consent is given, never assumed" in prompt


def test_a_clash_blocks_the_proposal_and_each_fix_needs_its_own_yes() -> None:
    """`clash_surfaced_before_hold` regression (FR-052, FR-054): a duplicate booking was quietly
    proposed. The service now refuses a clashing proposal; the voice front relays it."""
    prompt = REALTIME_VOICE_SYSTEM_PROMPT
    assert "A clash BLOCKS the proposal" in prompt
    assert "another time, move that booking, or cancel it" in prompt
    assert "its own yes" in prompt


def test_a_slot_taken_moments_ago_is_answered_with_nearest_times() -> None:
    """FR-053, FR-054: the voice front carries the slot-taken guidance and gains no tool."""
    prompt = REALTIME_VOICE_SYSTEM_PROMPT
    assert "taken moments ago" in prompt
    assert "nearest times" in prompt
    assert "propose nothing until the caller picks one" in prompt


def test_nothing_is_claimed_booked_before_the_system_commits() -> None:
    """7e5e6a5: the agent announced a booking that did not exist."""
    prompt = REALTIME_VOICE_SYSTEM_PROMPT
    assert "NEVER say something is booked" in prompt
    assert "past tense" in prompt
    assert "gives you the reference" not in prompt  # #158: nothing promises a reference to say


def test_a_request_the_venue_will_confirm_is_never_called_booked() -> None:
    """2026-10-09: the caller heard "Booked" for an appointment Go left pending."""
    assert 'a request the venue will confirm is never "booked"' in REALTIME_VOICE_SYSTEM_PROMPT


def test_the_caller_is_never_named_in_the_third_person() -> None:
    """2026-10-09: "Is there a time of day Ann prefers?", said to Ann."""
    prompt = REALTIME_VOICE_SYSTEM_PROMPT
    assert 'never "the user" or their name in the third person' in prompt


def test_the_booking_reference_is_never_spoken_it_is_in_the_app() -> None:
    """#158, live eval 2026-10-07: "Your booking reference is h_b8f39a7322916f0d50d2c16c." The
    asked-for case is paired: a caller who wants it is told it is in the app."""
    prompt = REALTIME_VOICE_SYSTEM_PROMPT
    assert "NEVER say a booking reference or any code" in prompt
    assert "it is in their app" in prompt
    assert "if they ask for it, say so" in prompt


def test_shortlist_is_delivered_as_one_turn() -> None:
    """3/10 call: four separate utterances over ~13 seconds to name one salon."""
    prompt = REALTIME_VOICE_SYSTEM_PROMPT
    assert "ONE turn" in prompt
    assert "Never a separate sentence or turn per place" in prompt


def test_numbers_are_spoken_with_what_they_measure() -> None:
    """2026-08-25: "four point nine" said aloud, with no word for what it measured."""
    assert "rated four point nine" in REALTIME_VOICE_SYSTEM_PROMPT


def test_unclear_audio_uses_the_wording_that_handles_noise_better() -> None:
    """OpenAI's guide: "unintelligible" outperforms "inaudible" on noisy input."""
    prompt = REALTIME_VOICE_SYSTEM_PROMPT
    assert "UNINTELLIGIBLE" in prompt
    assert "inaudible" not in prompt.lower()


def test_prompt_forbids_narrating_tool_work() -> None:
    """The single most common way a voice agent sounds broken: narrating its own plumbing."""
    prompt = REALTIME_VOICE_SYSTEM_PROMPT
    assert "say NOTHING before or during a tool call" in prompt
    assert "let me check" in prompt


def test_prompt_contains_no_markdown_the_agent_would_read_aloud() -> None:
    """The prompt USES headings and bullets — that is structure for the model. What it must do is
    forbid the agent from EMITTING them, since TTS reads them as punctuation soup."""
    assert "No markdown" in REALTIME_VOICE_SYSTEM_PROMPT


def test_a_request_as_the_first_words_still_gets_the_greeting() -> None:
    """Dev, 2026-10-06: a caller who opened with a request got no greeting, because the first reply
    was the tool call and nothing may precede a tool call. The two rules move as a pair: the first
    reply greets, acknowledges, and delegates — and that greeting is the preamble's one exception.
    """
    prompt = REALTIME_VOICE_SYSTEM_PROMPT
    assert "even when their first words are a request" in prompt
    assert "then delegate in the same reply" in prompt
    assert "say NOTHING before or during a tool call, except the first-reply greeting" in prompt
    # The voice stage's cue is what "a new conversation" refers to (transport/realtime.py).
    assert "until told a new conversation has started" in prompt
    assert "keep talking naturally while it works" not in prompt


def test_prompt_has_the_agent_speak_the_confirmation_question_it_is_given() -> None:
    """#159: the confirmation question arrives as ``ask_the_concierge``'s result, so the agent must
    speak it as given — not stay silent waiting for a system voice that never speaks it."""
    assert "speak it exactly as given" in REALTIME_VOICE_SYSTEM_PROMPT
    assert "say NOTHING about confirming" not in REALTIME_VOICE_SYSTEM_PROMPT
    assert "submit_gate_answer" in REALTIME_VOICE_SYSTEM_PROMPT
