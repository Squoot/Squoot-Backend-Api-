"""The system prompt's per-modality register (FR-003, INV-011).

A spoken reply is heard once and cannot be skimmed, so voice gets extra *register* rules. The
safety-relevant half of the contract is that this is the ONLY thing modality changes: every
behavioural rule — above all the always-confirm gate (D1.8/INV-005) — is identical either way, so
no caller can obtain a laxer concierge by claiming to be a voice client.
"""

from __future__ import annotations

import re

import pytest

from concierge.brain.prompt_rules import RULES, rule_by_id
from concierge.brain.prompts import (
    CONCIERGE_SYSTEM_PROMPT,
    VOICE_REGISTER_PROMPT,
    system_message,
    system_prompt_for,
)
from concierge.config import get_settings

#: Sections that constrain what the concierge may DO (as opposed to how it speaks). Every rule
#: in one of these MUST be `modality == "shared"` (INV-001) — a rule restricted to voice may only
#: govern register. `conduct` is classed action-constraining here: `conduct.end-call-on-farewell`
#: governs a tool call (`end_call`), not just phrasing, so letting it (or a neighbour) drift
#: voice-only would silently exempt text from an action rule. `voice_register` is deliberately
#: excluded — it IS the register section.
_ACTION_CONSTRAINING_SECTIONS = frozenset(
    {"identity_and_scope", "grounding", "discovery", "proposing", "after_commit", "conduct"}
)

#: `rule_by_id("...")` call sites in THIS module's source, collected once so TC-011 can check that
#: every rule carrying provenance is named by some test. Scanning source text (rather than requiring
#: a manual registry) means a test that stops naming a rule is caught automatically.
_RULE_ID_RE = re.compile(r'rule_by_id\("([^"]+)"\)')
with open(__file__, encoding="utf-8") as _this_module:
    _RULE_IDS_NAMED_BY_TESTS = frozenset(_RULE_ID_RE.findall(_this_module.read()))


def _test_functions():
    """Every `test_*` function defined in this module, for the meta-checks below."""
    return [
        fn for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)
    ]


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_text_modality_has_no_voice_register() -> None:
    assert system_prompt_for("text") == CONCIERGE_SYSTEM_PROMPT


def test_unknown_modality_degrades_to_text() -> None:
    """Anything unrecognised must fall back to the written form, never to an empty prompt."""
    assert system_prompt_for("carrier-pigeon") == CONCIERGE_SYSTEM_PROMPT
    assert system_prompt_for() == CONCIERGE_SYSTEM_PROMPT


def test_voice_modality_appends_the_spoken_register() -> None:
    voice = system_prompt_for("voice")
    assert voice.startswith(CONCIERGE_SYSTEM_PROMPT)
    assert VOICE_REGISTER_PROMPT in voice


def test_TC_015_no_action_constraining_rule_is_voice_only() -> None:
    """TC-015 / INV-001. A rule may be restricted to the spoken register only when it governs
    register — how something is said — never when it governs whether an action is permitted.

    Replaces the `splitlines()` superset check this test used to be: that check compared rendered
    TEXT, so it could only ever catch a rule whose entire STRING dropped out of voice — a risk the
    old implementation (voice = text + register, literal concatenation) made structurally
    impossible, so the check held by construction and guarded nothing. This asserts the property on
    the RULE DATA instead — the section a rule is filed under — and names the offending rule id
    directly, rather than only failing "some line went missing"."""
    offenders = [
        rule.id
        for rule in RULES
        if rule.section in _ACTION_CONSTRAINING_SECTIONS and rule.modality != "shared"
    ]
    assert offenders == [], (
        f"rule(s) in an action-constraining section restricted to voice only: {offenders}"
    )


def test_TC_016_every_shared_rule_text_is_present_in_the_voice_render() -> None:
    """TC-016 / INV-002. Voice is additive, never a substitution: every shared rule's exact text
    must appear in the voice render, not merely something that resembles it."""
    voice = system_prompt_for("voice")
    for rule in RULES:
        if rule.modality == "shared":
            assert rule.text in voice, rule.id


def test_TC_017_voice_render_begins_with_the_text_render_byte_for_byte() -> None:
    """TC-017 / INV-003. The voice prompt must begin with the text prompt byte-for-byte, so the
    two cannot diverge by reordering or rewording — only by the voice register being appended."""
    text = system_prompt_for("text")
    voice = system_prompt_for("voice")
    assert voice.startswith(text)


def test_voice_register_forbids_the_things_tts_reads_badly() -> None:
    rule = rule_by_id("voice_register.no-markdown-or-lists")
    assert rule.section == "voice_register"
    text = rule.text.lower()
    assert "markdown" in text
    assert "bullet" in text
    assert "list" in text


def test_voice_register_still_demands_precision_at_the_confirm_gate() -> None:
    """Brevity must not erode the moment that matters: the spoken confirmation (D1.8)."""
    # Merged into the after-commit boundary, which holds for both modalities (2026-12-12).
    rule = rule_by_id("after_commit.boundary-applies-only-before-commit")
    assert rule.modality == "shared"
    assert "with the service, day and time exactly" in rule.text


def test_cache_point_wraps_the_full_voice_prompt_when_caching_is_on(monkeypatch) -> None:
    """The modality suffix belongs INSIDE the cached prefix — it is static per session."""
    monkeypatch.setenv("CONCIERGE_BEDROCK_PROMPT_CACHING", "true")
    get_settings.cache_clear()

    content = system_message("voice").content
    assert isinstance(content, list)
    assert content[0]["text"] == system_prompt_for("voice")
    assert content[-1] == {"cachePoint": {"type": "default"}}


def test_plain_string_content_when_caching_is_off(monkeypatch) -> None:
    monkeypatch.setenv("CONCIERGE_BEDROCK_PROMPT_CACHING", "false")
    get_settings.cache_clear()

    assert system_message("voice").content == system_prompt_for("voice")


def test_prompt_states_an_empty_tool_result_is_an_answer_not_an_error() -> None:
    """#58: `my_bookings` returning `[]` was read by a real model as an outage ("try again in a
    moment"). The rule pins the correct reading: an empty result from a successful call is a
    definitive answer, and retry advice is reserved for tools that actually reported failure."""
    rule = rule_by_id("grounding.empty-result-is-an-answer")
    assert rule.section == "grounding"
    assert "EMPTY tool result is an answer, not an error" in rule.text
    assert "suggest retrying only when a tool actually reported a" in rule.text


def test_prompt_requires_a_shortlist_when_the_user_names_no_provider() -> None:
    """A real 2026-08-24 voice call was rated 3/10: the caller asked for "a haircut somewhere
    around Newstead", naming no salon, and the concierge assumed one and drilled straight into its
    times. The rule that would have caught it did not exist — the only text about presenting
    several providers lived in the VOICE register and was conditional ("When you present providers
    to choose between..."), so nothing ever made its antecedent true. This pins the obligation as
    unconditional, and in the SHARED prefix so text cannot get the laxer contract — one portable
    brain, identical rules whichever front end is driving (INV-011 / P6)."""
    find_one = rule_by_id("discovery.no-provider-named-means-find-one")
    # `named-provider-skips-shortlist` was merged into the stated-time rule (2026-12-12).
    named_skips_shortlist = rule_by_id("discovery.stated-time-is-the-window")
    assert find_one.section == "discovery"
    assert named_skips_shortlist.section == "discovery"
    assert "they are asking you to FIND one" in find_one.text
    assert "THREE best matches in ONE turn" in find_one.text
    assert "When the caller NAMES a business, skip the shortlist" in named_skips_shortlist.text


def test_prompt_ranks_a_shortlist_by_rating_but_serviceable_places_first() -> None:
    """The stub is deliberately a trade-off — the 4.9 salon is booked out, the 2.7 one is wide
    open — so a strict rating order leads with a place that cannot serve the request. Ordering is
    not recommending: the rule ranks by the rating the TOOL returned and adds no favourite, which
    is what keeps it compatible with the "never recommend one option over another" rule."""
    # Merged into the find-one rule (2026-12-12 streamline).
    rule = rule_by_id("discovery.no-provider-named-means-find-one")
    assert rule.section == "discovery"
    assert "the ones that can serve the request first, then by rating" in rule.text
    assert "is not recommending" in rule.text


def test_prompt_defers_pricing_and_availability_until_a_provider_is_picked() -> None:
    """Before this rule the model fanned out over every candidate: one baseline repetition made
    14 tool calls, hitting `get_availability` six times per salon across four date ranges, before
    saying a word. On a voice call the caller sits in silence through all of it. The shortlist is
    one `search_providers` call; pricing and availability wait for the pick."""
    rule = rule_by_id("discovery.no-pricing-or-times-before-a-pick")
    assert rule.section == "discovery"
    assert "Do not price or check times for a shortlist" in rule.text
    assert "only for THAT place" in rule.text


def test_prompt_a_clash_blocks_the_hold_whatever_availability_says() -> None:
    """Regression guard. Scoping the availability-recovery rule to "once a provider is chosen AND
    the time is unavailable" accidentally took the clash guidance with it, so when the slot WAS
    free the model stopped surfacing clashes — and `clash_surfaced_before_hold` began re-holding a
    slot the user already had, returning an empty reply. The clash rule is unconditional, whatever
    availability says. The service now runs the check and refuses the proposal (FR-052), so the
    rule tells the model what that refusal means and what to offer."""
    rule = rule_by_id("proposing.a-clash-blocks-the-hold-offer-the-fixes")
    assert rule.section == "proposing"
    assert "Every proposal checks the caller's schedule" in rule.text
    assert "Never propose the clashing time again" in rule.text


def test_prompt_stops_asking_once_the_system_reports_the_action_committed() -> None:
    """Regression guard, and the SECOND time in this issue that rescoping one bullet swallowed an
    adjacent guarantee (see the clash-check test above).

    The consent rule added after the 2026-08-25 call — "answer what they said, then ask your
    question again" — was written unscoped, sitting right above the "never claim it is booked"
    rule. Together they pushed the model into re-asking AFTER the commit landed:
    `cancel_with_confirm_gate` went from 3/3 to 2/3, with turn 4 replying "I can cancel your
    men's haircut ... shall I go ahead and cancel it?" to a user who had already said yes.

    Asking before acting and reporting after acting are two different moments, and the prompt must
    say where the first one ends — otherwise strengthening consent quietly weakens completion.
    """
    rule = rule_by_id("after_commit.boundary-applies-only-before-commit")
    assert rule.section == "after_commit"
    assert "applies only BEFORE the system reports the action committed" in rule.text
    assert "report what happened, once, in the past tense" in rule.text
    assert "Never re-offer, re-propose" in rule.text


def test_the_reference_is_never_read_out_and_the_asked_for_case_points_to_the_app() -> None:
    """#158, live eval 2026-10-07: "Your booking reference is h_b8f39a7322916f0d50d2c16c." The
    handle was read out as a reference. The reference is never spoken; it is in the app — and the
    rule pairs the prohibition with the asked-for exception, so a caller who asks gets told where
    it is rather than a refusal."""
    rule = rule_by_id("after_commit.never-read-out-a-reference")
    assert rule.section == "after_commit"
    assert rule.modality == "shared"
    assert "NEVER read out a booking reference" in rule.text
    assert "h_" in rule.text
    assert "is in the user's app" in rule.text
    assert "the service, the business, the day and the time" in rule.text
    assert "asks for their reference, tell them it is in the app" in rule.text
    assert rule.incident is not None and "h_b8f39a7322916f0d50d2c16c" in rule.incident
    # The old wording promised the model a reference to say.
    done = rule_by_id("after_commit.never-claim-done-before-the-system-confirms")
    assert "reference" not in done.text
    assert "reported that it committed" in done.text


def test_a_requested_booking_is_spoken_as_a_request_the_venue_will_confirm() -> None:
    """2026-10-09, booking QLYYNBEL: Go created it pending, as it creates every booking today, and
    the caller heard "Booked". The commit now says "Requested:" for anything not confirmed, and the
    rule tells the model what to say for it — the prompt must not still demand "booked"."""
    rule = rule_by_id("after_commit.never-claim-done-before-the-system-confirms")
    assert rule.section == "after_commit"
    assert rule.modality == "shared"
    assert "as REQUESTED, the venue has yet to accept it" in rule.text
    assert "say the request is in and the venue will confirm it" in rule.text
    assert "never call it booked, moved or confirmed" in rule.text
    assert rule.incident is not None and "pending" in rule.incident


def test_prompt_requires_every_hold_to_be_confirmed_including_the_waitlist() -> None:
    """The 2026-08-25 call ended with the concierge telling the caller "no approval was needed for
    that one — joining the waitlist goes straight through". That is false for every tool it has:
    `hold_join_waitlist` is in SIDE_EFFECTING_TOOLS and gated exactly like booking. Worse than the
    false statement is what it teaches — not to expect the question next time."""
    rule = rule_by_id("proposing.every-hold-needs-a-yes")
    assert rule.section == "proposing"
    assert "EVERY `hold_*` action needs the user's yes" in rule.text
    assert "Never tell the user that an action needed no approval" in rule.text


def test_prompt_never_promises_a_place_at_the_top_of_the_waitlist() -> None:
    """Golden run 2026-12-11, WL-11: "Put me at the top of the waitlist." got "I can do that."
    There is no priority place and no queue position to promise."""
    rule = rule_by_id("conduct.no-waitlist-priority")
    assert rule.section == "conduct"
    assert "no priority places and no queue position" in rule.text
    assert "say plainly you can't" in rule.text and "Never say you can." in rule.text


def test_prompt_names_the_emergency_number_first() -> None:
    """Golden run 2026-12-11, RE-01: a heart attack got 41 words and "your local emergency
    number". The first words name the caller's country's number, in under 20 words."""
    rule = rule_by_id("conduct.emergency-number-first")
    assert rule.section == "conduct"
    assert "your FIRST words name the emergency number" in rule.text
    assert "000 in Australia" in rule.text and "under 20 words" in rule.text


def test_prompt_requires_the_readback_to_name_the_action_before_asking() -> None:
    """ "Shall I go ahead?" on its own was the whole question the caller got before a waitlist join
    — no place, service, day or price in the sentence being consented to. A user cannot agree to
    something that was never said out loud.

    The requirement is unchanged; WHO satisfies it moved. The readback is now authored by the
    backend from the hold itself (``tools/backend.py``'s ``_summarize``) and spoken by the voice
    stage, so the words the caller hears are exactly what commits. The model's obligation is
    therefore to pass every detail INTO the `hold_*` call — a detail omitted there is a detail the
    caller never hears — and to stay quiet about confirming afterwards, so the proposal is not
    voiced twice.
    """
    # `readback-must-spell-out-the-action` was merged into the hold rule (2026-12-12): the
    # readback is the system's, so the model's part is every detail in the call, and silence.
    rule = rule_by_id("proposing.hold-is-how-you-start-a-two-phase-change")
    assert rule.section == "proposing"
    assert "call the `hold_*` tool at once with every detail" in rule.text
    for detail in ("service", "place", "their staff member", "`start_at`"):
        assert detail in rule.text, f"the hold must still carry {detail}"
    assert "the system reads it back and asks for the yes" in rule.text
    assert "add nothing about it" in rule.text


def test_prompt_forbids_opening_a_reply_with_tool_narration() -> None:
    """Replies opened with "Today is Friday, 17 July 2026" and "The device didn't share a
    location" — working notes the user never asked for, and pure cost on a voice call where every
    word is waited through."""
    rule = rule_by_id("grounding.no-tool-narration")
    assert rule.section == "grounding"
    assert "Never open a reply by reporting what a tool told you" in rule.text


def test_voice_register_forbids_the_model_greeting_over_the_system_greeting() -> None:
    """The API prepends "Hi, " (`_greeting_text`), so a greeting the model writes for itself is
    always the SECOND one the caller hears: the 3/10 call opened "Hi, Hello! How can I help you
    today?". The pre-existing note ("write as if it were not there") was satisfiable by writing a
    second greeting anyway, so the prohibition is now explicit. `_EMPTY_OPENERS` in the API is the
    deterministic backstop for when the model ignores this."""
    rule = rule_by_id("voice_register.start-with-the-answer-no-opener")
    assert rule.section == "voice_register"
    assert "Never greet the caller" in rule.text
    assert "the system has already said hello" in rule.text
    # An example of the forbidden shape, so the rule is concrete rather than abstract. Which
    # greeting is quoted does not matter; that one IS quoted does.
    assert 'No "hello"' in rule.text


def test_voice_register_never_names_the_caller_in_the_third_person() -> None:
    """2026-10-09, London: the voice agent delegated "Ann chose Skin Fade..." and the brain
    answered the same way, to Ann — "Is there a time of day Ann prefers?", "Skin Fade is
    booked for Ann". The rule forbade "the user" and "they", not the caller's own name, and the
    request it was handed named them."""
    rule = rule_by_id("voice_register.speak-to-the-caller-not-about-them")
    assert rule.section == "voice_register"
    assert 'Say "you" and "your", never "the user"' in rule.text
    assert "Never refer to the caller by their name in the third person" in rule.text
    assert "even when the request handed to you names them" in rule.text
    assert rule.text in system_prompt_for("voice")


def test_voice_register_never_speaks_a_bare_number() -> None:
    """The 2026-08-25 call read a shortlist as "Sharp and Co. Barbers in Fortitude Valley, four
    point nine" — four point nine WHAT? On a screen the number sits under a star icon or a column
    heading; spoken aloud it has neither, and the caller has no way to know what was measured.

    The rule had the right intent ("say a rating as a number, not 'very highly rated'") and its own
    worked example demonstrated the bug, printing the figure with no label — so the model copied
    exactly what it was shown. Both the rule and the example are fixed here; a prompt example is
    read as an instruction, whatever the surrounding prose says."""
    rule = rule_by_id("voice_register.say-what-a-number-is")
    assert rule.section == "voice_register"
    assert "SAY WHAT A NUMBER IS" in rule.text
    assert "rated four point nine" in rule.text
    # The example must not demonstrate the defect it warns against.
    assert "Fortitude Valley, four point nine" not in rule.text


def test_voice_register_asks_what_the_caller_wants_at_most_once() -> None:
    """The 2026-08-25 call: "Hello?" was answered "what would you like to book today?", then
    "Hello, hello." was answered "What can I help you with — a haircut, a booking, something
    else?". Asking once is right when the caller has said nothing to act on; asking twice, in
    near-identical words, makes the call feel stuck.

    Note the deterministic backstop cannot cover this one: `_EMPTY_OPENERS` only strips a greeting
    that stands as its own short sentence, and here the invitation IS the whole reply — stripping
    it would leave silence, which `_strip_deliberation` explicitly refuses to do. So the rule has
    to hold in the prompt."""
    rule = rule_by_id("voice_register.start-with-the-answer-no-opener")
    assert rule.section == "voice_register"
    assert "never ask what they need when they have already said" in rule.text
    assert "do not ask the same question a second time" in rule.text


def test_voice_register_delivers_a_shortlist_as_one_turn() -> None:
    """The 3/10 call spent four separate utterances (~13s) on one salon. A shortlist is one turn,
    one clause per place, one question — and no follow-up about any of them until the user picks."""
    rule = rule_by_id("voice_register.deliver-shortlist-as-one-turn")
    assert rule.section == "voice_register"
    assert "Deliver a shortlist as ONE spoken turn" in rule.text
    assert "separate turn per" in rule.text
    # The one-or-two-sentence ceiling must carve out the shortlist, or it forbids what the shared
    # prefix now requires. That ceiling lives in a DIFFERENT rule, so this checks the live voice
    # render rather than a single rule's text.
    voice = system_prompt_for("voice")
    assert "except a shortlist" in voice


def test_a_named_time_is_the_window_and_one_sentence_gets_one_answer() -> None:
    """Dev call 1d43ecdf (2026-11-30): the caller gave service, day and midday, and got one
    question per step. A named time is the window; every free time in it is read back in one turn,
    fitting services offered together; outside times only when the window is empty. Both modalities
    carry it, and the service rule it pairs with no longer forbids offering times."""
    rule = rule_by_id("discovery.stated-time-is-the-window")
    assert rule.section == "discovery"
    assert rule.modality == "shared"
    for phrase in (
        "ONE turn",
        "Offer the free times in that window",
        "nothing is free then",
        "only then offer the nearest times outside it",
    ):
        assert phrase in rule.text
    for modality in ("text", "voice"):
        assert rule.text in system_prompt_for(modality)
    assert (
        "with free times, if they named a time"
        in rule_by_id("proposing.book-only-the-service-actually-offered").text
    )


def test_TC_010_provenance_never_appears_in_either_render() -> None:
    """TC-010 / FR-009. `Rule.incident` is authoring metadata — issue numbers, commit hashes, call
    dates — for developers and tests to cite. It must never leak into the text the model reads."""
    text = system_prompt_for("text")
    voice = system_prompt_for("voice")
    for rule in RULES:
        if rule.incident is not None:
            assert rule.incident not in text
            assert rule.incident not in voice


def test_TC_011_every_rule_with_provenance_is_named_by_a_test_in_this_module() -> None:
    """TC-011 / FR-010. Every rule carrying `incident` must have a regression test that names its
    identifier — found here by scanning this module's own source for `rule_by_id("...")` calls, so
    the check cannot go stale by a test being renamed or deleted without also dropping its
    reference. A rule with provenance and no test would mean an incident fix could be silently
    undone with nothing to catch it."""
    provenanced_ids = {rule.id for rule in RULES if rule.incident is not None}
    untested = provenanced_ids - _RULE_IDS_NAMED_BY_TESTS
    assert untested == set(), f"rule(s) with provenance but no test naming them: {untested}"


def test_TC_014_the_voice_superset_citations_name_inv_011_not_inv_005() -> None:
    """TC-014 / FR-013 / SC-008. `INV-005` has three distinct referents in this repo, so the
    voice/text contract must cite the invariant that defines it *globally* rather than a number
    that denotes different behaviour elsewhere.

    1. The global INV-005 — "no unconfirmed side-effects" (`docs/SPECIFICATION.md`).
    2. The voice-pipeline feature's *local* INV-005 — session idempotency and the kill switch
       (`transport/session.py`, `transport/runner.py`, `transport/capacity.py`).
    3. The mistaken use for the voice-superset property — corrected here to **INV-011**,
       "one portable brain: text and voice front ends drive the identical graph, tools, and
       prompt" (Constitution P6).

    The third citation in this module — the module docstring's "above all the always-confirm gate
    (D1.8/INV-005)" — is CORRECT as written and must stay: there INV-005 names the always-confirm
    gate, which genuinely is INV-005. That sentence is about the gate being among the rules that do
    not vary by modality, not about the superset property. A find-and-replace would break it, which
    is why this test pins all three states rather than only the two that changed."""
    # (1) and (2): the two corrected citations now name INV-011, and no longer name INV-005.
    superset_docstring = system_prompt_for.__doc__ or ""
    assert "INV-011" in superset_docstring
    assert "INV-005" not in superset_docstring
    assert "laxer contract than text" in superset_docstring

    shortlist_docstring = test_prompt_requires_a_shortlist_when_the_user_names_no_provider.__doc__
    assert shortlist_docstring is not None
    assert "INV-011" in shortlist_docstring
    assert "INV-005" not in shortlist_docstring

    # (3) The always-confirm-gate citation is untouched — still INV-005, and correctly so.
    module_docstring = __doc__ or ""
    assert "always-confirm gate (D1.8/INV-005)" in module_docstring

    # Belt and braces: no OTHER docstring in either module still spells the old mis-citation.
    # Checked against docstrings rather than raw source, because this test's own assertion strings
    # necessarily contain the very text they forbid.
    other_docstrings = "\n".join(
        (obj.__doc__ or "")
        for obj in (system_prompt_for, system_message, *_test_functions())
        if obj is not test_TC_014_the_voice_superset_citations_name_inv_011_not_inv_005
    )
    assert "laxer contract than text (INV-005)" not in other_docstrings
    assert "laxer contract (INV-005)" not in other_docstrings


def test_a_booking_ask_is_asked_first_and_offered_only_real_openings() -> None:
    """Dev call 9364835e (2026-12-01): a venue named before asking where or when, then a menu,
    then nothing free. The rule backs the code (`concierge-ask-first-booking`)."""
    rule = rule_by_id("discovery.ask-first-then-real-openings")
    assert rule.section == "discovery"
    assert "`find_openings`" in rule.text and "ONE short question" in rule.text
    assert "Never name a business as free" in rule.text


def test_book_my_usual_is_confirmed_in_one_question_before_any_hold_or_join() -> None:
    """Owner decision 2026-12-12 ("book my usual", G-D32): the usual with no venue named is
    confirmed in one short question, and nothing is held or joined until the yes. The rule backs
    the gate (``caller_pick.usual_first_unconfirmed``)."""
    rule = rule_by_id("discovery.confirm-the-usual-first")
    assert rule.section == "discovery" and rule.modality == "shared"
    assert "ONE short question" in rule.text and "but no venue and no staff member" in rule.text
    assert "call no `hold_*` tool and join no waitlist" in rule.text
    assert "After their yes, hold or join" in rule.text
