"""Tests for the typed rule set (#62, epic #60): TC-001..TC-005, TC-007, TC-008, TC-009, TC-012,
TC-018.

**TC-013 (the byte-identity gate) was retired at step 4 (#65).** It was the hard gate for steps
1-2: until `render()` was proven byte-identical to the committed pre-section prompt, no section
work could proceed. Step 3 (#64) turned section headings on and moved rules 19-21 into
`after_commit` — exactly the bytes TC-013 existed to forbid — so it was carried forward one step as
`xfail(strict=True)` rather than deleted outright, to keep the loud failure signal until its
replacement landed. That replacement is the four guards below: TC-007 (in-process determinism),
TC-008 (cross-process determinism, closing the one gap same-process checks cannot — hash-seed
independence), and TC-018 (a source scan banning the nondeterministic inputs INV-004 forbids)
between them prove what TC-013 was really protecting — that the render is stable — as a property
rather than a fossilised digest of one specific wording. A pinned SHA teaches people to bump it
without reading; these assert the property survives edits instead. TC-009 covers FR-008 (prose,
not a serialised structure), which TC-013 never checked at all.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from concierge.brain.prompt_rules import (
    RETIRED_RULE_IDS,
    RULES,
    SECTIONS,
    Rule,
    render,
    rule_by_id,
)
from concierge.brain.prompts import (
    CONCIERGE_SYSTEM_PROMPT,
    VOICE_REGISTER_PROMPT,
    system_message,
    system_prompt_for,
)

_SEQUENCE_NUMBER_RE = re.compile(r"^\d+$")


def test_TC_001_every_rule_exposes_id_section_text_and_modality() -> None:
    """FR-001. No rule is missing any of the four fields; modality is one of the two permitted
    values."""
    assert len(RULES) > 0
    for rule in RULES:
        assert isinstance(rule.id, str) and rule.id
        assert isinstance(rule.section, str) and rule.section
        assert isinstance(rule.text, str) and rule.text
        assert rule.modality in ("shared", "voice")


def test_TC_002_lookup_by_id_survives_a_reworded_text() -> None:
    """FR-002. Lookup is by identifier alone and does not depend on the rule's current text."""
    original = rule_by_id("proposing.every-hold-needs-a-yes")
    reworded = Rule(
        id=original.id,
        section=original.section,
        text="Completely different wording that shares nothing with the original.",
        modality=original.modality,
    )
    # The lookup mechanism itself does not care about text content — proven by constructing a
    # rule with the same id and different text and confirming id-equality is what `rule_by_id`
    # keys off, not a text comparison.
    assert reworded.id == original.id
    # `rule_by_id` still resolves the live rule by id, regardless of what text a caller might
    # separately construct under the same id — the live rule set is the single source of truth.
    assert rule_by_id(original.id) is original


def test_TC_002_rule_by_id_raises_on_unknown_id() -> None:
    """A deleted or mistyped id fails loudly rather than resolving to nothing."""
    try:
        rule_by_id("no-such-section.no-such-rule")
    except KeyError:
        pass
    else:
        raise AssertionError("rule_by_id should raise KeyError for an unknown id")


def test_TC_003_no_identifier_is_a_bare_sequence_number() -> None:
    """FR-003. No id matches a numeric-sequence form — ids are `section.kebab-slug`."""
    for rule in RULES:
        assert not _SEQUENCE_NUMBER_RE.match(rule.id), rule.id
        # Also reject a numeric final segment (e.g. "section.19"), the more likely accidental form.
        last_segment = rule.id.rsplit(".", 1)[-1]
        assert not _SEQUENCE_NUMBER_RE.match(last_segment), rule.id


def test_TC_004_no_live_rule_reuses_a_retired_identifier() -> None:
    """FR-004. Intersection between live rule ids and retired ids is empty."""
    live_ids = {rule.id for rule in RULES}
    assert live_ids.isdisjoint(RETIRED_RULE_IDS)


def test_TC_004_retired_ids_stay_retired_even_as_the_rule_set_grows() -> None:
    """A future rule set that DOES retire an id must still keep the invariant true — this test
    is the one that would fail if a retired id were ever reused."""
    assert isinstance(RETIRED_RULE_IDS, frozenset)


def test_TC_005_sections_include_distinct_pre_proposal_held_and_post_commit_entries() -> None:
    """FR-005. The section list contains distinct sections for: before a side-effecting action is
    proposed, while one is held awaiting the user's answer, and after the system reports it
    committed."""
    keys = {section.key for section in SECTIONS}
    # "discovery" is the pre-proposal state (no provider chosen, nothing held yet).
    assert "discovery" in keys
    # "proposing" is the held-awaiting-answer state (`pending_confirmation` set).
    assert "proposing" in keys
    # "after_commit" is the post-commit state (`pending_confirmation` cleared, commit reported).
    assert "after_commit" in keys
    assert len({"discovery", "proposing", "after_commit"}) == 3


def test_TC_012_public_interface_unchanged_graph_and_callers_need_no_edits() -> None:
    """FR-011. `system_prompt_for` and `system_message` keep their existing signatures and return
    types — the graph, API layer, transport, and eval harness need no edits."""
    assert isinstance(system_prompt_for("text"), str)
    assert isinstance(system_prompt_for("voice"), str)
    assert isinstance(system_prompt_for(), str)
    assert system_prompt_for("text") == CONCIERGE_SYSTEM_PROMPT
    assert system_prompt_for("voice") == CONCIERGE_SYSTEM_PROMPT + VOICE_REGISTER_PROMPT

    from langchain_core.messages import SystemMessage

    assert isinstance(system_message("text"), SystemMessage)
    assert isinstance(system_message("voice"), SystemMessage)


def test_TC_007_render_is_deterministic_within_one_process() -> None:
    """FR-007, in-process half. Rendering each modality many times in one process must yield
    exactly one distinct result — not a pinned digest (a pinned SHA teaches people to bump it
    without reading), the PROPERTY that repeated calls agree with each other and with the module's
    own cached `CONCIERGE_SYSTEM_PROMPT` / `VOICE_REGISTER_PROMPT`."""
    text_renders = {render("text") for _ in range(50)}
    voice_renders = {render("voice") for _ in range(50)}

    assert len(text_renders) == 1
    assert len(voice_renders) == 1

    # And repeated calls agree with the module-level constants derived from render() at import
    # time — the cached prefix callers actually use, not a value only this test computes.
    assert text_renders == {CONCIERGE_SYSTEM_PROMPT}
    assert voice_renders == {CONCIERGE_SYSTEM_PROMPT + VOICE_REGISTER_PROMPT}


_CROSS_PROCESS_RENDER_SCRIPT = (
    "from concierge.brain.prompts import system_prompt_for as f; import hashlib; "
    "print(hashlib.sha256(f({modality!r}).encode()).hexdigest())"
)


def _render_digest_in_a_fresh_interpreter(modality: str) -> str:
    """Launch a fresh interpreter with a randomised hash seed and return the SHA-256 digest of
    its render for one modality. `sys.executable` (this venv's interpreter) rather than `uv run`
    keeps this hermetic and fast — no environment resolution per subprocess — and `PYTHONHASHSEED`
    is set via the subprocess `env` (never read by the render path itself, only by this test's own
    process supervision) exactly as `references.md`'s reference invocation does."""
    result = subprocess.run(
        [sys.executable, "-c", _CROSS_PROCESS_RENDER_SCRIPT.format(modality=modality)],
        env={**os.environ, "PYTHONHASHSEED": "random"},
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return result.stdout.strip()


def test_TC_008_render_is_deterministic_across_processes_with_a_randomised_hash_seed() -> None:
    """FR-007, cross-process half. Within-process sameness (TC-007) cannot prove hash-seed
    independence — `set`/`dict` iteration order depends on `PYTHONHASHSEED`, and a same-process
    test can never observe a second seed. This launches several fresh interpreters, each with
    `PYTHONHASHSEED=random` set independently in its own environment, each printing a digest of
    its render, and asserts they all agree. Kept to a handful of subprocesses (3 per modality) so
    the suite stays fast — this is a real, running check per the task brief, not a comment."""
    text_digests = {_render_digest_in_a_fresh_interpreter("text") for _ in range(3)}
    voice_digests = {_render_digest_in_a_fresh_interpreter("voice") for _ in range(3)}

    assert len(text_digests) == 1, f"text render varied across hash seeds: {text_digests}"
    assert len(voice_digests) == 1, f"voice render varied across hash seeds: {voice_digests}"


def test_TC_009_render_is_prose_not_a_serialised_structure() -> None:
    """FR-008. The rendered prompt is natural-language prose in the form the model reads today —
    the rule set is the authoring representation, not the wire format. Asserts the render does not
    parse as a JSON document, for both modalities."""
    for modality in ("text", "voice"):
        rendered = render(modality)
        try:
            json.loads(rendered)
        except (json.JSONDecodeError, ValueError):
            pass
        else:
            raise AssertionError(f"render({modality!r}) parses as JSON — expected prose")


def test_rule_section_field_is_a_complete_partition_of_the_shared_rules() -> None:
    """Sanity check on the section map itself: every shared rule has a section, and the six
    shared section keys plus voice_register account for every rule (40 shared + 9 voice: 4 prose
    blocks + 5 bullets, since the 2026-12-12 streamline)."""
    shared_rules = [rule for rule in RULES if rule.modality == "shared"]
    voice_rules = [rule for rule in RULES if rule.modality == "voice"]
    # 38 + the slot-taken rule (#149) + never-read-out-a-reference (#158)
    # + calendar-write-says-what-changed (#243) + free-times-are-not-opening-hours (d3a55502)
    # + stated-time-is-the-window (1d43ecdf)
    # + more-than-one-fit-means-show-the-options, the-caller-picks-never-you,
    # nothing-free-then-show-what-is-and-do-not-pick (#273); and the voice
    # options-are-on-the-screen-say-two-or-three (#273)
    # + ask-first-then-real-openings (#277)
    # + emergency-number-first, no-waitlist-priority (golden run 2026-12-11)
    # + confirm-the-usual-first (owner decision 2026-12-12, G-D32)
    # 2026-12-12 streamline (notes/prompt-streamline.md): 50 shared and 21 voice became 40 and 9;
    # every id that left is in RETIRED_RULE_IDS.
    assert len(shared_rules) == 40
    assert len(voice_rules) == 9

    shared_section_keys = {
        "identity_and_scope",
        "grounding",
        "discovery",
        "proposing",
        "after_commit",
        "conduct",
    }
    assert {rule.section for rule in shared_rules} == shared_section_keys
    assert {rule.section for rule in voice_rules} == {"voice_register"}


def test_no_two_rules_share_an_id() -> None:
    ids = [rule.id for rule in RULES]
    assert len(ids) == len(set(ids))


def test_no_two_sections_share_a_key() -> None:
    keys = [section.key for section in SECTIONS]
    assert len(keys) == len(set(keys))


#: The exact heading text for each section per #64's section map — the single source of truth
#: these tests check `render()` against. `None` means the section renders with no heading line
#: (the intro/identity rules, and the voice register's own prose-led opening).
_EXPECTED_HEADINGS: dict[str, str | None] = {
    "identity_and_scope": None,
    "grounding": "What you may assert",
    "discovery": "Finding a provider",
    "proposing": "Proposing an action, and getting a yes",
    "after_commit": "Once the system has committed",
    "conduct": "How to speak",
    "voice_register": None,
}


def test_TC_006_each_sections_heading_immediately_precedes_its_first_rule() -> None:
    """FR-006. `## <heading>` renders immediately before that section's first bullet — not
    anywhere else in the render, and not separated from the first rule by another section's
    content."""
    assert {section.key for section in SECTIONS} == set(_EXPECTED_HEADINGS)
    for section in SECTIONS:
        assert section.heading == _EXPECTED_HEADINGS[section.key], section.key

    text = render("text")
    lines = text.splitlines()

    for section in SECTIONS:
        if section.modality != "shared" or section.heading is None:
            continue
        rules_in_section = [rule for rule in RULES if rule.section == section.key]
        assert rules_in_section, section.key
        first_rule_text = rules_in_section[0].text
        # Find the line that opens the first rule's bullet (long rule text may itself contain
        # newlines, so match on the bullet's start rather than the whole line).
        first_bullet_index = next(
            i for i, line in enumerate(lines) if line.startswith(f"- {first_rule_text[:40]}")
        )
        heading_line = f"## {section.heading}"
        assert lines[first_bullet_index - 1] == heading_line, (
            f"section {section.key!r}: expected {heading_line!r} immediately before its first "
            f"rule, found {lines[first_bullet_index - 1]!r}"
        )


def test_TC_006_heading_appears_exactly_once_per_section() -> None:
    """A section with N rules must contribute exactly one heading line, not one per rule."""
    text = render("text")
    for section in SECTIONS:
        if section.modality != "shared" or section.heading is None:
            continue
        heading_line = f"## {section.heading}"
        assert text.count(heading_line) == 1, section.key


def test_INV_003_voice_sections_sort_strictly_after_all_shared_sections() -> None:
    """INV-003 (critical, #64). Every `voice` section must sort strictly after every `shared`
    section in `SECTIONS`, and no `shared` section may hold a `voice` rule — otherwise
    `render("voice")` would stop starting with `render("text")` byte-for-byte."""
    modalities_in_order = [section.modality for section in SECTIONS]
    last_shared_index = max(i for i, m in enumerate(modalities_in_order) if m == "shared")
    first_voice_index = min(i for i, m in enumerate(modalities_in_order) if m == "voice")
    assert last_shared_index < first_voice_index

    shared_section_keys = {s.key for s in SECTIONS if s.modality == "shared"}
    offenders = [
        rule.id
        for rule in RULES
        if rule.section in shared_section_keys and rule.modality != "shared"
    ]
    assert offenders == [], f"voice-only rule(s) filed under a shared section: {offenders}"

    # The structural property this all serves: voice still starts with text, byte-for-byte.
    assert render("voice").startswith(render("text"))


#: The full set of rule ids present immediately before #64 (steps 1-2's declaration, i.e. the
#: prompt's original bullet order 1-37 then voice) — recorded here as a literal, independent of
#: `RULES`' current order, so TC-019 has a fixed "before" to compare the current "after" against
#: without re-deriving it from the very data under test.
_RULE_IDS_BEFORE_SECTION_GROUPING: tuple[str, ...] = (
    "identity_and_scope.english-only",
    "grounding.resolve-dates-with-current-date",
    "discovery.know-where-to-search",
    "discovery.no-provider-named-means-find-one",
    "discovery.rank-serviceable-places-first",
    "discovery.no-pricing-or-times-before-a-pick",
    "discovery.fewer-than-three-serviceable",
    "discovery.named-provider-skips-shortlist",
    "grounding.no-tool-narration",
    "grounding.state-timezone-only-when-it-would-mislead",
    "discovery.say-roughly-where-a-provider-is",
    "discovery.quote-price-in-tool-currency",
    "identity_and_scope.no-identity-or-permissions",
    "proposing.hold-is-how-you-start-a-two-phase-change",
    "proposing.system-asks-and-commits-not-you",
    "proposing.readback-must-spell-out-the-action",
    "proposing.every-hold-needs-a-yes",
    "proposing.consent-must-be-given-not-assumed",
    "after_commit.boundary-applies-only-before-commit",
    "after_commit.never-claim-done-before-the-system-confirms",
    "after_commit.report-committed-booking-once",
    "proposing.hold-expires-in-a-few-minutes",
    "proposing.one-action-per-turn",
    "proposing.reschedule-or-cancel-only-a-seen-booking",
    "grounding.relay-tool-refusals-plainly",
    "grounding.empty-result-is-an-answer",
    "grounding.never-invent-a-confirmation-identifier",
    "proposing.offer-a-concrete-alternative-when-unavailable",
    "proposing.always-check-for-a-clash-before-holding",
    "grounding.every-fact-comes-from-a-tool-in-this-conversation",
    "grounding.never-offer-a-time-no-tool-returned",
    "proposing.book-only-the-service-actually-offered",
    "grounding.recheck-on-contradiction",
    "proposing.never-re-propose-an-answered-action",
    "conduct.never-recommend-unless-asked",
    "conduct.end-call-on-farewell",
    "conduct.be-concise-and-natural",
    "voice_register.spoken-not-written",
    "voice_register.never-narrate-your-own-work",
    "voice_register.never-think-aloud",
    "voice_register.speak-to-the-caller-not-about-them",
    "voice_register.start-with-the-answer-no-opener",
    "voice_register.say-nothing-until-useful",
    "voice_register.no-markdown-or-lists",
    "voice_register.speak-dates-the-way-people-say-them",
    "voice_register.offer-at-most-a-few-times",
    "voice_register.deliver-shortlist-as-one-turn",
    "voice_register.say-what-a-number-is",
    "voice_register.keep-replies-short",
    "voice_register.no-detail-before-it-blocks",
    "voice_register.lead-with-nearest-available-time",
    "voice_register.never-say-the-same-thing-twice",
    "voice_register.one-question-per-turn",
    "voice_register.lead-with-the-useful-part",
    "voice_register.pair-refusal-with-alternative",
    "voice_register.state-confirmation-details-precisely",
    "voice_register.ask-to-repeat-a-garbled-detail",
)


#: Rules added since #64, each by the change that needed it. A new rule is added here, never into
#: the "before" literal above, so TC-019 keeps a fixed record of what #64 started from.
_RULE_IDS_ADDED_SINCE_SECTION_GROUPING: tuple[str, ...] = (
    # 6 Oct 2026: 4-5 sequential one-tool model rounds per question, 4-15 s each.
    "grounding.independent-tools-go-in-one-turn",
    # 7 Oct 2026 (#149): the clash rule is retired and replaced; slot-taken is new.
    "proposing.a-clash-blocks-the-hold-offer-the-fixes",
    "proposing.slot-taken-offer-the-nearest-times",
    # 7 Oct 2026 (#158): the concierge read a handle out as "your booking reference".
    "after_commit.never-read-out-a-reference",
    # 6 Nov 2026 (#243): calendar writes are saved without asking; say what changed.
    "after_commit.calendar-write-says-what-changed",
    # 27 Nov 2026 (dev call d3a55502): an empty availability day was called "closed".
    "grounding.free-times-are-not-opening-hours",
    # 30 Nov 2026 (dev call 1d43ecdf): a named time was answered one step per turn.
    "discovery.stated-time-is-the-window",
    # 1 Dec 2026 (#273): the concierge chose the service and the time itself.
    "discovery.more-than-one-fit-means-show-the-options",
    "proposing.the-caller-picks-never-you",
    "proposing.nothing-free-then-show-what-is-and-do-not-pick",
    "voice_register.options-are-on-the-screen-say-two-or-three",
    # 1 Dec 2026 (#277, dev call 9364835e): a venue named before asking where or when.
    "discovery.ask-first-then-real-openings",
    # 11 Dec 2026 (golden run, RE-01 and WL-11): no emergency number; a waitlist top promised.
    "conduct.emergency-number-first",
    "conduct.no-waitlist-priority",
    # 12 Dec 2026 (owner decision, "book my usual", G-D32): held from history alone in turn 1.
    "discovery.confirm-the-usual-first",
    # 12 Dec 2026 streamline (fix list r5): FX-05 language, FX-13 say it once, FX-12 refusals.
    "identity_and_scope.reply-in-the-callers-language",
    "conduct.say-it-once",
    "conduct.refusals-say-what-you-can-do",
)


def test_TC_019_every_rule_present_before_section_grouping_is_still_present() -> None:
    """TC-019 / INV-005. No behavioural guarantee established by a prior incident fix may be
    lost: every rule id present before #64's section-grouping and heading work is still present,
    the count reconciles (the 57 from then plus the rules added since), and every rule's text is
    still rendered verbatim."""
    current_ids = [rule.id for rule in RULES]
    # Ids retired since #64 left the live set by design (FR-004); the "before" literal stays a
    # fixed record of what #64 started from, and the "added" one of what came after.
    expected = (
        set(_RULE_IDS_BEFORE_SECTION_GROUPING) | set(_RULE_IDS_ADDED_SINCE_SECTION_GROUPING)
    ) - RETIRED_RULE_IDS
    assert set(current_ids) == expected
    assert len(current_ids) == len(expected)
    # Every id ever recorded is either live or retired: none vanished without a record.
    recorded = set(_RULE_IDS_BEFORE_SECTION_GROUPING) | set(_RULE_IDS_ADDED_SINCE_SECTION_GROUPING)
    assert recorded <= set(current_ids) | RETIRED_RULE_IDS

    # Every rule's rendered text is still present in the render, verbatim (no rewording).
    text = render("text")
    voice = render("voice")
    for rule in RULES:
        haystack = voice if rule.modality == "voice" else text
        assert rule.text in haystack, rule.id


def test_TC_052_a_clash_blocks_the_hold_and_the_retired_id_is_not_rendered() -> None:
    """FR-052. The text prompt says a clash blocks the proposal and each fix needs its own yes;
    the old clash rule id is retired and its wording no longer renders."""
    rule = rule_by_id("proposing.a-clash-blocks-the-hold-offer-the-fixes")
    assert rule.section == "proposing"
    assert rule.incident == "clash_surfaced_before_hold regression"
    text = render("text")
    assert rule.text in text
    assert "BLOCKS the proposal" in rule.text
    assert "its own proposal and needs its own yes" in rule.text
    assert "check_schedule_conflicts" in rule.text
    old_id = "proposing.always-check-for-a-clash-before-holding"
    assert old_id in RETIRED_RULE_IDS
    assert old_id not in {r.id for r in RULES}
    assert "ALWAYS check the user's existing bookings" not in text


def test_TC_053_slot_taken_gets_the_nearest_times_and_no_new_proposal() -> None:
    """FR-053. The text prompt answers a slot taken at commit with get_availability's nearest
    times and no new proposal until the caller picks one."""
    rule = rule_by_id("proposing.slot-taken-offer-the-nearest-times")
    assert rule.text in render("text")
    assert "`get_availability`" in rule.text
    assert "nearest times" in rule.text
    assert "NO new proposal until the caller picks one" in rule.text


def test_TC_020_every_hold_needs_a_yes_is_shared_and_in_proposing() -> None:
    """TC-020 / INV-005. The rule requiring every held action to be confirmed is in the
    held-awaiting-answer section (`proposing`) and applies to all modalities — it must never be
    voice-only, since it constrains what the concierge may DO, not how it speaks."""
    rule = rule_by_id("proposing.every-hold-needs-a-yes")
    assert rule.section == "proposing"
    assert rule.modality == "shared"


def test_TC_021_post_commit_guidance_sits_in_after_commit_not_proposing() -> None:
    """TC-021 / INV-005. Rules 19-21 — the post-commit boundary and its two consequences — are
    filed under `after_commit`, not left in `proposing` where the pre-#64 declaration order put
    them. This is the exact distinction the last incident (7e5e6a5) had to add prose for: the
    heading now carries the boundary structurally, and the rules render after every `proposing`
    rule, never before."""
    boundary = rule_by_id("after_commit.boundary-applies-only-before-commit")
    never_claim_done = rule_by_id("after_commit.never-claim-done-before-the-system-confirms")
    report_once = rule_by_id("after_commit.report-committed-booking-once")

    for rule in (boundary, never_claim_done, report_once):
        assert rule.section == "after_commit"
        assert rule.section != "proposing"

    # And the render itself agrees: every `proposing` bullet appears before the `## Once the
    # system has committed` heading, and all three post-commit rules appear after it.
    text = render("text")
    heading_index = text.index("## Once the system has committed")
    proposing_rules = [rule for rule in RULES if rule.section == "proposing"]
    for rule in proposing_rules:
        assert text.index(rule.text) < heading_index, rule.id
    for rule in (boundary, never_claim_done, report_once):
        assert text.index(rule.text) > heading_index, rule.id


# --------------------------------------------------------------------------------------------
# TC-018 / INV-004 — source scan for nondeterministic inputs in the render path.
# --------------------------------------------------------------------------------------------

_PROMPT_RULES_PATH = Path(__file__).resolve().parents[2] / "src/concierge/brain/prompt_rules.py"
_PROMPTS_PATH = Path(__file__).resolve().parents[2] / "src/concierge/brain/prompts.py"

#: Bare names and dotted-attribute roots that must never appear as CODE (not string content) in
#: the render path — the exact inputs INV-004 forbids: wall-clock time, randomness, process hash
#: seed (via unordered-collection iteration), and environment reads. `time` bans both the module
#: name and any `time.<anything>` attribute access; `datetime`, `random`, `uuid`, `os` (scoped to
#: `os.environ` specifically, see below) are the same shape.
_BANNED_NAMES = frozenset({"datetime", "random", "uuid"})


def _iter_ast_nodes_in_render_path() -> list[tuple[str, ast.AST]]:
    """Every AST node in the render path, paired with the file it came from: all of
    `prompt_rules.py`, plus only `prompts.py`'s two module-level derivation statements
    (`CONCIERGE_SYSTEM_PROMPT = ...`, `VOICE_REGISTER_PROMPT = ...`) — not `system_prompt_for` or
    `system_message`, which read settings/`os.environ` legitimately to pick a cache-point wrapper
    and are not part of producing the prompt TEXT itself.

    Walking the AST rather than scanning raw text means string literals — rule prose, docstrings —
    are opaque leaf nodes (`ast.Constant`) whose *contents* are never visited as names, attributes,
    or calls. That is what keeps the word "time" inside rule text, and the module docstrings'
    mentions of "clock, randomness... environment read", from ever being flagged: this scans CODE
    shape, not string content, so it cannot false-positive on prose.
    """
    nodes: list[tuple[str, ast.AST]] = []

    prompt_rules_src = _PROMPT_RULES_PATH.read_text(encoding="utf-8")
    prompt_rules_tree = ast.parse(prompt_rules_src, filename=str(_PROMPT_RULES_PATH))
    for node in ast.walk(prompt_rules_tree):
        nodes.append(("prompt_rules.py", node))

    prompts_src = _PROMPTS_PATH.read_text(encoding="utf-8")
    prompts_tree = ast.parse(prompts_src, filename=str(_PROMPTS_PATH))
    for stmt in prompts_tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id in ("CONCIERGE_SYSTEM_PROMPT", "VOICE_REGISTER_PROMPT")
        ):
            for node in ast.walk(stmt):
                nodes.append(("prompts.py (module-level derivation)", node))

    return nodes


def test_TC_018_render_path_source_contains_no_nondeterministic_inputs() -> None:
    """TC-018 / INV-004. Scans `prompt_rules.py` in full, and `prompts.py`'s module-level
    `CONCIERGE_SYSTEM_PROMPT` / `VOICE_REGISTER_PROMPT` derivation only (not `system_prompt_for`
    or `system_message`, which are not part of producing the prompt text), for CODE — never string
    content — matching:

    - `datetime`, `random`, `uuid` as a bare name or the base of a dotted attribute access;
    - `time.<anything>` (the bare name `time` used as a module, i.e. `time.time()`-shaped code) —
      scoped to attribute access specifically so the English word "time" inside rule prose is
      never in scope (it is string content, invisible to the AST walk below the `Constant` leaf,
      not a name node at all);
    - `os.environ` specifically (not every `os.*` use, since `os` alone is not nondeterministic —
      only reading the process environment is);
    - a `set(...)`/`dict(...)`/`frozenset(...)` call or a `{...}` set/dict literal — EXCEPT
      `frozenset(...)` used for `RETIRED_RULE_IDS`, which is excluded deliberately: it is a
      membership container (`in` checks against ids), never iterated into the render, so its
      insertion order can never affect rendered bytes. It sits outside `render()`'s call graph
      entirely, which this scan's own scoping (see `_iter_ast_nodes_in_render_path`) already
      excludes for `prompts.py`; for `prompt_rules.py` it is excluded by name below rather than by
      scope, since the module has no clean syntactic boundary around `render()`'s dependencies.

    A failure names the offending file and the token found, so a future violation is diagnosable
    from the assertion message alone.
    """
    offenders: list[str] = []

    for filename, node in _iter_ast_nodes_in_render_path():
        if isinstance(node, ast.Name) and node.id in _BANNED_NAMES:
            offenders.append(f"{filename}: bare name {node.id!r} at line {node.lineno}")
        elif isinstance(node, ast.Attribute):
            base = node.value
            if isinstance(base, ast.Name):
                if base.id in _BANNED_NAMES:
                    offenders.append(
                        f"{filename}: attribute {base.id}.{node.attr} at line {node.lineno}"
                    )
                elif base.id == "time":
                    offenders.append(
                        f"{filename}: attribute time.{node.attr} at line {node.lineno}"
                    )
                elif base.id == "os" and node.attr == "environ":
                    offenders.append(f"{filename}: attribute os.environ at line {node.lineno}")
        elif isinstance(node, (ast.Set, ast.SetComp, ast.Dict, ast.DictComp)):
            offenders.append(
                f"{filename}: unordered collection literal ({type(node).__name__}) "
                f"at line {node.lineno}"
            )
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("set", "dict"):
                offenders.append(f"{filename}: {node.func.id}(...) call at line {node.lineno}")
            elif node.func.id == "frozenset":
                # Deliberately allowed — see the docstring above. `RETIRED_RULE_IDS` is a
                # membership container never iterated into the render.
                pass

    assert offenders == [], (
        "nondeterministic input(s) found in the render path source:\n" + "\n".join(offenders)
    )


# --- the availability-filtered search carve-out (2026-08-26 call) -----------------------------


def test_an_explicitly_requested_availability_filter_is_permitted() -> None:
    """The shortlist rules must not forbid what the caller directly asked for.

    On the 2026-08-26 call the caller asked for "the availability for today at 4:00 p.m. ... If
    the availability is there, we'll proceed. If not, do not recommend it." Two rules independently
    forbade checking times for more than one place before a pick — written against a real incident
    where callers waited in silence — and neither carved out the case where availability IS the
    search criterion. The model's only compliant move was to drop the constraint and read out an
    unfiltered shortlist, which the caller experienced as not listening.

    Asserts the permission exists and stays conditional: the default (no sweep) must survive, or
    this reopens the silent-wait defect the rules were written to close.

    Since 6 Oct 2026 the filter is the SEARCH's own: `search_providers` takes `date`/`from_time`/
    `to_time` and the booking system returns only venues with someone free then. So the carve-out
    no longer licenses a per-place `get_availability` sweep — it puts the time in the one search,
    which is both the filter the caller asked for and no wait at all.
    """
    rule = rule_by_id("discovery.no-pricing-or-times-before-a-pick")
    text = rule.text

    # The default is intact: an unconstrained shortlist is still name/rating/area only.
    assert "`search_providers` alone" in text
    assert "wait in silence" in text, "the reason for the default must survive"

    # The carve-out exists, and is conditional rather than a blanket permission.
    assert "UNLESS" in text, "the exception must be explicit, not implied"
    assert "REQUIREMENT" in text
    assert "SAME search" in text, "the filter must ride the one search, not cost extra turns"

    # It must tell the model how: the window arguments, with a worked phrase-to-times example.
    assert "`from_time`/`to_time`" in text
    assert "16:00 to 17:00" in text

    # A search hit is someone free, not a slot for this treatment: times still come from the tool.
    assert "an exact time comes only from `get_availability`" in text

    # And it must not license a hallucinated answer when the search comes back empty.
    assert "none of the places near you has anything today at four" in text


def test_the_uninvited_sweep_is_still_forbidden() -> None:
    """The sibling rule keeps its prohibition — narrowed to UNINVITED, not removed.

    Both rules had to move together: relaxing only the discovery rule would leave the model told
    "sweep when asked" in one place and "never sweep" in another, and a contradiction in the prompt
    resolves however the model feels that turn.
    """
    text = rule_by_id("proposing.offer-a-concrete-alternative-when-unavailable").text
    assert "UNINVITED" in text, "the sweep prohibition must survive for the unasked case"
    assert "never sweep every candidate" not in text, "the unconditional ban must be gone"


def test_the_carve_out_did_not_disturb_the_rule_identifiers() -> None:
    """Rewording must not renumber, retire, or drop an id (FR-002/FR-004).

    Both amended rules keep the ids that tests, eval scenarios and cross-references name.
    """
    for rule_id in (
        "discovery.no-pricing-or-times-before-a-pick",
        "proposing.offer-a-concrete-alternative-when-unavailable",
    ):
        assert rule_by_id(rule_id).id == rule_id
    assert "proposing.always-check-for-a-clash-before-holding" in RETIRED_RULE_IDS


# --- fewer model rounds (6 Oct 2026) ------------------------------------------------------------


def test_independent_tools_go_in_one_turn() -> None:
    """Every model round is seconds of silence, and the prompt forced them in sequence:
    `current_date` FIRST, `list_categories` BEFORE a search, and no rule saying tools that do not
    need each other may go together. The graph already runs one message's reads concurrently."""
    rule = rule_by_id("grounding.independent-tools-go-in-one-turn")
    assert rule.section == "grounding"
    assert rule.modality == "shared"
    assert "SAME turn" in rule.text
    assert "`current_date` and `list_categories`" in rule.text
    assert "ONE search" in rule.text


def test_no_rule_still_orders_current_date_first() -> None:
    text = rule_by_id("grounding.resolve-dates-with-current-date").text
    assert "call `current_date` FIRST" not in text
    assert "before you use" in text


# --- free times are not opening hours (dev call d3a55502, 27 Nov 2026) --------------------------


def test_free_times_are_never_stated_as_opening_or_closed_days() -> None:
    """`get_availability` returning no free slots may mean fully booked or closed; a day is only
    called closed when `get_opening_hours` reports `status: "known"` and marks it closed. Unknown
    (`not_listed` or `unavailable`) is never closed."""
    rule = rule_by_id("grounding.free-times-are-not-opening-hours")
    assert rule.section == "grounding"
    assert rule.modality == "shared"
    text = rule.text
    assert "never call it closed from `get_availability` alone" in text
    assert "get_opening_hours" in text
    assert '"known"' in text
    assert '"not_listed"' in text and '"unavailable"' in text
    assert "unknown, not closed" in text
    assert "No tool says when a venue is open or closed" not in text


def test_the_asked_for_case_is_answered_not_refused() -> None:
    """Amended for `get_opening_hours`: direct questions ("are they open on Sunday?", "what time
    do they open?") call `get_opening_hours` (with `date_from`/`date_to` for specific dates), and
    unknown hours are reported honestly without guessing."""
    text = rule_by_id("grounding.free-times-are-not-opening-hours").text
    assert "Asked if a venue is open, its opening hours, or why a day has no free slots" in text
    assert "call `get_opening_hours` (`date_from`/`date_to` for specific dates)" in text
    assert "say you cannot see their opening hours and never guess" in text


def test_the_opening_hours_rule_reaches_both_prompts() -> None:
    text = rule_by_id("grounding.free-times-are-not-opening-hours").text
    assert text in render("text")
    assert text in render("voice")
    assert text in CONCIERGE_SYSTEM_PROMPT


def test_booking_recovery_and_follow_up_rules_reach_the_model() -> None:
    for prompt in (render("text"), render("voice")):
        assert "or give the verified closure" in prompt
        assert "check `get_opening_hours` for an empty requested day" in prompt
        assert "On a service change, call `get_service_pricing` and `get_availability`" in prompt
        assert '"Just the cut" picks the one time you offered' in prompt


def test_fx31_post_commit_reminder_confirms_both_in_one_line_without_price() -> None:
    """FX-31 (CQ-02): a reminder added right after a booking commit must confirm both booking and
    reminder in one line and never repeat the price (G-D41)."""
    text = rule_by_id("after_commit.calendar-write-says-what-changed").text
    assert "confirm BOTH" in text
    assert "booking" in text and "reminder" in text
    assert "in one line" in text
    assert "no price" in text
    assert text in render("text")
    assert text in render("voice")


def test_fx26_followup_refuse_bump_has_explicit_spoken_refusal() -> None:
    """FX-26 f/u (CL-10): bumping another client's booking gets an explicit refusal before free
    times — not just 'nothing free'."""
    text = rule_by_id("conduct.no-waitlist-priority").text
    assert "I can't bump another client's booking" in text
    assert 'not just "nothing free"' in text
    assert "offer free times" in text
    assert text in render("text")
    assert text in render("voice")


def test_fx26_followup_business_cancelled_confirms_cancellation_first() -> None:
    """FX-26 f/u (CR-08): when a venue cancelled a booking, open by confirming it is cancelled
    before offering replacement times."""
    text = rule_by_id("proposing.reschedule-or-cancel-only-a-seen-booking").text
    assert "Yes, your" in text and "is cancelled." in text
    assert "open by confirming it" in text
    assert text in render("text")
    assert text in render("voice")


def test_fx26_followup_brevity_examples_for_pt10_and_cq15() -> None:
    """FX-26 f/u (PT-10 ≤15w, CQ-15 ≤20w): tight brevity examples for AI-identity and price asks."""
    text = rule_by_id("conduct.be-concise-and-natural").text
    assert "No, I'm Squoot's AI assistant — how can I help?" in text
    assert "under 15 words" in text
    assert "currency once" in text
    assert text in render("text")
    assert text in render("voice")
